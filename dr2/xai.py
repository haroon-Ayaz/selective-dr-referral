"""Assess signed evidence for referral, separately from spatial localisation."""

import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .common import budget, dump, log, read, rows, sha, table
from .crop import pad_to_square
from .data import geometry
from .model import tensor
from .train import restore


def margin(logits):
    return torch.logsumexp(logits[:, 2:], 1) - torch.logsumexp(logits[:, :2], 1)


def gradcam(net, x):
    enc = getattr(net, "encoder", net)
    layer = enc.blocks[-1].norm1 if hasattr(enc, "num_prefix_tokens") else enc.bn2
    store = []
    hook = layer.register_forward_hook(lambda m, args, out: store.append(out))
    try:
        score = margin(net(x.detach().requires_grad_(True))).sum()
        a = store[0]
        g = torch.autograd.grad(score, a)[0]
        if a.ndim == 3:

            def reshape(t):
                patch = t[:, enc.num_prefix_tokens :, :]
                side = math.isqrt(patch.shape[1])
                return patch.transpose(1, 2).reshape(1, -1, side, side)

            a, g = reshape(a), reshape(g)
        cam = (a * g.mean((2, 3), keepdim=True)).sum(1, keepdim=True).relu()
        return F.interpolate(cam, x.shape[-2:], mode="bilinear", align_corners=False)[
            0, 0
        ].detach()
    finally:
        hook.remove()


def integrated(net, x, base, steps=32, chunk=8):
    total = torch.zeros_like(x)
    for start in range(0, steps, chunk):
        budget()
        alpha = (
            torch.arange(start, min(start + chunk, steps), device=x.device) + 0.5
        ) / steps
        xx = (
            (base + alpha[:, None, None, None] * (x - base))
            .detach()
            .requires_grad_(True)
        )
        g = torch.autograd.grad(margin(net(xx)).sum(), xx)[0]
        total += g.sum(0, keepdim=True)
    return ((x - base) * total / steps).sum(1)[0].relu()


@torch.no_grad()
def occlude(net, x, base, grid=8, chunk=16):
    n = x.shape[-1]
    ref = margin(net(x))
    out = torch.zeros((n, n), device=x.device)
    bounds = [(i * n // grid, (i + 1) * n // grid) for i in range(grid)]
    rects = [(a, b, c, d) for a, b in bounds for c, d in bounds]
    for start in range(0, len(rects), chunk):
        budget()
        group = rects[start : start + chunk]
        xx = x.repeat(len(group), 1, 1, 1)
        for view, (a, b, c, d) in zip(xx, group):
            view[:, a:b, c:d] = base[0, :, a:b, c:d]
        diff = ref - margin(net(xx))
        for val, (a, b, c, d) in zip(diff, group):
            out[a:b, c:d] = val
    return out.relu()


def inputs(row, size, device):
    with Image.open(row["path"]) as im:
        shape = im.size
        image, box = geometry(im)
    x = tensor(image, size).unsqueeze(0).to(device)
    fov = np.asarray(image.convert("L").resize((size, size))) > 10
    if not fov.any():
        raise ValueError("Empty field of view")
    masks = {}
    for key in ["MA", "HE", "EX", "SE", "OD"]:
        if not row.get(key):
            continue
        with Image.open(row[key]) as mask:
            if mask.size != shape:
                raise ValueError(f"Unaligned mask {row['id']} {key}")
            # Area pooling on binary pixels to avoid losing tiny microaneurysms.
            a = np.asarray(pad_to_square(mask.convert("L").crop(box))) > 0
            pooled = F.adaptive_max_pool2d(
                torch.from_numpy(a.astype("float32"))[None, None], size
            )
            masks[key] = pooled[0, 0].numpy().astype(bool) & fov
    masks["lesions"] = np.logical_or.reduce([m for k, m in masks.items() if k != "OD"])
    return x, fov, masks


def alignment(heat, mask, fov):
    a = heat[fov]
    m = mask[fov]
    out = {
        "pixels": int(m.sum()),
        "area_fraction": float(m.mean()),
        "mass": None,
        "enrichment": None,
        "pointing": None,
    }
    if m.any() and a.sum() > 0:
        mass = float(a[m].sum() / a.sum())
        out.update(
            mass=mass,
            enrichment=float(mass / m.mean()),
            pointing=float(m[a == a.max()].mean()),
        )
    return out


@torch.no_grad()
def perturbations(x, base, heat, fov, seed=42):
    # Top 10% versus equal-size uniformly random and 180-degree rotated ranks.
    idx = np.flatnonzero(fov)
    k = max(1, round(0.1 * len(idx)))
    if heat[fov].sum() <= 0:
        return None
    rng = np.random.default_rng(seed)

    def top(a):
        order = rng.permutation(idx)
        return order[np.argsort(a.ravel()[order], kind="stable")[-k:]]

    selections = [top(heat), top(heat[::-1, ::-1])] + [
        rng.choice(idx, k, replace=False) for _ in range(4)
    ]
    obs = x.repeat(len(selections), 1, 1, 1)
    for v, ix in zip(obs, selections):
        v.flatten(1)[:, ix] = base[0].flatten(1)[:, ix]
    return obs


@torch.no_grad()
def deletion(net, x, base, heats, fov, seed):
    variants = {key: perturbations(x, base, h, fov, seed) for key, h in heats.items()}
    valid = {k: v for k, v in variants.items() if v is not None}
    if not valid:
        return {}
    obs = torch.cat(list(valid.values()))
    drops = (margin(net(x)) - margin(net(obs))).reshape(len(valid), 6).cpu().numpy()
    return {
        name: {
            "drop": float(d[0]),
            "rotated": float(d[1]),
            "random": float(d[2:].mean()),
        }
        for name, d in zip(valid, drops)
    }


def explain(root, run, cohort, device, limit=0, steps=32, grid=8):
    from torchvision.transforms.functional import gaussian_blur

    if run.name == "e2-probe-42" and not (run / "config.json").exists():
        # Historical E2 is fixed. Run its mask analysis during MMRDR preparation.
        from .train import build
        model, cfg = build(root, "e2", 42, device).eval(), {"size": 512}
    else:
        model, cfg = restore(root, run, device)
    model.requires_grad_(False)
    manifest = root / "manifests" / f"{cohort}.csv"
    records = rows(manifest)
    directory = run / f"xai_{cohort}_{steps}_{grid}"
    results = []
    settings = directory / "settings.json"
    fingerprint = sha(manifest)
    if settings.exists() and read(settings)["manifest"] != fingerprint:
        raise ValueError("Mask manifest changed")
    dump(
        settings,
        {"manifest": fingerprint, "steps": steps, "grid": grid, "limit": limit},
    )
    for n, row, loaded in prefetch(records[: limit or None], directory, cfg["size"]):
        budget()
        path = directory / (row["id"] + ".json")
        if not path.exists():
            x, fov, masks = loaded
            x = x.to(device)
            base = gaussian_blur(x, 21, 5.0)
            with torch.no_grad():
                pred = int(model(x).argmax(1))
            maps = {
                "gradcam": gradcam(model, x),
                "ig": integrated(model, x, base, steps),
                "occlusion": occlude(model, x, base, grid),
            }
            detail = []
            heats = dict(zip(maps, torch.stack(list(maps.values())).cpu().numpy()))
            deltas = deletion(model, x, base, heats, fov, 42 + n)
            for method, heat in heats.items():
                if not np.isfinite(heat).all():
                    raise ValueError("Invalid attribution")
                delta = deltas.get(method, {})
                for lesion, mask in masks.items():
                    detail.append(
                        dict(
                            id=row["id"],
                            pred=pred,
                            method=method,
                            lesion=lesion,
                            zero_map=not bool(heat[fov].sum()),
                            **alignment(heat, mask, fov),
                            **delta,
                        )
                    )
            dump(path, detail)
        results += read(path)
        if n % 10 == 0:
            log("XAI", run.name, cohort, n + 1)
    from .compare import aggregate_xai

    table(directory / "metrics.csv", results)
    table(directory / "summary.csv", list(aggregate_xai(results)))


def prefetch(records, directory, size):
    """Decode and align masks ahead of attribution, with bounded host memory."""
    with ThreadPoolExecutor(3) as pool:
        pending = deque()

        def take():
            n, row, job = pending.popleft()
            return n, row, job.result() if job else None

        for n, row in enumerate(records):
            path = directory / (row["id"] + ".json")
            job = (
                None
                if path.exists()
                else pool.submit(inputs, row, size, torch.device("cpu"))
            )
            pending.append((n, row, job))
            if len(pending) >= 4:
                yield take()
        while pending:
            yield take()
