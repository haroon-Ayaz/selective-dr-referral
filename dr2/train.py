"""Frozen-feature probes plus optional end-to-end or last-block tuning."""

import random
import time

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .common import budget, dump, log, read, rows, sha, temp
from .model import SIZES, Grader, backbone
from .performance import augment_batch, gpu_cache, normalizer, pipeline


class Photos(Dataset):
    def __init__(self, data, size, augment=False):
        self.data, self.size = data, size

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        r = self.data[i]
        with Image.open(r["processed"]) as img:
            img = img.convert("RGB")
            if self.size != img.width:
                img = img.resize((self.size, self.size), Image.Resampling.BICUBIC)
            x = torch.from_numpy(np.array(img, dtype=np.uint8))
        return x, int(r["grade"])


def loader(data, size, batch, workers, device, augment=False):
    # Bound in-flight shared batches on containers with small /dev/shm.
    import os

    if workers and device.type == "cuda" and os.path.isdir("/dev/shm"):
        import shutil

        safe = int(
            shutil.disk_usage("/dev/shm").free * 0.65 / (2 * batch * size * size * 3)
        )
        workers = min(safe, workers)
    return DataLoader(
        Photos(data, size, augment),
        batch_size=batch,
        shuffle=augment,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=bool(workers and augment),
    )


def save(path, obj):
    t = temp(path)
    torch.save(obj, t)
    t.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def amp(device):
    return torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    )


@torch.no_grad()
def forward(net, data, size, batch, workers, device, stay=False):
    net.eval()
    start = time.monotonic()
    chunks = []
    normalize = normalizer(device)
    for i, (x, _) in enumerate(
        pipeline(loader(data, size, batch, workers, device), device)
    ):
        budget()
        with amp(device):
            out = net(normalize(x))
        chunks.append(out.float())
        if i in (2, 10) or i % 50 == 49:
            if device.type == "cuda":
                torch.cuda.synchronize()
            log(
                "forward",
                i + 1,
                "batches",
                round((i + 1) * batch / (time.monotonic() - start), 1),
                "images/s",
            )
    out = torch.cat(chunks)
    if not torch.isfinite(out).all():
        raise ValueError("Non-finite outputs")
    return out if stay else out.cpu()


def fit_probe(net, data, size, batch, workers, device, epochs):
    f = forward(net.encoder, data, size, batch, workers, device, stay=True)
    y = torch.tensor([int(r["grade"]) for r in data], device=device)
    net.mu.copy_(f.mean(0))
    net.sd.copy_(f.std(0, unbiased=False).clamp_min(1e-5))
    opt = torch.optim.AdamW(net.head.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    history = []
    for epoch in range(epochs):
        budget()
        total = 0.0
        for ix in torch.randperm(len(y), device=device).split(256):
            loss = nn.functional.cross_entropy(net.classify(f[ix]), y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(ix)
        sched.step()
        history.append(
            {"stage": "probe", "epoch": epoch + 1, "loss": float(total / len(y))}
        )
    return history


def train_mode(net, mode):
    """Set module modes for one tuning epoch.

    The probe head and net.mu/net.sd were fitted on eval-mode encoder features, so
    BatchNorm layers stay in eval mode with their running statistics fixed. Letting
    them use per-batch statistics shifted EfficientNet's features away from what the
    head expected and made last-block tuning diverge. Their affine weights still
    train. LayerNorm encoders (RETFound, DINOv2) are unaffected.
    """
    net.train()
    if mode == "last":
        net.encoder.eval()
        net.encoder.blocks[-1].train()
    for m in net.encoder.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def tune(net, data, size, batch, workers, device, epochs, mode, run):
    if mode == "full":
        net.encoder.requires_grad_(True)
    else:
        net.encoder.blocks[-1].requires_grad_(True)
        for key in ("norm", "fc_norm"):
            if hasattr(net.encoder, key):
                getattr(net.encoder, key).requires_grad_(True)
    params = [p for p in net.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": params, "lr": 1e-5}, {"params": net.head.parameters(), "lr": 1e-4}],
        weight_decay=0.01,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    normalize = normalizer(device)
    cached = gpu_cache(
        loader(data, size, max(batch, 64), workers, device), len(data), size, device
    )
    it = None if cached else loader(data, size, batch, workers, device, True)

    def batches():
        if cached:
            for idx in torch.randperm(len(data), device=device).split(batch):
                yield cached[0][idx], cached[1][idx]
        else:
            yield from pipeline(it, device)

    steps = (len(data) + batch - 1) // batch
    ck = run / "resume.pt"
    history = []
    if ck.exists():
        state = torch.load(ck, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        history = state["history"]
        del state
    for epoch in range(len(history), epochs):
        seed_all(read(run / "config.json")["seed"] + epoch)
        train_mode(net, mode)
        total = 0.0
        start = time.monotonic()
        for step, (x, y) in enumerate(batches()):
            budget()
            opt.zero_grad(set_to_none=True)
            with amp(device):
                loss = nn.functional.cross_entropy(net(normalize(augment_batch(x))), y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(y)
            if step in (5, 25) or step % 100 == 99:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                log(
                    "train",
                    epoch + 1,
                    step + 1,
                    steps,
                    "estimated epoch seconds",
                    round((time.monotonic() - start) * steps / (step + 1)),
                )
        sched.step()
        history.append(
            {"stage": mode, "epoch": epoch + 1, "loss": float(total / len(data))}
        )
        save(
            ck,
            {
                "model": net.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "history": history,
            },
        )
        log(history[-1])
    return history


def dataset(root, name, split):
    records = [
        r for r in rows(root / "manifests" / f"{name}.csv") if r["split"] == split
    ]
    if not records:
        raise ValueError(f"Empty {name} {split}")
    return records


def build(root, name, seed, device):
    seed_all(seed)
    encoder = backbone(root, name).requires_grad_(False).eval()
    if device.type == "cuda" and name in ("effnet", "e2"):
        encoder.to(memory_format=torch.channels_last)
    return (encoder if name == "e2" else Grader(encoder)).to(device)


def train(
    root,
    name,
    device,
    seed=42,
    mode="probe",
    epochs=3,
    probe_epochs=20,
    batch=64,
    workers=6,
):
    if name == "e2" and mode != "probe":
        raise ValueError("E2 is a fixed historical checkpoint")
    if min(epochs, probe_epochs, batch) < 1:
        raise ValueError("Invalid schedule")
    run = root / "runs" / f"{name}-{mode}-{seed}"
    cfg = {
        "name": name,
        "mode": mode,
        "seed": seed,
        "epochs": epochs,
        "probe_epochs": probe_epochs,
        "batch": batch,
        "manifest": sha(root / "manifests/mmrdr.csv"),
        "size": SIZES[name],
    }
    if name not in ("e2", "toy"):
        cfg["weights"] = read(root / "weights" / f"{name}.json")["sha256"]
    # Inference chunk size can change across GPU hosts without changing a linear probe's SGD batch.
    if (run / "config.json").exists() and mode == "probe":
        cfg["batch"] = read(run / "config.json")["batch"]
    if (run / "config.json").exists() and read(run / "config.json") != cfg:
        raise ValueError("Conflicting run configuration. Use a separate root.")
    dump(run / "config.json", cfg)
    if (run / "ready.json").exists():
        return run
    net = build(root, name, seed, device)
    history = []
    if name != "e2":
        data = dataset(root, "mmrdr", "train")
        probe = run / "probe.pt"
        if mode != "probe" and not probe.exists():
            cached = root / "runs" / f"{name}-probe-{seed}"
            if (cached / "ready.json").exists():
                old = read(cached / "config.json")
                if all(
                    cfg.get(k) == old.get(k)
                    for k in (
                        "manifest",
                        "weights",
                        "probe_epochs",
                        "size",
                        "seed",
                        "name",
                    )
                ):
                    import shutil

                    target = temp(probe)
                    shutil.copyfile(cached / "probe.pt", target)
                    target.replace(probe)
        if probe.exists():
            state = torch.load(probe, map_location="cpu", weights_only=True)
            net.head.load_state_dict(state["head"])
            net.mu.copy_(state["mu"])
            net.sd.copy_(state["sd"])
            history = state["history"]
        else:
            history = fit_probe(
                net, data, SIZES[name], batch, workers, device, probe_epochs
            )
            save(
                probe,
                {
                    "head": net.head.state_dict(),
                    "mu": net.mu,
                    "sd": net.sd,
                    "history": history,
                },
            )
        if mode != "probe":
            history += tune(
                net, data, SIZES[name], batch, workers, device, epochs, mode, run
            )
            save(run / "tuned.pt", net.state_dict())
    dump(run / "ready.json", {"history": history})
    log("Ready", run)
    return run


def restore(root, run, device):
    cfg = read(run / "config.json")
    if not (run / "ready.json").exists():
        raise ValueError("Run incomplete")
    if sha(root / "manifests/mmrdr.csv") != cfg["manifest"]:
        raise ValueError("MMRDR manifest changed")
    if (
        "weights" in cfg
        and read(root / "weights" / f"{cfg['name']}.json")["sha256"] != cfg["weights"]
    ):
        raise ValueError("Pretrained model changed")
    net = build(root, cfg["name"], cfg["seed"], device)
    if cfg["mode"] != "probe":
        net.load_state_dict(
            torch.load(run / "tuned.pt", map_location="cpu", weights_only=True)
        )
    elif cfg["name"] != "e2":
        state = torch.load(run / "probe.pt", map_location="cpu", weights_only=True)
        net.head.load_state_dict(state["head"])
        net.mu.copy_(state["mu"])
        net.sd.copy_(state["sd"])
    return net.eval(), cfg
