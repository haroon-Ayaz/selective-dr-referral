import argparse
import os
import shutil
import sys
from pathlib import Path

from .common import budget, dump, guard, log, rows, sha
from .data import EXPECTED, EXT, prepare
from .fetch import fetch, resolve

MODELS = ("retfound", "dino", "effnet", "e2")


def device():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected CUDA and BF16 support")
    d = torch.device("cuda")
    x = torch.randn(128, 128, device=d, dtype=torch.bfloat16)
    if not (x @ x).isfinite().all():
        raise RuntimeError("CUDA matrix multiply failed")
    return d


def check(root, names):
    import numpy
    import PIL
    import timm
    import torch
    import torchvision

    device()
    if (
        shutil.disk_usage(root).free < 45 * 2**30
        and not (root / "raw/mmrdr/.complete").exists()
    ):
        raise RuntimeError("Too little workspace for fresh downloads")
    if not shutil.which("7z"):
        raise RuntimeError("7z is required")
    info = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "timm": timm.__version__,
        "torchvision": torchvision.__version__,
        "python": sys.version,
        "pillow": PIL.__version__,
        "numpy": numpy.__version__,
        "free_gib": shutil.disk_usage(root).free // 2**30,
        "cpu": os.cpu_count(),
    }
    log(info)
    for name in names:
        if name == "e2":
            continue
        repo, file, rev, _ = resolve(name)
        log("Read access confirmed", repo, file, rev)
    dump(root / "results/platform.json", info)


def verify(root, names):
    import torch

    from .evaluate import unpack
    from .paper1 import FILES, TEMPERATURE
    from .risk import evaluate, fit
    from .train import build, dataset, forward

    d = device()
    for rel, digest in FILES.items():
        if sha(root / "paper1" / Path(rel).name) != digest:
            raise ValueError(rel)
    data = dataset(root, "mmrdr", "train")
    val = dataset(root, "mmrdr", "val")
    test = dataset(root, "mmrdr", "test")
    if (len(data), len(val), len(test)) != (7625, 1268, 2225):
        raise ValueError("Split mismatch")

    def historical(split, subset):
        labels = {r["id"]: r["grade"] for r in subset}
        recs = rows(root / "paper1" / f"{split}.csv")
        if {r["image_id"]: r["true_grade"] for r in recs} != labels:
            raise ValueError("E2 label drift")
        return unpack([dict(r, grade=r["true_grade"]) for r in recs])

    rules = fit(*historical("val", val), t=TEMPERATURE)
    r2 = next(
        r for r in evaluate(*historical("test", test), rules) if r["policy"] == "R2"
    )
    if (r2.get("review"), r2.get("missed"), r2.get("retained_ref")) != (802, 16, 203):
        raise ValueError("Historical comparison failed")
    from .performance import benchmark

    for name in names:
        from .model import SIZES

        model = build(root, name, 42, d)
        output = forward(model, data[:4], SIZES[name], 4, 0, d)
        if output.shape != (4, 5):
            raise ValueError(name)
        log("Forward pass OK", name)
        dump(root / "results" / f"bench_{name}.json", benchmark(model, SIZES[name], d))
        del model
        torch.cuda.empty_cache()
    log("Preflight complete. No training performed.")


def main():
    parser = argparse.ArgumentParser(
        description="Selective DR referral experiments on a RunPod GPU host"
    )
    parser.add_argument(
        "--root", type=Path, default=Path(os.getenv("DR_ROOT", "/workspace/dr2"))
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for k in ("check", "verify"):
        p = sub.add_parser(k)
        p.add_argument("models", nargs="+", choices=MODELS)
    p = sub.add_parser("fetch")
    p.add_argument("name", choices=["mmrdr", "paper1", "ddr", *EXT, *MODELS[:3]])
    p = sub.add_parser("prepare")
    p.add_argument("name", choices=EXPECTED)
    p.add_argument("--workers", type=int, default=8)
    for k in ("train", "score", "xai"):
        p = sub.add_parser(k)
        p.add_argument("model", choices=MODELS)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--mode", choices=["probe", "last", "full"], default="probe")
        if k != "xai":
            p.add_argument("--batch", type=int, default=64)
            p.add_argument("--workers", type=int, default=6)
        if k == "train":
            p.add_argument("--epochs", type=int, default=3)
            p.add_argument("--probe-epochs", type=int, default=20)
        if k == "score":
            p.add_argument(
                "--cohorts", nargs="+", choices=["mmrdr", *EXT], default=["mmrdr"]
            )
            p.add_argument("--repeats", type=int, default=10)
        if k == "xai":
            p.add_argument(
                "--cohort", choices=["idrid_masks", "ddr"], default="idrid_masks"
            )
            p.add_argument("--limit", type=int, default=0)
    sub.add_parser("compare")
    sub.add_parser("summary")
    a = parser.parse_args()
    guard()
    budget()
    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if a.cmd == "fetch":
        fetch(root, a.name)
    elif a.cmd == "prepare":
        prepare(root, a.name, a.workers)
    elif a.cmd == "check":
        check(root, a.models)
    elif a.cmd == "verify":
        verify(root, a.models)
    elif a.cmd == "compare":
        from .compare import compare

        compare(root)
    elif a.cmd == "summary":
        from .evaluate import summary

        summary(root)
    else:
        from .train import train

        if a.cmd != "xai" and a.batch == 0:
            from .common import read

            if a.mode != "probe":
                raise ValueError("Choose an explicit batch size for fine-tuning")
            a.batch = read(root / "results" / f"bench_{a.model}.json")["batch"]
        run = root / "runs" / f"{a.model}-{a.mode}-{a.seed}"
        if a.cmd == "train":
            train(
                root,
                a.model,
                device(),
                a.seed,
                a.mode,
                a.epochs,
                a.probe_epochs,
                a.batch,
                a.workers,
            )
        if a.cmd == "score":
            from .evaluate import score, summary

            score(root, run, a.cohorts, device(), a.batch, a.workers, a.repeats)
            summary(root)
        if a.cmd == "xai":
            from .xai import explain

            explain(root, run, a.cohort, device(), a.limit)


if __name__ == "__main__":
    main()
