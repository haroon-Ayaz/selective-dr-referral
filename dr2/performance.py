"""Cheap CUDA tuning and pipelined transfers. Throughput and allocated bytes are distinct."""

import time

import torch

from .common import budget, log


def pipeline(loader, device):
    if device.type != "cuda":
        yield from loader
        return
    copy = torch.cuda.Stream(device=device)

    def upload(batch):
        with torch.cuda.stream(copy):
            return tuple(t.to(device, non_blocking=True) for t in batch)

    it = iter(loader)
    item = upload(next(it))
    stream = torch.cuda.current_stream(device)
    for cpu in it:
        stream.wait_stream(copy)
        for t in item:
            t.record_stream(stream)
        next_item = upload(cpu)
        yield item
        item = next_item
    stream.wait_stream(copy)
    for t in item:
        t.record_stream(stream)
    yield item


@torch.no_grad()
def benchmark(model, size, device):
    """Forward-only benchmark on synthetic tensors. Leave room for inputs and concurrent processes."""
    model.eval()
    timings = []
    for b in (16, 32, 64, 128, 256):
        budget()
        torch.cuda.reset_peak_memory_stats()
        try:
            x = torch.randn(b, 3, size, size, device=device).contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(x)
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(4):
                    model(x)
                torch.cuda.synchronize()
                speed = 4 * b / (time.perf_counter() - start)
            del x
            peak = torch.cuda.max_memory_allocated() / 2**30
            timings.append(
                {
                    "batch": b,
                    "images_per_second": round(speed, 1),
                    "peak_gib": round(peak, 2),
                }
            )
            if (
                peak
                > 0.60 * torch.cuda.get_device_properties(device).total_memory / 2**30
            ):
                break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            break
    if not timings:
        raise RuntimeError("Even the minimum probe batch failed")
    fastest = max(t["images_per_second"] for t in timings)
    chosen = next(
        t["batch"] for t in timings if t["images_per_second"] >= 0.95 * fastest
    )
    log("Forward benchmark", timings, "selected", chosen)
    return {"batch": chosen, "timings": timings}


def normalizer(device):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device) * 255
    std = torch.tensor([0.229, 0.224, 0.225], device=device) * 255

    def apply(x):
        return ((x.float() - mean) / std).permute(0, 3, 1, 2)

    return apply


def augment_batch(x):
    # Independent spatial transforms on GPU, without per-example host synchronisation.
    for dim in (1, 2):
        flag = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
        x = torch.where(flag, x.flip(dim), x)
    flag = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
    return torch.where(flag, x.transpose(1, 2), x)


def gpu_cache(data_iter, count, size, device):
    if device.type != "cuda":
        return None
    need = count * size * size * 3
    if need > torch.cuda.mem_get_info()[0] * 0.12:
        return None
    features = torch.empty(count, size, size, 3, device=device, dtype=torch.uint8)
    labels = torch.empty(count, device=device, dtype=torch.long)
    i = 0
    for x, y in pipeline(data_iter, device):
        budget()
        features[i : i + len(y)] = x
        labels[i : i + len(y)] = y
        i += len(y)
    if i != count:
        raise ValueError("Incomplete training cache")
    log("Training images cached on GPU", round(need / 2**30, 2), "GiB")
    return features, labels
