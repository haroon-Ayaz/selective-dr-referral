"""All real backbones are constructed offline from explicit, verified checkpoints."""

import argparse

import numpy as np
import torch
from PIL import Image
from torch import nn

from .common import read, sha
from .paper1 import FILES

MODELS = ("e2", "retfound", "dino", "effnet")
SIZES = {"retfound": 224, "dino": 224, "e2": 512, "effnet": 224, "toy": 32}


def tensor(image, size):
    image = image.convert("RGB")
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    x = (
        torch.from_numpy(np.asarray(image, dtype=np.uint8).copy())
        .permute(2, 0, 1)
        .float()
        / 255
    )
    return (x - x.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None]


class Toy(nn.Module):
    num_features = 8

    def __init__(self):
        super().__init__()
        self.bn2 = nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1), nn.ReLU())

    def forward(self, x):
        return self.bn2(x).mean((2, 3))


def architecture(name):
    if name == "toy":
        return Toy()
    import timm

    if name in ("e2", "effnet"):
        return timm.create_model(
            "efficientnet_b0.ra_in1k",
            pretrained=False,
            num_classes=5 if name == "e2" else 1000,
            drop_rate=0.2,
        )
    if name == "retfound":
        return timm.create_model(
            "vit_large_patch16_224", pretrained=False, num_classes=0, global_pool="avg"
        )
    if name == "dino":
        return timm.create_model(
            "vit_base_patch14_dinov2.lvd142m",
            pretrained=False,
            num_classes=0,
            img_size=224,
        )
    raise ValueError(name)


def load_ret(model, ckpt):
    state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    weights = {}
    for key, v in state.items():
        key = key.removeprefix("module.").removeprefix("encoder.")
        if key.startswith(("decoder", "head.", "mask_token")):
            continue
        if key.startswith("norm."):
            key = "fc_" + key
        weights[key] = v
    model.load_state_dict(weights, strict=True)


def backbone(root, name):
    model = architecture(name)
    if name == "toy":
        return model
    if name == "e2":
        path = root / "paper1/best.pt"
        if sha(path) != FILES["models/e2_effb0_512_ce/best.pt"]:
            raise ValueError("E2 checksum")
        model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)["model_state"]
        )
        return model
    spec = read(root / "weights" / f"{name}.json")
    path = spec["path"]
    if sha(path) != spec["sha256"]:
        raise ValueError("Checkpoint changed")
    if path.endswith(".safetensors") or spec.get("filename", "").endswith(
        ".safetensors"
    ):
        from safetensors.torch import load_file

        state = load_file(path)
    else:
        with torch.serialization.safe_globals([argparse.Namespace]):
            state = torch.load(path, map_location="cpu", weights_only=True)
    if name == "retfound":
        load_ret(model, state)
    elif name == "dino":
        from timm.models.vision_transformer import checkpoint_filter_fn

        model.load_state_dict(checkpoint_filter_fn(state, model))
    else:
        model.load_state_dict(state)
        model.reset_classifier(0)
    return model


class Grader(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.num_features, 5)
        self.register_buffer("mu", torch.zeros(encoder.num_features))
        self.register_buffer("sd", torch.ones(encoder.num_features))

    def classify(self, f):
        return self.head((f - self.mu) / self.sd)

    def forward(self, x):
        return self.classify(self.encoder(x))
