import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from dr2.common import rows
from dr2.data import prepare
from dr2.evaluate import adapted
from dr2.model import Toy, tensor
from dr2.performance import augment_batch, normalizer
from dr2.risk import fit
from dr2.train import Photos, forward
from tests.test_study import CPU, fake


class Parallel(unittest.TestCase):
    def test_preparation_and_loader_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fake(root)
            a = prepare(root, "mmrdr", 0, False)
            b = prepare(root, "mmrdr", 2, False)
            self.assertEqual(a, b)
            data = rows(root / "manifests/mmrdr.csv")
            model = Toy()
            serial = forward(model, data, 32, 5, 0, CPU)
            parallel = forward(model, data, 32, 5, 2, CPU)
            self.assertTrue(torch.equal(serial, parallel))
            x, _y = Photos(data, 32)[0]
            with Image.open(data[0]["processed"]) as img:
                torch.testing.assert_close(normalizer(CPU)(x[None])[0], tensor(img, 32))
            expected = x.sum((0, 1))
            self.assertTrue(
                torch.equal(augment_batch(x[None])[0].sum((0, 1)), expected)
            )

    def test_local_repeats(self):
        rng = np.random.default_rng(3)
        z = rng.normal(size=(516, 5))
        y = rng.integers(0, 5, len(z))
        rec = [
            dict(
                group=str(i), grade=y[i], **{f"logit_{j}": v for j, v in enumerate(row)}
            )
            for i, row in enumerate(z)
        ]
        out = list(adapted(rec, fit(z[:100], y[:100]), 2))
        self.assertEqual({r["n"] for r in out}, {266})
        self.assertEqual(len(out), 2 * 4 * 7)

    def test_token_needed(self):
        from dr2.fetch import resolve

        with (
            patch("dr2.fetch.guard"),
            patch.dict("os.environ", {}, clear=True),
            self.assertRaisesRegex(ValueError, "HF_TOKEN"),
        ):
            resolve("retfound")

    def test_paired_bootstrap(self):
        from dr2.compare import paired

        a = np.array([[1, 1, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1]])
        b = a.copy()
        stats = paired(["A", "A", "B"], a, b)
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["delta_miss"], 0.0)
        self.assertEqual(stats["miss_high"], 0.0)
        a[0, 0] = 0
        self.assertEqual(paired(["A", "A", "B"], a, b)["delta_miss"], -0.5)

class ReleaseLayouts(unittest.TestCase):
    def test_idrid_partitions(self):
        from dr2.data import external
        from dr2.common import table
        from tests.test_study import image
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            for i, group in enumerate(("Training","Testing")):
                image(d / (group + " Set") / "IDRiD_001.jpg",i)
                table(d / ("Disease Grading " + group + ".csv"),
                      [{"Image name":"IDRiD_001","Retinopathy grade":i}])
            records=external(d,"idrid")
            self.assertEqual({r["id"]:r["grade"] for r in records},
                             {"training_IDRiD_001":0,"testing_IDRiD_001":1})

    def test_public_aptos_labels(self):
        from dr2.data import external
        from dr2.common import table
        from tests.test_study import image
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            for i, group in enumerate(("train_1","valid","test")):
                image(d / (group + "_images") / f"{i}.png",i)
                table(d / (group + ".csv"),[{"id_code":str(i),"diagnosis":i}])
            records=external(d,"aptos")
            self.assertEqual([r['grade'] for r in records],[0,1,2])

    def test_real_efficientnet_cam(self):
        from dr2.xai import gradcam
        from dr2.model import architecture
        net=architecture('e2').eval().requires_grad_(False)
        self.assertEqual(tuple(gradcam(net,torch.rand(1,3,64,64)).shape),(64,64))


class BatchNormTuning(unittest.TestCase):
    """Regression: last-block tuning must not move BatchNorm running statistics."""

    @staticmethod
    def encoder():
        from torch import nn

        class Encoder(nn.Module):
            num_features = 4

            def __init__(self):
                super().__init__()
                self.stem = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4))
                self.blocks = nn.Sequential(
                    nn.Sequential(nn.Conv2d(4, 4, 1), nn.BatchNorm2d(4), nn.Dropout(0.5))
                )

            def forward(self, x):
                return self.blocks(self.stem(x)).mean((2, 3))

        return Encoder()

    def check(self, net, mode):
        from torch import nn
        from dr2.train import train_mode

        train_mode(net, mode)
        norms = [m for m in net.encoder.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        self.assertTrue(norms)
        self.assertFalse(any(m.training for m in norms))
        before = [(m.running_mean.clone(), m.running_var.clone()) for m in norms]
        net(torch.randn(8, 3, 32, 32) * 5 + 3)
        for (mean, var), m in zip(before, norms):
            self.assertTrue(torch.equal(mean, m.running_mean))
            self.assertTrue(torch.equal(var, m.running_var))

    def test_toy_modes(self):
        from dr2.model import Grader

        net = Grader(self.encoder())
        for mode in ("last", "full"):
            self.check(net, mode)
        self.check(net, "last")
        self.assertTrue(net.encoder.blocks[-1][2].training)
        self.assertFalse(net.encoder.stem.training)
        self.check(net, "full")
        self.assertTrue(net.encoder.stem.training)

    def test_real_efficientnet(self):
        try:
            import timm  # noqa: F401
        except ImportError:
            self.skipTest("timm not installed")
        from dr2.model import Grader, architecture

        encoder = architecture("effnet")
        encoder.reset_classifier(0)
        self.check(Grader(encoder), "last")
