import math
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from dr2.common import read, rows, table
from dr2.data import external, groups, prepare
from dr2.evaluate import score, summary
from dr2.fetch import extract, fetch
from dr2.model import Grader, architecture, load_ret
from dr2.risk import (
    auc,
    binomial_lower,
    evaluate,
    fit,
    local_split,
    metrics,
    prob,
    scores,
    wilson,
)
from dr2.train import restore, train
from dr2.xai import alignment, explain, gradcam, inputs
from scripts.export import export

torch.set_num_threads(2)
CPU = torch.device("cpu")


def image(p, i=0):
    p.parent.mkdir(exist_ok=True, parents=True)
    x = np.random.default_rng(i).integers(30, 210, size=(48, 64, 3), dtype=np.uint8)
    x[:, 0:3] = 0
    Image.fromarray(x).save(p)
    return p


def fake(root):
    data = root / "raw/mmrdr/MMRDR/MMRDR-CFP"
    labels = []
    split = []
    for i in range(30):
        key = ("tr" if i < 24 else "ts") + f"{i:06}"
        rel = "img/" + key + ".jpg"
        image(data / rel, i)
        labels.append({"type": "FP", "image": rel, "grade": i % 5})
        split.append(
            {
                "image_id": key,
                "subset": "train" if i < 18 else "val" if i < 24 else "test",
            }
        )
    table(data / "FP.csv", labels)
    table(root / "paper1/split_v1.csv", split)
    table(root / "paper1/test_with_train_copy.csv", [{"image_id": key}])
    d = root / "raw/idrid/A. Segmentation"
    image(d / "1. Original Images/a. Training Set/IDRiD_01.jpg", 41)
    m = np.zeros((48, 64), dtype=np.uint8)
    m[10:18, 10:18] = 255
    mask = d / "2. Groundtruths/IDRiD_01_MA.tif"
    mask.parent.mkdir(parents=True)
    Image.fromarray(m).save(mask)
    b = root / "raw/idrid/B. Disease Grading"
    image(b / "IDRiD_01.jpg", 42)
    table(
        b / "IDRiD_Disease Grading_Training Labels.csv",
        [{"Image name": "IDRiD_01", "Retinopathy grade": 4}],
    )


class RiskTests(unittest.TestCase):
    def test_rates(self):
        y = np.array([2, 4, 1, 0, 3, 3])
        p = np.eye(5)[[0, 1, 1, 2, 3, 0]]
        a = metrics(y, p, np.array([0, 1, 1, 1, 1, 0], bool))
        self.assertEqual(a["retained_miss"], 0.5)
        self.assertEqual(a["miss_per_all_ref"], 0.25)
        self.assertEqual(a["grade4_missed"], 1)
        self.assertEqual(a["false_positive"], 1)
        self.assertIsNone(metrics(y, p, np.zeros(6, bool))["retained_miss"])
        self.assertAlmostEqual(wilson(16, 203)[0], 0.049, places=3)
        self.assertAlmostEqual(auc(np.array([True, False]), np.ones(2)), 0.5)

    def test_binomial(self):
        for k, n in [(0, 18), (1, 120), (7, 200), (16, 1000)]:
            self.assertAlmostEqual(
                binomial_lower(k, n),
                sum(math.comb(n, j) * 0.05**j * 0.95 ** (n - j) for j in range(k + 1)),
                places=12,
            )

    def test_ltt_and_crc(self):
        z = np.array([[0, 0, 1, 0, 0]] * 300 + [[1, 0, 0, 0, 0]] * 50)
        y = np.full(len(z), 2)
        policies = fit(z, y)
        a = {r["policy"]: r for r in evaluate(z, y, policies)}
        self.assertEqual(a["LTT_retained"]["missed"], 0)
        self.assertEqual(a["LTT_retained"]["retained_ref"], 300)
        self.assertEqual(a["CRC_all_ref"]["missed"], 0)
        self.assertEqual(a["LTT_retained"]["T"], 1.0)
        self.assertEqual(a["R1"]["review"], 350)
        self.assertEqual(fit(z[:10], y[:10])[-1]["cutoff"], None)
        self.assertEqual(fit(z[:10], y[:10])[-2]["cutoff"], None)

    def test_crc_conservative(self):
        rng = np.random.default_rng(4)
        for size in [19, 30, 100, 501]:
            z = rng.normal(size=(size, 5))
            y = np.full(size, 2)
            r = list(evaluate(z, y, fit(z, y)))[-2]
            self.assertLessEqual((r["missed"] + 1) / (r["all_ref"] + 1), 0.05)

    def test_disjoint(self):
        g = np.repeat(np.arange(300), 2)
        parts, held = local_split(g, 42)
        self.assertEqual(list(parts), [50, 100, 250])
        for ix in parts.values():
            self.assertFalse(set(g[ix]) & set(g[held]))
            self.assertTrue(set(ix) <= set(parts[250]))

    def test_stability(self):
        self.assertAlmostEqual(prob([[1e5, 0, -1e6, 0, 0]])[0, 0], 1.0)
        with self.assertRaises(ValueError):
            prob([[math.nan] * 5])
        self.assertEqual(scores(prob([[0, 0, 0, 1, 0]]), True)[0], 2.0)


class Files(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.r = Path(t.name)

    def test_guard(self):
        with patch.dict("os.environ", {}, clear=True), self.assertRaises(SystemExit):
            fetch(self.r, "mmrdr")

    def test_zip(self):
        a = self.r / "a.zip"
        with zipfile.ZipFile(a, "w") as f:
            f.writestr("../escape", "x")
        with self.assertRaises(ValueError):
            extract(a, self.r / "b")

    def test_aptos_messidor(self):
        d = self.r / "aptos"
        image(d / "train_images/abc.png")
        table(d / "train.csv", [{"id_code": "abc", "diagnosis": "3"}])
        self.assertEqual(external(d, "aptos")[0]["grade"], 3)
        table(d / "train.csv", [{"id_code": "absent", "diagnosis": "3"}])
        with self.assertRaises(ValueError):
            external(d, "aptos")
        d = self.r / "raw/messidor"
        image(d / "abc.JPG")
        table(
            d / "messidor_data.csv",
            [
                {"image_id": "abc.jpg", "adjudicated_dr_grade": "3.0"},
                {"image_id": "xyz", "adjudicated_dr_grade": ""},
            ],
        )
        self.assertEqual(len(external(d, "messidor")), 1)
        with self.assertRaises(ValueError):
            prepare(self.r, "messidor", 0)

    def test_groups(self):
        rec = [
            {"id": str(i), "group": str(i // 2), "digest": str(i % 2)} for i in range(4)
        ]
        groups(rec, self.r)
        self.assertEqual(len({r["group"] for r in rec}), 1)

    def test_masks(self):
        fake(self.r)
        a = prepare(self.r, "idrid_masks", 0, False)[0]
        b = prepare(self.r, "idrid", 0, False)[0]
        self.assertNotEqual(a["path"], b["path"])
        _, fov, m = inputs(a, 32, CPU)
        self.assertEqual(alignment(m["MA"].astype(float), m["MA"], fov)["mass"], 1.0)
        self.assertIsNone(alignment(np.zeros_like(fov), m["MA"], fov)["mass"])
        Image.new("L", (20, 20)).save(a["MA"])
        with self.assertRaises(ValueError):
            inputs(a, 32, CPU)

    def test_end_to_end(self):
        fake(self.r)
        for name in ["mmrdr", "idrid", "idrid_masks"]:
            prepare(self.r, name, 0, False)
        run = train(self.r, "toy", CPU, probe_epochs=2, workers=0, batch=4)
        score(self.r, run, ["mmrdr", "idrid"], CPU, 4, 0)
        before = (run / "mmrdr_fixed.csv").read_bytes()
        score(self.r, run, ["mmrdr"], CPU, 4, 0)
        self.assertEqual(before, (run / "mmrdr_fixed.csv").read_bytes())
        self.assertEqual(rows(run / "mmrdr_no_links.csv")[0]["n"], "5")
        summary(self.r)
        explain(self.r, run, "idrid_masks", CPU, steps=4, grid=4)
        m = rows(run / "xai_idrid_masks_4_4/metrics.csv")
        self.assertEqual({x["method"] for x in m}, {"gradcam", "ig", "occlusion"})
        self.assertTrue((self.r / "results/comparison.csv").exists())
        with tarfile.open(export(self.r)) as z:
            self.assertFalse(
                any(x.startswith(("raw/", "cache/")) for x in z.getnames())
            )
        with self.assertRaises(ValueError):
            train(self.r, "toy", CPU, probe_epochs=3, workers=0, batch=4)
        pred = run / "predictions/mmrdr_test.csv"
        pred.write_text("corrupt")
        with self.assertRaises(ValueError):
            score(self.r, run, ["mmrdr"], CPU, 4, 0)

    def test_resume(self):
        fake(self.r)
        prepare(self.r, "mmrdr", 0, False)
        run = train(
            self.r,
            "toy",
            CPU,
            mode="full",
            epochs=1,
            probe_epochs=2,
            workers=0,
            batch=4,
        )
        (run / "ready.json").unlink()
        train(
            self.r,
            "toy",
            CPU,
            mode="full",
            epochs=1,
            probe_epochs=2,
            workers=0,
            batch=4,
        )
        self.assertEqual(len(read(run / "ready.json")["history"]), 3)
        restore(self.r, run, CPU)

    def test_adapters(self):
        from timm.models.vision_transformer import VisionTransformer

        with torch.device("meta"):
            for name in ("retfound", "dino", "e2", "effnet"):
                m = architecture(name)
                self.assertGreater(m.num_features, 0)
        v = VisionTransformer(
            img_size=32,
            patch_size=8,
            embed_dim=16,
            depth=2,
            num_heads=2,
            num_classes=0,
            global_pool="avg",
        )
        ck = {k.replace("fc_norm.", "norm."): t for k, t in v.state_dict().items()}
        ck["mask_token"] = torch.ones(1)
        load_ret(v, {"model": ck})
        target = Grader(v).eval()
        self.assertEqual(gradcam(target, torch.randn(1, 3, 32, 32)).shape, (32, 32))
        del ck["pos_embed"]
        with self.assertRaises(RuntimeError):
            load_ret(v, {"model": ck})
