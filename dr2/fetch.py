"""Explicit pod-only retrieval. Do not send unrelated credentials to dataset hosts."""

import json
import os
import shutil
import stat
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import budget, dump, guard, log, sha, temp
from .paper1 import BASE, FILES

RET = "YukunZhou/RETFound_mae_natureCFP"
DINO = "timm/vit_base_patch14_dinov2.lvd142m"
EFF = "timm/efficientnet_b0.ra_in1k"
FIG = "https://api.figshare.com/v2/articles/29423747"


def stream(url, path, expected=None, algorithm="sha256", size=None):
    guard()
    import requests

    if not url.startswith("https://"):
        raise ValueError("Expected an HTTPS URL")

    def ok(p):
        return (
            p.is_file()
            and p.stat().st_size > 0
            and (not size or p.stat().st_size == size)
            and (not expected or sha(p, algorithm) == expected.lower())
        )

    if ok(path):
        return
    t = temp(path)
    for i in range(4):
        budget()
        try:
            offset = t.stat().st_size if t.exists() else 0
            if size and offset >= size:
                offset = 0
            with requests.get(
                url,
                headers={"Range": f"bytes={offset}-"} if offset else {},
                stream=True,
                timeout=(15, 90),
            ) as r:
                if r.status_code == 416:
                    t.unlink(missing_ok=True)
                r.raise_for_status()
                if "text/html" in r.headers.get("content-type", ""):
                    raise ValueError("Login page")
                if r.status_code == 206 and not r.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {offset}-"):
                    raise ValueError("Bad resume range")
                with t.open("ab" if r.status_code == 206 else "wb") as f:
                    for block in r.iter_content(2**21):
                        budget()
                        f.write(block)
            if not ok(t):
                t.unlink(missing_ok=True)
                raise ValueError("Checksum or length mismatch")
            t.replace(path)
            log("Verified", path.name)
            return
        except (requests.RequestException, ValueError) as exc:
            if i == 3:
                raise RuntimeError(
                    f"{path.name} failed ({type(exc).__name__}). Check access and checksum."
                ) from None
            time.sleep(2**i)


def extract(archive, dest):
    """Handle ordinary and nested ZIPs without following links or escaping dest."""
    dest.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(archive) as z:
        # Some public APTOS archives repartition the labelled cohort into three folds.
        labelled_folds = {"train_1.csv", "test.csv", "valid.csv"} <= set(z.namelist())
        for info in z.infolist():
            budget()
            name = info.filename.replace("\\", "/")
            if info.is_dir() or "__MACOSX" in name or Path(name).name.startswith("._"):
                continue
            if (
                stat.S_ISLNK(info.external_attr >> 16)
                or ".." in Path(name).parts
                or Path(name).is_absolute()
            ):
                raise ValueError("Unsafe archive member")
            if "test_images" in name and "aptos" in dest.parts and not labelled_folds:
                continue
            out = dest / name
            if not out.resolve().is_relative_to(dest.resolve()):
                raise ValueError(name)
            if not out.exists() or out.stat().st_size != info.file_size:
                t = temp(out)
                with z.open(info) as src, t.open("wb") as f:
                    shutil.copyfileobj(src, f)
                t.replace(out)
            if out.suffix.lower() == ".zip":
                extract(out, out.with_suffix(""))


def mmr(root):
    guard()
    import requests

    d = root / "raw/mmrdr"
    if (d / ".complete").exists():
        return
    meta = requests.get(FIG, timeout=30).json()
    files = {r["name"]: r for r in meta["files"] if r["name"].startswith("MMRDR.zip.")}
    if sorted(files) != [f"MMRDR.zip.{i:03d}" for i in range(1, 10)]:
        raise ValueError("Check Figshare version and split archive names")
    parts = root / "archives/mmrdr"

    def part(item):
        name, r = item
        checksum = r.get("computed_md5") or r.get("supplied_md5")
        if not checksum:
            raise ValueError(name)
        stream(
            r["downloadUrl"] if "downloadUrl" in r else r["download_url"],
            parts / name,
            checksum,
            "md5",
            r["size"],
        )

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(part, files.items()))
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "7z",
            "x",
            "-y",
            str(parts / "MMRDR.zip.001"),
            "-o" + str(d),
            "MMRDR-CFP/*",
            "MMRDR/MMRDR-CFP/*",
        ],
        check=True,
    )
    if len(list(d.rglob("MMRDR-CFP/FP.csv"))) != 1:
        raise ValueError("Missing FP.csv")
    dump(
        d / ".complete",
        {
            "version": meta.get("version"),
            "files": {k: r.get("computed_md5") for k, r in files.items()},
        },
    )


def resolve(name):
    guard()
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url

    repo = {"retfound": RET, "dino": DINO, "effnet": EFF}[name]
    token = (
        (os.getenv("HF_TOKEN") or os.getenv("RUNPOD_SECRET_HF_TOKEN"))
        if name == "retfound"
        else False
    )
    if name == "retfound" and (not token or token.startswith("{{")):
        raise ValueError("Provide HF_TOKEN from RunPod Secrets")
    info = HfApi(token=token).model_info(repo)
    if name == "retfound":
        options = [
            x.rfilename
            for x in info.siblings
            if x.rfilename.endswith((".pth", ".pt", ".safetensors"))
        ]
        filename = os.getenv("RET_FILE") or (options[0] if len(options) == 1 else None)
        if filename not in options:
            raise ValueError(f"Select RET_FILE from {options}")
    else:
        filename = "model.safetensors"
    get_hf_file_metadata(hf_hub_url(repo, filename, revision=info.sha), token=token)
    return repo, filename, info.sha, token


def weights(root, name):
    from huggingface_hub import hf_hub_download

    repo, filename, rev, token = resolve(name)
    path = Path(
        hf_hub_download(
            repo, filename, revision=rev, cache_dir=root / "hf", token=token
        )
    )
    dump(
        root / "weights" / f"{name}.json",
        {
            "path": str(path.resolve()),
            "repo": repo,
            "filename": filename,
            "revision": rev,
            "sha256": sha(path),
        },
    )


def fetch(root, name):
    guard()
    root = Path(root).resolve()
    if name == "mmrdr":
        return mmr(root)
    if name == "paper1":

        def get(rel):
            stream(BASE + rel, root / "paper1" / Path(rel).name, FILES[rel])

        with ThreadPoolExecutor(5) as ex:
            list(ex.map(get, FILES))
        return
    if name in ("retfound", "dino", "effnet"):
        return weights(root, name)
    dest = root / "raw" / name
    if (dest / ".complete").exists():
        return
    cache = root / "archives" / name
    cache.mkdir(parents=True, exist_ok=True)
    # Pre-authorised direct ZIP URLs, or stage files directly on the pod.
    urls = json.loads(os.environ.get(name.upper() + "_URLS", "[]"))
    if not isinstance(urls, list):
        raise TypeError("Expected an array of URLs")
    if not urls and name not in ("aptos", "messidor") and not list(cache.glob("*.zip")):
        raise ValueError("Provide authorised ZIP URLs or archives for " + name)
    if name == "messidor" and not urls and not list(cache.glob("*.zip")):
        raise ValueError("Supply ADCIS image archive(s) first")

    def get_zip(item):
        i, url = item
        stream(url, cache / f"file{i}.zip")

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get_zip, enumerate(urls)))
    if name == "aptos" and not list(cache.glob("*.zip")):
        subprocess.run(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                "aptos2019-blindness-detection",
                "-p",
                str(cache),
            ],
            check=True,
        )
    if name == "messidor" and not os.getenv("MESSIDOR_LABELS_INCLUDED"):
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "google-brain/messidor2-dr-grades",
                "-p",
                str(cache),
            ],
            check=True,
        )
    archives = sorted(cache.glob("*.zip"))
    if not archives:
        raise ValueError("No archives found")
    for z in archives:
        extract(z, dest)
    if name == "messidor":
        # Preserve the specialist CSV if an image mirror contains an identically named CSV.
        labels = []
        for archive in archives:
            with zipfile.ZipFile(archive) as z:
                for member in z.namelist():
                    if Path(member).name.lower() == "messidor_data.csv":
                        body = z.read(member)
                        if b"adjudicated_dr_grade" in body.splitlines()[0]:
                            labels.append(body)
        if len(set(labels)) > 1:
            raise ValueError("Conflicting grade sources")
        if labels:
            copies = list(dest.rglob("messidor_data.csv"))
            if len(copies) != 1:
                raise ValueError("Ambiguous Messidor label files")
            copies[0].write_bytes(labels[0])
    dump(dest / ".complete", {z.name: sha(z) for z in archives})
