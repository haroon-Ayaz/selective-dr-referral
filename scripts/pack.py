"""Build a deterministic source-only upload, also usable without git."""

import hashlib
import re
import zipfile
from pathlib import Path


def package(base):
    members = [
        base / f
        for f in (
            "LICENSE",
            "README.md",
            "DATA.md",
            "docs/REPRODUCING.md",
            "requirements.txt",
            ".gitignore",
            "scripts/pod.sh",
        )
    ]
    for folder in ["dr2", "tests", "scripts"]:
        members.extend(sorted((base / folder).glob("*.py")))
    archive = base / "selective-dr-referral-pod.zip"
    tmp = archive.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in members:
            if not path.is_file() or path.is_symlink():
                raise ValueError(path.name)
            body = path.read_bytes()
            if re.search(
                rb"\bhf_[a-zA-Z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----", body
            ):
                raise ValueError("Potential secret in " + path.name)
            item = zipfile.ZipInfo("selective-dr-referral/" + str(path.relative_to(base)))
            z.writestr(item, body, compress_type=zipfile.ZIP_DEFLATED)
    tmp.replace(archive)
    print(
        len(members),
        "files",
        archive.stat().st_size,
        "bytes",
        hashlib.sha256(archive.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    package(Path(__file__).resolve().parents[1])
