#!/usr/bin/env python3
"""
Download the arXiv:2612.03693 TeX source tarball into a local directory and verify
its SHA-256 fingerprint against the audited 21-file TeX bundle.

We do not redistribute the authors' copyrighted LaTeX source in this repository;
run this helper once before executing scripts that parse tables from the TeX files.

Usage:
    python scripts/fetch_arxiv_tex.py --out data/tex-arxiv-2612.03693
"""
from __future__ import annotations

import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path

ARXIV_ID = "2612.03693"
ARXIV_EPRINT_URL = f"https://arxiv.org/e-print/{ARXIV_ID}"
EXPECTED_BUNDLE_SHA256 = "e5ad4758f47ff25f7e5785b2f1a0d23b9672af69fd43bb150ad061bdadde3b20"


def bundle_sha256(tex_dir: Path) -> tuple[str, int]:
    tex_files = sorted(p for p in tex_dir.glob("*.tex") if p.is_file())
    lines = []
    for p in tex_files:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {p.name}")
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return digest, len(tex_files)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch arXiv:2612.03693 TeX sources.")
    parser.add_argument("--out", type=Path, default=Path("data/tex-arxiv-2612.03693"), help="Destination directory")
    parser.add_argument("--verify-only", action="store_true", help="Only verify an existing directory")
    args = parser.parse_args()

    out_dir: Path = args.out
    if not args.verify_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        tar_path = out_dir.parent / f"arxiv-{ARXIV_ID}.tar.gz"
        print(f"Downloading {ARXIV_EPRINT_URL} -> {tar_path} ...")
        req = urllib.request.Request(ARXIV_EPRINT_URL, headers={"User-Agent": "song-yue-176-audit/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            tar_path.write_bytes(resp.read())
        with tarfile.open(tar_path, "r:gz") as tf:
            # Safe extraction: only regular files without path traversal
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                target = (out_dir / Path(member.name).name).resolve()
                if not str(target).startswith(str(out_dir.resolve())):
                    raise RuntimeError(f"Unsafe archive member: {member.name}")
                with tf.extractfile(member) as src:
                    target.write_bytes(src.read())
        tar_path.unlink(missing_ok=True)

    digest, count = bundle_sha256(out_dir)
    print(f"Found {count} .tex files in {out_dir}")
    print(f"Bundle SHA-256 : {digest}")
    print(f"Audited SHA-256: {EXPECTED_BUNDLE_SHA256}")
    if digest == EXPECTED_BUNDLE_SHA256:
        print("SHA-256 MATCH: exact audited 21-file arXiv:2612.03693 TeX bundle.")
    else:
        print("NOTE: SHA-256 differs (arXiv may have posted a newer revision). Verify table line numbers before running.")


if __name__ == "__main__":
    main()
