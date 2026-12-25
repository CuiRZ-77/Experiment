"""Download the assignment's test data: 50 arXiv papers + COCO128 images.

Robust variant: sequential downloads with generous timeouts + retries so a
throttling arXiv endpoint can't poison the whole run.

Usage:
    python scripts/prepare_data.py --papers
    python scripts/prepare_data.py --images
    python scripts/prepare_data.py --all
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "Experiment2.md"
PAPERS_DIR = ROOT / "data" / "papers_raw"
IMAGES_DIR = ROOT / "data" / "images"
COCO_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
# GitHub can time out on some networks; try mirrors after the direct URL.
COCO_MIRRORS = [
    "https://ghproxy.net/" + COCO_URL,
    "https://gh-proxy.com/" + COCO_URL,
]
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36"}


def parse_papers():
    text = SPEC.read_text(encoding="utf-8")
    rows = re.findall(r"\|\s*(.+?)\s*\|\s*\[PDF\]\((https://arxiv\.org/pdf/[^)]+)\)\s*\|", text)
    out = []
    for i, (title, url) in enumerate(rows, 1):
        slug = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:60]
        out.append((i, title, url, f"{i:02d}_{slug}.pdf"))
    return out


def download_one(url: str, dest: Path, timeout: int = 240, retries: int = 4) -> str:
    if dest.exists() and dest.stat().st_size > 10_000:
        return f"skip  {dest.name} ({dest.stat().st_size // 1024} KB)"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = None
    for attempt in range(1, retries + 1):
        try:
            if tmp.exists():
                tmp.unlink()
            # arxiv needs a "real" browser-ish Accept header nowadays
            h = dict(HEADERS)
            h["Accept"] = "application/pdf,*/*"
            r = requests.get(url, headers=h, timeout=(30, timeout), stream=True, allow_redirects=True)
            r.raise_for_status()
            got = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 15):
                    if chunk:
                        f.write(chunk)
                        got += len(chunk)
            if got <= 10_000:
                raise RuntimeError(f"too small ({got} bytes)")
            tmp.replace(dest)
            return f"ok    {dest.name} ({got // 1024} KB)"
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * attempt)
    if tmp.exists():
        tmp.unlink()
    return f"FAIL  {dest.name}: {last}"


def do_papers():
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    rows = parse_papers()
    print(f"downloading {len(rows)} papers (sequential, robust) -> {PAPERS_DIR}", flush=True)
    ok = fail = 0
    for i, title, url, fname in rows:
        line = download_one(url, PAPERS_DIR / fname)
        print(f"[{i:02d}] {line}", flush=True)
        if line.startswith("FAIL"):
            fail += 1
        else:
            ok += 1
    print(f"papers done: ok={ok} fail={fail}", flush=True)


def do_images():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(IMAGES_DIR.glob("*.jpg"))
    if len(existing) >= 128:
        print(f"images already present: {len(existing)}", flush=True)
        return
    tmp_zip = ROOT / "data" / "coco128.zip"
    if not (tmp_zip.exists() and tmp_zip.stat().st_size > 1_000_000):
        last = None
        for url in [COCO_URL, *COCO_MIRRORS]:
            try:
                print(f"downloading {url}", flush=True)
                r = requests.get(url, headers=HEADERS, timeout=(30, 300), stream=True)
                r.raise_for_status()
                with open(tmp_zip, "wb") as f:
                    for chunk in r.iter_content(1 << 15):
                        f.write(chunk)
                if tmp_zip.stat().st_size > 1_000_000:
                    break
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"  mirror failed: {e}", flush=True)
        else:
            raise RuntimeError(f"failed to download COCO128 from all sources: {last}")
    print(f"extracting {tmp_zip}", flush=True)
    with zipfile.ZipFile(tmp_zip) as zf:
        for name in zf.namelist():
            if "/images/train2017/" in name and not name.endswith("/"):
                tgt = IMAGES_DIR / Path(name).name
                if not tgt.exists():
                    tgt.write_bytes(zf.read(name))
    print(f"images done: {len(list(IMAGES_DIR.glob('*.jpg')))}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", action="store_true")
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.papers or a.all:
        do_papers()
    if a.images or a.all:
        do_images()
    if not (a.papers or a.images or a.all):
        ap.print_help()


if __name__ == "__main__":
    sys.exit(main())
