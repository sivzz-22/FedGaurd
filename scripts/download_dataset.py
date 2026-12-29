"""Download CICIDS2017 CSV files from Hugging Face with LFS SHA-256 verification.

Uses only Python standard library modules so it works cleanly before installing ML deps.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

HF_REPO_ID = "c01dsnap/CIC-IDS2017"
HF_REVISION = "main"
TREE_API_URL = f"https://huggingface.co/api/datasets/{HF_REPO_ID}/tree/{HF_REVISION}"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB streaming chunks


def fetch_repo_tree() -> list[dict[str, Any]]:
    req = urllib.request.Request(
        TREE_API_URL,
        headers={"User-Agent": "FedGuard-Downloader/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(filename: str, dest: Path, expected_size: int | None, expected_sha256: str | None) -> dict[str, Any]:
    if dest.exists():
        actual_size = dest.stat().st_size
        size_ok = expected_size is None or actual_size == expected_size
        if size_ok:
            actual_sha256 = sha256_file(dest) if expected_sha256 else None
            if expected_sha256 is None or actual_sha256 == expected_sha256:
                print(f"[SKIP] {filename} already exists and passed verification ({actual_size:,} bytes).")
                return {
                    "filename": filename,
                    "path": str(dest),
                    "expected_size": expected_size,
                    "actual_size": actual_size,
                    "expected_sha256": expected_sha256,
                    "actual_sha256": actual_sha256,
                    "status": "verified_existing",
                }
            print(f"[RE-DOWNLOAD] {filename} SHA-256 mismatch.")
        else:
            print(f"[RE-DOWNLOAD] {filename} size mismatch ({actual_size} != {expected_size}).")

    encoded_name = urllib.parse.quote(filename, safe="")
    url = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/{HF_REVISION}/{encoded_name}"
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    print(f"[DOWNLOADING] {filename} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "FedGuard-Downloader/1.0"})
    downloaded = 0
    h = hashlib.sha256()
    last_pct = -10
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
        while True:
            chunk = resp.read(CHUNK_BYTES)
            if not chunk:
                break
            out.write(chunk)
            h.update(chunk)
            downloaded += len(chunk)
            if expected_size and expected_size > 0:
                pct = int(downloaded * 100 / expected_size)
                if pct >= last_pct + 25 or pct == 100:
                    print(f"  {filename}: {pct}% ({downloaded / (1024*1024):.1f} / {expected_size / (1024*1024):.1f} MiB)")
                    last_pct = pct

    actual_sha256 = h.hexdigest()
    if expected_size is not None and downloaded != expected_size:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch for {filename}: got {downloaded}, expected {expected_size}")
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {filename}: got {actual_sha256}, expected {expected_sha256}")

    tmp_path.replace(dest)
    print(f"[OK] {filename} verified ({downloaded:,} bytes).")
    return {
        "filename": filename,
        "path": str(dest),
        "expected_size": expected_size,
        "actual_size": downloaded,
        "expected_sha256": expected_sha256,
        "actual_sha256": actual_sha256,
        "status": "downloaded_and_verified",
    }


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Fetching repository tree for {HF_REPO_ID} ({HF_REVISION})...")
    tree = fetch_repo_tree()

    targets = [
        entry
        for entry in tree
        if entry.get("type") == "file"
        and (entry["path"].endswith(".csv") or entry["path"] in {"README.md", "LICENSE"})
    ]
    targets.sort(key=lambda e: (not e["path"].endswith(".csv"), e["path"]))

    print(f"Found {len(targets)} target files (no PCAPs or archives).")
    results: list[dict[str, Any]] = []
    for entry in targets:
        filename = entry["path"]
        expected_size = entry.get("size")
        lfs_info = entry.get("lfs") or {}
        expected_sha256 = lfs_info.get("oid")
        dest = RAW_DIR / filename
        result = download_file(filename, dest, expected_size, expected_sha256)
        results.append(result)

    manifest = {
        "repo_id": HF_REPO_ID,
        "revision": HF_REVISION,
        "total_files": len(results),
        "total_bytes": sum(r["actual_size"] for r in results),
        "files": results,
    }
    manifest_path = REPORTS_DIR / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved download manifest to {manifest_path}")
    print(f"Total verified size: {manifest['total_bytes'] / (1024*1024):.2f} MiB across {len(results)} files.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (urllib.error.URLError, RuntimeError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
