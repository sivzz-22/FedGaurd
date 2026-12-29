"""Phase 1 verification tests: dataset acquisition and inspection artifacts."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
REPORTS_DIR = ROOT / "reports"
MANIFEST_PATH = REPORTS_DIR / "download_manifest.json"
INSPECTION_JSON_PATH = REPORTS_DIR / "dataset_inspection.json"
INSPECTION_MD_PATH = REPORTS_DIR / "dataset_inspection_report.md"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class TestPhase1Dataset(unittest.TestCase):
    def test_download_manifest_exists_and_valid(self) -> None:
        self.assertTrue(MANIFEST_PATH.exists(), f"Missing {MANIFEST_PATH}")
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(manifest["repo_id"], "c01dsnap/CIC-IDS2017")
        csv_entries = [f for f in manifest["files"] if f["filename"].endswith(".csv")]
        self.assertEqual(len(csv_entries), 8, "Expected 8 CICIDS2017 CSV files.")

        for entry in manifest["files"]:
            path = RAW_DIR / entry["filename"]
            self.assertTrue(path.exists(), f"Missing downloaded file: {path}")
            self.assertEqual(path.stat().st_size, entry["actual_size"])
            if entry["expected_size"] is not None:
                self.assertEqual(path.stat().st_size, entry["expected_size"])
            if entry["expected_sha256"] is not None:
                self.assertEqual(sha256_file(path), entry["expected_sha256"])

    def test_no_pcap_or_archive_files_downloaded(self) -> None:
        forbidden_suffixes = {".pcap", ".pcapng", ".zip", ".tar", ".gz", ".7z"}
        for path in RAW_DIR.iterdir():
            self.assertNotIn(path.suffix.lower(), forbidden_suffixes, f"Unexpected large/archive file: {path.name}")

    def test_inspection_artifacts_exist_and_consistent(self) -> None:
        self.assertTrue(INSPECTION_JSON_PATH.exists(), f"Missing {INSPECTION_JSON_PATH}")
        self.assertTrue(INSPECTION_MD_PATH.exists(), f"Missing {INSPECTION_MD_PATH}")

        report = json.loads(INSPECTION_JSON_PATH.read_text(encoding="utf-8"))
        summary = report["summary"]
        self.assertEqual(summary["num_files"], 8)
        self.assertGreater(summary["total_rows"], 0)
        self.assertGreater(summary["num_raw_labels"], 1)
        self.assertEqual(
            sum(f["num_rows"] for f in report["per_file"]),
            summary["total_rows"],
        )
        self.assertEqual(
            sum(report["global_labels_raw"].values()),
            summary["total_rows"],
        )
        self.assertEqual(len(summary["schema_mismatches"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
