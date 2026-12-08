import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentic_opd.replay import validate_manifests


class ReplayValidationTests(unittest.TestCase):
    def test_rejects_sample_changed_after_manifest_was_written(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sample = root / "sample.pt"
            sample.write_bytes(b"original scored sample")
            (root / "rollout_0.pt").touch()
            manifest = {
                "format": "offline_opd_sample_manifest_v1",
                "rollout_id": 0,
                "sample_files": [sample.name],
                "sample_indices": [0],
                "sample_sha256": [hashlib.sha256(sample.read_bytes()).hexdigest()],
            }
            with patch.dict(sys.modules, {"torch": SimpleNamespace(load=lambda *args, **kwargs: manifest)}):
                self.assertEqual(validate_manifests(root), 1)
                sample.write_bytes(b"modified scored sample")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    validate_manifests(root)

    def test_rejects_relative_path_outside_sample_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest_dir = root / "manifests"
            manifest_dir.mkdir()
            (manifest_dir / "rollout_0.pt").touch()
            sample = root / "outside.pt"
            sample.write_bytes(b"outside")
            manifest = {
                "format": "offline_opd_sample_manifest_v1",
                "rollout_id": 0,
                "sample_files": ["../outside.pt"],
                "sample_indices": [0],
                "sample_sha256": [hashlib.sha256(sample.read_bytes()).hexdigest()],
            }
            with patch.dict(sys.modules, {"torch": SimpleNamespace(load=lambda *args, **kwargs: manifest)}):
                with self.assertRaisesRegex(ValueError, "escapes its declared root"):
                    validate_manifests(manifest_dir)
