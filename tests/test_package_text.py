import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from conversion import package_text


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = json.loads((package_text.ROOT / "conversion/board-tested.json").read_text())

    def stage(self, model, chip, corrupt=False):
        src = self.root / model / chip
        src.mkdir(parents=True)
        dest = src / "stage"
        (src / "intermediate.pkl").write_bytes(b"exclude")
        for file in self.manifest[model][chip]:
            (src / file).write_bytes(file.encode())
            if not corrupt:
                self.manifest[model][chip][file] = hashlib.sha256(file.encode()).hexdigest()
        with patch.object(package_text.json, "loads", return_value=self.manifest):
            config = package_text.stage(src, dest, model, chip)
        files = {p.name for p in dest.rglob("*") if p.is_file()}
        self.assertEqual(files, set(self.manifest[model][chip]))
        return config

    def test_only_board_files_are_staged(self):
        self.assertEqual(sum(map(len, self.manifest.values())), 7)
        self.assertNotIn("rk3572", self.manifest["MiniCPM5-2B"])
        for model, targets in self.manifest.items():
            for chip in targets:
                with self.subTest(model=model, chip=chip):
                    config = self.stage(model, chip)
                    self.assertEqual(config["TARGET_PLATFORM"], chip)
                    if chip in ("rk3576", "rk3588"):
                        self.assertEqual(config["RKLLM_TOOLKIT_VERSION"], "1.3.1")
                        self.assertTrue(config["MODEL_FILE"].endswith("_w8a8.rkllm"))
                    else:
                        self.assertEqual(config["RKNN3_TOOLKIT_VERSION"], "1.2.0")
                        family = "rk3572" if chip == "rk3572" else "rk182x"
                        self.assertIn(f"env-{family}-host-1.2.0-", config["BASE_IMAGE"])

    def test_rejects_changed_bytes(self):
        with self.assertRaisesRegex(ValueError, "Untested artifact"):
            self.stage("MiniCPM5-1B", "rk3572", corrupt=True)
