import hashlib
import io
import json
import unittest
from unittest.mock import patch

from conversion import catalog_text as catalog


class CatalogTests(unittest.TestCase):
    def hub(self, model, family, revision, wrong=False):
        tested = json.loads((catalog.ROOT / "conversion/board-tested.json").read_text())[model]
        files = []
        for chip, artifacts in tested.items():
            prefix = chip.upper() if family == "RKLLM" else chip.upper() + "/w4a16"
            for file, digest in artifacts.items():
                files.append({"rfilename": prefix + "/" + file, "lfs": {"sha256": "0" * 64 if wrong else digest}})
        info = dict(id=f"HanzoHuang/{model}-{family}", sha=revision, private=False, siblings=files)
        return io.BytesIO(json.dumps(info).encode())

    def test_matrix_pins_revision_and_does_not_replace_legacy_2b(self):
        revision = "a" * 40
        results = {}
        for model in ("MiniCPM5-1B", "MiniCPM5-2B"):
            for family in ("RKNN3", "RKLLM"):
                with patch.object(catalog.urllib.request, "urlopen", return_value=self.hub(model, family, revision)):
                    files = catalog.definitions(model, family, revision)
                    results.update({str(k): v for k, v in files.items()})
        self.assertEqual(len(results), 7)
        for values in results.values():
            self.assertIn("/resolve/" + revision + "/", values)
        self.assertIn("models/llm/minicpm5-2b/rk1820/w4a16-1.2.0.env", results)
        native = results["models/llm/minicpm5-1b/rk3572/w4a16.env"]
        self.assertIn("HOST_RUNTIME_TAG=env-rk3572-host-1.2.0-", native)
        self.assertIn("/RK3572/w4a16/", native)

    def test_reject_mutable_ref_and_mismatched_digest(self):
        args = ("MiniCPM5-1B", "RKLLM", "b" * 40)
        with self.assertRaises(ValueError):
            catalog.definitions(*args[:2], "main")
        with patch.object(catalog.urllib.request, "urlopen", return_value=self.hub(*args, wrong=True)):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                catalog.definitions(*args)

    def test_ordinary_git_file(self):
        with patch.object(catalog.urllib.request, "urlopen", return_value=io.BytesIO(b"graph")):
            catalog.verify("example", hashlib.sha256(b"graph").hexdigest(), {})
