import os
import runpy
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


class DownloadTests(unittest.TestCase):
    def test_checksum_failure_then_retry(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "model.onnx"
            data = b"model"
            files = [("onnx/model.onnx", sha256(data).hexdigest())]
            script = str(Path(__file__).with_name("download.py"))
            with patch.dict(os.environ, VERITY_MODEL=folder), patch(
                "integrity.FILES", files
            ), patch("urllib.request.urlretrieve") as retrieve:
                retrieve.side_effect = lambda url, path: path.write_bytes(b"bad")
                with self.assertRaisesRegex(RuntimeError, "Unexpected model checksum"):
                    runpy.run_path(script)
                self.assertFalse(dest.exists())
                self.assertFalse(dest.with_suffix(".part").exists())

                retrieve.side_effect = lambda url, path: path.write_bytes(data)
                runpy.run_path(script)
                self.assertEqual(dest.read_bytes(), data)
                self.assertFalse(dest.with_suffix(".part").exists())
