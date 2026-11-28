#!/usr/bin/env python3
"""Network-free tests of revision discovery, reuse, updates, offline and corruption."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
spec = importlib.util.spec_from_file_location("sync", Path(__file__).resolve().parents[1] / "scripts/unbound-sync.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
REPO = "nokeepai/Inkling-2-Mini-Unbound"
NAMES = ["config.json", "model.safetensors.index.json", "tokenizer.json", m.MTP, m.TARGET]
R1 = "a" * 40
R2 = "b" * 40


class SyncTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "cache"
        self.legacy = Path(self.tmp.name) / "legacy"
        self.legacy.mkdir()
        config = {"model_type": "inkling2_loop", "quantization_config": {"quant_method": "modelopt"},
                  "text_config": {"num_hidden_layers": 24, "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}},
                  "mtp_config": {"enabled": True}}
        self.blobs = {"config.json": json.dumps(config).encode(),
                      "model.safetensors.index.json": json.dumps({"weight_map": {"x": m.TARGET}}).encode(),
                      "tokenizer.json": b"tokenizer", m.MTP: b"mtp", m.TARGET: b"target-1"}
        self.revision = R1
        self.downloads = []
        self.calls = []
        self.addCleanup(patch.stopall)
        patch.object(m, "curl", side_effect=self.fake_curl).start()

    def fake_curl(self, url, out=None):
        self.calls.append(url)
        if out is None:
            siblings = []
            for n, body in self.blobs.items():
                row = {"rfilename": n, "size": len(body)}
                if n.endswith(".safetensors"):
                    row["lfs"] = {"sha256": hashlib.sha256(body).hexdigest(), "size": len(body)}
                else:
                    row["blobId"] = hashlib.sha1(("blob %d\0" % len(body)).encode() + body).hexdigest()
                siblings.append(row)
            return json.dumps({"sha": self.revision, "siblings": siblings}).encode()
        name = url.rsplit("/", 1)[-1]
        self.assertIn("/resolve/" + self.revision + "/", url)
        self.downloads.append(name)
        out.write_bytes(self.blobs[name])
        return b""

    def sync(self, mode="sync"):
        return m.sync(self.root, REPO, "main", self.legacy, NAMES, mode)

    def test_update_reuse_offline(self):
        (self.legacy / m.TARGET).write_bytes(self.blobs[m.TARGET])
        first, data = self.sync()
        self.assertNotIn(m.TARGET, self.downloads)
        self.assertEqual(data["revision"], R1)
        self.downloads.clear()
        self.sync()
        self.assertEqual(self.downloads, [])
        self.revision = R2
        self.blobs[m.TARGET] = b"target-2"
        second, _ = self.sync()
        self.assertEqual(self.downloads, [m.TARGET])
        self.assertEqual((first / m.TARGET).read_bytes(), b"target-1")
        self.assertEqual((second / m.TARGET).read_bytes(), b"target-2")
        self.calls.clear()
        cached, _ = self.sync("cached")
        self.assertEqual(cached, second)
        self.assertEqual(self.calls, [])
        (second / m.TARGET).write_bytes(b"corrupt!")
        with self.assertRaises(ValueError):
            self.sync("cached")

    def test_plan_no_writes(self):
        dest, data = self.sync("plan")
        self.assertEqual(data["revision"], R1)
        self.assertFalse(dest.exists())
        self.assertFalse(self.root.exists())
        self.assertEqual(self.downloads, [])

    def test_incompatible_layout_preserves_current(self):
        first, _ = self.sync()
        self.revision = R2
        self.blobs.pop(m.TARGET)
        with self.assertRaises(ValueError):
            self.sync()
        cached, _ = self.sync("cached")
        self.assertEqual(first, cached)


if __name__ == "__main__":
    unittest.main()
