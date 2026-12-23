"""Small synthetic archives exercise deployment without reading actual models."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_models", ROOT / "scripts/prepare_models.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class PrepareModelsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.target = self.base / "models"
        self.archive = self.base / "models.zip"
        self.manifest = self.base / "manifest.json"
        self.payloads = {"gpt.pth": b"tiny-model", "hf_cache/example/config.json": b'{"ok":true}'}
        self.write_manifest()

    def write_manifest(self, payloads=None):
        payloads = self.payloads if payloads is None else payloads
        files = {
            name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in payloads.items()
        }
        self.manifest.write_text(json.dumps({"files": files}), encoding="utf-8")

    def write_archive(self, payloads=None, extra=None):
        payloads = self.payloads if payloads is None else payloads
        with zipfile.ZipFile(self.archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name, data in payloads.items():
                bundle.writestr(prepare.ARCHIVE_PREFIX + name, data)
            for name, data in (extra or {}).items():
                bundle.writestr(name, data)

    def test_restore_streams_verified_members_and_ignores_unrequested_archive_paths(self):
        self.write_archive(extra={
            prepare.ARCHIVE_PREFIX + "LICENSE": b"demo-license",
            "../../escape.txt": b"never-extract",
            prepare.ARCHIVE_PREFIX + "../escape.txt": b"never-extract",
        })
        result = prepare.prepare_models(self.target, self.archive, self.manifest)
        self.assertTrue(result["ready"], result)
        self.assertEqual((result["checked"], result["reused"], result["restored"]), (2, 0, 2))
        for name, data in self.payloads.items():
            self.assertEqual((self.target / name).read_bytes(), data)
        self.assertEqual((self.target / "LICENSE").read_bytes(), b"demo-license")
        self.assertFalse((self.base / "escape.txt").exists())
        self.assertEqual(list(self.target.rglob("*.partial")), [])

    def test_repeated_prepare_reuses_all_files_without_opening_an_archive(self):
        self.write_archive()
        first = prepare.prepare_models(self.target, self.archive, self.manifest)
        self.assertTrue(first["ready"])
        with patch.object(prepare.zipfile, "ZipFile", side_effect=AssertionError("must reuse")):
            second = prepare.prepare_models(self.target, self.base / "absent.zip", self.manifest)
        self.assertTrue(second["ready"])
        self.assertEqual((second["checked"], second["reused"], second["restored"]), (2, 2, 0))

    def test_bad_archive_hash_does_not_replace_an_existing_file(self):
        self.target.mkdir()
        original = b"old-model!"
        (self.target / "gpt.pth").write_bytes(original)
        corrupt = dict(self.payloads)
        corrupt["gpt.pth"] = b"bad-model!"  # Same length as the valid model; exercise SHA verification.
        self.write_archive(corrupt)
        result = prepare.prepare_models(self.target, self.archive, self.manifest)
        self.assertFalse(result["ready"])
        self.assertIn("SHA-256 mismatch", " ".join(result["errors"]))
        self.assertEqual((self.target / "gpt.pth").read_bytes(), original)
        self.assertEqual(list(self.target.rglob("*.partial")), [])

    def test_missing_models_without_archive_report_each_required_path(self):
        result = prepare.prepare_models(self.target, manifest=self.manifest)
        self.assertFalse(result["ready"])
        self.assertEqual(result["checked"], 2)
        self.assertIn("--archive", " ".join(result["errors"]))
        for relative in self.payloads:
            self.assertIn(relative, " ".join(result["errors"]))

    def test_manifest_rejects_traversal_absolute_and_windows_unsafe_paths(self):
        for relative in (".", "../escape.bin", "/absolute.bin", "C:/escape.bin", "a/../escape.bin", "a\\escape.bin", "CON.txt"):
            with self.subTest(path=relative):
                self.write_manifest({relative: b"payload"})
                result = prepare.prepare_models(self.target, self.archive, self.manifest)
                self.assertFalse(result["ready"])
                self.assertIn("Unsafe manifest path", " ".join(result["errors"]))
                self.assertFalse(self.target.exists())

    def test_wrong_zip_prefix_is_rejected(self):
        self.write_archive({}, extra={name: data for name, data in self.payloads.items()})
        result = prepare.prepare_models(self.target, self.archive, self.manifest)
        self.assertFalse(result["ready"])
        self.assertIn("models/IndexTTS-2.5/gpt.pth", " ".join(result["errors"]))

    def test_oversized_support_file_is_optional_and_skipped(self):
        self.write_archive(extra={prepare.ARCHIVE_PREFIX + "README.md": b"x" * (prepare.SUPPORT_FILE_LIMIT + 1)})
        result = prepare.prepare_models(self.target, self.archive, self.manifest)
        self.assertTrue(result["ready"], result)
        self.assertFalse((self.target / "README.md").exists())
        self.assertIn("1 MiB", " ".join(result["warnings"]))

    def test_archive_size_mismatch_does_not_replace_original(self):
        self.target.mkdir()
        (self.target / "gpt.pth").write_bytes(b"keep")
        corrupt = dict(self.payloads, **{"gpt.pth": b"too-long-model"})
        self.write_archive(corrupt)
        result = prepare.prepare_models(self.target, self.archive, self.manifest)
        self.assertFalse(result["ready"])
        self.assertIn("unexpected size", " ".join(result["errors"]))
        self.assertEqual((self.target / "gpt.pth").read_bytes(), b"keep")

    def test_cli_prints_json_and_returns_failure_for_incomplete_target(self):
        with patch("sys.stdout", new=io.StringIO()) as output:
            code = prepare.main(["--target", str(self.target), "--manifest", str(self.manifest)])
        result = json.loads(output.getvalue())
        self.assertEqual(code, 1)
        self.assertFalse(result["ready"])
        self.assertEqual(result["checked"], 2)


if __name__ == "__main__":
    unittest.main()
