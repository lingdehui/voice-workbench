"""Meaningful stdlib checks: path anchoring, secret handling and WAV transport."""

import argparse
import ast
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
import wave


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("workbench", ROOT / "scripts" / "workbench.py")
workbench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workbench)


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.config_path = self.base / "config" / "local.json"
        self.config_path.parent.mkdir()
        self.raw = json.loads(workbench.EXAMPLE_CONFIG.read_text(encoding="utf-8"))
        self.raw["api_key"] = "test-secret-kept-out-of-logs"
        self.write_config()
        self.cfg = workbench.load_config(self.config_path)

    def write_config(self):
        self.config_path.write_text(json.dumps(self.raw), encoding="utf-8")

    def test_paths_do_not_depend_on_working_directory(self):
        self.assertEqual(self.cfg["source_dir"], (self.base / "vendor" / "indextts25-desktop").resolve())
        self.assertEqual(self.cfg["references_dir"], (self.base / "references").resolve())

    def test_invalid_port_and_uninitialized_key_are_rejected(self):
        for field, value in (("port", True), ("port", 70000), ("api_key", "")):
            with self.subTest(field=field, value=value):
                invalid = dict(self.raw)
                invalid[field] = value
                self.config_path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaises(workbench.WorkbenchError):
                    workbench.load_config(self.config_path)

    def test_init_keeps_custom_paths_and_key(self):
        self.raw["output_dir"] = "custom-outputs"
        self.write_config()
        with patch("sys.stdout", new=io.StringIO()) as output:
            workbench.initialize(self.config_path)
        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["api_key"], self.raw["api_key"])
        self.assertEqual(saved["output_dir"], "custom-outputs")
        self.assertNotIn(self.raw["api_key"], output.getvalue())
        self.assertTrue((self.config_path.parent / "custom-outputs").is_dir())

    def test_model_status_distinguishes_missing_and_wrong_size(self):
        source = self.cfg["source_dir"]
        source.mkdir(parents=True)
        (source / "desktop_model_manifest.json").write_text(
            json.dumps({"files": {"a": {"size": 2}, "b": {"size": 3}}}), encoding="utf-8")
        self.cfg["model_dir"].mkdir(parents=True)
        (self.cfg["model_dir"] / "a").write_bytes(b"x")
        state = workbench.model_readiness(self.cfg)
        self.assertFalse(state["ready"])
        self.assertEqual(state["missing"], ["b"])
        self.assertEqual(state["size_mismatch"], ["a"])

    def test_serve_passes_key_in_environment_not_command(self):
        command, env = workbench.serve_command(self.cfg)
        self.assertNotIn(self.raw["api_key"], " ".join(command))
        self.assertEqual(env["T8STAR_INDEXTTS_API_KEY"], self.raw["api_key"])
        self.assertIn("--reference-device", command)

    def upstream_argument_parser(self):
        # Execute only the actual upstream argument-parser function. Importing
        # desktop_webui would unnecessarily import the model runtime in this test.
        source = ROOT / "vendor" / "indextts25-desktop" / "desktop_webui.py"
        module = ast.parse(source.read_text(encoding="utf-8"))
        function = next(node for node in module.body
                        if isinstance(node, ast.FunctionDef) and node.name == "parse_args")
        namespace = {"argparse": argparse, "os": os, "MODES": ("off",)}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        return namespace["parse_args"]

    def test_text_emotion_modes_are_accepted_by_actual_upstream_parser(self):
        upstream_parse = self.upstream_argument_parser()
        for mode, enabled, disabled in (("auto", False, False), ("on", True, False), ("off", False, True)):
            with self.subTest(mode=mode):
                cfg = {**self.cfg, "text_emotion_model": mode}
                command, _ = workbench.serve_command(cfg)
                with patch.object(sys, "argv", command[1:]):
                    args = upstream_parse()
                self.assertEqual(args.qwen_emo, enabled)
                self.assertEqual(args.no_qwen_emo, disabled)

    def test_actual_upstream_parser_rejects_conflicting_emotion_flags(self):
        command, _ = workbench.serve_command(self.cfg)
        with patch.object(sys, "argv", command[1:] + ["--qwen_emo", "--no-qwen-emo"]):
            with patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.upstream_argument_parser()()
        self.assertEqual(error.exception.code, 2)

    def test_old_configs_keep_auto_and_unknown_emotion_mode_is_rejected(self):
        self.raw.pop("text_emotion_model", None)
        self.write_config()
        self.assertEqual(workbench.load_config(self.config_path)["text_emotion_model"], "auto")
        self.raw["text_emotion_model"] = "invalid"
        self.write_config()
        with self.assertRaises(workbench.WorkbenchError):
            workbench.load_config(self.config_path)

    def start_server(self, payload, status=200):
        observed = {}
        class Handler(BaseHTTPRequestHandler):
            def do_POST(inner):
                observed["path"] = inner.path
                observed["authorization"] = inner.headers.get("Authorization")
                observed["body"] = inner.rfile.read(int(inner.headers["Content-Length"]))
                inner.send_response(status)
                inner.send_header("Content-Type", "audio/wav")
                inner.send_header("X-T8-Request-ID", "test-request")
                inner.end_headers()
                inner.wfile.write(payload)
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.cfg["host"], self.cfg["port"] = server.server_address
        return observed

    def test_real_http_wav_and_metadata_do_not_store_key(self):
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes(b"\0\0" * 2400)
        observed = self.start_server(data.getvalue())
        result = workbench.synthesize(self.cfg, "欢迎来到直播间！", output="test.wav")
        self.assertEqual(observed["path"], "/api/v1/speech")
        self.assertEqual(observed["authorization"], "Bearer " + self.raw["api_key"])
        self.assertNotIn(self.raw["api_key"].encode(), observed["body"])
        metadata = Path(result["metadata"]).read_text(encoding="utf-8")
        self.assertNotIn(self.raw["api_key"], metadata)
        self.assertEqual(json.loads(metadata)["request"]["emotion_mode"], "inherit")
        self.assertAlmostEqual(result["duration_seconds"], 0.1)

    def test_bad_wav_is_not_saved_as_success(self):
        self.start_server(b'{"error":"not an audio response"}')
        with self.assertRaises(workbench.WorkbenchError):
            workbench.synthesize(self.cfg, "测试", output="bad.wav")
        self.assertFalse((self.cfg["output_dir"] / "bad.wav").exists())

    def test_http_error_redacts_echoed_key(self):
        self.start_server(self.raw["api_key"].encode(), status=401)
        with self.assertRaises(workbench.WorkbenchError) as error:
            workbench.synthesize(self.cfg, "测试")
        self.assertNotIn(self.raw["api_key"], str(error.exception))
        self.assertIn("[redacted]", str(error.exception))


if __name__ == "__main__":
    unittest.main()
