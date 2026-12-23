"""Small stdlib CLI around the existing T8 IndexTTS WebUI and voice library.

Configured paths are relative to the JSON config's directory. A seed reference
is relative to references_dir; an explicit synthesis output is relative to
output_dir. Text-file input is relative to the config directory. No model is
imported by init, status, or synthesize.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request
import uuid
import wave


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "workbench.local.json"
EXAMPLE_CONFIG = PROJECT_ROOT / "config" / "workbench.example.json"
PATH_FIELDS = ("source_dir", "model_dir", "data_dir", "output_dir", "references_dir")
SERVICE_ID = "t8star-indextts-2.5"
PRESETS = (
    ("自然口播", "speaker", None, 1.0),
    ("热情欢迎", "vector", [0.5, 0, 0, 0, 0, 0, 0.1, 0.1], 0.6),
    ("激情解说", "vector", [0.45, 0, 0, 0, 0, 0, 0.3, 0], 0.65),
)


class WorkbenchError(Exception):
    pass


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise WorkbenchError(f"配置/文件不存在：{path}；首次使用先运行 init。") from exc
    except (OSError, ValueError) as exc:
        raise WorkbenchError(f"无法读取 JSON：{path}（{type(exc).__name__}）") from exc
    if not isinstance(value, dict):
        raise WorkbenchError(f"JSON 顶层必须为对象：{path}")
    return value


def resolved_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def load_config(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    cfg = read_json(path)
    if cfg.get("schema_version") != 1:
        raise WorkbenchError("不支持的配置版本，schema_version 必须为 1。")
    for field in PATH_FIELDS:
        if not isinstance(cfg.get(field), str) or not cfg[field].strip():
            raise WorkbenchError(f"配置项 {field} 必须是非空路径。")
        cfg[field] = resolved_path(cfg[field], path.parent)
    executable = cfg.get("python_executable") or sys.executable
    cfg["python_executable"] = resolved_path(str(executable), path.parent)
    host = cfg.get("host", "127.0.0.1")
    if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]+", host):
        raise WorkbenchError("host 应为主机名或 IP 地址，不要填写 URL。")
    cfg["host"] = host
    port = cfg.get("port", 7861)
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise WorkbenchError("port 必须是 1–65535 的整数。")
    cfg["port"] = port
    cfg.setdefault("text_emotion_model", "auto")
    choices = {
        "precision": ("auto", "bfloat16", "float16", "float32"),
        "acceleration": ("off", "auto_safe", "bigvgan_cuda", "torch_compile", "gpt_accel", "deepspeed"),
        "reference_device": ("auto", "same", "cpu"),
        "text_emotion_model": ("auto", "on", "off"),
    }
    for field, allowed in choices.items():
        if cfg.get(field) not in allowed:
            raise WorkbenchError(f"{field} 必须为：{', '.join(allowed)}")
    timeout = cfg.get("request_timeout_seconds", 600)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 3600:
        raise WorkbenchError("request_timeout_seconds 必须大于 0 且不超过 3600。")
    cfg["request_timeout_seconds"] = timeout
    if not isinstance(cfg.get("default_voice"), str):
        raise WorkbenchError("default_voice 必须是音色库中的角色名称或 ID。")
    key = cfg.get("api_key")
    if not isinstance(key, str) or len(key.strip()) < 16 or "\n" in key or "\r" in key:
        raise WorkbenchError("本地配置缺少有效 API Key；请运行 init 生成（不会输出 Key）。")
    cfg["api_key"] = key.strip()
    cfg["config_path"] = path
    return cfg


def service_url(cfg: dict[str, Any]) -> str:
    host = cfg["host"]
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{cfg['port']}"


def http_request(cfg: dict[str, Any], endpoint: str, body: dict[str, Any] | None = None,
                 timeout: float | None = None) -> tuple[bytes, Any]:
    headers = {}
    payload = None
    if body is not None:
        headers = {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(service_url(cfg) + endpoint, data=payload, headers=headers)
    # Local model requests should not inherit an unrelated system HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout or cfg["request_timeout_seconds"]) as response:
            return response.read(), response.headers
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read(2048).decode("utf-8", errors="replace")
        finally:
            exc.close()
        detail = detail.replace(cfg["api_key"], "[redacted]")
        raise WorkbenchError(f"API HTTP {exc.code}：{detail}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise WorkbenchError(f"无法连接语音服务 {service_url(cfg)}（{type(exc).__name__}）。") from None


def model_readiness(cfg: dict[str, Any]) -> dict[str, Any]:
    manifest = cfg["source_dir"] / "desktop_model_manifest.json"
    if not manifest.is_file():
        return {"ready": False, "reason": "源码缺少 desktop_model_manifest.json"}
    files = read_json(manifest).get("files", {})
    if not isinstance(files, dict) or not files:
        return {"ready": False, "reason": "模型清单缺少文件列表"}
    missing, mismatched = [], []
    for name, item in files.items():
        file = cfg["model_dir"] / name
        if not file.is_file():
            missing.append(name)
        elif file.stat().st_size != item["size"]:
            mismatched.append(name)
    return {"ready": not missing and not mismatched, "check": "existence_and_size_only",
            "file_count": len(files), "missing": missing, "size_mismatch": mismatched}


def inspect_status(cfg: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "source_ready": (cfg["source_dir"] / "desktop_webui.py").is_file(),
        "python_exists": cfg["python_executable"].is_file(),
        "model": model_readiness(cfg),
        "url": service_url(cfg),
        "api_ready": False,
        "note": "仅检查文件和 HTTP 健康；不导入或加载模型，依赖与声音效果需实际验证。",
    }
    try:
        raw, _ = http_request(cfg, "/health", timeout=2)
        health = json.loads(raw)
        if not isinstance(health, dict) or health.get("service") != SERVICE_ID:
            raise WorkbenchError("该端口上的服务不是预期的 T8 IndexTTS API。")
        result["api_ready"] = health.get("status") == "ok"
        result["health"] = {name: health.get(name) for name in
                            ("status", "service", "version", "model", "voice_count", "jobs")}
    except (WorkbenchError, ValueError) as exc:
        result["api_error"] = str(exc)
    return result


def initialize(path: Path) -> None:
    path = path.expanduser().resolve()
    defaults = read_json(EXAMPLE_CONFIG)
    cfg = {**defaults, **(read_json(path) if path.exists() else {})}
    if not isinstance(cfg.get("api_key"), str) or len(cfg["api_key"].strip()) < 16:
        cfg["api_key"] = secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    loaded = load_config(path)
    for name in ("data_dir", "output_dir", "references_dir"):
        loaded[name].mkdir(parents=True, exist_ok=True)
    print(f"本地配置已准备：{path}。API Key 保存在该文件，未输出。")
    print("配置内相对路径均基于配置文件所在目录；再次 init 会保留已有设置和 Key。")


def serve_command(cfg: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    command = [str(cfg["python_executable"]), str(cfg["source_dir"] / "desktop_webui.py"),
               "--model_dir", str(cfg["model_dir"]), "--output_dir", str(cfg["output_dir"]),
               "--data_dir", str(cfg["data_dir"]), "--host", cfg["host"], "--port", str(cfg["port"]),
               "--precision", cfg["precision"], "--acceleration", cfg["acceleration"],
               "--reference-device", cfg["reference_device"]]
    text_emotion = cfg.get("text_emotion_model", "auto")
    if text_emotion == "on":
        command.append("--qwen_emo")
    elif text_emotion == "off":
        command.append("--no-qwen-emo")
    env = os.environ.copy()
    env.update(T8STAR_INDEXTTS_API_KEY=cfg["api_key"],
               T8STAR_INDEXTTS_API_DEFAULT_VOICE=cfg["default_voice"],
               PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    return command, env


def serve(cfg: dict[str, Any]) -> int:
    if not (cfg["source_dir"] / "desktop_webui.py").is_file():
        raise WorkbenchError("源码未就绪：找不到 desktop_webui.py。")
    if not cfg["python_executable"].is_file():
        raise WorkbenchError("配置的 Python 不存在，请先安装项目环境或修改 python_executable。")
    resources = model_readiness(cfg)
    if not resources["ready"]:
        raise WorkbenchError("模型资源未就绪；先运行原项目 desktop_model_download.py，再用 status 检查。")
    for name in ("output_dir", "data_dir"):
        cfg[name].mkdir(parents=True, exist_ok=True)
    command, env = serve_command(cfg)
    probe = subprocess.run([str(cfg["python_executable"]), "-c",
                            "import av, gradio, torch, torchaudio, desktop_api"],
                           cwd=cfg["source_dir"], env=env, check=False)
    if probe.returncode:
        raise WorkbenchError("运行依赖导入失败；请修复项目环境后重试。")
    print(f"启动现成 WebUI/API：{service_url(cfg)}；Ctrl+C 停止。", flush=True)
    return_code = subprocess.call(command, cwd=cfg["source_dir"], env=env)
    if return_code:
        raise WorkbenchError(f"语音服务进程退出，代码 {return_code}；请查看该进程的启动日志。")
    return 0


def seed_voices(cfg: dict[str, Any], reference: str, replace: bool = False) -> int:
    audio = resolved_path(reference, cfg["references_dir"])
    if not audio.is_file():
        raise WorkbenchError(f"参考音频不存在：{audio}")
    if not (cfg["source_dir"] / "desktop_voice_library.py").is_file():
        raise WorkbenchError("源码缺少现成语音库模块。")
    runtime = cfg["python_executable"]
    if not runtime.is_file():
        raise WorkbenchError("配置的 Python 不存在，无法调用现成语音库。")
    if os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(str(runtime)):
        command = [str(runtime), str(Path(__file__).resolve()), "--config", str(cfg["config_path"]),
                   "seed-voices", "--reference", str(audio)]
        if replace:
            command.append("--replace")
        return subprocess.call(command, cwd=cfg["source_dir"])
    sys.path.insert(0, str(cfg["source_dir"]))
    library_class = importlib.import_module("desktop_voice_library").VoiceLibrary
    library = library_class(cfg["data_dir"])
    created, skipped = [], []
    # The existing library transaction prevents a half-created preset group.
    with library.transaction() as target:
        existing = {item.name for item in target.list()}
        for name, mode, vector, strength in PRESETS:
            if name in existing and not replace:
                skipped.append(name)
                continue
            target.save(name, audio, language="ZH", emotion_mode=mode,
                        emotion_vector=vector, emotion_strength=strength,
                        emotion_use_random=False, allow_name_overwrite=replace,
                        tags=["起始预设", "未试听验证"],
                        notes="参数仅为调音起点；未证明能够复现参考样片的激情或真人感。")
            created.append(name)
    preset_store = importlib.import_module("desktop_presets")
    existing_presets = set(preset_store.list_presets(cfg["data_dir"]))
    created_presets = []
    for name, mode, vector, strength in PRESETS:
        if name in existing_presets and not replace:
            continue
        profile = library.get(name)
        preset_store.save_preset(cfg["data_dir"], name, {
            "text": "", "language": profile.language, "duration_factor": 1.0,
            "emotion_mode": {"speaker": 0, "reference_audio": 1, "vector": 2, "text": 3}[profile.emotion_mode],
            "emotion_weight": profile.emotion_strength, "emotion_text": profile.emotion_text,
            "random_emotion": profile.emotion_use_random,
            "emotion_vector": list(profile.emotion_vector), "pronunciation_strict": True,
            "advanced": {"seed": 42},
        }, prompt_audio=profile.audio_path, emotion_audio=profile.emotion_audio_path or None)
        created_presets.append(name)
    print(json.dumps({"created": created, "skipped_existing": skipped,
                      "created_full_presets": created_presets,
                      "note": "三个起始预设复用同一音色参考，情绪参数仍需试听标定。"}, ensure_ascii=False))
    return 0


def synthesize(cfg: dict[str, Any], text: str, voice: str | None = None,
               output: str | None = None, seed: int = 42, duration_factor: float = 1.0) -> dict[str, Any]:
    if not text.strip():
        raise WorkbenchError("合成文案不能为空。")
    if not 0 <= seed <= 0xFFFFFFFF or not 0.5 <= duration_factor <= 2:
        raise WorkbenchError("seed 必须为 uint32；duration-factor 必须在 0.5–2.0。")
    selected_voice = voice or cfg["default_voice"]
    if not selected_voice:
        raise WorkbenchError("请指定音色库中的 --voice 或配置 default_voice。")
    filename = output or f"speech-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}.wav"
    target = resolved_path(filename, cfg["output_dir"])
    metadata_path = target.with_suffix(target.suffix + ".json")
    if target.suffix.lower() != ".wav":
        raise WorkbenchError("当前命令固定生成 WAV，输出文件应以 .wav 结尾。")
    if target.exists() or metadata_path.exists():
        raise WorkbenchError("输出文件或元数据已存在，请改用新文件名。")
    body = {"model": "indextts-2.5", "input": text.strip(), "voice": selected_voice,
            "response_format": "wav", "emotion_mode": "inherit", "seed": seed,
            "duration_factor": duration_factor, "text_normalization": True}
    started = time.perf_counter()
    raw, headers = http_request(cfg, "/api/v1/speech", body)
    elapsed = time.perf_counter() - started
    try:
        with wave.open(io.BytesIO(raw), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
            audio = {"duration_seconds": duration, "sample_rate": wav.getframerate(),
                     "channels": wav.getnchannels()}
            if duration <= 0:
                raise ValueError("empty audio")
    except (wave.Error, EOFError, ValueError, ZeroDivisionError):
        raise WorkbenchError("API 未返回有效且非空的 PCM WAV；未保存为成功结果。") from None
    metadata = {"created_at": datetime.now(timezone.utc).isoformat(),
                "endpoint": service_url(cfg) + "/api/v1/speech", "request": body,
                "elapsed_seconds": round(elapsed, 4), **audio,
                "real_time_factor": round(elapsed / duration, 4),
                "request_id": headers.get("X-T8-Request-ID", ""),
                "output": str(target), "note": "生成成功不代表音质与激情表现已经通过试听。"}
    target.parent.mkdir(parents=True, exist_ok=True)
    wrote_audio = wrote_metadata = False
    try:
        with target.open("xb") as handle:
            wrote_audio = True
            handle.write(raw)
        with metadata_path.open("x", encoding="utf-8") as handle:
            wrote_metadata = True
            json.dump(metadata, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except OSError:
        if wrote_audio:
            target.unlink(missing_ok=True)
        if wrote_metadata:
            metadata_path.unlink(missing_ok=True)
        raise
    return {"output": str(target), "metadata": str(metadata_path),
            "duration_seconds": duration, "elapsed_seconds": round(elapsed, 4)}


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="本地 JSON 配置（放在子命令之前）")
    sub = root.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="创建/补齐本地配置，保留已有设置与 Key")
    sub.add_parser("status", help="仅检查资源及 API 健康，不加载模型")
    sub.add_parser("serve", help="启动现成 Gradio/WebUI 和原生 API")
    seed = sub.add_parser("seed-voices", help="使用现成语音库创建三个待试听的起始预设")
    seed.add_argument("--reference", required=True, help="参考音频；相对路径基于 references_dir")
    seed.add_argument("--replace", action="store_true", help="明确替换同名起始角色；默认跳过已有角色")
    synth = sub.add_parser("synthesize", help="通过现成原生 API 合成 WAV 与请求元数据")
    inputs = synth.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text")
    inputs.add_argument("--text-file", help="UTF-8 文本文件；相对路径基于配置文件目录")
    synth.add_argument("--voice", help="已保存的角色名称或 ID；省略使用配置默认值")
    synth.add_argument("--output", help="WAV 路径；相对路径基于 output_dir；默认自动命名")
    synth.add_argument("--seed", type=int, default=42)
    synth.add_argument("--duration-factor", type=float, default=1.0)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    cfg = None
    try:
        if args.command == "init":
            initialize(args.config)
            return 0
        cfg = load_config(args.config)
        if args.command == "status":
            print(json.dumps(inspect_status(cfg), ensure_ascii=False, indent=2))
            return 0
        if args.command == "serve":
            return serve(cfg)
        if args.command == "seed-voices":
            return seed_voices(cfg, args.reference, args.replace)
        text = args.text
        if args.text_file:
            text = resolved_path(args.text_file, cfg["config_path"].parent).read_text(encoding="utf-8-sig")
        print(json.dumps(synthesize(cfg, text, args.voice, args.output, args.seed, args.duration_factor),
                         ensure_ascii=False, indent=2))
        return 0
    except (WorkbenchError, OSError, ImportError, ValueError) as exc:
        message = str(exc)
        if cfg:
            message = message.replace(cfg["api_key"], "[redacted]")
        print(f"错误：{message}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
