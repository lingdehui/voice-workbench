from __future__ import annotations

import hashlib
import sys
from types import ModuleType, SimpleNamespace

import pytest

import desktop_model_download as downloader


def metadata(payload, **values):
    return {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), **values}


def mock_hub(monkeypatch, module_name, **functions):
    module = ModuleType(module_name)
    for name, function in functions.items():
        setattr(module, name, function)
    monkeypatch.setitem(sys.modules, module_name, module)


@pytest.mark.parametrize(
    ("relative_path", "expected"),
    [
        ("gpt.pth", ("IndexTeam/IndexTTS-2.5", "master", "gpt.pth")),
        ("bpe.model", ("IndexTeam/IndexTTS-2", "master", "bpe.model")),
        (
            "hf_cache/w2v-bert-2.0/model.safetensors",
            (
                "AI-ModelScope/w2v-bert-2.0",
                "master",
                "model.safetensors",
            ),
        ),
        (
            "hf_cache/campplus_cn_common.bin",
            ("iic/speech_campplus_sv_zh-cn_16k-common", "v1.0.0", "campplus_cn_common.bin"),
        ),
        (
            "hf_cache/bigvgan/bigvgan_generator.pt",
            ("nv-community/bigvgan_v2_22khz_80band_256x", "master", "bigvgan_generator.pt"),
        ),
    ],
)
def test_modelscope_resolves_repository_relative_paths(relative_path, expected):
    assert downloader._modelscope_file_source(relative_path) == expected


def test_modelscope_only_fetches_requested_files_and_preserves_bundle_layout(monkeypatch, tmp_path):
    payload = b"verified-model"
    files = {
        "gpt.pth": metadata(payload),
        "bpe.model": metadata(payload, modelScopeRepository="IndexTeam/IndexTTS-2"),
        "hf_cache/w2v-bert-2.0/config.json": metadata(payload, group="auxiliary"),
        "hf_cache/campplus_cn_common.bin": metadata(payload, group="auxiliary"),
        "hf_cache/bigvgan/config.json": metadata(payload, group="auxiliary"),
        "hf_cache/bigvgan/bigvgan_generator.pt": metadata(payload, group="auxiliary"),
    }
    monkeypatch.setattr(downloader, "MODEL_FILES", files)
    calls = []
    cache = tmp_path / "cache"
    cache.mkdir()

    def model_file_download(**kwargs):
        calls.append(kwargs)
        source = cache / str(len(calls))
        source.write_bytes(payload)
        return str(source)

    mock_hub(monkeypatch, "modelscope.hub.file_download", model_file_download=model_file_download)
    target = tmp_path / "target"
    target.mkdir()
    (target / "ready.bin").write_bytes(b"keep")
    requested = [*files, "bpe.model"]

    downloader.download_modelscope(target, requested)

    assert len(calls) == len(files)
    assert [call["file_path"] for call in calls] == [
        "gpt.pth", "bpe.model", "config.json", "campplus_cn_common.bin",
        "config.json", "bigvgan_generator.pt",
    ]
    assert all("local_dir" not in call for call in calls)
    assert downloader.verify_selected_files(target, list(files)) == []
    assert (target / "ready.bin").read_bytes() == b"keep"
    assert not (target / "config.json").exists()


def test_modelscope_explicit_remote_path_does_not_change_local_bundle_path(monkeypatch):
    monkeypatch.setattr(
        downloader,
        "MODEL_FILES",
        {"bundle/file.bin": {"modelScopeRepository": "owner/model", "modelScopeRevision": "v1", "modelScopeFilePath": "remote.bin"}},
    )
    assert downloader._modelscope_file_source("bundle/file.bin") == ("owner/model", "v1", "remote.bin")


def test_bigvgan_uses_pinned_hf_mirror_then_origin_and_validates(monkeypatch, tmp_path):
    payload = b"vocoder"
    relative = "hf_cache/bigvgan/bigvgan_generator.pt"
    entry = metadata(payload, group="auxiliary", sourceRepository="nvidia/bigvgan_v2_22khz_80band_256x", sourceRevision="633ff708ed5b74903e86ff1298cf4a98e921c513")
    monkeypatch.setattr(downloader, "MODEL_FILES", {relative: entry})
    calls = []

    def model_file_download(**kwargs):
        assert kwargs["model_id"] == "nv-community/bigvgan_v2_22khz_80band_256x"
        raise TimeoutError("ModelScope unavailable")

    mock_hub(monkeypatch, "modelscope.hub.file_download", model_file_download=model_file_download)

    def hf_hub_download(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise TimeoutError("mirror unavailable")
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        return str(destination)

    mock_hub(monkeypatch, "huggingface_hub", hf_hub_download=hf_hub_download)
    downloader.download_modelscope(tmp_path, [relative])

    assert [call["endpoint"] for call in calls] == list(downloader.HUGGINGFACE_FALLBACK_ENDPOINTS)
    assert all(call["repo_id"] == entry["sourceRepository"] for call in calls)
    assert all(call["revision"] == entry["sourceRevision"] for call in calls)
    assert all(call["filename"] == "bigvgan_generator.pt" for call in calls)
    assert all(call["local_dir"] == str((tmp_path / relative).parent) for call in calls)
    assert downloader.verify_selected_files(tmp_path, [relative]) == []


def test_corrupt_modelscope_cache_falls_back_and_forces_repair(monkeypatch, tmp_path):
    payload = b"right"
    monkeypatch.setattr(downloader, "MODEL_FILES", {"gpt.pth": metadata(payload)})
    cached = tmp_path / "cached.pth"
    cached.write_bytes(b"wrong")
    mock_hub(monkeypatch, "modelscope.hub.file_download", model_file_download=lambda **kwargs: str(cached))
    calls = []

    def hf_hub_download(**kwargs):
        calls.append(kwargs)
        destination = tmp_path / "gpt.pth"
        destination.write_bytes(payload)
        return str(destination)

    mock_hub(monkeypatch, "huggingface_hub", hf_hub_download=hf_hub_download)
    downloader.download_modelscope(tmp_path, ["gpt.pth"])
    assert calls[0]["force_download"] is True
    assert downloader.verify_selected_files(tmp_path, ["gpt.pth"]) == []


def test_all_fallbacks_reject_incorrect_hashes(monkeypatch, tmp_path):
    relative = "hf_cache/bigvgan/config.json"
    monkeypatch.setattr(downloader, "MODEL_FILES", {relative: metadata(b"right", group="auxiliary", sourceRepository="nvidia/bigvgan_v2_22khz_80band_256x", sourceRevision="fixed")})

    def model_file_download(**kwargs):
        raise TimeoutError("ModelScope unavailable")

    mock_hub(monkeypatch, "modelscope.hub.file_download", model_file_download=model_file_download)

    def hf_hub_download(**kwargs):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"wrong")
        return str(destination)

    mock_hub(monkeypatch, "huggingface_hub", hf_hub_download=hf_hub_download)
    with pytest.raises(RuntimeError, match="Cannot download verified model file"):
        downloader.download_modelscope(tmp_path, [relative])


def test_main_includes_auxiliary_files_and_keeps_final_hash_verification(monkeypatch, tmp_path):
    payload = b"verified"
    files = {"gpt.pth": metadata(payload), "hf_cache/w2v-bert-2.0/config.json": metadata(payload, group="auxiliary")}
    monkeypatch.setattr(downloader, "MODEL_FILES", files)
    monkeypatch.setattr(downloader, "configure_manifest", lambda path: None)
    monkeypatch.setattr(downloader, "parse_args", lambda: SimpleNamespace(target=str(tmp_path), manifest=tmp_path / "manifest.json", source="modelscope"))
    monkeypatch.setattr(downloader.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))
    requested = []

    def download(target, required, reporter):
        requested.extend(required)
        for relative in required:
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)

    monkeypatch.setattr(downloader, "download_modelscope", download)
    downloader.main()
    assert requested == list(files)

    def corrupt_download(target, required, reporter):
        for relative in required:
            (target / relative).write_bytes(b"bad-hash")

    (tmp_path / "gpt.pth").unlink()
    monkeypatch.setattr(downloader, "download_modelscope", corrupt_download)
    with pytest.raises(RuntimeError, match="verification failed"):
        downloader.main()


def test_huggingface_download_keeps_bundle_path_revision_and_force_refresh(monkeypatch, tmp_path):
    relative = "hf_cache/bigvgan/config.json"
    calls = []
    mock_hub(monkeypatch, "huggingface_hub", hf_hub_download=lambda **kwargs: calls.append(kwargs))
    downloader.download_huggingface(tmp_path, [], [relative])
    assert calls == [{"repo_id": downloader.REPO_ID, "revision": downloader.MODEL_REVISION, "filename": relative, "local_dir": str(tmp_path), "force_download": True}]
