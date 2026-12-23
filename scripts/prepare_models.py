"""Verify or restore the external model bundle without third-party dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "vendor/indextts25-desktop/desktop_model_manifest.json"
ARCHIVE_PREFIX = "models/IndexTTS-2.5/"
CHUNK_SIZE = 1024 * 1024
SUPPORT_FILE_LIMIT = 1024 * 1024
SUPPORT_FILES = ("LICENSE", "THIRD_PARTY_NOTICES.md", "README.md")


def _safe_relative_path(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Unsafe manifest path: {value!r}")
    path = PurePosixPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or path.as_posix() != value
        or any(part in {".", ".."} for part in path.parts)
        or any(re.search(r'[\x00-\x1f<>:"|?*]', part) for part in path.parts)
        or any(part.endswith((".", " ")) for part in path.parts)
    ):
        raise ValueError(f"Unsafe manifest path: {value!r}")
    reserved = {"CON", "PRN", "AUX", "NUL"} | {
        f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)
    }
    if any(part.split(".", 1)[0].upper() in reserved for part in path.parts):
        raise ValueError(f"Unsafe manifest path: {value!r}")
    return value


def load_manifest(path: Path) -> dict[str, dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Manifest must be a JSON object.")
    files = raw.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Manifest has no model files.")
    validated = {}
    seen = set()
    for relative, metadata in files.items():
        _safe_relative_path(relative)
        if relative.casefold() in seen:
            raise ValueError(f"Duplicate manifest path: {relative}")
        seen.add(relative.casefold())
        if not isinstance(metadata, dict):
            raise ValueError(f"Invalid model metadata: {relative}")
        size = metadata.get("size")
        checksum = metadata.get("sha256", "")
        if type(size) is not int or size < 0 or not isinstance(checksum, str):
            raise ValueError(f"Invalid model size or SHA-256: {relative}")
        if re.fullmatch(r"[0-9a-fA-F]{64}", checksum) is None:
            raise ValueError(f"Invalid model SHA-256: {relative}")
        validated[relative] = {"size": size, "sha256": checksum.lower()}
    return validated


def _destination(target: Path, relative: str) -> Path:
    destination = target / relative
    if not destination.resolve().is_relative_to(target):
        raise ValueError(f"Model path escapes target directory: {relative}")
    return destination


def _matches(path: Path, metadata: dict) -> bool:
    try:
        if not path.is_file() or path.stat().st_size != metadata["size"]:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
                digest.update(chunk)
        return digest.hexdigest() == metadata["sha256"]
    except OSError:
        return False


def _restore_member(
    archive: zipfile.ZipFile,
    target: Path,
    relative: str,
    *,
    size: int,
    sha256: str | None = None,
) -> None:
    member = ARCHIVE_PREFIX + relative
    try:
        info = archive.getinfo(member)
    except KeyError as exc:
        raise ValueError(f"Archive is missing required member: {member}") from exc
    if info.is_dir() or info.file_size != size:
        raise ValueError(f"Archive member has unexpected size: {member}")
    destination = _destination(target, relative)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination = _destination(target, relative)
    partial = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=destination.parent,
            prefix=destination.name + ".", suffix=".partial", delete=False,
        ) as output:
            partial = Path(output.name)
            received = 0
            digest = hashlib.sha256()
            with archive.open(info, "r") as source:
                for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
                    received += len(chunk)
                    if received > size:
                        raise ValueError(f"Archive member exceeds expected size: {member}")
                    output.write(chunk)
                    digest.update(chunk)
            if received != size:
                raise ValueError(f"Archive member is incomplete: {member}")
            if sha256 is not None and digest.hexdigest() != sha256:
                raise ValueError(f"Archive member SHA-256 mismatch: {member}")
        partial.replace(destination)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def prepare_models(target: Path, archive: Path | None = None, manifest: Path = DEFAULT_MANIFEST) -> dict:
    target = Path(target).expanduser().resolve()
    result = {
        "target": str(target), "checked": 0, "reused": 0, "restored": 0,
        "ready": False, "errors": [], "warnings": [],
    }
    try:
        files = load_manifest(Path(manifest).expanduser().resolve())
        # Validate every destination before creating any directories or files.
        destinations = {relative: _destination(target, relative) for relative in files}
    except (OSError, ValueError, TypeError) as exc:
        result["errors"].append(f"Cannot prepare model manifest: {exc}")
        return result
    result["checked"] = len(files)
    required = []
    for relative, metadata in files.items():
        if _matches(destinations[relative], metadata):
            result["reused"] += 1
        else:
            required.append(relative)
    if not required:
        result["ready"] = True
        return result
    if archive is None:
        result["errors"].append(
            "Missing or invalid model files; provide --archive with the model ZIP: "
            + ", ".join(required)
        )
        return result
    try:
        with zipfile.ZipFile(Path(archive).expanduser().resolve(), "r") as bundle:
            for relative in required:
                try:
                    _restore_member(bundle, target, relative, **files[relative])
                    result["restored"] += 1
                except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
                    result["errors"].append(f"Cannot restore {relative}: {exc}")
            for relative in SUPPORT_FILES:
                try:
                    if _destination(target, relative).exists():
                        continue
                    try:
                        info = bundle.getinfo(ARCHIVE_PREFIX + relative)
                    except KeyError:
                        continue
                    if info.file_size > SUPPORT_FILE_LIMIT:
                        result["warnings"].append(f"Skipped optional file larger than 1 MiB: {relative}")
                        continue
                    _restore_member(bundle, target, relative, size=info.file_size)
                except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
                    result["warnings"].append(f"Cannot restore optional {relative}: {exc}")
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        result["errors"].append(f"Cannot open model archive {archive}: {exc}")
    result["ready"] = not result["errors"] and result["reused"] + result["restored"] == result["checked"]
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="Directory containing the 26 model files.")
    parser.add_argument("--archive", type=Path, help="Optional model ZIP containing models/IndexTTS-2.5/.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)
    result = prepare_models(args.target, args.archive, args.manifest)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
