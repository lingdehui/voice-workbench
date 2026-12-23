"""Build portable source and optional model archives without machine settings."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_PARTS = {'.git', '.venv', '.python', '__pycache__', '.pytest_cache', 'node_modules', 'out'}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def source_files():
    for name in ('README.md', '.gitignore', '.gitattributes', 'setup.cmd', 'start.cmd'):
        yield ROOT / name, name
    for directory in ('config', 'docs', 'scripts', 'samples', 'patches', 'tests',
                      'vendor/index-tts-official', 'vendor/indextts25-desktop'):
        base = ROOT / directory
        for file in sorted(base.rglob('*')):
            relative = file.relative_to(ROOT)
            if not file.is_file() or EXCLUDED_PARTS.intersection(relative.parts):
                continue
            if file.name.endswith(('.local.json', '.pyc', '.download')) or file.name.startswith('.source-restore'):
                continue
            if file.name == 'desktop-tree.txt':
                continue
            yield file, relative.as_posix()
    # Ship the evidence referenced by the docs, without transient service logs.
    for name in ('model-integrity.json', 'inference-results.json', 'voice-portability.json',
                 'deployment-model-check.json', 'deployment-package-check.json',
                 'preset-initialization-check.json', 'workbench-tests.log',
                 'upstream-runtime-tests.log', 'bootstrap-cpu.log'):
        report = ROOT / 'reports' / name
        if report.is_file():
            yield report, 'reports/' + name


def write_archive(destination: Path, entries, *, expected=None, secret: bytes = b''):
    temporary = destination.with_suffix(destination.suffix + '.partial')
    records = []
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for source, name in entries:
            print(f'Packing {name}', flush=True)
            value = hashlib.sha256()
            with source.open('rb') as incoming, archive.open(name, 'w', force_zip64=True) as outgoing:
                for chunk in iter(lambda: incoming.read(1024 * 1024), b''):
                    if secret and secret in chunk:
                        raise RuntimeError(f'Local API key found in package input: {name}')
                    value.update(chunk)
                    outgoing.write(chunk)
            checksum = value.hexdigest()
            if expected and name in expected and checksum != expected[name]:
                raise RuntimeError(f'Model integrity mismatch: {name}')
            records.append({'path': name, 'size': source.stat().st_size, 'sha256': checksum})
        archive.writestr('PACKAGE-MANIFEST.json', json.dumps(records, ensure_ascii=False, indent=2))
    temporary.replace(destination)
    return {'file': destination.name, 'size': destination.stat().st_size,
            'sha256': digest(destination), 'file_count': len(records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--voice-bundle', type=Path)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    local = ROOT / 'config/workbench.local.json'
    secret = json.loads(local.read_text(encoding='utf-8-sig')).get('api_key', '').encode() if local.exists() else b''
    entries = list(source_files())
    if args.reference:
        entries.append((args.reference, 'references/examples/' + args.reference.name))
    if args.voice_bundle:
        entries.append((args.voice_bundle, 'starter-voices.t8voice.zip'))
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'archives': [],
              'note': 'Recreate the runtime on the target machine; local settings, API keys and environments are excluded.'}
    result['archives'].append(write_archive(output / 'voice-workbench-source.zip', entries, secret=secret))
    previous_receipt = output / 'release.json'
    if args.model_dir is None and previous_receipt.is_file():
        previous = json.loads(previous_receipt.read_text(encoding='utf-8'))
        for item in previous.get('archives', []):
            if item.get('file') != 'voice-workbench-models.zip':
                continue
            existing = output / item['file']
            if existing.is_file() and existing.stat().st_size == item.get('size'):
                result['archives'].append(item)
    if args.model_dir:
        manifest = json.loads((ROOT / 'vendor/indextts25-desktop/desktop_model_manifest.json').read_text())
        model_entries, expected = [], {}
        for name, info in manifest['files'].items():
            source = args.model_dir / name
            if not source.is_file() or source.stat().st_size != info['size'] or Path(str(source) + '.aria2').exists():
                raise RuntimeError(f'Model is not ready: {name}')
            member = 'models/IndexTTS-2.5/' + name
            model_entries.append((source, member))
            expected[member] = info['sha256']
        for name in ('LICENSE', 'README.md', 'THIRD_PARTY_NOTICES.md'):
            extra = args.model_dir / name
            if extra.is_file():
                model_entries.append((extra, 'models/IndexTTS-2.5/' + name))
        if not (args.model_dir / 'LICENSE').is_file():
            model_entries.append((ROOT / 'vendor/indextts25-desktop/LICENSE', 'models/IndexTTS-2.5/LICENSE'))
        result['archives'].append(write_archive(output / 'voice-workbench-models.zip', model_entries, expected=expected))
    (output / 'release.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
