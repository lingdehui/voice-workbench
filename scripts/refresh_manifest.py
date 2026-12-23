"""Refresh the source integrity manifest after intentional repository edits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from package_release import ROOT, source_files


def main() -> None:
    entries = list(source_files())
    for relative in ('references/examples/voice_06.wav', 'starter-voices.t8voice.zip'):
        source = ROOT / relative
        if source.is_file():
            entries.append((source, relative))
    records = []
    for source, relative in entries:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        records.append({'path': relative, 'size': source.stat().st_size, 'sha256': digest})
    destination = ROOT / 'PACKAGE-MANIFEST.json'
    destination.write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Source manifest refreshed: {len(records)} files.')


if __name__ == '__main__':
    main()
