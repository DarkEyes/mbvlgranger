"""Verify the distributed evidence manifest and exact evaluated source cells."""
from hashlib import sha256
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent


def digest(data):
    return sha256(data).hexdigest()


def main():
    manifest = ROOT / 'SHA256SUMS'
    entries = [line.split('  ', 1) for line in manifest.read_text().splitlines()]
    for expected, name in entries:
        assert digest((ROOT / name).read_bytes()) == expected, name
    benchmark = ROOT / 'synthetic-benchmark'
    release = json.loads((benchmark / 'release_archive.json').read_text())
    source = (ROOT / 'bandpass-granger.ipynb').read_bytes()
    assert digest(source) == release['review_authoritative_notebook_sha256']
    cells = json.loads(source)['cells']
    with zipfile.ZipFile(benchmark / 'archive/synthetic_final.zip') as archive:
        assert digest((benchmark / 'archive/synthetic_final.zip').read_bytes()) == release['review_archive_sha256']
        frozen = archive.read('synthetic_final/notebook_before.ipynb')
        assert digest(frozen) == release['review_notebook_member_sha256']
        original_cells = json.loads(frozen)['cells']
        for key, expected in release['runtime_cells'].items():
            i = int(key)
            assert digest(''.join(cells[i]['source']).encode()) == expected, key
            if i != 3:
                assert original_cells[i]['source'] == cells[i]['source'], key
            if i in (3, 5, 7):
                assert (ROOT / f'mbvlgranger/source/cell{i}.txt').read_bytes() == ''.join(cells[i]['source']).encode()
    print(f'PASS {len(entries)} release file hashes and exact evaluated source cells')


if __name__ == '__main__':
    main()
