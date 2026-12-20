"""Verify read-only preservation and fit coverage, or build the full review ZIP."""
import argparse
from hashlib import sha256, file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from reconstruct import FROZEN, HERE, ROOT, array_digest
from preservation import CHECKOUT, SCOPE, files, head, status

PROVENANCE = HERE/'provenance'
ZIP = HERE/'MB-VLGC-cross-band-failure-review.zip'


def workspace_status():
    data = subprocess.check_output(['git', '--no-optional-locks', 'status',
                                    '--porcelain=v1', '-z', '--untracked-files=normal'], cwd=ROOT)
    return [row for row in data.decode().split('\0') if row and row != f'?? {HERE.name}/']


def snapshot(stage):
    entries = [*SCOPE, 'gg_component_validation', 'vlgranger_test_data']
    manifest = dict(accepted=files(ROOT, entries), github=files(CHECKOUT, CHECKOUT.iterdir()),
                    status_workspace=workspace_status(), status_github=status(CHECKOUT),
                    head_workspace=head(ROOT), head_github=head(CHECKOUT))
    result = PROVENANCE/f'{stage}.json'
    result.write_text(json.dumps(manifest, sort_keys=True, indent=2)+'\n')
    print(f'{stage}: {len(manifest["accepted"])} workspace evidence paths and {len(manifest["github"])} checkout paths')
    if stage == 'after':
        expected = json.loads((PROVENANCE/'before.json').read_text())
        assert expected == manifest, 'An existing worktree fingerprint, path, HEAD or status changed'
        print('SHA-256 fingerprints, symlink targets, Git status and HEADs match.')


def check():
    rec = pd.read_csv(PROVENANCE/'input_verification.csv').set_index('case_id')
    assert len(rec) == 90 and rec.index.is_unique
    mapping = pd.read_csv(FROZEN/'input_fingerprints.csv').set_index('case_id')
    assert set(rec.index) == set(mapping.index)
    for case, r in rec.iterrows():
        with np.load(HERE/'components'/f'{case}.npz', allow_pickle=False) as bag:
            assert array_digest(dict(bag)) == r.complete_component_sha256
            for field in ['x', 'y']:
                assert array_digest({field: bag[field]}) == r[field+'_sha256']
            for role in ['x', 'y']:
                np.testing.assert_array_equal(bag[role], bag[role+'_main']+
                                              (bag[role+'_nuisance_packet']+bag[role+'_noise']))
        assert r.frozen_input_sha256 == r.reconstructed_input_sha256 == mapping.loc[case].input_sha256
    d = dict(components=pd.read_csv(HERE/'01_components/pairs.csv'),
             main=pd.read_csv(HERE/'02_filter_order/profile_pairs.csv'),
             common=pd.read_csv(HERE/'02_filter_order/same_row_refits.csv'),
             matrix=pd.read_csv(HERE/'02_filter_order/matrix_confirmation.csv'),
             alignment=pd.read_csv(HERE/'03_alignment_regression/pairs.csv'))
    for stage, table in d.items():
        assert table.p_val.between(0, 1).all() and table.n_obs.gt(0).all(), stage
        assert table['native_enhanced'].eq(table['XgCsY'] | table['XgCsY_ftest']).all(), stage
        assert table.groupby('case_id').input_sha256.nunique().eq(1).all(), stage
        np.testing.assert_array_equal(table.input_sha256, mapping.loc[table.case_id, 'input_sha256'])
    assert len(d['components']) == 270 and d['components'].reused.sum() == 90
    assert len(d['main']) == 810 and d['main'].reused.sum() == 90
    assert len(d['common']) == 30 and d['common'].n_obs.eq(1664).all()
    assert len(d['matrix']) == 300 and (~d['matrix'].reused & ~d['matrix'].profile_match).sum() == 150
    assert len(d['alignment']) == 390 and d['alignment'].reused.sum() == 60
    for g in d['matrix'].groupby(['filter', 'policy', 'case_id']):
        assert len(g[1][['source_band', 'target_band']].drop_duplicates()) == 4
    native = pd.read_csv(FROZEN/'fits.csv')
    original = native[native.profile_match].set_index('case_id')
    for case, r in d['components'][d['components'].reused].set_index('case_id').iterrows():
        ref = original.loc[case]
        np.testing.assert_allclose(r[['ftest', 'p_val', 'BIC_diff_ratio', 'n_obs', 'rss_restricted', 'rss_full']].to_numpy(float),
                                   ref[['ftest', 'p_val', 'BIC_diff_ratio', 'n_obs', 'rss_restricted', 'rss_full']].to_numpy(float),
                                   atol=1e-15, rtol=1e-12)
        assert bool(r.native_enhanced) == bool(ref.native_enhanced)
    for case in d['alignment'].case_id.unique():
        with np.load(HERE/'03_alignment_regression/traces'/f'{case}.npz', allow_pickle=False) as traces:
            for field in [key for key in traces.files if key.endswith('__oracle__effective_indices')]:
                targets = traces[field.removesuffix('effective_indices')+'targets']
                actual = traces[field]
                assert np.all(np.floor(actual) >= 0) and np.all(np.ceil(actual) < targets[:, None])
    tools = ['numpy', 'scipy', 'pandas', 'dtaidistance', 'statsmodels', 'matplotlib']
    (PROVENANCE/'environment.json').write_text(json.dumps(
        dict(python=sys.version, versions={p: version(p) for p in tools},
             thread_limits={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS')},
             worker_processes=4), indent=2)+'\n')
    print('Verified 90 complete inputs, 1,410 new pair estimates, frozen parity, all matrix cells, and past-only oracle indices.')


def package():
    paths = sorted(p for p in HERE.rglob('*') if p.is_file() and p != ZIP and
                   p.suffix != '.tmp' and '__pycache__' not in p.parts)
    checksum_rows = []
    temp = ZIP.with_suffix('.tmp')
    with ZipFile(temp, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for file in paths:
            name = str(file.relative_to(HERE))
            with file.open('rb') as stream:
                checksum_rows.append(f'{file_digest(stream, "sha256").hexdigest()}  {name}')
            archive.write(file, name)
        archive.writestr('SHA256SUMS', '\n'.join(checksum_rows)+'\n')
    with ZipFile(temp) as archive:
        assert archive.testzip() is None and len(archive.namelist()) == len(checksum_rows)+1
        for row in checksum_rows:
            digest, name = row.split('  ', 1)
            assert sha256(archive.read(name)).hexdigest() == digest
    temp.replace(ZIP)
    print(f'Verified {len(paths)} packaged files, including all components and diagnostic traces.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['before', 'after', 'check', 'package'])
    action = parser.parse_args().action
    if action in ('before', 'after'):
        snapshot(action)
    elif action == 'check':
        check()
    else:
        package()


if __name__ == '__main__':
    main()
