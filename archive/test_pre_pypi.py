#!/usr/bin/env python3
"""Offline distribution checks for the GitHub review snapshot.

Use an existing pinned numerical environment and, if needed, a separate Python
with setuptools and wheel installed. Builds and installs only in temporary paths.
"""
import argparse
from email.parser import BytesParser
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-python', default=sys.executable)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='mbvlgranger-build-') as directory:
        work = Path(directory)
        source = work / 'source'
        source.mkdir()
        for name in ('pyproject.toml', 'setup.py', 'README.md', 'LICENSE'):
            shutil.copy2(ROOT / name, source / name)
        shutil.copytree(ROOT / 'mbvlgranger', source / 'mbvlgranger',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        env = os.environ | {
            'PIP_NO_INDEX': '1', 'PIP_DISABLE_PIP_VERSION_CHECK': '1',
            'PYTHONDONTWRITEBYTECODE': '1', 'MPLCONFIGDIR': str(work / 'mpl'),
            'XDG_CACHE_HOME': str(work / 'cache'),
        }
        distribution = work / 'dist'
        subprocess.run([args.build_python, 'setup.py', 'sdist', '--dist-dir', str(distribution)],
                       cwd=source, env=env, check=True)
        sdist, = distribution.glob('*.tar.gz')
        subprocess.run([args.build_python, '-m', 'pip', 'wheel', '--no-deps',
                        '--no-build-isolation', '--no-index', '--wheel-dir', str(distribution), str(sdist)],
                       cwd=work, env=env, check=True)
        wheel, = distribution.glob('*.whl')
        with ZipFile(wheel) as archive:
            metadata, = [name for name in archive.namelist() if name.endswith('.dist-info/METADATA')]
            msg = BytesParser().parsebytes(archive.read(metadata))
            for index in (3, 5, 7):
                name = f'mbvlgranger/source/cell{index}.txt'
                assert archive.read(name) == (ROOT / name).read_bytes(), name
            assert msg['Name'] == 'mbvlgranger'
            assert msg['Version'] == '0.1.4'
        target = work / 'installed'
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                        '--target', str(target), str(wheel)], cwd=work, env=env, check=True)
        # Import the installed copy and all numerical dependencies. A deterministic
        # shape/routing fixture verifies the public API without fitting any data.
        subprocess.run([sys.executable, '-c', '''
from unittest.mock import patch
import numpy, pandas, scipy, matplotlib, statsmodels, sklearn, dtaidistance
import mbvlgranger
from mbvlgranger import quick_mbvl_granger, MultiBandVLGranger
import mbvlgranger.statistical_tests as api
assert mbvlgranger.__version__ == '0.1.4'
with patch.object(api, 'vlf_granger', return_value={'overall_causality': False}) as mock:
    result = quick_mbvl_granger([1, 2], [3, 4], fs=250, max_lag=10, print_results=False)
    assert not result['overall_causality']
    assert mock.call_args.kwargs['allow_neg_lag'] is True
    assert mock.call_args.kwargs['gamma'] == 0.5
    assert mock.call_args.kwargs['noise_aware'] is False
assert MultiBandVLGranger is mbvlgranger.FrequencyBandVLGranger
print('PASS fresh wheel import and signed evaluated API routing')
'''], cwd=work, env=env | {'PYTHONPATH': str(target)}, check=True)
    print('PASS offline source distribution, wheel, metadata, exact cell files and installed import')


if __name__ == '__main__':
    main()
