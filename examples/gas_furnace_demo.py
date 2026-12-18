"""Analyze the published nine-second Gas Furnace series on explicit request."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from mbvlgranger import print_mbvlgranger_results
from examples.configured_pair import furnace_components


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matfile', type=Path, help='Published Series J gasfurnace.mat')
    parser.add_argument('--characterization', action='store_true')
    args = parser.parse_args()
    data = np.asarray(loadmat(args.matfile)['gasfurnace'], dtype=float)
    if data.shape != (2, 296):
        raise ValueError('Expected two series of 296 nine-second samples')
    x, y = (data - data.mean(axis=1, keepdims=True)) / data.std(axis=1, keepdims=True)
    print_mbvlgranger_results(furnace_components(x, y, characterization=args.characterization))


if __name__ == '__main__':
    main()
