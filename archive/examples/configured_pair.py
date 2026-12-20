"""Explicit settings for supplied arrays; importing this example performs no fit."""
from mbvlgranger import vlf_granger


def synthetic_ao(x, y):
    return vlf_granger(x, y, fs=250, max_lag=25,
                       bands={'low': (1, 20), 'middle': (20, 60), 'high': (60, 100)},
                       alpha=.05, gamma=.5, allow_neg_lag=True,
                       adaptive_lag=False, noise_aware=False,
                       combination_method='fisher', filter_method='butter_zerophase')


def furnace_components(x, y, *, characterization=False):
    """Primary band settings for already standardized 296-point Series J levels."""
    fs = 1 / 9  # samples per second; band edges below are converted to Hz.
    bands = {'low': (.015 * fs, .07 * fs), 'high': (.07 * fs, .23 * fs)}
    return vlf_granger(x, y, fs=fs, max_lag=6, bands=bands,
                       alpha=.05, gamma=.5, allow_neg_lag=not characterization,
                       adaptive_lag=False, noise_aware=False,
                       combination_method='fisher', filter_method='butter_zerophase')
