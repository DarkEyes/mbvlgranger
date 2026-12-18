"""Public convenience interfaces for the exact evaluated estimator."""
from ._evaluated import (
    vlf_granger, print_vlgranger_results, fishers_combined_test,
    stouffers_method, bonferroni_combination, estimate_noise_characteristics,
    broadband_vl_granger_with_strict_mode, residualize, test_partial_correlation,
    pcmci_inspired_lag_selection,
)


def mbvl_granger(X, Y, fs, max_lag=None, bands=None, alpha=0.05, gamma=0.5,
                 combination_method='fisher', adaptive_lag=False, pcmci_alpha=0.05,
                 fallback_max_lag=15, noise_aware=False, noise_threshold=1.0,
                 allow_neg_lag=True, filter_method='butter_zerophase'):
    """Run the frozen dispatcher with the evaluated detection defaults."""
    return vlf_granger(
        X, Y, fs=fs, max_lag=max_lag, bands=bands, alpha=alpha, gamma=gamma,
        combination_method=combination_method, adaptive_lag=adaptive_lag,
        pcmci_alpha=pcmci_alpha, fallback_max_lag=fallback_max_lag,
        noise_aware=noise_aware, noise_threshold=noise_threshold,
        allow_neg_lag=allow_neg_lag, filter_method=filter_method,
    )


def print_mbvlgranger_results(results):
    """Print banded or broadband results without altering analysis outputs."""
    display = dict(results)
    display.setdefault('combination_method', 'broadband')
    display.setdefault('n_valid_bands', len(display['band_results']))
    print_vlgranger_results(display)


def quick_mbvlgranger(x, y, fs=300, max_lag=30, bands=None,
                      combination_method='fisher', print_results=True):
    """Convenience API; supply the physical sampling rate of the input."""
    result = mbvl_granger(x, y, fs=fs, max_lag=max_lag, bands=bands,
                         combination_method=combination_method)
    if print_results:
        print_mbvlgranger_results(result)
    return result


# Historical spelling used by the pre-release installation test.
quick_mbvl_granger = quick_mbvlgranger
