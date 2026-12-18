"""Core MB-VLGC interface backed by the evaluated notebook definitions."""
from ._evaluated import VLGrangerCausality, r_ccf_peak, r_regression_order


def vl_granger_causality(Y, X, alpha=0.05, max_lag=None, gamma=0.5,
                         auto_lag=True, allow_neg_lag=True):
    """Analyze target Y against source X using the evaluated AO estimator."""
    return VLGrangerCausality().analyze_causality(
        Y, X, alpha=alpha, max_lag=max_lag, gamma=gamma,
        auto_lag=auto_lag, allow_neg_lag=allow_neg_lag,
    )
