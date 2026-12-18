"""MB-VLGC: frozen ECML-PKDD review estimator and historical utilities."""
from .core import VLGrangerCausality, vl_granger_causality, r_ccf_peak, r_regression_order
from .frequency_analysis import FrequencyBandVLGranger, MultiBandVLGranger, multiband_vl_granger_analysis
from .statistical_tests import (vlf_granger, mbvl_granger, quick_mbvlgranger,
                                quick_mbvl_granger, print_mbvlgranger_results,
                                fishers_combined_test)
from .data_generation import generate_complete_dataset, load_dataset_file
from .evaluation import run_comprehensive_test

__version__ = "0.1.4"

DEFAULT_EEG_BANDS = {
    'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
    'beta': (13, 30), 'low_gamma': (30, 45),
}

__all__ = [
    'VLGrangerCausality', 'vl_granger_causality', 'r_ccf_peak', 'r_regression_order',
    'FrequencyBandVLGranger', 'MultiBandVLGranger', 'multiband_vl_granger_analysis',
    'vlf_granger', 'mbvl_granger', 'quick_mbvlgranger', 'quick_mbvl_granger',
    'print_mbvlgranger_results', 'fishers_combined_test', 'generate_complete_dataset',
    'load_dataset_file', 'run_comprehensive_test', 'DEFAULT_EEG_BANDS',
]
