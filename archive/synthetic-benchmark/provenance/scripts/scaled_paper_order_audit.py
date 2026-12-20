from hashlib import md5
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f

root = Path('.')
frozen = root / 'synthetic_final'
order = root / 'gg_differentiation/vlgc_auto_order'
paper = root / 'gg_differentiation/vlgc_paper_replication'

cases = pd.read_csv(frozen / 'dataset_hashes.csv').query("regime == 'variable' and actual")
cases = cases.rename(columns={'filename': 'frozen_filename'})
assert len(cases) == 30 and cases.model.value_counts().to_dict() == {'gaussian': 15, 'ar1': 15}
assert cases.max_lag.tolist() == [round(.20*n) for n in cases.n]
paper_cases = pd.read_csv(paper / 'dataset_hashes.csv').query("version == 'scaled' and actual").set_index('filename')
for row in cases.itertuples():
    reference = paper_cases.loc[row.paper_filename]
    assert reference.md5 == row.md5 and reference.n == row.n
    for path in (row.path, row.source_path, reference.path):
        assert md5(Path(path).read_bytes()).hexdigest() == row.md5

def join_cases(path):
    data = pd.read_csv(path).query("version == 'scaled' and actual").rename(columns={'filename': 'paper_filename'})
    return cases[['frozen_filename', 'paper_filename', 'model', 'md5', 'n', 'max_lag']].merge(
        data, on=['paper_filename', 'max_lag', 'n'], validate='one_to_many'
    )

fits = join_cases(order / 'reference_regressions.csv')
pred = join_cases(order / 'reference_predictions.csv')
keys = ['frozen_filename', 'variant']
fits = fits.merge(pred[keys + ['predicted', 'error', 'warnings']], on=keys, validate='one_to_one')
assert len(fits) == 60 and fits.band.eq('unfiltered').all()
assert fits[['fit_error', 'error', 'warnings']].isna().all().all()
assert fits.n_used.eq(fits.n - fits.fit_order).all()
assert fits.alignment_search_horizon.eq(fits.max_lag).all()
coupled = fits.query("variant == 'before'").set_index('frozen_filename').sort_index()
automatic = fits.query("variant == 'after'").set_index('frozen_filename').sort_index()
assert coupled.fit_order.eq(coupled.max_lag).all()
assert automatic.fit_order.eq(automatic.r_ccf_peak.clip(lower=1)).all()
assert coupled.alignment_mean_delay.equals(automatic.alignment_mean_delay)
assert coupled.r_ccf_peak.equals(automatic.r_ccf_peak)
r_native = pd.read_csv(order / 'r_selected_orders.csv').query("version == 'scaled'")
r_match = automatic.reset_index().merge(r_native, left_on=['paper_filename', 'max_lag'], right_on=['filename', 'max_lag'], validate='one_to_one')
assert len(r_match) == 30
assert r_match.fit_order.eq(r_match.native_order).all() and r_match.r_ccf_peak.eq(r_match.native_ccf_peak).all()
assert fits.h0_rank.eq(fits.fit_order + 1).all() and fits.h1_rank.eq(2*fits.fit_order + 1).all()
assert fits.effective_f_df.eq(fits.n_used - 2*fits.fit_order - 1).all() and fits.effective_f_df.gt(0).all()

saved = pd.read_csv(paper / 'mb_predictions.csv').query("version == 'scaled' and fraction == 0.2")
final_auto = pd.read_csv(frozen / 'mb_band_regressions_and_lags.csv')
final_pred = pd.read_csv(frozen / 'predictions.csv')
methods = {
    'before': 'MB-VLGC (inclusive DTW)',
    'after': 'MB-VLGC (inclusive DTW, R auto order)',
}
for variant, comparison, left_id in [('before', saved, 'paper_filename'), ('after', final_auto, 'frozen_filename')]:
    paired = fits.query('variant == @variant').merge(
        comparison[comparison.filename.isin(fits[left_id].unique())], left_on=[left_id, 'max_lag'], right_on=['filename', 'max_lag'],
        suffixes=('', '_check'), validate='one_to_one'
    )
    assert len(paired) == 30
    numeric_fields = ['fit_order', 'n_used', 'rss0', 'rss1', 'bic_ratio', 'p_value']
    if variant == 'after':
        numeric_fields += ['bic_h0', 'bic_h1', 'alignment_mean_delay']
    for field in numeric_fields:
        np.testing.assert_allclose(paired[field], paired[field+'_check'], rtol=1e-10, atol=1e-12)
    method = methods[variant]
    decisions = fits.query('variant == @variant').merge(
        final_pred.query('method == @method')[['filename', 'predicted', 'status']],
        left_on='frozen_filename', right_on='filename', suffixes=('', '_check'), validate='one_to_one'
    )
    assert len(decisions) == 30 and decisions.status.eq('success').all()
    assert decisions.predicted.astype(str).eq(decisions.predicted_check.astype(str)).all()

alignment = final_auto[final_auto.filename.isin(cases.frozen_filename)]
fits = fits.merge(
    alignment[['filename','ccf_peak','dtw_bound_inclusive','raw_dtw_available']],
    left_on='frozen_filename', right_on='filename', validate='many_to_one'
).drop(columns='filename')
fits['paired_alignment_parity_logged'] = True
assert 'Verified 480 paired cases/horizons with identical alignment outputs.' in (order / 'reference_execution.log').read_text()

m, p = fits.n_used, fits.fit_order
fits['bic_ratio_threshold'] = .5
fits['f_p_threshold'] = .05
fits['bic_penalty_multiplier'] = m.pow(p / m)
fits['rss_reduction_achieved'] = 1 - fits.rss1/fits.rss0
fits['rss_reduction_bic_break_even'] = 1 - 1/fits.bic_penalty_multiplier
fits['rss_reduction_required_for_decision'] = 1 - (1-fits.bic_ratio_threshold)/fits.bic_penalty_multiplier
fits['rss_reduction_margin_pp'] = 100*(fits.rss_reduction_achieved-fits.rss_reduction_required_for_decision)
fits['rss1_max_for_decision'] = fits.rss0*(1-fits.rss_reduction_required_for_decision)
fits['f_critical'] = f.isf(fits.f_p_threshold, p, fits.effective_f_df)
fits['rss_reduction_required_for_f'] = (
    fits.f_critical*p/(fits.effective_f_df+fits.f_critical*p)
)
np.testing.assert_allclose(fits.bic_h0, fits.rss0/m*m.pow((p + 1)/m), rtol=1e-12)
np.testing.assert_allclose(fits.bic_h1, fits.rss1/m*m.pow((2*p + 1)/m), rtol=1e-12)
np.testing.assert_allclose(fits.bic_ratio, 1-fits.bic_h1/fits.bic_h0, atol=1e-12)
assert fits.predicted.eq(fits.regression_bic_decision).all()
assert fits.predicted.eq(fits.rss_reduction_margin_pp >= 0).all()
assert fits.ftest_decision.eq(fits.f_stat >= fits.f_critical).all()
assert fits.ftest_decision.eq(fits.p_value <= fits.f_p_threshold).all()
assert fits.ftest_decision.eq(fits.rss_reduction_achieved >= fits.rss_reduction_required_for_f).all()
fits['configuration'] = fits.variant.map({'before': 'horizon-coupled MB-VLGC', 'after': 'automatic-order MB-VLGC'})
fields = [
    'frozen_filename','paper_filename','model','md5','configuration','band','n','max_lag',
    'alignment_search_horizon','ccf_peak','dtw_bound_inclusive','raw_dtw_available',
    'alignment_mean_delay','paired_alignment_parity_logged','r_ccf_peak','fit_order','n_used',
    'h0_rank','h1_rank','effective_f_df','rss0','rss1','bic_h0','bic_h1','bic_ratio',
    'bic_ratio_threshold','bic_penalty_multiplier','rss_reduction_achieved','rss_reduction_bic_break_even',
    'rss_reduction_required_for_decision','rss_reduction_margin_pp','rss1_max_for_decision',
    'f_stat','p_value','f_p_threshold','f_critical','rss_reduction_required_for_f',
    'ftest_decision','regression_bic_decision','predicted',
]
dest = root / 'scaled_paper_regression_order_diagnostics.csv'
fits.assign(sort_order=fits.variant.map({'before': 0, 'after': 1})).sort_values(['frozen_filename','sort_order'])[fields].to_csv(dest,index=False)

stats = ['n','fit_order','n_used','rss0','rss1','bic_h0','bic_h1','bic_ratio','bic_penalty_multiplier',
         'rss_reduction_achieved','rss_reduction_bic_break_even','rss_reduction_required_for_decision',
         'rss_reduction_margin_pp','rss_reduction_required_for_f','p_value','effective_f_df',
         'ccf_peak','r_ccf_peak','dtw_bound_inclusive','alignment_mean_delay']
for label, frame in fits.groupby('configuration', sort=False):
    print(label)
    print(frame[stats].agg(['min','median','max']).T.to_string())
    print('decisions',frame[['predicted','ftest_decision','raw_dtw_available']].sum().to_dict())
    print('BIC1 < BIC0',sum(frame.bic_h1<frame.bic_h0))
    print('nearest threshold:',frame.loc[frame.rss_reduction_margin_pp.abs().idxmin(),['frozen_filename','bic_ratio','rss_reduction_margin_pp']].to_dict())
print('rows gained', (automatic.n_used-coupled.n_used).agg(['min','median','max']).to_dict())
print('higher achieved RSS reduction, horizon-coupled:',sum((coupled.rss1/coupled.rss0) < (automatic.rss1/automatic.rss0)))
print(fits.query("frozen_filename=='variable_lag_001.mat'")[fields].to_string(index=False))
