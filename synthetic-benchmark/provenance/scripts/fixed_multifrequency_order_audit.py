from hashlib import md5
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import chi2

order = Path('gg_differentiation/vlgc_auto_order')
final = Path('synthetic_final')
out = Path('fixed_multifrequency_order_diagnostics')
out.mkdir(exist_ok=True)
bands = ['band_10hz', 'band_40hz', 'band_80hz']
variants = {'before': 'horizon-coupled MB-VLGC', 'after': 'automatic-order MB-VLGC'}
methods = {'before': 'MB-VLGC (inclusive DTW)', 'after': 'MB-VLGC (inclusive DTW, R auto order)'}
keys = ['filename', 'variant']

with ZipFile(order.with_suffix('.zip')) as z:
    for filename in ('benchmark_regressions.csv','benchmark_predictions.csv','benchmark_execution.log','evaluate.py','variant.py'):
        entries = [n for n in z.namelist() if n.rsplit('/',1)[-1] == filename]
        assert len(entries) == 1 and z.read(entries[0]) == (order / filename).read_bytes()

pred = pd.read_csv(order / 'benchmark_predictions.csv')
archive = pd.read_csv(order / 'benchmark_regressions.csv')
inv = pd.read_csv(final / 'dataset_hashes.csv')
revised = pd.read_csv('synthetic_revision/full_benchmark/inputs.csv').query("cohort == 'revised'")
final_pred = pd.read_csv(final / 'predictions.csv')
final_fit = pd.read_csv(final / 'mb_band_regressions_and_lags.csv')

positive = inv.query("regime == 'multifreq' and actual")
controls = inv.query("regime == 'random' and not actual")
assert len(positive) == 30 and len(controls) == 150
fixed_names = set(positive.filename)
control_matrix = pred[pred.filename.isin(controls.filename)].pivot(index='filename',columns='variant',values='predicted')
assert len(control_matrix) == 150 and not control_matrix.isna().any().any()
control_names = set(control_matrix.query("after and not before").index)
assert len(control_names) == 4 and not (control_matrix.before & ~control_matrix.after).any()
assert control_matrix.sum().to_dict() == {'after':10,'before':6}

names = fixed_names | control_names
cases = inv[inv.filename.isin(names)]
checks = cases.merge(revised, on=['filename','md5','n','regime','actual'],suffixes=('', '_revised'),validate='one_to_one')
assert len(checks) == 34
for row in checks.itertuples():
    for path in (row.path, row.source_path, row.path_revised):
        assert md5(Path(path).read_bytes()).hexdigest() == row.md5

fits = archive[archive.filename.isin(names)].copy().merge(cases[['filename','md5']],on='filename',validate='many_to_one')
picks = pred[pred.filename.isin(names)].copy()
assert len(fits) == 188 and len(picks) == 68
assert set(fits.loc[fits.actual,'band']) == set(bands)
assert fits.loc[~fits.actual,'band'].eq('unfiltered').all()
assert fits.fit_error.isna().all() and picks[['error','warnings']].isna().all().all()
assert fits.n_used.eq(fits.n - fits.fit_order).all()
assert fits.alignment_search_horizon.eq(25).all() and fits.max_lag.eq(25).all()
assert fits.loc[fits.variant.eq('before'),'fit_order'].eq(25).all()
assert fits.effective_f_df.eq(fits.n_used - 2*fits.fit_order - 1).all()
assert fits.effective_f_df.gt(0).all()
assert 'Verified 300 paired cases/horizons with identical alignment outputs.' in (order / 'benchmark_execution.log').read_text()
paired_delays = fits.pivot(index=['filename','band'],columns='variant',values='alignment_mean_delay')
assert paired_delays.before.equals(paired_delays.after)
fits['alignment_parity_verified_in_archived_run'] = True

auto = fits.query("variant == 'after'").merge(
    final_fit, on=['filename','band','max_lag','n'],suffixes=('', '_integrated'),validate='one_to_one')
assert len(auto) == 94
for field in ('fit_order','n_used','rss0','rss1','bic_h0','bic_h1','bic_ratio','f_stat','p_value','alignment_mean_delay'):
    np.testing.assert_allclose(auto[field],auto[field+'_integrated'],rtol=1e-10,atol=1e-12)
fits = fits.merge(auto[['filename','band','ccf_peak','dtw_bound_inclusive','raw_dtw_available']],
                  on=['filename','band'],validate='many_to_one')
auto_band_details = pd.read_csv('mb_vlgc_fixed_lag/results/diagnostics.csv').query("evidence == 'frozen_export'").copy()
auto_band_details['band'] = auto_band_details.frequency_hz.map(dict(zip([10,40,80],bands)))
detail_fields = ['filename','band','fit_order','r_ccf_peak','effective_low_hz','effective_high_hz',
                 'period_samples','truth','coupling_coefficient']
autocheck = auto[auto.actual].merge(auto_band_details[detail_fields],on=['filename','band'],
                                  suffixes=('', '_detail'),validate='one_to_one')
assert len(autocheck) == 90 and autocheck.fit_order.eq(autocheck.fit_order_detail).all()
assert autocheck.fit_order.eq(autocheck.r_ccf_peak.clip(lower=1)).all()
fits = fits.merge(auto_band_details[detail_fields].drop(columns='fit_order'),
                  how='left',on=['filename','band'],validate='many_to_one')
picks['configuration'] = picks.variant.map(variants)
picks['method'] = picks.variant.map(methods)
assert set(picks.filename) == names
reconciled = picks.merge(final_pred[['filename','method','predicted','status']],on=['filename','method'],
                         suffixes=('', '_frozen'),validate='one_to_one')
assert len(reconciled) == 68 and reconciled.status.eq('success').all()
assert reconciled.predicted.astype(str).eq(reconciled.predicted_frozen.astype(str)).all()
all_controls = pred[pred.filename.isin(controls.filename)].copy()
all_controls['method'] = all_controls.variant.map(methods)
all_controls = all_controls.merge(final_pred[['filename','method','predicted','status']],on=['filename','method'],
                                   validate='one_to_one',suffixes=('', '_frozen'))
assert len(all_controls) == 300 and all_controls.status.eq('success').all()
assert all_controls.predicted.astype(str).eq(all_controls.predicted_frozen.astype(str)).all()

fits['configuration'] = fits.variant.map(variants)
fits['alpha'] = .05
fits['gamma'] = .5
m, p = fits.n_used, fits.fit_order
fits['restricted_rss_per_obs'] = fits.rss0/m
fits['augmented_rss_per_obs'] = fits.rss1/m
fits['bic_penalty_multiplier'] = m.pow(p/m)
fits['rss_reduction_achieved'] = 1-fits.rss1/fits.rss0
fits['rss_reduction_required'] = 1-(1-fits.gamma)/fits.bic_penalty_multiplier
fits['rss_reduction_margin_pp'] = 100*(fits.rss_reduction_achieved-fits.rss_reduction_required)
fits['bic_ratio_margin'] = fits.bic_ratio-fits.gamma
fits['bic_prefers_augmented'] = fits.bic_h1 < fits.bic_h0
np.testing.assert_allclose(fits.bic_h0, fits.rss0/m*m.pow((p+1)/m), rtol=1e-12)
np.testing.assert_allclose(fits.bic_h1, fits.rss1/m*m.pow((2*p+1)/m), rtol=1e-12)
np.testing.assert_allclose(fits.bic_ratio, 1-fits.bic_h1/fits.bic_h0, atol=1e-12)
np.testing.assert_allclose(fits.f_stat,(fits.rss0-fits.rss1)/p/(fits.rss1/fits.effective_f_df),rtol=1e-10,atol=1e-12)
assert fits.regression_bic_decision.eq(fits.rss_reduction_margin_pp.ge(0)).all()
assert fits.ftest_decision.eq(fits.p_value.le(fits.alpha)).all()
fits['full_h0_rank'] = fits.h0_rank.eq(p+1)
fits['full_h1_rank'] = fits.h1_rank.eq(2*p+1)

fixed = fits[fits.actual].copy()
broad = fits[~fits.actual].copy()
fixed['band_significant'] = fixed.regression_bic_decision | fixed.ftest_decision
with np.errstate(divide='ignore'):
    fixed['fisher_band_term'] = -2*np.log(fixed.p_value)
fixed_wide = fixed.pivot(index=keys,columns='band',values='fisher_band_term')[bands]
fisher = fixed_wide.copy()
fisher.columns = [name + '_fisher_term' for name in fisher]
fisher['fisher_statistic'] = fixed_wide.sum(axis=1)
fisher['fisher_df'] = 6
fisher['fisher_p_as_implemented'] = 1-chi2.cdf(fisher.fisher_statistic,6)
fisher['fisher_alpha'] = .05
fisher['fisher_predicted'] = fisher.fisher_p_as_implemented.le(.05)
for band in bands:
    others = [b for b in bands if b != band]
    fisher[band+'_alone_passes'] = (1-chi2.cdf(fixed_wide[band],2)) <= .05
    fisher['fisher_p_without_'+band] = 1-chi2.cdf(fixed_wide[others].sum(axis=1),4)
fisher['bands_individually_significant'] = fixed.groupby(keys).band_significant.sum()
fisher = fisher.reset_index().merge(picks[picks.actual],on=keys,validate='one_to_one')
np.testing.assert_allclose(fisher.fisher_p_as_implemented,fisher.combined_p_value,atol=1e-14)
assert fisher.fisher_predicted.eq(fisher.predicted).all()
assert fisher.predicted.all()

broad = broad.merge(picks[~picks.actual][keys+['predicted','combined_p_value']],on=keys,validate='one_to_one')
assert broad.predicted.eq(broad.regression_bic_decision).all()
np.testing.assert_allclose(broad.combined_p_value,broad.p_value,atol=1e-15)
other = broad[['filename','variant','rss_reduction_required']].copy()
other['variant'] = other.variant.map({'before':'after','after':'before'})
other = other.rename(columns={'rss_reduction_required':'other_order_rss_reduction_required'})
broad = broad.merge(other,on=keys,validate='one_to_one')
broad['passes_other_order_cutoff_at_observed_rss'] = (
    broad.rss_reduction_achieved >= broad.other_order_rss_reduction_required
)
assert broad.passes_other_order_cutoff_at_observed_rss.eq(~broad.predicted).all()
timing_fields = {
    'first_contemporaneous_signed':'auto_first_x_contemporaneous_rows',
    'any_future_rows_signed':'auto_any_x_future_rows',
}
timing = pd.read_csv('mb_vlgc_search_sensitivity/results/band_fits_and_timing.csv')
timing = timing[timing.filename.isin(control_names)]
assert len(timing) == 4 and timing.band.eq('unfiltered').all()
timing['variant'] = 'after'
timing_check = broad.query("variant == 'after'").merge(timing,on=keys,validate='one_to_one')
assert timing_check.fit_order.eq(timing_check.regression_order_signed).all()
assert timing_check.n_used.eq(timing_check.n_rows_signed).all()
np.testing.assert_allclose(timing_check.bic_ratio,timing_check.bic_ratio_signed,atol=1e-12)
broad = broad.merge(timing[keys+list(timing_fields)].rename(columns=timing_fields),
                    on=keys,how='left',validate='one_to_one')

fixed = fixed.merge(fisher[keys+['fisher_statistic','fisher_df','combined_p_value','predicted']],on=keys,validate='many_to_one')
fit_fields = ['filename','md5','configuration','band','n','max_lag','fit_order','n_used','h0_rank','h1_rank',
    'rss0','rss1','restricted_rss_per_obs','augmented_rss_per_obs','bic_h0','bic_h1','bic_ratio',
    'bic_penalty_multiplier','gamma','bic_ratio_margin','rss_reduction_achieved','rss_reduction_required',
    'rss_reduction_margin_pp','bic_prefers_augmented','regression_bic_decision','f_stat','p_value','alpha',
    'effective_f_df','ftest_decision','alignment_search_horizon','ccf_peak','dtw_bound_inclusive',
    'raw_dtw_available','alignment_mean_delay','alignment_parity_verified_in_archived_run']
fixed_fields = ['r_ccf_peak','effective_low_hz','effective_high_hz','period_samples','truth','coupling_coefficient',
                'band_significant','fisher_band_term','fisher_statistic','fisher_df','combined_p_value','predicted']
fixed.sort_values(['filename','band','variant'],ascending=[True,True,False])[fit_fields+fixed_fields].to_csv(out/'band_fits.csv',index=False)
fisher.sort_values(['filename','variant'],ascending=[True,False]).drop(columns=['version','actual','regime','alignment_search_horizon',
      'variant','method','error','warnings']).to_csv(out/'fisher_decisions.csv',index=False)
broad.sort_values(['filename','variant'],ascending=[True,False])[fit_fields+['predicted','other_order_rss_reduction_required','passes_other_order_cutoff_at_observed_rss']+list(timing_fields.values())].to_csv(out/'broadband_control_reversals.csv',index=False)

for (band, variant), group in fixed.groupby(['band','variant']):
    print(band,variant)
    numeric = ['fit_order','n_used','rss_reduction_achieved','rss_reduction_required','rss_reduction_margin_pp',
               'bic_ratio','fisher_band_term','r_ccf_peak','ccf_peak','dtw_bound_inclusive','effective_low_hz','effective_high_hz']
    print(group[numeric].agg(['min','median','max']).T.to_string())
    counts = ['regression_bic_decision','ftest_decision','band_significant','raw_dtw_available','full_h0_rank','full_h1_rank']
    print(group[counts].sum().to_dict(), 'exact zero F p',sum(group.p_value.eq(0)))
    print('p median',group.p_value.median(),'history short of physical delay',sum(group.fit_order<group.truth))
for variant,group in fisher.groupby('variant'):
    print('FISHER',variant,group[['fisher_statistic','combined_p_value']].agg(['min','median','max']).to_string(),
          'zero p count',sum(group.combined_p_value.eq(0)), 'all bands counts',group.bands_individually_significant.value_counts().to_dict())
    for band in bands:
        print(band,'alone',sum(group[band+'_alone_passes']),
              'necessary',sum(group['fisher_p_without_'+band]>.05))
paired = fixed.pivot(index=['band','filename'],columns='variant',
                     values=['restricted_rss_per_obs','augmented_rss_per_obs','rss_reduction_achieved','band_significant','fisher_band_term','p_value'])
for band in bands:
    group=paired.loc[band]
    print('PAIRED',band)
    for field in ['restricted_rss_per_obs','augmented_rss_per_obs']:
        ratio=group[field].before/group[field].after
        print(field,ratio.agg(['min','median','max']).to_dict(),sum(ratio<1),sum(ratio==1))
    for field in ['rss_reduction_achieved','band_significant','fisher_band_term','p_value']:
        left,right=group[field].before,group[field].after
        print(field,'greater, equal, lower',sum(left>right),sum(left==right),sum(left<right))
print('CONTROLS')
fields=['filename','variant','fit_order','n_used','ccf_peak','raw_dtw_available','rss_reduction_achieved','rss_reduction_required',
        'rss_reduction_margin_pp','bic_ratio','p_value','predicted']
print(broad[fields].sort_values(['filename','variant'],ascending=[True,False]).to_string(index=False))
