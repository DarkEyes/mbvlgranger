"""Frozen notebook adapters, alignment indices and matched regression scoring."""
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
import json
import warnings

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import f as f_dist

from reconstruct import FROZEN, HERE, ROOT, CONFIG, INDEX, array_digest, design_inputs
from generator import BANDS, FS, OPPOSITE
from component_pairs import frozen

PLAN = json.loads((HERE / 'protocol.json').read_text())
H = PLAN['signed_horizon']
TRIM, STOP = PLAN['common_interior']
CORE = (INDEX >= TRIM) & (INDEX < STOP)
ORDER = PLAN['fixed_order']
ALPHA = PLAN['alpha']
GAMMA = PLAN['bic_ratio_threshold']
FILTERS = ('butter_zerophase', 'fir_zerophase', 'fir_minphase')
POLICIES = ('fixed', 'HC', 'AO')
NEUTRAL = {'case_id', 'cohort', 'profile_source', 'profile_target', 'seed', 'input_sha256'}
ARCHIVED_FIELDS = ('ftest', 'p_val', 'BIC_H0', 'BIC_H1', 'BIC_diff_ratio', 'n_obs',
                   'rank_restricted', 'rank_full', 'df_numerator', 'df_denominator',
                   'rss_restricted', 'rss_full', 'fractional_rss_gain', 'native_enhanced',
                   'XgCsY', 'XgCsY_BIC', 'XgCsY_ftest')


def inventory():
    design_inputs()
    status = json.loads((HERE / 'provenance/reconstruction.json').read_text())
    assert status == {'status': 'passed', 'cases': 90, 'frozen_fields': 10}
    return pd.read_csv(FROZEN / 'input_fingerprints.csv')


def arrays_for(case):
    with np.load(HERE / 'components' / f'{case}.npz', allow_pickle=False) as store:
        arrays = dict(store)
    verification = verified_arrays().loc[case]
    if array_digest(arrays) != verification.complete_component_sha256:
        raise ValueError(f'Changed reconstruction for {case}')
    return arrays


def verified_arrays():
    # Small table, cache in each worker.
    return _verified_arrays


def setup():
    global _verified_arrays, MODEL
    _verified_arrays = pd.read_csv(HERE / 'provenance/input_verification.csv').set_index('case_id')
    MODEL = Notebook()


def base_fields(record, sb, tb):
    match = (sb, tb) == (record['profile_source'], record['profile_target'])
    truth = 'independent' if record['cohort'] == 'independent' else 'intended' if match else 'unintended'
    return {key: record[key] for key in sorted(NEUTRAL)} | dict(
        source_band=sb, target_band=tb, profile_match=match, truth=truth)


@dataclass
class Alignment:
    index: np.ndarray
    values: np.ndarray
    shift: int
    reported: np.ndarray
    label: str
    anchor: int | None = None
    anchor_r: float | None = None
    path: np.ndarray | None = None
    ccf: np.ndarray | None = None
    window: int | None = None
    fallback: bool = False
    candidate: np.ndarray | None = None


class Notebook:
    def __init__(self):
        self.namespace = frozen.load_notebook(ROOT / 'bandpass-granger.ipynb')
        self.model = self.namespace['VLGrangerCausality']()
        self.bank = self.namespace['FrequencyBandVLGranger']()
        # H=96, N=2048. The HC return delay is either negative or a mean of
        # lags in [0,H], so the accepted max(H, min(delay, N//4)) is always H.

    @cached_property
    def provenance(self):
        from zipfile import ZipFile
        bench = ROOT.parent / 'GitHub/mbvlgranger/synthetic-benchmark'
        a2 = json.loads((ROOT / 'manuscript/batch-a2-v02/frozen-filter-ablation/configuration.json').read_text())
        for file, key in [('benchmark_mb.py', 'batch1_benchmark_helper_sha256'),
                          ('mb_vlgc_configs.json', 'batch1_config_sha256'),
                          ('archive/synthetic_final.zip', 'frozen_archive_sha256')]:
            assert sha256((bench / file).read_bytes()).hexdigest() == a2[key], file
        a1 = json.loads((bench / 'mb_vlgc_configs.json').read_text())
        with ZipFile(bench / 'archive/synthetic_final.zip') as z:
            old = json.loads(z.read(a1['notebook_member']))['cells']
        current = json.loads((ROOT / 'bandpass-granger.ipynb').read_text())['cells']
        assert current[5]['source'] == old[5]['source']
        assert sha256(''.join(current[3]['source']).encode()).hexdigest() == a1['authoritative_cell3_sha256']
        hc_line = "max_lag = max(max_lag, min(abs(following_result['opt_delay']), T // 4))"
        assert hc_line in ''.join(old[3]['source'])
        return dict(cell3_sha256=a1['authoritative_cell3_sha256'],
                    cell5_sha256=sha256(''.join(current[5]['source']).encode()).hexdigest(),
                    frozen_HC_expression=hc_line, A1_archive_sha256=a2['frozen_archive_sha256'])

    def filter(self, x, band, method):
        filtered, info = self.bank.apply_bandpass_filter(x, *BANDS[band], FS, CONFIG['filter_order'], method)
        if not info['success'] or not np.allclose(info['actual_frequencies'], BANDS[band], atol=1e-12, rtol=0):
            raise ValueError(f'Filter failure or changed cutoff: {band}, {method}, {info}')
        return filtered

    def native(self, x, y):
        probe = frozen.PathProbe()
        self.namespace['dtw'] = probe
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            out = self.model.following_relation_analysis(y, x, H, allow_neg_lag=True)
        ccf = out['ccf_out']
        peak = int(np.argmax(abs(ccf)))
        anchor, anchor_r = peak-H, float(ccf[peak])
        assert np.isfinite(ccf).all() and len(ccf) == 2*H+1
        selected = np.asarray(out['opt_index_vec'])
        path = np.asarray(probe.last) if probe.last is not None else None
        if anchor < 0:
            assert path is None and np.all(selected == anchor)
            index, candidate = INDEX, None
        else:
            assert probe.window == anchor+1 and path is not None
            assert np.max(abs(path[:, 0] - path[:, 1])) <= anchor
            candidate = path_to_index(path)
            index = INDEX-selected
        assert np.all((index >= 0) & (index <= INDEX))
        np.testing.assert_array_equal(out['nX'], polarity(anchor, anchor_r)*x[index])
        return Alignment(index, out['nX'], int(out['opt_delay'] != 0), INDEX-selected, 'native',
                         anchor, anchor_r, path, ccf, probe.window, anchor < 0, candidate)

    def orders(self, x, y, native):
        assert H <= len(y)//4
        assert native.index.min() >= 0 and np.max(INDEX-native.index) <= H
        ao_peak = int(self.namespace['r_ccf_peak'](y, x, H))
        return {'fixed': ORDER, 'HC': H, 'AO': max(1, ao_peak)}, ao_peak

    def fit(self, y, a, p, active, support='natural'):
        design = regression_design(self.model, y, a, p, support)
        targets, endog, exog0, exog1 = design
        h0 = self.namespace['OLS'](endog, exog0).fit()
        h1 = self.namespace['OLS'](endog, exog1).fit()
        idx = effective_indices(a, targets, p)
        assert np.all(np.ceil(idx) <= targets[:, None])
        first = a.values[targets - 1 + a.shift]
        np.testing.assert_array_equal(exog1[:, 2], first)
        stats = summarize_regression(y, p, targets, idx, h0.resid, h1.resid, active)
        for suffix, h in [('restricted', h0), ('full', h1)]:
            stats['rank_'+suffix] = int(h.model.rank)
            stats['condition_'+suffix] = float(h.condition_number)
        return stats, (targets, h0.resid, h1.resid)


def polarity(anchor, r):
    return -1 if anchor >= 0 and r < 0 else 1


def path_to_index(path):
    # The notebook retains the last source cell per target row and clamps
    # negative lag to zero before using candidate values.
    last_cells = path[np.r_[np.diff(path[:, 0]) == 1, True]]
    np.testing.assert_array_equal(last_cells[:, 0], INDEX)
    return np.minimum(last_cells[:, 1], INDEX)


def effective_indices(alignment, targets, p):
    return alignment.index[targets[:, None] - np.arange(1, p+1) + alignment.shift]


def regression_design(model, y, a, p, support):
    warped = np.r_[a.values[1:], 0.] if a.shift else a.values
    endog, exog0, exog1 = model.create_regression_matrices(y, warped, p)
    targets = INDEX[p:]
    if support == 'common_interior':
        mask = CORE[targets]
        targets, endog, exog0, exog1 = targets[mask], endog[mask], exog0[mask], exog1[mask]
    return targets, endog, np.c_[np.ones(len(targets)), exog0], np.c_[np.ones(len(targets)), exog1]


def residual_acf(values, dates, lag):
    eligible = np.isin(dates-lag, dates)
    if eligible.sum() < 3:
        return np.nan
    previous = np.searchsorted(dates, dates[eligible]-lag)
    a, b = values[eligible], values[previous]
    a, b = a-a.mean(), b-b.mean()
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b / denom) if denom > 0 else np.nan


def summarize_regression(y, p, targets, idx, resid0, resid1, active):
    n = len(targets)
    rss0, rss1 = float(resid0@resid0), float(resid1@resid1)
    df = n-2*p-1
    assert df > 0 and rss0 > 0 and rss1 >= 0
    f = float(((rss0-rss1)/p)/(rss1/df)) if rss0 >= rss1 > 0 else 0.
    nominal_p = float(1-f_dist.cdf(f, p, df))
    bic0, bic1 = rss0/n * n**((p+1)/n), rss1/n * n**((2*p+1)/n)
    ratio = (bic0-bic1)/bic0
    reduced = 1 - n**(-p/n)
    strict = 1 - (1-GAMMA)*n**(-p/n)
    result = dict(n_obs=n, regression_order=p, df_numerator=p, df_denominator=df,
                  df_restricted=n-p-1, rss_restricted=rss0, rss_full=rss1,
                  restricted_residual_variance_df=rss0/(n-p-1), full_residual_variance_df=rss1/df,
                  fractional_rss_gain=1-rss1/rss0, BIC_H0=bic0, BIC_H1=bic1, BIC_diff_ratio=ratio,
                  bic_ordinary_required_gain=reduced, bic_ratio_required_gain=strict,
                  bic_ratio_required_rss_reduction=strict*rss0, bic_ratio_gain_margin=1-rss1/rss0-strict,
                  ftest=f, p_val=nominal_p, f_sf_diagnostic=float(f_dist.sf(f, p, df)),
                  XgCsY=ratio >= GAMMA, XgCsY_BIC=bic1 < bic0, XgCsY_ftest=nominal_p <= ALPHA,
                  native_enhanced=ratio >= GAMMA or nominal_p <= ALPHA,
                  exact_zero_rss_full=rss1 == 0)
    for label, use in [('full', np.ones(n, dtype=bool)), ('interior', CORE[targets]),
                       ('active', active[targets] & CORE[targets])]:
        r0, r1, ts = resid0[use], resid1[use], targets[use]
        s0, s1 = float(r0@r0), float(r1@r1)
        target_ss = float(np.sum((y[ts]-y[ts].mean())**2))
        result.update({f'{label}_{key}': value for key, value in dict(
            n=len(ts), rss0=s0, rss1=s1, restricted_mse=s0/len(ts), full_mse=s1/len(ts),
            frac_gain=1-s1/s0 if s0 else np.nan, restricted_r2_centered=1-s0/target_ss if target_ss else np.nan,
            contemporaneous_first=float(np.mean(np.ceil(idx[use, 0]) == ts)),
            contemporaneous_all=float(np.mean(np.ceil(idx[use]) == ts[:, None])),
            residual0_acf1=residual_acf(r0, ts, 1), residual1_acf1=residual_acf(r1, ts, 1),
            residual0_acf6=residual_acf(r0, ts, 6), residual1_acf6=residual_acf(r1, ts, 6),
            residual0_acf18=residual_acf(r0, ts, 18), residual1_acf18=residual_acf(r1, ts, 18)
        ).items()})
    return result


def archived_fit(model, y, arrays, saved, row, sb, tb, condition=True):
    key = f'{sb}_to_{tb}__'
    p = ORDER
    targets = saved['regression_sample']
    idx = targets[:, None] - saved[key+'effective_x_offsets']
    resid0, resid1 = saved[key+'residual_h0'], saved[key+'residual_h1']
    stats = summarize_regression(y, p, targets, idx, resid0, resid1, arrays['active'])
    for name in ARCHIVED_FIELDS:
        archived = row[name]
        if name.startswith('rank_'):
            stats[name] = int(archived)
        np.testing.assert_allclose(stats[name], archived, atol=5e-13, rtol=5e-9)
        stats[name] = archived
    if condition:
        a = Alignment(INDEX, saved[key+'aligned_source'], int(row['notebook_full_mean_samples'] != 0),
                      INDEX-saved[key+'hybrid'], 'native')
        _, _, exog0, exog1 = regression_design(model.model, y, a, p, 'natural')
        stats.update(condition_restricted=np.linalg.cond(exog0), condition_full=np.linalg.cond(exog1))
    return stats, (targets, resid0, resid1)


def lag_errors(a, arrays, truth):
    truth_map = arrays['mapping']
    estimates = a.index
    metrics = dict(anchor=a.anchor, anchor_r=a.anchor_r, library_window=a.window,
                   negative_anchor_fallback=a.fallback, notebook_shift=a.shift)
    if truth != 'intended':
        return metrics
    targets = INDEX[ORDER:]
    first = effective_indices(a, targets, ORDER)[:, 0]
    for support, mask in [('interior', CORE), ('active', CORE & arrays['active'])]:
        e = estimates[mask]-truth_map[mask]
        report = a.reported[mask]-truth_map[mask]
        used = first[mask[targets]]-truth_map[mask]
        weights = arrays['y_main'][mask]**2
        metrics.update({f'{support}_{key}': value for key, value in dict(
            alignment_mae=np.mean(abs(e)), alignment_rmse=np.sqrt(np.mean(e**2)),
            source_index_bias=np.mean(e), reported_alignment_mae=np.mean(abs(report)),
            first_predictor_mae=np.mean(abs(used)), power_weighted_mae=np.average(abs(e), weights=weights)
        ).items()})
    return metrics


def similarity(main, isolated, recovered, band, active):
    """Return channel-specific distortion on full interior and original packet intervals."""
    rows = []
    analytic_ref = signal.hilbert(main)
    for kind, values in [('B_filtered_isolated', isolated), ('C_filtered_observed', recovered),
                         ('C_versus_B', recovered)]:
        reference = isolated if kind == 'C_versus_B' else main
        hr = signal.hilbert(reference) if kind == 'C_versus_B' else analytic_ref
        hv = signal.hilbert(values)
        for scope, mask in [('interior', CORE), ('active', CORE & active)]:
            t = INDEX[mask]
            a, b = reference[mask], values[mask]
            energy = float(a@a)
            ccf = np.array([np.corrcoef(a, values[t+shift])[0, 1] for shift in range(-24, 25)])
            best = min(range(len(ccf)), key=lambda i: (-ccf[i], abs(i-24), i))
            weights = abs(hr[mask])**2
            delta = np.angle(hv[mask]*hr[mask].conj())
            circular = np.average(np.exp(1j*delta), weights=weights)
            # Preserve the regular time grid for scoped FFTs, including gaps between packets.
            power_fields = {}
            for tag, values_at_scope in [('reference', a), ('test', b)]:
                window = np.zeros(STOP-TRIM)
                window[t-TRIM] = values_at_scope
                power = np.abs(np.fft.rfft(window))**2
                power[1:-1] *= 2
                frequencies = np.fft.rfftfreq(len(window), 1/FS)
                for key, (lo, hi) in BANDS.items():
                    power_fields[f'{tag}_{key}_energy_fraction'] = power[(frequencies >= lo) & (frequencies <= hi)].sum()/power.sum()
            rows.append(dict(comparison=kind, scope=scope, n=len(t), designed_band=band,
                             pearson=np.corrcoef(a, b)[0, 1], nrmse=np.sqrt(np.sum((b-a)**2)/energy),
                             relative_energy=(b@b)/energy, rms_amplitude_ratio=np.sqrt((b@b)/energy),
                             peak_amplitude_ratio=np.max(abs(b))/np.max(abs(a)),
                             envelope_nrmse=np.sqrt(np.sum((abs(hv[mask])-abs(hr[mask]))**2)/weights.sum()),
                             energy_centroid_displacement=np.average(t, weights=b*b)-np.average(t, weights=a*a),
                             peak_corr_delay_samples=best-24, delay_adjusted_pearson=ccf[best],
                             phase_difference_radians=np.angle(circular), phase_concentration=abs(circular),
                             **power_fields))
    return rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)
