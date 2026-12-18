"""Verify and summarize frozen A5 records. This script performs zero estimator fits."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, rankdata, spearmanr

from plot_figures import timing, bfi

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'evidence'
DIRECTIONS = ('P_to_Q', 'Q_to_P')
BANDS = ('high', 'low')
LABELS = {'broadband': 'Broadband', 'high': 'High frequency', 'low': 'Low frequency'}


def csv(name):
    return pd.read_csv(EVIDENCE / name, dtype={'gauge_id': str, 'case_id': str, 'huc_02': str})


def verified_evidence():
    lines = (EVIDENCE / 'SHA256SUMS').read_text().splitlines()
    for line in lines:
        expected, name = line.split('  ', 1)
        with (EVIDENCE / name).open('rb') as stream:
            assert file_digest(stream, 'sha256').hexdigest() == expected, name
    return len(lines)


def cohort_replay(config):
    cohort = csv('camels/cohort.csv')
    frame = csv('camels/provenance/basin_eligibility.csv')
    eligible = frame[frame.primary].sort_values(['baseflow_index', 'gauge_id']).reset_index(drop=True)
    assert len(eligible) == 274 and frame.published_531.sum() == 531
    assert eligible.complete_nonconstant.all() and eligible.frac_snow.le(.1).all()
    groups = np.array_split(np.arange(len(eligible)), 3)
    assert [len(group) for group in groups] == [92, 91, 91]
    rng = np.random.default_rng(config['selection']['seed'])
    examples, all_selected = {}, []
    for tertile, indices in enumerate(groups, 1):
        group = eligible.iloc[indices]
        shuffled = group.iloc[rng.permutation(len(group))]
        first = shuffled.drop_duplicates('huc_02').head(10)
        remainder = shuffled.loc[~shuffled.gauge_id.isin(first.gauge_id)].head(10-len(first))
        selected = pd.concat([first, remainder]).sort_values(['baseflow_index', 'gauge_id'])
        expected = cohort[cohort.bfi_tertile.eq(tertile)]
        np.testing.assert_array_equal(selected.gauge_id, expected.gauge_id)
        np.testing.assert_allclose(selected.baseflow_index, expected.baseflow_index, atol=1e-15)
        bfi_median = group.baseflow_index.median()
        nearest = selected.assign(delta=abs(selected.baseflow_index-bfi_median)).sort_values(
            ['delta', 'gauge_id']).iloc[0]
        assert expected.loc[expected.representative, 'gauge_id'].tolist() == [nearest.gauge_id]
        examples[tertile] = nearest.gauge_id
        all_selected.extend(selected.gauge_id)
    assert cohort.huc_02.nunique() == 13 and len(set(all_selected)) == 30
    assert config['data']['product'] == 'CAMELS-US v1.2 basin-mean Daymet'
    assert config['shared_horizon_days'] == 45 and config['estimator']['fixed_regression_order'] == 3
    assert config['preprocessing']['annual_harmonics'] == 3 and config['preprocessing']['filter_order'] == 4
    for band, ends, radius in [('high', [3, 10], 5), ('low', [30, 240], 45)]:
        rep = config['representations'][band]
        assert rep['period_days'] == ends and rep['search_limit_days'] == radius
        np.testing.assert_allclose(rep['cycles_per_day'], 1/np.array(ends[::-1]))
    return cohort, examples


def vl_and_timing(config, cohort, examples):
    fits = csv('camels/results/fits.csv')
    choices = csv('camels/results/decisions.csv')
    benchmark = csv('camels/results/benchmark_detection_summary.csv')
    assert len(fits) == 300 and fits.fit_status.eq('ok').all()
    assert fits.n_obs.eq(5842).all() and fits.max_lag.eq(3).all()
    assert (fits.native_enhanced == (fits.XgCsY | fits.XgCsY_ftest)).all()
    decision = choices.set_index(['gauge_id', 'direction', 'setting', 'method']).detected
    by_band = fits.groupby(['direction', 'setting', 'band']).native_enhanced.sum()
    for (gauge, direction, setting), rows in fits.groupby(['gauge_id', 'direction', 'setting']):
        bands = rows[rows.band.isin(BANDS)]
        assert len(bands) == 2
        assert decision[gauge, direction, setting, 'MB_VLGC'] == bands.native_enhanced.any()
        with np.errstate(divide='ignore'):
            fisher = 1-chi2.cdf(-2*np.log(bands.p_val.to_numpy()).sum(), 4)
        assert fisher <= .05
        if setting == 'primary':
            wide = rows[rows.band.eq('broadband')].iloc[0]
            assert decision[gauge, direction, setting, 'broadband_VLGC'] == wide.native_enhanced
    integrated = choices[choices.method.eq('MB_VLGC')].groupby(['direction', 'setting']).detected.sum()
    assert integrated.eq(30).all() and choices.fit_status.eq('ok').all()
    assert benchmark[benchmark.method.eq('MB_VLGC')].positive.eq(30).all() and benchmark.failures.eq(0).all()
    alt_broadband = benchmark[benchmark.method.eq('broadband_VLGC')].set_index('direction').positive
    assert alt_broadband.to_dict() == {'P_to_Q': 1, 'Q_to_P': 0}
    wide = fits[fits.band.eq('broadband')].groupby('direction').XgCsY.sum()
    assert wide.to_dict() == alt_broadband.to_dict()

    curves = csv('camels/results/ccf.csv')
    reference = csv('camels/results/references.csv').set_index(['gauge_id', 'direction', 'setting', 'band'])
    chosen = {}
    for key, group in curves.groupby(['gauge_id', 'direction', 'setting', 'band']):
        lags, corr = group.lag_days.to_numpy(), group.r.to_numpy()
        k = min(range(len(lags)), key=lambda i: (-abs(corr[i]), abs(lags[i]), lags[i]))
        assert reference.loc[key, 'ccf_delay'] == lags[k]
        np.testing.assert_allclose(reference.loc[key, 'ccf_r'], corr[k], atol=1e-15)
        chosen[key] = lags[k]

    points, plotted = [], None
    support = config['support']
    for gauge in cohort.gauge_id:
        with np.load(EVIDENCE/f'camels/results/trajectories/{gauge}.npz') as t:
            mask = t['timing_mask']
            dates = t['fit_dates'][mask]
            assert len(t['fit_dates']) == 5845 and len(dates) == 5755
            assert str(dates[0]) == support['timing_start'] and str(dates[-1]) == support['timing_end']
            for row in fits[fits.gauge_id.eq(gauge)].itertuples(index=False):
                field = f'{row.direction}__{row.setting}__{row.band}'
                lag = t[field+'__hybrid'][mask]
                offsets = t[field+'__effective_x_offsets']
                assert offsets.shape == (5842, 3)
                np.testing.assert_allclose(lag.mean(), row.characteristic_days, atol=1e-14)
                np.testing.assert_allclose(np.subtract(*np.quantile(lag, [.75, .25])), row.iqr_days, atol=1e-14)
                np.testing.assert_allclose((offsets[:, 0] == 0).mean(), row.effective_x1_zero_share, atol=1e-14)
            forward = {band: t[f'P_to_Q__primary__{band}__hybrid'][mask] for band in BANDS}
            for band, vals in forward.items():
                np.testing.assert_array_equal(vals, t[f'P_to_Q__shared__{band}__hybrid'][mask])
            points.append(dict(gauge_id=gauge, high_days_hybrid=forward['high'].mean(),
                               low_days_hybrid=forward['low'].mean(),
                               high_days_ccf=int(chosen[(gauge, 'P_to_Q', 'primary', 'high')]),
                               low_days_ccf=int(chosen[(gauge, 'P_to_Q', 'primary', 'low')]),
                               low_iqr=np.subtract(*np.quantile(forward['low'], [.75, .25]))))
            if gauge == examples[2]:
                start_year = int(str(dates[0])[:4])
                start = np.datetime64(f'{start_year}-10-01')
                if start < dates[0]:
                    start_year += 1
                    start = np.datetime64(f'{start_year}-10-01')
                end = np.datetime64(f'{start_year+1}-10-01')
                window = (dates >= start) & (dates < end)
                assert dates[-1] >= end
                plotted = pd.DataFrame(dict(date=pd.to_datetime(dates[window]), gauge_id=gauge,
                                           high_lag_days=forward['high'][window], low_lag_days=forward['low'][window]))
    points = cohort.merge(pd.DataFrame(points), on='gauge_id', validate='one_to_one').sort_values(
        ['baseflow_index', 'gauge_id'])
    previous = csv('camels/results/timing_comparisons.csv').query("setting=='primary'").set_index('gauge_id')
    for col in ['high_days_hybrid', 'low_days_hybrid', 'high_days_ccf', 'low_days_ccf']:
        np.testing.assert_allclose(points[col], previous.loc[points.gauge_id, col], atol=1e-14)
    h = points.low_days_hybrid-points.high_days_hybrid
    c = points.low_days_ccf-points.high_days_ccf
    rho, p = spearmanr(points.baseflow_index, points.low_days_hybrid)
    exact = json.loads((EVIDENCE/'camels/p4_and_p5b.json').read_text())
    np.testing.assert_allclose([rho, p, h.median(), c.median()],
        [exact[k] for k in ['spearman_rho', 'asymptotic_two_sided_p',
                             'hybrid_median_contrast_days', 'ccf_median_contrast_days']], atol=1e-14)
    assert (h.ge(1).sum(), c.ge(1).sum(), (h-c).abs().ge(1).sum(), points.low_iqr.gt(0).sum()) == (27, 30, 17, 30)
    np.testing.assert_allclose([points.high_days_hybrid.median(), points.low_days_hybrid.median()],
                               [0, 2.0591659426585576], atol=1e-12)
    assert examples[2] == '11476600' and len(plotted) == 365
    stats = dict(median_high_lag_days=points.high_days_hybrid.median(), median_low_lag_days=points.low_days_hybrid.median(),
                 hybrid_ordered=int(h.ge(1).sum()), ccf_ordered=int(c.ge(1).sum()), positive_low_IQR=int(points.low_iqr.gt(0).sum()),
                 median_hybrid_contrast_days=h.median(), median_ccf_contrast_days=float(c.median()),
                 contrast_difference_at_least_one=int((h-c).abs().ge(1).sum()),
                 rho=rho, p=p, n=len(points), representative_gauge=examples[2],
                 trajectory_start=str(plotted.date.min().date()), trajectory_end=str(plotted.date.max().date()))
    return by_band, integrated, points, plotted, stats


def gg(cohort):
    bands = csv('gg/camels_band_results.csv').set_index(['case_id', 'direction', 'band'])
    bounds = {'broadband': (0, .5), 'high': (.1, 1/3), 'low': (1/240, 1/30)}
    bins = {'broadband': (1, 3000), 'high': (600, 2000), 'low': (25, 200)}
    table = []
    for gauge in cohort.gauge_id:
        curve = csv(f'gg/curves/{gauge}.csv.gz')
        x = curve.f_cycles_per_sample.to_numpy()
        for direction, standard_column, native_column in zip(
                DIRECTIONS, ('gg_x_to_y', 'gg_y_to_x'), ('native_x_to_y', 'native_y_to_x'), strict=True):
            native = csv(f'camels/results/gg/{gauge}_{direction}_spectrum.csv')
            assert len(native) == 3000
            indices = np.rint(native.cycles_per_day*6000).astype(int)
            np.testing.assert_array_equal(indices, np.arange(1, 3001))
            np.testing.assert_allclose(curve.loc[curve.on_native_grid, native_column], native.gg,
                                       atol=2e-14, rtol=5e-12)
            for band, (lo, hi) in bounds.items():
                from_bin, to_bin = bins[band]
                chosen = native.loc[indices.between(from_bin, to_bin)]
                selected = np.flatnonzero((x >= lo-1e-14) & (x <= hi+1e-14))
                grid = x[selected].copy()
                np.testing.assert_allclose(grid[[0, -1]], [lo, hi], atol=1e-14, rtol=0)
                grid[[0, -1]] = lo, hi
                row = bands.loc[(gauge, direction, band)]
                std = np.trapezoid(curve[standard_column].iloc[selected], grid)/(hi-lo)
                old = np.trapezoid(curve[native_column].iloc[selected], grid)/(hi-lo)
                np.testing.assert_allclose([std, old], [row.standard_gg_mean, row.native_curve_mean],
                                           atol=2e-14, rtol=1e-11)
                assert chosen.native_bonferroni.any() == row.native_bonferroni_any
                assert chosen.native_pointwise.any() == row.native_pointwise_any
                table.append(dict(gauge_id=gauge, direction=direction, band=band, standard=std, native=old,
                                  pointwise=row.native_pointwise_any, adjusted=row.native_bonferroni_any))
    table = pd.DataFrame(table)
    return table.groupby(['direction', 'band']).agg(adjusted=('adjusted', 'sum'),
            pointwise=('pointwise', 'sum'), standard=('standard', 'median'), native=('native', 'median')), table


def matrix():
    pairs = csv('component_pairs/camels_fits.csv')
    assert len(pairs) == 240 and pairs.fit_status.eq('ok').all()
    assert pairs.horizon_days.eq(45).all() and pairs.n_obs.eq(5842).all()
    status = pairs.assign(all_contemporaneous=pairs.effective_x1_zero_share.eq(1)).groupby(
        ['direction', 'source_band', 'target_band']).agg(
            n=('gauge_id', 'size'), flags=('native_enhanced', 'sum'), lag=('characteristic_days', 'median'),
            fallback=('negative_anchor_fallback', 'sum'), all_contemporaneous=('all_contemporaneous', 'sum'))
    expected = [(30, 0, 1), (8, 1.26, 14), (19, .57, 6), (30, 2.06, 0),
                (30, 0, 7), (5, -1, 19), (14, -2, 15), (30, -3, 30)]
    np.testing.assert_array_equal(status[['flags', 'lag', 'fallback']].round(2), expected)
    assert status.n.eq(30).all()
    assert status.loc[('Q_to_P', 'low', 'low'), 'all_contemporaneous'] == 30
    return status


def auc(x, positive):
    rank = rankdata(x)
    n1, n0 = np.count_nonzero(positive), np.count_nonzero(~positive)
    return (rank[positive].sum()-n1*(n1+1)/2)/(n1*n0)


def synthetic():
    rows = csv('gg/synthetic_band_results.csv').query("direction=='X_to_Y'")
    group = ['multifreq', 'multifreq_variable', 'random']
    test_fields = ['bc_band_any', 'bootstrap_native_band_any', 'mb_nominal_p_le_05']
    bands = ['band_10hz', 'band_40hz', 'band_80hz']
    data = rows.groupby(['band', 'regime'])[test_fields].sum()
    templates = [
        [(29,29,8),(30,30,1),(24,25,38)],
        [(30,30,8),(30,30,1),(29,30,41)],
        [(28,29,8),(30,30,1),(28,28,48)]]
    summary, rankings = {}, []
    for band, ref in zip(bands, templates, strict=True):
        flags = data.loc[[(band, entry) for entry in group]].to_numpy().T.astype(int)
        np.testing.assert_array_equal(flags, ref)
        summary[band] = flags
        for regime in group[:2]:
            matched = rows.loc[rows.band.eq(band) & rows.regime.isin([regime, group[2]])]
            pred = matched.regime.eq(regime).to_numpy()
            assert len(matched) == 180 and pred.sum() == 30
            active = matched.stable_var.to_numpy()
            rankings.append(dict(band=band, regime=regime,
                gg_auc=auc(matched.standard_gg_mean, pred), mb_auc=auc(matched.mb_f_statistic, pred),
                gg_auc_stable=auc(matched.standard_gg_mean[active], pred[active])))
    evidence = pd.DataFrame(rankings)
    original = csv('gg/synthetic_threshold_free.csv').rename(columns={'positive_regime': 'regime'})
    check = evidence.merge(original, on=['band', 'regime'], validate='one_to_one')
    np.testing.assert_allclose(check.gg_auc_x, check.gg_auc_y)
    np.testing.assert_allclose(check.mb_auc, check.mb_f_stat_auc)
    np.testing.assert_allclose(check.gg_auc_stable, check.gg_auc_stable_var)
    return summary, evidence


def failure():
    control = csv('component_pairs/controlled_fits.csv')
    assert len(control) == 360 and control.fit_status.eq('ok').all()
    independent = control[control.cohort.eq('independent')]
    assert len(independent) == 120 and independent.native_enhanced.sum() == 74
    assert independent.groupby('case_id')[['holm_reject', 'bonferroni_reject']].any().all().all()
    intended = control[control.truth.eq('intended')].groupby(['cohort','source_band']).native_enhanced.sum()
    assert intended.to_dict() == {('cross','high'): 5, ('cross','low'): 6, ('same','high'): 15, ('same','low'): 15}
    assert control[control.cohort.eq('cross') & control.truth.eq('unintended')].native_enhanced.sum() == 62
    a = csv('failure/component_fits.csv')
    b = csv('failure/alignment_fits.csv').query("representation=='C_filtered_observed'")
    rows = [('Raw isolated components', a.query("representation=='A_original'")),
            ('Filtered isolated components', a.query("representation=='B_filtered_isolated'")),
            ('Native, filtered mixtures', a.query("representation=='C_filtered_observed'")),
            ('Full-horizon DTW, filtered mixtures', b.query("alignment=='full_horizon_dtw'")),
            ('Oracle, filtered mixtures', b.query("alignment=='oracle'")),
            ('CCF-only, filtered mixtures', b.query("alignment=='ccf_only'")),
            ('Unaligned lagged, filtered mixtures', b.query("alignment=='unaligned_lagged'"))]
    expected = [(30,17), (17,18), (11,17), (17,22), (28,19), (0,14), (0,10)]
    checks = []
    for (label, table), pair in zip(rows, expected, strict=True):
        cross = table[table.cohort.eq('cross')]
        null = table[table.cohort.eq('independent')]
        assert len(cross) == len(null) == 30
        assert (cross.native_enhanced.sum(), null.native_enhanced.sum()) == pair
        checks.append(dict(fit=label, cross=int(pair[0]), independent=int(pair[1]),
                           median_mae=cross.active_alignment_mae.median(),
                           median_incremental_RSS_gain=cross.fractional_rss_gain.median(),
                           null_restricted_residual_acf1=null.full_residual0_acf1.median()))
    profile = csv('failure/profile_fits.csv')
    grid = profile.groupby(['filter','policy','cohort']).native_enhanced.sum().unstack('cohort')
    assert grid.loc[('fir_zerophase','fixed'), ['cross','independent']].tolist() == [14,18]
    assert grid.loc[('fir_minphase','fixed'), ['cross','independent']].tolist() == [16,20]
    assert grid.loc[('butter_zerophase','HC'),'cross'] == 10 and grid.loc[('butter_zerophase','AO'),'cross'] == 4
    common = csv('failure/common_row_fits.csv')
    assert common.n_obs.eq(1664).all() and common.groupby('policy').native_enhanced.sum().to_dict() == {'AO':2,'HC':3,'fixed':5}
    confirm = csv('failure/matrix_confirmation.csv').groupby(['filter','policy','truth']).native_enhanced.sum()
    assert confirm.loc[('fir_minphase','HC','independent')] == 7 and confirm.loc[('fir_minphase','AO','independent')] == 21
    assert confirm.loc[('butter_zerophase','fixed','independent')] == 29
    assert confirm.loc[('fir_minphase','HC','intended')] == 8 and confirm.loc[('fir_minphase','AO','intended')] == 9
    assert confirm.loc[('butter_zerophase','fixed','intended')] == 9
    audit = csv('failure/alignment_audit.csv').query("cohort=='cross'")
    assert audit.negative_anchor_fallback.sum() == 15
    np.testing.assert_allclose(audit.active_outside_native_window_where_run.median(), .577465, atol=1e-6)
    oracle = b.query("alignment=='oracle' & cohort=='cross'")
    assert oracle.XgCsY.sum() == 0 and oracle.query("profile_source=='high'").native_enhanced.sum() == 13
    return pd.DataFrame(checks), grid, confirm


def tex_table(path, columns, headers, rows):
    row_end = r' \\'
    lines = [
        '% Generated by reproduction/replay.py from frozen evidence.',
        r'\begin{tabular}{'+columns+'}', r'\toprule',
        ' & '.join(headers)+row_end, r'\midrule',
        *(' & '.join(map(str, row))+row_end for row in rows),
        r'\bottomrule', r'\end{tabular}']
    path.write_text('\n'.join(lines)+'\n')


def render_tables(out, gg_summary, band_flags, integrated, matrix_summary, synthetic_flags, diagnosis):
    gen = out/'generated'
    gen.mkdir(exist_ok=True)
    detected, reverse = [], []
    for band, label in LABELS.items():
        f, r = (gg_summary.loc[(d, band)] for d in DIRECTIONS)
        vl_f, vl_r = (band_flags[d, 'primary', band] for d in DIRECTIONS)
        detected.append([label, f'{int(f.adjusted)}/30', f'{vl_f}/30'])
        reverse.append([label, f'{int(f.adjusted)}/{int(r.adjusted)}', f'{int(f.pointwise)}/{int(r.pointwise)}',
                        f'{vl_f}/{vl_r}', f'{f.standard:.5f}/{r.standard:.5f}'])
    assert detected == [['Broadband','26/30','28/30'],['High frequency','25/30','30/30'],
                        ['Low frequency','23/30','30/30']]
    assert [r[1:4] for r in reverse] == [['26/17','30/25','28/27'], ['25/16','29/24','30/30'],
                                         ['23/15','30/20','30/30']]
    detected.append(['Integrated MB-VLGC', '---', f'{integrated["P_to_Q", "primary"]}/30'])
    reverse.append(['Integrated MB-VLGC', '---', '---',
                    '/'.join(str(integrated[d, 'primary']) for d in DIRECTIONS), '---'])
    tex_table(gen/'camels-detection-rows.tex', 'lcc',
              ['Representation','GG detections','VLGC detections'], detected)
    tex_table(gen/'camels-reverse-rows.tex', 'lcccc',
              ['Representation','GG adjusted','GG pointwise','VLGC native','GG strength'], reverse)
    matrix_lines = []
    for (d, source, target), row in matrix_summary.iterrows():
        arrow = r'$P\to Q$' if d == 'P_to_Q' else r'$Q\to P$'
        matrix_lines.append([arrow, source.capitalize()+r' $\to$ '+target,
                             f'{int(row["flags"])}/30', f'{row.lag:.2f}',
                             int(row.fallback), int(row.all_contemporaneous)])
    tex_table(gen/'camels-offset-rows.tex', 'llrrrr',
              ['Ordering',r'Source $\to$ target','Flags','Median lag (d)','N','C'], matrix_lines)
    forward = []
    for source in BANDS:
        cells = []
        for target in BANDS:
            row = matrix_summary.loc[('P_to_Q',source,target)]
            lag = f'{row.lag:.2f}'.rstrip('0').rstrip('.')
            cells.append(f'{int(row["flags"])}/30 ({lag} d)')
        forward.append([source.capitalize(), *cells])
    tex_table(gen/'camels-cross-matrix.tex', 'lcc', ['Source component','High target','Low target'], forward)
    names = ['1.25--20 Hz','20--60 Hz','60--100 Hz']
    tex_table(gen/'camels-synthetic-rows.tex', 'lccc',
              ['Effective band','GG--BC','Native GG','MB-VLGC'], [[name, *['/'.join(map(str, row)) for row in flags]]
                  for name, flags in zip(names, synthetic_flags.values(), strict=True)])
    tex_table(gen/'camels-failure-rows.tex', 'lcc',
              ['Fit at $p=3$','Intended','Independent'], [[r.fit, f'{r.cross}/30', f'{r.independent}/30']
                                           for r in diagnosis.itertuples(index=False)])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Root for generated tables, figures and checked CSVs')
    args = parser.parse_args()
    out = args.output
    fig = out / 'FIG'
    derived = out / 'derived'
    for folder in (fig, derived):
        folder.mkdir(parents=True, exist_ok=True)
    verified = verified_evidence()
    cfg = json.loads((EVIDENCE/'camels/config.json').read_text())
    cohort, examples = cohort_replay(cfg)
    band_flags, integrated, points, trace, metrics = vl_and_timing(cfg, cohort, examples)
    gg_summary, gg_per_case = gg(cohort)
    pairs = matrix()
    synthetic_flags, rankings = synthetic()
    diagnosis, grid, confirmation = failure()
    render_tables(out, gg_summary, band_flags, integrated, pairs, synthetic_flags, diagnosis)
    timing(points, trace, fig)
    bfi(points, fig)
    for name, rows in [('basin-lags', points), ('example-trajectory', trace), ('gg-by-basin', gg_per_case),
                       ('gg-summary', gg_summary.reset_index()), ('matrix-summary', pairs.reset_index()),
                       ('synthetic-ranking', rankings), ('cross-band-diagnosis', diagnosis),
                       ('filter-order-grid', grid.reset_index()), ('matrix-confirmation', confirmation.reset_index())]:
        rows.to_csv(derived/f'{name}.csv', index=False)
    (derived/'verified.json').write_text(json.dumps(dict(evidence_files=verified, estimator_fits=0, **metrics),
                                                     indent=2)+'\n')
    print(f'Verified {verified} evidence files, the frozen cohort, 300 CAMELS fits and their traces, '
          '180 GG band rows, 240 CAMELS component cells and the cross-band evidence. Zero new fits.')


if __name__ == '__main__':
    main()
