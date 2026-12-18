"""Audit native alignment, fixed alternatives and past-only oracle regressions."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from dtaidistance import dtw
from scipy.signal import find_peaks

import diagnostics as d
from components_stage import archive_for
from filter_order_stage import STAGE as PRIOR

STAGE = d.HERE / '03_alignment_regression'


def oracle(x, mapping):
    valid = d.INDEX[1:]
    lo = np.floor(mapping[1:]).astype(int)
    hi = np.ceil(mapping[1:]).astype(int)
    assert np.all(lo >= 0) and np.all(hi < valid)
    y = np.zeros_like(x)
    y[1:] = np.interp(mapping[1:], d.INDEX, x)
    # The notebook advances nX when delay is nonzero, making the first
    # predictor use the mapped source for target t, and later terms map t-1, …
    return d.Alignment(mapping.copy(), y, 1, mapping.copy(), 'oracle')


def alignment_variants(x, y, a):
    sign = d.polarity(a.anchor, a.anchor_r)
    x_work = sign*x
    distance, costs = dtw.warping_paths(y, x_work, window=d.H+1, use_pruning=True)
    path = np.asarray(dtw.best_path(costs))
    assert np.isfinite(distance) and np.max(abs(path[:, 0]-path[:, 1])) <= d.H
    full = d.path_to_index(path)
    long = d.Alignment(full, x_work[full], int(np.any(full != d.INDEX)), full, 'full_horizon_dtw',
                       a.anchor, a.anchor_r, path, a.ccf, d.H+1)
    fixed = np.maximum(0, d.INDEX-max(0, a.anchor))
    if a.anchor < 0:
        ccf = d.Alignment(d.INDEX, x, 1, d.INDEX-a.anchor, 'ccf_only',
                          a.anchor, a.anchor_r, ccf=a.ccf, fallback=True)
    else:
        # At start dates where fixed-lag source is unavailable, use the
        # unshifted source. The interior excludes these start dates.
        fixed = np.where(d.INDEX >= a.anchor, fixed, d.INDEX)
        ccf = d.Alignment(fixed, x_work[fixed], int(a.anchor != 0), d.INDEX-a.anchor, 'ccf_only',
                          a.anchor, a.anchor_r, ccf=a.ccf)
    unchanged = d.Alignment(d.INDEX, x, 0, d.INDEX, 'unaligned_lagged',
                            a.anchor, a.anchor_r, ccf=a.ccf)
    return long, ccf, unchanged


def rounding_feasible(mapping, radius, active):
    # A path visits integer cells with (1,0), (0,1), or (1,1) steps.
    # To realize the rounded map as the *last* cell per target row, a
    # diagonal step is used when possible, followed by horizontal steps.
    n = len(mapping)
    projected = np.r_[0, np.rint(mapping[1:]).astype(int)]
    ceiling = np.r_[0, np.ceil(mapping[1:]).astype(int)]
    floor = np.r_[0, np.floor(mapping[1:]).astype(int)]
    assert np.all(np.diff(projected) >= 0)
    def raster(mask, forced_end):
        cells = np.where(mask)[0]
        path = projected.copy()
        if forced_end:
            path[-1] = n-1
        step_entry = np.r_[0, np.minimum(path[1:], path[:-1]+1)]
        last_ok = np.all(abs(cells-path[cells]) <= radius)
        # For disconnected active packets only check entries within each run.
        within = cells[np.r_[False, np.diff(cells) == 1]]
        entry_ok = np.all(abs(within-step_entry[within]) <= radius)
        return bool(last_ok and entry_ok)
    return dict(rounded_active_path_feasible=raster(active, False),
                rounded_full_preterminal_feasible=raster(d.INDEX < n-1, False),
                rounded_full_forced_endpoint_feasible=raster(np.ones(n, bool), True),
                round_exact_active_share=float(np.mean(np.isclose(mapping[active], projected[active], rtol=0, atol=1e-12))),
                active_adjacent_brackets_backtrack_share=float(
                    np.mean((ceiling[:-1] > floor[1:])[active[:-1] & active[1:]])),
                extra_source_cells_required_at_final_target=n-1-projected[-1])


def audit_alignment(arrays, x, y, a, full, fixed):
    active, true = arrays['active'], arrays['mapping']
    lags = (d.INDEX-true)[active]
    summary = dict(anchor=a.anchor, anchor_r=a.anchor_r, library_window=a.window,
                   effective_radius=None if a.window is None else a.window-1,
                   negative_anchor_fallback=a.fallback, true_active_min_lag=lags.min(),
                   true_active_max_lag=lags.max(), true_active_mean_lag=lags.mean(),
                   active_outside_native_window=float(np.mean(lags > a.anchor)) if not a.fallback else 1.,
                   active_outside_native_window_where_run=float(np.mean(lags > a.anchor)) if not a.fallback else np.nan,
                   full_interior_outside_native_window=float(np.mean((d.INDEX-true)[d.CORE] > a.anchor)) if not a.fallback else 1.,
                   active_outside_full_horizon=float(np.mean(lags > d.H)),
                   abs_ccf_at_center_lag=float(abs(a.ccf[d.H+45])),
                   abs_ccf_peak=float(abs(a.anchor_r)), fixed_anchor_error_abs=float(np.mean(abs(a.anchor-lags))),
                   strict_exact_active_map_feasible=bool(np.all(lags == np.rint(lags))),
                   strict_exact_full_map_feasible=bool(true[-1] == d.INDEX[-1]),
                   **{f'full_horizon_{k}': v for k, v in rounding_feasible(true, d.H, active).items()})
    apart = abs(a.ccf)
    peaks, _ = find_peaks(apart)
    summary['competing_ccf_peaks_within_0p01'] = int(np.sum((apart[peaks] >= abs(a.anchor_r)-.01) &
                                                        (abs(peaks-d.H-a.anchor) >= 2)))
    if not a.fallback:
        summary.update({f'native_window_{k}': v for k, v in rounding_feasible(true, a.anchor, active).items()})
        step = np.diff(a.path, axis=0)
        assert np.isin(step, [0, 1]).all() and (step.sum(axis=1) >= 1).all()
        x_work = d.polarity(a.anchor, a.anchor_r)*x
        chose_dtw = a.index != fixed.index
        assert np.all((a.index == fixed.index) | (a.index == a.candidate))
        np.testing.assert_array_equal(a.index[d.CORE], np.where(
            abs(y[d.CORE]-x_work[a.candidate[d.CORE]]) < abs(y[d.CORE]-x_work[fixed.index[d.CORE]]),
            a.candidate[d.CORE], fixed.index[d.CORE]))
        for label, mask in [('active', active), ('interior', d.CORE)]:
            hybrid_err = abs(a.index[mask]-true[mask])
            candidate_err = abs(a.candidate[mask]-true[mask])
            fixed_err = abs(fixed.index[mask]-true[mask])
            summary.update({f'{label}_{key}': value for key, value in dict(
                native_dtw_candidate_mae=candidate_err.mean(), hybrid_mae=hybrid_err.mean(),
                ccf_candidate_mae=fixed_err.mean(), hybrid_dtw_choice_share=chose_dtw[mask].mean(),
                hybrid_worse_than_dtw_share=np.mean(hybrid_err > candidate_err),
                hybrid_worse_than_fixed_share=np.mean(hybrid_err > fixed_err),
                hybrid_minus_dtw_amplitude_error=np.mean(
                    abs(y[mask]-a.values[mask])-abs(y[mask]-x_work[a.candidate[mask]]))
            ).items()})
    summary['full_horizon_raw_path_future_cell_share'] = np.mean(full.path[:, 1] > full.path[:, 0])
    return summary


def record_trace(traces, representation, a, trace):
    ts, resid0, resid1 = trace
    prefix = f'{representation}__{a.label}__'
    vals = dict(aligned_source=a.values, index=a.index, reported_index=a.reported,
                effective_indices=d.effective_indices(a, ts, d.ORDER), targets=ts,
                residual_h0=resid0, residual_h1=resid1)
    if a.label != 'oracle':
        vals.update(error_basis='selected_source_index_minus_generating_source_index')
    if a.path is not None:
        vals['path'] = a.path
    if a.candidate is not None:
        vals['native_dtw_candidate_index'] = a.candidate
    if a.ccf is not None:
        vals['ccf'] = a.ccf
    traces.update({prefix+key: value for key, value in vals.items()})


def evaluate(record):
    case = record['case_id']
    sb, tb = record['profile_source'], record['profile_target']
    fields = d.base_fields(record, sb, tb)
    arrays = d.arrays_for(case)
    x, y = d.MODEL.filter(arrays['x'], sb, d.FILTERS[0]), d.MODEL.filter(arrays['y'], tb, d.FILTERS[0])
    a = d.MODEL.native(x, y)
    old = archived.loc[(case, sb, tb)]
    archived_traces = archive_for(case)
    group = f'{sb}_to_{tb}__'
    np.testing.assert_array_equal(a.reported, d.INDEX-archived_traces[group+'hybrid'])
    np.testing.assert_array_equal(a.values, archived_traces[group+'aligned_source'])
    np.testing.assert_array_equal(a.ccf, archived_traces[group+'native_ccf'])
    np.testing.assert_array_equal(d.effective_indices(a, archived_traces['regression_sample'], d.ORDER),
                                  archived_traces['regression_sample'][:, None]-archived_traces[group+'effective_x_offsets'])
    full, fixed, unchanged = alignment_variants(x, y, a)
    audit = fields | audit_alignment(arrays, x, y, a, full, fixed)
    if fields['truth'] == 'independent':
        audit['map_role'] = 'independent target donor map, absent link to tested source'
    else:
        audit['map_role'] = 'generating source-index map'
    rows, traces = [], dict(mapping=arrays['mapping'], active=arrays['active'], interior=d.CORE,
                            x_mixed_filtered=x, y_mixed_filtered=y)
    scenarios = [('C_filtered_observed', y, path) for path in
                 (a, full, fixed, unchanged, oracle(x, arrays['mapping']))]
    raw_oracle = oracle(arrays['x_main'], arrays['mapping'])
    if fields['truth'] == 'intended':
        np.testing.assert_array_equal(raw_oracle.values, arrays['y_main'])
        ix = d.effective_indices(raw_oracle, d.INDEX[d.ORDER:], d.ORDER)
        assert np.all(np.ceil(ix) < d.INDEX[d.ORDER:, None])
    scenarios.append(('A_original', arrays['y_main'], raw_oracle))
    if fields['truth'] == 'intended':
        fx = d.MODEL.filter(arrays['x_main'], sb, d.FILTERS[0])
        fy = d.MODEL.filter(arrays['y_main'], tb, d.FILTERS[0])
        scenarios.append(('B_filtered_isolated', fy, oracle(fx, arrays['mapping'])))
    for rep, target, path in scenarios:
        reused = path.label == 'native'
        if reused:
            stats, trace = d.archived_fit(d.MODEL, target, arrays, archived_traces, old, sb, tb)
        else:
            stats, trace = d.MODEL.fit(target, path, d.ORDER, arrays['active'])
        ts = trace[0]
        if path.label == 'oracle':
            ix = d.effective_indices(path, ts, d.ORDER)
            assert np.all(np.floor(ix) >= 0) and np.all(np.ceil(ix) < ts[:, None])
        rows.append(fields | dict(representation=rep, alignment=path.label, reused=reused, support='natural') |
                    stats | d.lag_errors(path, arrays, fields['truth']))
        record_trace(traces, rep, path, trace)
        if fields['truth'] == 'intended':
            prefix = f'{rep}__{path.label}__'
            traces[prefix+'pointwise_index_error'] = path.index-arrays['mapping']
            traces[prefix+'first_predictor_error'] = d.effective_indices(path, ts, d.ORDER)[:, 0]-arrays['mapping'][ts]
    np.savez_compressed(STAGE / 'traces' / f'{case}.npz', **traces)
    return rows, audit


def setup():
    global archived
    d.setup()
    archived = pd.read_csv(d.FROZEN / 'fits.csv').set_index(['case_id', 'source_band', 'target_band'])


def main():
    assert len(pd.read_csv(PRIOR/'profile_pairs.csv')) == 810
    assert (PRIOR/'matrix_confirmation.csv').is_file()
    jobs = [r for r in d.inventory().to_dict('records') if r['cohort'] in ('cross', 'independent')]
    (STAGE/'traces').mkdir(parents=True, exist_ok=True)
    rows, audit = [], []
    with ProcessPoolExecutor(max_workers=4, initializer=setup) as pool:
        for i, (fits, alignment_audit) in enumerate(pool.map(evaluate, jobs), 1):
            rows.extend(fits)
            audit.append(alignment_audit)
            if i % 15 == 0:
                print(f'Alignment and regression diagnosis: {i}/60', flush=True)
    assert len(rows) == 390 and sum(not row['reused'] for row in rows) == 330
    d.write_csv(rows, STAGE/'pairs.csv')
    d.write_csv(audit, STAGE/'alignment_audit.csv')
    print('Alignment/regression: 330 new fits, 60 archived native fits.')


if __name__ == '__main__':
    main()
