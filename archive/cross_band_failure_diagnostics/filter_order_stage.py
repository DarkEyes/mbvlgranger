"""Run accepted filter/order ablations on the frozen 90 profile pairs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import pandas as pd
from scipy import signal

import diagnostics as d
from components_stage import STAGE as PRIOR

STAGE = d.HERE / '02_filter_order'


def filter_response():
    rows, settings = [], []
    frequencies = np.unique(np.r_[np.linspace(0, d.FS/2, 2501), 14, 42])
    for band, edges in d.BANDS.items():
        for method in d.FILTERS:
            if method == d.FILTERS[0]:
                sos, lo, hi = d.MODEL.bank.design_bandpass_filter(*edges, d.FS, d.CONFIG['filter_order'])
                _, single_pass = signal.sosfreqz(sos, worN=frequencies, fs=d.FS)
                h = abs(single_pass)**2 + 0j
                config = dict(application='sosfiltfilt', pad_type='odd', pad_samples=27,
                              prototype_order=4, digital_bandpass_order=8, sos=sos.tolist())
            else:
                lo, hi = edges
                taps = max(31, min(101, int(2*d.FS/max(lo, 1.))))
                taps += int(taps % 2 == 0)
                prototype = taps if method == d.FILTERS[1] else 3*taps
                b = signal.firwin(prototype, edges, pass_zero=False, window='hamming', fs=d.FS)
                if method == d.FILTERS[1]:
                    _, single_pass = signal.freqz(b, worN=frequencies, fs=d.FS)
                    h = abs(single_pass)**2 + 0j
                    config = dict(application='filtfilt', pad_type='odd', pad_samples=3*taps)
                else:
                    b = signal.minimum_phase(b, method='homomorphic')
                    _, h = signal.freqz(b, worN=frequencies, fs=d.FS)
                    config = dict(application='lfilter', pad_type='none', pad_samples=0,
                                  initial_state='zero', conversion='homomorphic, half=True')
                config.update(window='Hamming', prototype_taps=prototype, output_taps=len(b),
                              coefficients=b.tolist())
            impulse = np.zeros(len(d.INDEX))
            impulse[len(impulse)//2] = 1
            measured = d.MODEL.filter(impulse, band, method)
            # Check the analytic response against the actual notebook call on its interior impulse.
            phase_grid = 2*np.pi*frequencies[:, None]*(d.INDEX-len(impulse)//2)/d.FS
            transfer = np.exp(-1j*phase_grid)@measured
            np.testing.assert_allclose(transfer, h, atol=5e-12, rtol=5e-11)
            phase = np.unwrap(np.angle(h))
            group_delay = -np.gradient(phase, 2*np.pi*frequencies/d.FS)
            in_band = (frequencies >= lo) & (frequencies <= hi)
            center = 14 if band == 'low' else 42
            settings.append(dict(filter=method, band=band, requested_hz=edges,
                                 effective_hz=[lo, hi], center_hz=center,
                                 center_magnitude=abs(h[frequencies == center][0]),
                                 center_phase_rad=np.angle(h[frequencies == center][0]),
                                 center_group_delay_samples=group_delay[frequencies == center][0],
                                 in_band_group_delay_min=group_delay[in_band].min(),
                                 in_band_group_delay_max=group_delay[in_band].max(), **config))
            rows.extend(dict(filter=method, band=band, hz=f, magnitude=abs(v), power=abs(v)**2,
                             phase_rad=float(np.angle(v)), group_delay_samples=gd,
                             real=v.real, imaginary=v.imag, impulse_parity_abs_error=abs(m-v))
                        for f, v, gd, m in zip(frequencies, h, group_delay, transfer))
    (STAGE / 'filter_settings.json').write_text(json.dumps(settings, indent=2)+'\n')
    d.write_csv(rows, STAGE / 'frequency_response.csv')


def evaluate(record, data, method, sb, tb, policies, common, archived=False, native=None):
    row = d.base_fields(record, sb, tb)
    x, y = d.MODEL.filter(data['x'], sb, method), d.MODEL.filter(data['y'], tb, method)
    native = native or d.MODEL.native(x, y)
    orders, peak = d.MODEL.orders(x, y, native)
    rows = []
    for policy in policies:
        for support in (('natural', 'common_interior') if common else ('natural',)):
            if archived and policy == 'fixed' and support == 'natural':
                continue
            stats, _ = d.MODEL.fit(y, native, orders[policy], data['active'], support)
            rows.append(row | dict(filter=method, policy=policy, support=support, reused=False, ao_ccf_peak=peak) |
                        stats | d.lag_errors(native, data, row['truth']))
    return rows, (x, y)


def primary_case(record):
    sb, tb = record['profile_source'], record['profile_target']
    case = record['case_id']
    data = d.arrays_for(case)
    fits, fidelity = [], []
    common = record['cohort'] == 'cross' and int(case.rsplit('_', 1)[1]) <= 5
    for method in d.FILTERS:
        is_butter = method == d.FILTERS[0]
        new, observed = evaluate(record, data, method, sb, tb, d.POLICIES, common and is_butter,
                                 archived=is_butter)
        fits.extend(new)
        if not is_butter:
            fields = d.base_fields(record, sb, tb)
            for role, band, j, channel, mask in [('source', sb, 0, 'x', data['x_active']),
                                                  ('target', tb, 1, 'y', data['active'])]:
                main = data[channel+'_main']
                isolated = d.MODEL.filter(main, band, method)
                fidelity.extend(fields | dict(role=role, filter=method) | item for item in
                                d.similarity(main, isolated, observed[j], band, mask))
    return fits, fidelity


def confirmation_plan(natural):
    summary = natural.groupby(['filter', 'policy', 'cohort']).native_enhanced.sum().unstack('cohort').reset_index()
    ref = summary[(summary['filter'] == d.FILTERS[0]) & (summary.policy == 'fixed')].iloc[0]
    summary['cross_detect_gain'] = summary.cross-ref.cross
    summary['independent_flag_gain'] = summary.independent-ref.independent
    summary['net_gain'] = summary.cross_detect_gain-summary.independent_flag_gain
    eligible = summary[(summary.cross_detect_gain > 0) & (summary.net_gain > 0)].sort_values(
        ['net_gain', 'cross', 'filter', 'policy'], ascending=[False, False, True, True])
    selected = list(eligible[['filter', 'policy']].head(2).itertuples(index=False, name=None))
    summary['selected_for_confirmation'] = [(method, policy) in selected for method, policy in
                                           zip(summary['filter'], summary.policy)]
    d.write_csv(summary, STAGE / 'confirmation_selection.csv')
    return selected


def confirmation_case(task):
    record, selected = task
    data = d.arrays_for(record['case_id'])
    rows = []
    for method, policy in selected:
        for sb in d.BANDS:
            for tb in d.BANDS:
                if (sb, tb) == (record['profile_source'], record['profile_target']):
                    continue
                fit, _ = evaluate(record, data, method, sb, tb, (policy,), False)
                rows.extend(fit)
    return rows


def confirm_subset(record):
    number = int(record['case_id'].rsplit('_', 1)[1])
    return number <= 3 or number == 4 and record['case_id'] == 'cross_low_high_04'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-confirmation', action='store_true',
                        help='Use completed primary and same-row outputs without refitting')
    args = parser.parse_args()
    previous = pd.read_csv(PRIOR / 'pairs.csv')
    assert len(previous) == 270
    records = d.inventory().to_dict('records')
    STAGE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4, initializer=d.setup) as pool:
        if args.resume_confirmation:
            natural = pd.read_csv(STAGE / 'profile_pairs.csv')
            same_rows = pd.read_csv(STAGE / 'same_row_refits.csv')
            assert len(natural) == 810 and len(same_rows) == 30
            assert natural.reused.sum() == 90
        else:
            d.setup()
            filter_response()
            running, fidelity = [], []
            for i, (new, compare) in enumerate(pool.map(primary_case, records), 1):
                running.extend(new)
                fidelity.extend(compare)
                if i % 15 == 0:
                    print(f'Filter/order comparison: {i}/90', flush=True)
            natural_new = pd.DataFrame(running)
            common = natural_new.support.eq('common_interior')
            assert len(natural_new) == 750 and common.sum() == 30
            archived = previous[previous.reused].drop(columns=['representation', 'alignment']).assign(
                filter=d.FILTERS[0], policy='fixed')
            natural = pd.concat([natural_new.loc[~common], archived], ignore_index=True)
            assert len(natural) == 810
            d.write_csv(natural, STAGE / 'profile_pairs.csv')
            d.write_csv(natural_new.loc[common], STAGE / 'same_row_refits.csv')
            d.write_csv(pd.concat([pd.read_csv(PRIOR/'fidelity.csv'), pd.DataFrame(fidelity)], ignore_index=True),
                        STAGE / 'all_filter_fidelity.csv')
        selected = confirmation_plan(natural)
        subset = [record for record in records if confirm_subset(record)]
        assert len(subset) == 25
        (STAGE / 'confirmation_cases.json').write_text(json.dumps([r['case_id'] for r in subset], indent=2)+'\n')
        if selected:
            print(f'Running confirmation on {len(selected)} configurations × {len(subset)} cases', flush=True)
            extra = [item for rows in pool.map(confirmation_case, [(r, selected) for r in subset]) for item in rows]
        else:
            extra = []
    exact = natural[natural.case_id.isin([r['case_id'] for r in subset])].set_index(
        ['filter', 'policy']).sort_index()
    stage = pd.concat([exact.loc[[(d.FILTERS[0], 'fixed'), *selected]].reset_index(), pd.DataFrame(extra)],
                      ignore_index=True)
    frozen = pd.read_csv(d.FROZEN / 'fits.csv')
    archived_matrix = frozen[frozen.case_id.isin(stage.case_id) & ~frozen.profile_match].assign(
        filter=d.FILTERS[0], policy='fixed', reused=True, support='natural')
    stage = pd.concat([stage, archived_matrix], ignore_index=True)
    assert len(extra) == 75*len(selected)
    assert stage.groupby(['filter', 'policy', 'case_id']).size().eq(4).all()
    d.write_csv(stage, STAGE / 'matrix_confirmation.csv')
    print(f'Filter/order: 750 new primary estimates, 90 reused. Matrix confirmation: {len(extra)} new estimates.')


if __name__ == '__main__':
    main()
