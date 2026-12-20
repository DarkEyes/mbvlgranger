"""Run the fixed-order isolated component comparison before filter/order ablations."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import pandas as pd

import diagnostics as d

STAGE = d.HERE / '01_components'
REPRESENTATIONS = ('A_original', 'B_filtered_isolated', 'C_filtered_observed')


def archive_for(case):
    with np.load(d.FROZEN / 'trajectories' / f'{case}.npz', allow_pickle=False) as store:
        return dict(store)


def setup():
    global archive_rows
    d.setup()
    archive_rows = pd.read_csv(d.FROZEN / 'fits.csv').set_index(['case_id', 'source_band', 'target_band'])


def run_case(record):
    case = record['case_id']
    sb, tb = record['profile_source'], record['profile_target']
    fields = d.base_fields(record, sb, tb)
    data = d.arrays_for(case)
    methods = dict(A_original=(data['x_main'], data['y_main']),
                   B_filtered_isolated=(d.MODEL.filter(data['x_main'], sb, d.FILTERS[0]),
                                        d.MODEL.filter(data['y_main'], tb, d.FILTERS[0])),
                   C_filtered_observed=(d.MODEL.filter(data['x'], sb, d.FILTERS[0]),
                                        d.MODEL.filter(data['y'], tb, d.FILTERS[0])))
    saved = archive_for(case)
    old = archive_rows.loc[(case, sb, tb)]
    assert old.fit_status == 'ok' and old.input_sha256 == record['input_sha256']
    name = f'{sb}_to_{tb}__'
    rows, fidelity, traces = [], [], {}
    for rep, (x, y) in methods.items():
        reused = rep == 'C_filtered_observed'
        if reused:
            shift = int(old.notebook_full_mean_samples != 0)
            indices = d.INDEX if old.negative_anchor_fallback else d.INDEX-saved[name+'hybrid']
            a = d.Alignment(indices, saved[name+'aligned_source'], shift, d.INDEX-saved[name+'hybrid'],
                            'native', int(old.anchor_samples), old.anchor_r, ccf=saved[name+'native_ccf'],
                            window=int(old.dtw_library_window) if not old.negative_anchor_fallback else None,
                            fallback=bool(old.negative_anchor_fallback))
            np.testing.assert_array_equal(a.values, d.polarity(a.anchor, a.anchor_r)*x[indices])
            stats, trace = d.archived_fit(d.MODEL, y, data, saved, old, sb, tb)
        else:
            a = d.MODEL.native(x, y)
            stats, trace = d.MODEL.fit(y, a, d.ORDER, data['active'])
        rows.append(fields | dict(representation=rep, reused=reused, alignment='native', support='natural') |
                    stats | d.lag_errors(a, data, fields['truth']))
        if case in d.PLAN['examples']:
            ts, resid0, resid1 = trace
            traces.update({f'{rep}__{key}': value for key, value in dict(
                x=x, y=y, index=a.index, reported=a.reported, native_ccf=a.ccf, targets=ts,
                residual_h0=resid0, residual_h1=resid1).items()})
    for role, band, j, mask in [('source', sb, 0, data['x_active']), ('target', tb, 1, data['active'])]:
        fidelity.extend(fields | dict(role=role, filter=d.FILTERS[0]) | row for row in
                        d.similarity(*(methods[rep][j] for rep in REPRESENTATIONS), band, mask))
    if traces:
        np.savez_compressed(STAGE / 'examples' / f'{case}.npz', **traces)
    return rows, fidelity


def main():
    records = d.inventory().to_dict('records')
    (STAGE / 'examples').mkdir(parents=True, exist_ok=True)
    d.setup()
    (d.HERE / 'provenance/accepted_implementations.json').write_text(
        json.dumps(d.MODEL.provenance, indent=2)+'\n')
    rows, fidelity = [], []
    with ProcessPoolExecutor(max_workers=4, initializer=setup) as pool:
        for i, (fit, comparisons) in enumerate(pool.map(run_case, records), 1):
            rows.extend(fit)
            fidelity.extend(comparisons)
            if i % 15 == 0:
                print(f'Component comparison: {i}/90', flush=True)
    assert len(rows) == 270 and sum(not r['reused'] for r in rows) == 180
    assert len(fidelity) == 1080
    d.write_csv(rows, STAGE / 'pairs.csv')
    d.write_csv(fidelity, STAGE / 'fidelity.csv')
    print(pd.DataFrame(rows).groupby(['representation', 'cohort']).native_enhanced.agg(['sum', 'size']))


if __name__ == '__main__':
    main()
