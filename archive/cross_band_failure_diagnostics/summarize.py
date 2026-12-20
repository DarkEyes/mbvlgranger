"""Aggregate frozen case joins and produce the prespecified review figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diagnostics import HERE, H, INDEX, PLAN, polarity, write_csv

OUT = HERE / 'summary'
FIGURES = HERE / 'figures'
SOURCE = '#235a89'
WARM = '#b94730'
TEAL = '#207866'
GREY = '#65717c'


def summarize(table, group, metrics):
    flag_fields = ['native_enhanced', 'XgCsY_ftest', 'XgCsY', 'XgCsY_BIC']
    groups = table.groupby(group, dropna=False)
    counts = groups[flag_fields].sum().astype(int)
    available = [field for field in metrics if field in table]
    medians = groups[available].median().add_suffix('_median')
    return counts.join(groups.size().rename('n')).join(medians).reset_index()


def paired(table, by, reference, label, only_columns):
    idx = ['case_id', 'source_band', 'target_band', *by]
    if isinstance(reference, tuple):
        ref = table
        for key, value in zip(label, reference):
            ref = ref[ref[key].eq(value)]
    else:
        ref = table[table[label[0]].eq(reference)]
    baseline = ref.set_index(idx)[only_columns].add_suffix('_reference')
    combined = table.join(baseline, on=idx, validate='many_to_one')
    for field in only_columns:
        if field == 'native_enhanced':
            combined['gained_flag'] = combined[field] & combined[field+'_reference'].eq(False)
            combined['lost_flag'] = ~combined[field] & combined[field+'_reference'].eq(True)
        else:
            combined[field+'_delta'] = combined[field]-combined[field+'_reference']
    return combined


def midpoint_span(active):
    dates = INDEX[active]
    first = dates[0]
    holes = np.flatnonzero(np.diff(dates) > 1)
    return first, dates[holes[0]] if len(holes) else dates[-1]


def figures_cases(alignment, audit):
    for case in PLAN['examples']:
        with np.load(HERE/'01_components/examples'/f'{case}.npz') as bundle:
            c = dict(bundle)
        with np.load(HERE/'03_alignment_regression/traces'/f'{case}.npz') as bundle:
            t = dict(bundle)
        with np.load(HERE/'components'/f'{case}.npz') as bundle:
            data = dict(bundle)
        baseline = audit.loc[case]
        rows = alignment[alignment.case_id.eq(case) & alignment.representation.eq('C_filtered_observed')].set_index('alignment')
        active = t['active']
        first, last = midpoint_span(active)
        lo, hi = first-24, last+24
        xfirst, xlast = midpoint_span(data['x_active'])
        extent = np.arange(lo, hi+1)
        sx = np.arange(xfirst-24, xlast+25)
        prefix = 'C_filtered_observed__'
        native = t[prefix+'native__index']
        full = t[prefix+'full_horizon_dtw__index']
        f, axes = plt.subplots(3, 2, figsize=(11.3, 9.), layout='constrained')
        independent = baseline.cohort == 'independent'
        title = f"{baseline.profile_source.capitalize()} → {baseline.profile_target} Hz bands"
        title = title.replace(' Hz', '')
        f.suptitle(f"{'Independent control' if independent else 'Cross-band positive'} · {title}\n{case}", fontsize=14)
        for ax, role, display, window in [(axes[0, 0], 'x', 'Source', sx),
                                          (axes[0, 1], 'y', 'Target', extent)]:
            for rep, legend, color, ls in [('A_original', 'Original isolated', '#252525', '-'),
                                           ('B_filtered_isolated', 'Filtered isolated', TEAL, '--'),
                                           ('C_filtered_observed', 'Filtered mixture', WARM, '-')]:
                ax.plot(window, c[rep+'__'+role][window], color=color, label=legend, lw=1.4, ls=ls)
            ax.set(title=f'{display} component · first packet', xlabel='Sample', ylabel='Amplitude')
            ax.legend(loc='upper right', fontsize=8)
        ax = axes[1, 0]
        lag_axis = np.arange(-H, H+1)
        ccf = t[prefix+'native__ccf']
        anchor = int(baseline.anchor)
        if anchor >= 0:
            ax.axvspan(-anchor, anchor, alpha=.12, color=SOURCE, label='Admissible native DTW offsets')
        else:
            ax.text(.03, .92, 'Negative anchor · DTW skipped', transform=ax.transAxes, fontsize=9)
        ax.plot(lag_axis, ccf, color=GREY, lw=1.4)
        ax.axvline(anchor, color=WARM, lw=1.6, label=f'Signed peak {anchor:+d}')
        if not independent:
            ax.axvspan(baseline.true_active_min_lag, baseline.true_active_max_lag, alpha=.2,
                       color=TEAL, label='Generating packet lags')
        ax.set(title='Notebook overlap CCF', xlabel='Signed lag (samples)', ylabel='Pearson r')
        ax.legend(loc='lower left', fontsize=8)
        ax = axes[1, 1]
        regions = extent[(extent >= first) & (extent <= last)]
        ax.plot(regions, t['mapping'][regions], color=TEAL, lw=2,
                label='Independent donor map' if independent else 'Generating map / oracle')
        ax.plot(regions, native[regions], color=WARM, lw=1.4, label='Native used index')
        ax.plot(regions, full[regions], color=SOURCE, lw=1.4, ls='--', label='Full-horizon used index')
        if anchor >= 0:
            ax.fill_between(regions, regions-anchor, regions, color=GREY, alpha=.1, label='Native usable index range')
        ax.set(title='Source indices · first target packet', xlabel='Target sample', ylabel='Source sample')
        ax.legend(loc='best', fontsize=8)
        ax = axes[2, 0]
        for label, color, title_res in [('native', WARM, 'Native unrestricted'),
                                         ('oracle', TEAL, 'Oracle unrestricted')]:
            ts = t[prefix+label+'__targets']
            in_view = (ts >= lo) & (ts <= hi)
            if label == 'native':
                ax.plot(ts[in_view], t[prefix+label+'__residual_h0'][in_view], color=GREY, alpha=.55, label='Restricted')
            ax.plot(ts[in_view], t[prefix+label+'__residual_h1'][in_view], color=color, lw=1.2, label=title_res)
        ax.set(title='Regression residuals · first target packet', xlabel='Sample', ylabel='Residual amplitude')
        ax.legend(fontsize=8)
        ax = axes[2, 1]
        show = rows.loc[['native', 'full_horizon_dtw', 'oracle']]
        positions = np.arange(len(show))
        for j, (name, color, label) in enumerate([
                ('interior_frac_gain', SOURCE, 'Common interior'), ('active_frac_gain', TEAL, 'Active packets')]):
            ax.bar(positions+(j-.5)*.32, 100*show[name], width=.31, color=color, label=label)
        ax.axhline(0, color=GREY, lw=.8)
        ax.set_xticks(positions, ['Native', 'Full horizon', 'Oracle'])
        ax.set(title='Incremental RSS reduction', ylabel='Reduction (%)')
        ax.legend(fontsize=8)
        for ax in axes.flat:
            ax.spines[['top', 'right']].set_visible(False)
        f.savefig(FIGURES/f'{case}.png', dpi=175)
        plt.close(f)


def compare_wide_hybrid(audit):
    rows = []
    prefix = 'C_filtered_observed__'
    for case, row in audit[audit.cohort.eq('cross')].iterrows():
        with np.load(HERE/'03_alignment_regression/traces'/f'{case}.npz') as t:
            true = t['mapping']
            fixed = t[prefix+'ccf_only__index']
            wide = t[prefix+'full_horizon_dtw__index']
            native = t[prefix+'native__index']
            y = t['y_mixed_filtered']
            x = polarity(row.anchor, row.anchor_r)*t['x_mixed_filtered']
            # For negative anchors the counterpart of native fallback is the
            # unshifted source. Native never performs a hybrid choice then.
            choose_wide = abs(y-x[wide]) < abs(y-x[fixed])
            wide_hybrid = np.where(choose_wide, wide, fixed)
            stats = dict(case_id=case, profile_source=row.profile_source, profile_target=row.profile_target,
                         negative_anchor_fallback=row.negative_anchor_fallback)
            for scope, mask in [('active', t['active']), ('interior', t['interior'])]:
                for method, path in [('native', native), ('wide_dtw', wide), ('wide_hybrid', wide_hybrid)]:
                    stats[f'{scope}_{method}_mae'] = float(np.mean(abs(path[mask]-true[mask])))
                k = prefix+'native__native_dtw_candidate_index'
                if k in t:
                    stats[f'{scope}_native_dtw_only_mae'] = float(np.mean(abs(t[k][mask]-true[mask])))
                stats[f'{scope}_wide_hybrid_chose_dtw_share'] = float(np.mean(choose_wide[mask]))
            rows.append(stats)
    write_csv(rows, OUT/'hybrid_selection_timing.csv')


def figure_response():
    response = pd.read_csv(HERE/'02_filter_order/frequency_response.csv')
    methods = {'butter_zerophase': ('Butterworth', SOURCE), 'fir_zerophase': ('Zero-phase FIR', GREY),
               'fir_minphase': ('Minimum-phase FIR', TEAL)}
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.8), layout='constrained')
    for j, (band, frequency_edges) in enumerate([('low', (7, 21)), ('high', (30, 55))]):
        for key, (label, color) in methods.items():
            part = response[response['filter'].eq(key) & response.band.eq(band)]
            axes[0, j].plot(part.hz, 20*np.log10(np.maximum(part.magnitude, 1e-5)), color=color, label=label)
            inside = part.hz.between(*frequency_edges)
            axes[1, j].plot(part.hz[inside], part.group_delay_samples[inside], color=color, label=label)
        axes[0, j].set(title=f'{band.capitalize()} band', ylabel='Magnitude (dB)', ylim=(-100, 5), xlim=(0, 80))
        axes[1, j].set(ylabel='Group delay (samples)', xlabel='Frequency (Hz)')
        axes[0, j].axvspan(*frequency_edges, color=GREY, alpha=.1)
        for ax in axes[:, j]:
            ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(FIGURES/'filter_responses.png', dpi=175)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    components = pd.read_csv(HERE/'01_components/pairs.csv')
    profiles = pd.read_csv(HERE/'02_filter_order/profile_pairs.csv')
    same_rows = pd.read_csv(HERE/'02_filter_order/same_row_refits.csv')
    matrix = pd.read_csv(HERE/'02_filter_order/matrix_confirmation.csv')
    alignment = pd.read_csv(HERE/'03_alignment_regression/pairs.csv')
    audit = pd.read_csv(HERE/'03_alignment_regression/alignment_audit.csv').set_index('case_id')
    fidelity = pd.read_csv(HERE/'02_filter_order/all_filter_fidelity.csv')
    metrics = ['regression_order', 'n_obs', 'ftest', 'BIC_diff_ratio', 'fractional_rss_gain',
               'active_alignment_mae', 'interior_alignment_mae', 'active_first_predictor_mae',
               'active_restricted_r2_centered', 'active_frac_gain', 'interior_frac_gain',
               'active_residual0_acf1', 'active_residual1_acf1', 'interior_contemporaneous_first', 'condition_full']
    for name, table, group in [
            ('components', components, ['representation', 'cohort']),
            ('components_by_profile', components, ['representation', 'cohort', 'profile_source', 'profile_target']),
            ('profile_grid', profiles, ['filter', 'policy', 'cohort']),
            ('profile_grid_by_direction', profiles, ['filter', 'policy', 'cohort', 'profile_source', 'profile_target']),
            ('same_row', same_rows, ['filter', 'policy', 'cohort']),
            ('confirmation', matrix, ['filter', 'policy', 'truth']),
            ('confirmation_by_cell', matrix, ['filter', 'policy', 'cohort', 'source_band', 'target_band']),
            ('alignment', alignment, ['representation', 'alignment', 'cohort']),
            ('alignment_by_profile', alignment, ['representation', 'alignment', 'cohort', 'profile_source', 'profile_target'])]:
        write_csv(summarize(table, group, metrics), OUT/f'{name}.csv')
    for name, table, label, reference, by in [
            ('components', components, ['representation'], 'C_filtered_observed', []),
            ('profile_grid', profiles, ['filter', 'policy'], ('butter_zerophase', 'fixed'), []),
            ('alignment_mixed', alignment[alignment.representation.eq('C_filtered_observed')],
             ['alignment'], 'native', ['representation'])]:
        changes = paired(table, by, reference, label, ['native_enhanced', 'fractional_rss_gain',
                                                      'active_alignment_mae', 'interior_alignment_mae'])
        write_csv(changes, OUT/f'{name}_paired.csv')
    keys = ['filter', 'cohort', 'role', 'comparison', 'scope']
    fidelity['test_opposite_energy_fraction'] = np.where(
        fidelity.designed_band.eq('low'), fidelity.test_high_energy_fraction, fidelity.test_low_energy_fraction)
    measures = ['pearson', 'nrmse', 'relative_energy', 'rms_amplitude_ratio', 'peak_amplitude_ratio',
                'envelope_nrmse', 'energy_centroid_displacement', 'peak_corr_delay_samples',
                'phase_difference_radians', 'phase_concentration', 'test_opposite_energy_fraction']
    fsum = fidelity.groupby(keys)[measures].quantile([.1, .5, .9]).rename_axis(index=keys+['quantile'])
    write_csv(fsum.reset_index(), OUT/'fidelity_quantiles.csv')
    keys = ['case_id', 'cohort', 'source_band', 'target_band', 'regression_order',
            'n_obs', 'rank_restricted', 'rank_full', 'df_numerator', 'df_denominator',
            'condition_restricted', 'condition_full', 'native_enhanced']
    ranks = []
    for stage, table, identifiers in [('components', components, ['representation']),
                                     ('profile_grid', profiles, ['filter', 'policy']),
                                     ('same_row', same_rows, ['filter', 'policy']),
                                     ('confirmation', matrix, ['filter', 'policy']),
                                     ('alignment', alignment, ['representation', 'alignment'])]:
        r = table.reindex(columns=keys+identifiers).copy()
        r['rank_based_residual_df_restricted'] = r.n_obs-r.rank_restricted
        r['rank_based_residual_df_full'] = r.n_obs-r.rank_full
        r['rank_based_added_columns'] = r.rank_full-r.rank_restricted
        r['unrestricted_rank_deficit'] = 2*r.regression_order+1-r.rank_full
        ranks.append(r.assign(stage=stage))
    write_csv(pd.concat(ranks, ignore_index=True), OUT/'rank_and_degrees_of_freedom.csv')
    coverage = dict(reconstructed_cases=90, isolated_component_fits=int((~components.reused).sum()),
                    primary_filter_order_profile_fits=int((~profiles.reused).sum()),
                    primary_same_row_refits=int((~same_rows.reused).sum()),
                    confirmation_fits=int((~matrix.reused & ~matrix.profile_match).sum()),
                    alignment_diagnostic_fits=int((~alignment.reused).sum()))
    total = sum(v for k, v in coverage.items() if k.endswith(('fits', 'refits')))
    assert total <= PLAN['maximum_new_estimates']['total_planned']
    write_csv([coverage | dict(total_new_pair_fits=total)], OUT/'fit_counts.csv')
    compare_wide_hybrid(audit)
    figures_cases(alignment, audit)
    figure_response()
    print('Summaries, matched differences, rank audit and four figures written.')


if __name__ == '__main__':
    main()
