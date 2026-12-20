"""Draw data figures from the verified per-basin and per-date exports."""
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

HIGH = '#bc602e'
LOW = '#175b80'
INK = '#28333b'
META = {'CreationDate': datetime(2026, 12, 17, tzinfo=timezone.utc),
        'ModDate': datetime(2026, 12, 17, tzinfo=timezone.utc)}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.6, 'pdf.fonttype': 42,
                     'axes.labelcolor': INK, 'axes.edgecolor': '#8d969a',
                     'xtick.color': INK, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.axisbelow': True})


def save(fig, dest):
    fig.savefig(dest, metadata=META)
    plt.close(fig)


def timing(points, trace, out):
    fig, (paired, timeseries) = plt.subplots(
        1, 2, figsize=(6.65, 2.14), gridspec_kw={'width_ratios': (1.05, 1)}, layout='constrained')
    ranks = np.arange(1, len(points)+1)
    cols = ('high_days_hybrid', 'low_days_hybrid')
    for boundary in (10.5, 20.5):
        paired.axvline(boundary, color='#e1e5e6', lw=0.7, zorder=0)
    paired.vlines(ranks, points[cols[0]], points[cols[1]], color='#aeb9be', lw=.65)
    paired.scatter(ranks, points[cols[0]], s=12, marker='s', color=HIGH, label='High', zorder=3)
    paired.scatter(ranks, points[cols[1]], s=12, marker='o', color=LOW, label='Low', zorder=3)
    paired.set(xlim=(0, 31), xticks=(1, 10, 20, 30), xlabel='Basin rank by BFI',
               ylabel='Characteristic lag (days)')
    paired.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    paired.set_title('(a) Paired basin lags', loc='left', color=INK, fontsize=9)
    paired.legend(frameon=False, ncol=2, loc='upper left', labelspacing=.2, handletextpad=.25)
    timeseries.step(trace.date, trace.high_lag_days, where='post', color=HIGH, lw=1.1, label='High')
    timeseries.step(trace.date, trace.low_lag_days, where='post', color=LOW, lw=1.1, label='Low')
    timeseries.set(xlim=(trace.date.min(), trace.date.max()), xlabel='Target date',
                   ylabel='Selected lag (days)')
    timeseries.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    timeseries.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    timeseries.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    timeseries.set_title('(b) Bull Creek, water year 1993', loc='left', color=INK, fontsize=9)
    timeseries.grid(axis='y', color='#e9ecec', lw=.7)
    paired.grid(axis='y', color='#e9ecec', lw=.7)
    save(fig, out/'camels-timing.pdf')


def bfi(points, out):
    fig, ax = plt.subplots(figsize=(4.45, 2.10), layout='constrained')
    for tertile, marker, color, lab in [(1, 'o', '#175b80', 'Low BFI'),
                                        (2, 's', '#267b68', 'Middle BFI'),
                                        (3, '^', '#bc602e', 'High BFI')]:
        subset = points[points.bfi_tertile.eq(tertile)]
        ax.scatter(subset.baseflow_index, subset.low_days_hybrid, label=lab, s=24,
                   marker=marker, color=color, edgecolor='white', linewidth=.35, zorder=4)
    ax.set(xlabel='Baseflow index', ylabel='Low-band lag (days)')
    ax.grid(axis='y', color='#e9ecec', lw=.7)
    ax.legend(loc='upper left', ncol=3, frameon=False, handletextpad=.25, columnspacing=.9)
    ax.set_ylim(.35, max(4.65, points.low_days_hybrid.max()+.50))
    save(fig, out/'camels-bfi.pdf')
