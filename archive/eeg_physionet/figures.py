"""Generate publication-readable alignment, cohort timing, and GG spectrum figures."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from prepare import CFG, FS

MS = 1000 / FS
COLORS = {"selected": "#165D77", "offset": "#B5532F", "fixed": "#632B73"}
BANDS = list(CFG["bands_hz"])
LABELS = ["Broadband", "Delta", "Theta", "Alpha", "Beta", "Low gamma"]


def save(fig, folder, label):
    fig.savefig(folder / f"{label}.png", dpi=180, facecolor="white", bbox_inches="tight")
    fig.savefig(folder / f"{label}.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def s001(out, folder):
    fig, ax = plt.subplots(3, 2, figsize=(10.25, 6.55), sharex=True, sharey=True, layout="constrained")
    tail = int(6*FS)
    p = CFG["vl_regression_order"]
    with np.load(out / "shards/observed/S001R01_published_alignment.npz") as traces:
        for i, band in enumerate(("alpha", "beta", "low_gamma")):
            for j, direct in enumerate(("forward", "reverse")):
                a = ax[i,j]
                key = f"{direct}_{band}"
                lag = traces[f"{key}_lags"][:tail]
                offset = traces[f"{key}_offsets"][:tail-p]
                fx = traces[f"{key}_ccf_lags"]
                r = traces[f"{key}_ccf_r"]
                lag_ccf = fx[np.argmax(np.abs(r))]
                a.axhline(0, color="#dadada", linewidth=.9)
                a.axhline(lag_ccf*MS, color=COLORS["fixed"], lw=1.3, ls=":", zorder=4)
                a.step(1+np.arange(len(lag))/FS, lag*MS, where="post",
                       color=COLORS["selected"], linewidth=1.0)
                a.step(1+(p+np.arange(len(offset)))/FS, offset*MS, where="post",
                       color=COLORS["offset"], linewidth=1.0, alpha=.8)
                if i == 0:
                    a.set_title(["F1 → FC1", "FC1 → F1"][j], fontweight="bold")
                if j == 0:
                    a.set_ylabel(f"{band.replace('_',' ').title()}\nLag (ms)")
                a.set_xlim(1,7)
                a.set_yticks(np.arange(-12.5,18.76,6.25))
                a.set_ylim(-16,19)
                a.spines[["top","right"]].set_visible(False)
    for a in ax[-1]:
        a.set_xlabel("Time in the original recording (s)")
    handles = [
        Line2D([0],[0],color=COLORS["selected"],label="Selected alignment"),
        Line2D([0],[0],color=COLORS["offset"],label="First fitted source offset"),
        Line2D([0],[0],color=COLORS["fixed"],ls=":",label="Fixed-lag CCF peak"),
    ]
    ax[0,0].legend(handles=handles, loc="upper left", fontsize=8, frameon=True, facecolor="white")
    fig.suptitle("S001 eyes-open alignment at 160 Hz", fontsize=15, fontweight="bold")
    save(fig, folder, "s001_alignment")


def cohort(out, folder):
    fits = pd.read_csv(out / "observed_vl.csv")
    chosen = fits[(fits.horizon == 19) & (fits.vl_order == 3) &
                  (fits.family == "within") & (fits.preprocess == "recorded_reference")]
    keys = [(s,r) for s in CFG["subjects"] for r in CFG["runs"]]
    fig, axes = plt.subplots(1,4, figsize=(12.5,6.5), sharey=True, layout="constrained")
    names = ["F1 → FC1", "FC1 → F1", "FC5 → FC3", "FC3 → FC5"]
    cap = max(3, int(np.ceil(chosen.alignment_median_samples.abs().max())))
    bound = np.arange(-cap-.5,cap+1,1)
    cmap = plt.get_cmap("RdBu_r", len(bound)-1)
    norm = BoundaryNorm(bound, cmap.N, clip=True)
    for a, (pair, direction), title in zip(axes, [(p,d) for p in ("published","legacy")
                                               for d in ("forward","reverse")], names, strict=True):
        t = chosen[(chosen.pair == pair)&(chosen.direction == direction)].set_index(["subject","run","band"])
        matrix, delta, fallback = [], [], []
        for subject, run in keys:
            z = t.loc[(subject,run), :].reindex(["broadband", *BANDS])
            matrix.append(z.alignment_median_samples)
            delta.append(z.alignment_median_samples != z.ccf_lag_samples)
            fallback.append(z.fallback)
        im = a.imshow(matrix, aspect="auto", cmap=cmap, norm=norm)
        for i, (d,f) in enumerate(zip(delta, fallback, strict=True)):
            for j, (different, neg) in enumerate(zip(d,f,strict=True)):
                if different:
                    a.text(j-.17,i,"•",fontsize=9,color="#161616",va="center")
                if neg:
                    a.text(j+.11,i,"×",fontsize=8,color="#161616",va="center")
        for i in range(1,len(keys),2):
            a.axhline(i+.5,color="white",linewidth=.75)
        a.set_xticks(range(len(LABELS)),LABELS,rotation=55,ha="right",rotation_mode="anchor",fontsize=8)
        a.set_title(title, fontweight="bold",fontsize=11)
    axes[0].set_yticks(range(len(keys)),[f"{s} {'open' if r=='R01' else 'closed'}" for s,r in keys],fontsize=8)
    bar = fig.colorbar(im,ax=axes,shrink=.86,ticks=np.arange(-cap,cap+1))
    bar.set_label("Selected median lag (samples, 6.25 ms each)")
    fig.suptitle("Resting EEG across ten participants",fontsize=15,fontweight="bold")
    axes[-1].legend(handles=[
        Line2D([],[],color="none",marker="x",markeredgecolor="#161616",label="Negative-anchor fallback"),
    ],loc="upper right",bbox_to_anchor=(1.0,-.14),frameon=False,fontsize=8)
    save(fig, folder, "cohort_alignment")


def gg_spectra(out, folder):
    fig, axes = plt.subplots(2,2,figsize=(9.4,5.9),layout="constrained",sharex=True)
    names = {"published": ["F1 → FC1","FC1 → F1"], "legacy":["FC5 → FC3","FC3 → FC5"]}
    for i, run in enumerate(("R01","R02")):
        for j, pair in enumerate(("published","legacy")):
            ax = axes[i,j]
            with np.load(out / "shards/observed" / f"S001{run}_{pair}_alignment.npz") as t:
                hz = t["frequency_hz"]
                for d,col,label in zip(("forward","reverse"),("#165D77","#B5532F"),names[pair],strict=True):
                    ax.plot(hz,t[f"gg_{d}"],label=label,color=col,lw=1.7)
                for x in (1,4,8,13,30,45):
                    ax.axvline(x,color="#d5d6d9",lw=.7,zorder=-1)
            ax.set_xlim(0,50)
            ax.set_title(("Eyes open" if run=="R01" else "Eyes closed") + " · " + ("F1 / FC1" if j==0 else "FC5 / FC3"),
                         fontsize=11,fontweight="bold")
            ax.legend(fontsize=8,frameon=False)
            ax.spines[["top","right"]].set_visible(False)
            if j==0:
                ax.set_ylabel("Spectral GG")
            if i==1:
                ax.set_xlabel("Frequency (Hz)")
    fig.suptitle("S001 directional spectra from the broadband VAR(19)",fontsize=15,fontweight="bold")
    save(fig,folder,"s001_gg_spectra")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":"#182328",
                         "axes.labelcolor":"#263940","axes.titlepad":8,"font.size":9})
    s001(out, folder)
    cohort(out, folder)
    gg_spectra(out, folder)
