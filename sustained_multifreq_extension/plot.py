"""Create standalone figures from prespecified cases and full-cohort spectra."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat

from generate import CONFIG, ROOT, powers

COLORS = ["#276A9C","#DC8531","#568253"]
FREQUENCIES = CONFIG["frequencies_hz"]


def trajectories(inputs, fits):
    new = inputs[inputs.cohort.eq("sustained")]
    representatives = [1,new.loc[new.n.idxmin(),"case"],new.loc[new.n.idxmax(),"case"]]
    for case in representatives:
        selected = inputs[(inputs.case.eq(case)) & inputs.actual].sort_values("cohort",ascending=False)
        fig, axes = plt.subplots(3,2,figsize=(11,7.2),layout="constrained",sharex="col",sharey=True)
        for col, row in enumerate(selected.itertuples()):
            r = fits[(fits.filename.eq(row.filename)) & fits.method.eq("MB-VLGC automatic")]
            path = ROOT/"mb_paths"/(Path(row.filename).stem+".npz")
            with np.load(path) as d:
                for i, f in enumerate(FREQUENCIES):
                    ax = axes[i,col]
                    valid = d["source_valid"][i]
                    t = np.arange(row.n)
                    ax.plot(t,np.where(valid,d["truth"][i],np.nan),color="black",lw=1.6,label="Ground truth")
                    ax.plot(t,d[f"auto_{i}_effective"],color=COLORS[i],alpha=.85,lw=.85,
                            label="Effective first-regressor lag (automatic)")
                    if col==0:
                        ax.set_ylabel(f"{f} Hz\nLag (samples)")
                    fit = r[r.band.eq(f"band_{f}hz")].iloc[0]
                    if pd.notna(fit.dtw_bound):
                        ax.axhline(fit.dtw_bound,color="0.55",ls=":",lw=1.2)
                    note = (f"DTW bound {int(fit.dtw_bound)}" if pd.notna(fit.dtw_bound)
                            else f"DTW skipped, anchor {fit.ccf_anchor:g}")
                    ax.text(.98,.93,note,transform=ax.transAxes,fontsize=8,ha="right",va="top")
                    if i==0 and col==0:
                        ax.legend(loc="upper left",fontsize=8)
                    ax.grid(alpha=.2)
                    ax.set_xlim(0,row.n-1)
            axes[0,col].set_title(["Sustained","Near-fixed, matched horizon"][col])
            axes[-1,col].set_xlabel("Target sample")
        fig.suptitle(f"Case {case:03d}  •  Configured horizon {selected.iloc[0].horizon} samples")
        fig.savefig(ROOT/"figures"/f"lag_case_{case:03d}.pdf")
        plt.close(fig)


def spectra():
    data = pd.read_csv(ROOT/"spectra.csv")
    fig,ax=plt.subplots(figsize=(10,4.2),layout="constrained")
    series = data[data.signal.eq("target_carrier")].groupby(["carrier_hz","regime"]).mean(numeric_only=True)
    names = ["10 Hz band","40 Hz band","80 Hz band","Outside all bands"]
    for j, f in enumerate(FREQUENCIES):
        for i, regime in enumerate(["near_matched","sustained"]):
            values = series.loc[(f,regime),["share_10","share_40","share_80","outside_bands"]].to_numpy()
            left=0
            for k, value in enumerate(values):
                ax.barh(2.7*j+i,value,left=left,color=[*COLORS,"#B8BEC5"][k],
                        label=names[k] if j==i==0 else None,height=.76)
                left+=value
    ax.set_yticks([2.7*j+i for j in range(3) for i in range(2)],
                  [f"{f} Hz  {'sustained' if i else 'near-fixed'}" for f in FREQUENCIES for i in range(2)])
    ax.invert_yaxis()
    ax.set_xlim(0,1)
    ax.set_xlabel("Mean fraction of target carrier power across 30 cases")
    ax.legend(ncol=4,loc="upper center",bbox_to_anchor=(.5,1.17),frameon=False)
    fig.savefig(ROOT/"figures"/"spectral_allocation.pdf")
    plt.close(fig)

    d=loadmat(ROOT/"data/multifreq_sustained_001.mat",simplify_cells=True)
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained",sharex=True)
    panels=[("Observed X",d["x"],d["x"]),("Observed Y",d["near_target_carriers"].sum(axis=0)+d["noise_y"],d["y"])]
    panels.extend((f"{q} Hz target carrier",d["near_target_carriers"][k],d["target_carriers"][k]) for k,q in [(1,40),(2,80)])
    for ax,(label,near,warped) in zip(axes.ravel(),panels):
        for series,color,name in [(near,"#276A9C","Near-fixed"),(warped,"#B84B32","Sustained")]:
            f,power=powers(series,CONFIG["fs"])
            ax.plot(f,np.maximum(power/power.sum(),1.e-10),color=color,label=name,lw=.95,alpha=.8)
        ax.set_yscale("log")
        ax.set_title(label)
        ax.set_xlim(0,125)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Power fraction per FFT bin")
    axes[0,1].legend(fontsize=8)
    fig.suptitle("Case 001 power spectra, including DC")
    fig.savefig(ROOT/"figures"/"spectra_case_001.pdf")
    plt.close(fig)


if __name__ == "__main__":
    (ROOT/"figures").mkdir(exist_ok=True)
    spectra()
    trajectories(pd.read_csv(ROOT/"inputs.csv"),pd.read_csv(ROOT/"mb_band_fits.csv"))
