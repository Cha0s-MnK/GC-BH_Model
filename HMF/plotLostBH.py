#!/usr/bin/env python3
"""
Compare initial nuclear BH mass loss between native and degraded TNG50 runs.

Usage:  /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/HMF/plotLostBH.py
Author: Chuizheng Kong
Date:   2026-11-19

Use saved initial seed-mass sums at integer redshifts z=0–10, matching the same
descendant halos across all three runs. M_SMBH_init counts the original seed
masses of BHs that have reached the nucleus by each epoch, excluding accretion.
No tree reconstruction or simulation rerun is needed.
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Times New Roman",
                     "mathtext.default": "regular",
                     "xtick.direction": "in",
                     "ytick.direction": "in",
                     "text.usetex": True,
                     "text.latex.preamble": r"\usepackage{amsmath, bm}"})
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, NullFormatter


RunRoot = Path("/lingshan/disk3/czkong/GC-BH_Model")
RunSuffix = "_e10_Eddington2_Min1e5_MinHalo12_p2-7.0_p3-0.5_z1.9_Rantala+2026"
Parser = argparse.ArgumentParser(description="Compare saved initial nuclear BH masses, excluding accretion, with the native TNG50 reference.")
Parser.add_argument("--out-dir", "--out_dir", dest="OutDir", type=Path, default=RunRoot / ("TNG50vir" + RunSuffix), help="High-resolution reference output directory.")
Parser.add_argument("--rez100-dir", "--rez100_dir", dest="Rez100Dir", type=Path, default=RunRoot / ("TNG50virRez100" + RunSuffix), help="TNG100-equivalent resolution output directory.")
Parser.add_argument("--rez300-dir", "--rez300_dir", dest="Rez300Dir", type=Path, default=RunRoot / ("TNG50virRez300" + RunSuffix), help="TNG300-equivalent resolution output directory.")
Parser.add_argument("--output", dest="PdfPath", type=Path, default=Path(__file__).resolve().with_name("lostBH.PDF"), help="Destination PDF.")
Args = Parser.parse_args()
PdfPath = Args.PdfPath.expanduser().resolve()
Redshifts = list(range(11))

for RunDir, Column in zip([Args.OutDir, Args.Rez100Dir, Args.Rez300Dir], ["HighMass", "Rez100Mass", "Rez300Mass"]):
    RunDir = RunDir.expanduser().resolve()
    Metadata = json.loads((RunDir / "run_metadata.json").read_text())
    Parameters = {Key: Metadata[Key] for Key in ["accretion_mode", "Eddington", "p2", "p3"]}
    # Compare the saved prescription; retain support for older fixed-duration run sets.
    if Metadata.get("accretion_duration_model") == "halo_dynamical_time":
        Parameters.update({Key: Metadata[Key] for Key in ["accretion_duration_model", "accretion_dynamical_fraction", "accretion_dynamical_time_definition"]})
    else:
        Parameters["accretion_duration_myr"] = Metadata["accretion_duration_myr"]
    if Parameters["accretion_mode"] != "episodic":
        raise ValueError(f"{RunDir}: expected episodic accretion.")
    Summary = pd.read_csv(RunDir / "haloSummary.csv", usecols=["hid_z0", "logMh_z0", "M_SMBH_init"]).set_index("hid_z0").sort_index()
    Lookup = pd.read_csv(RunDir / "halo_tree_lookup.csv", usecols=["hid_z0", "simulation", "subhalo_id_z0"]).set_index("hid_z0").sort_index()
    if not Summary.index.is_unique or not Lookup.index.is_unique or not Lookup.index.equals(Summary.index) or not Lookup.simulation.eq("TNG50-1-Dark").all():
        raise ValueError(f"{RunDir}: invalid or inconsistent TNG50 host lookup.")
    if not np.isfinite(Summary[["logMh_z0", "M_SMBH_init"]]).all().all() or Summary.M_SMBH_init.lt(0).any():
        raise ValueError(f"{RunDir}: invalid descendant halo or initial BH masses.")
    Epochs = pd.read_csv(RunDir / "haloSummaryByZ.csv", usecols=["hid_z0", "z_out", "M_SMBH_init"])
    # Require actual saved rows, including z=0; never round or interpolate epochs.
    Epochs = Epochs[Epochs.z_out.isin(Redshifts)].set_index(["hid_z0", "z_out"]).sort_index()
    if not Epochs.index.is_unique or not Epochs.index.equals(pd.MultiIndex.from_product([Summary.index, Redshifts], names=["hid_z0", "z_out"])):
        raise ValueError(f"{RunDir}: require one saved row per host at every integer redshift z=0–10.")
    if not np.isfinite(Epochs.M_SMBH_init).all() or Epochs.M_SMBH_init.lt(0).any():
        raise ValueError(f"{RunDir}: invalid saved initial BH masses.")
    if not np.allclose(Epochs.xs(0, level="z_out").M_SMBH_init, Summary.M_SMBH_init, rtol=1e-10, atol=0):
        raise ValueError(f"{RunDir}: z=0 epoch initial BH masses disagree with the final summary.")
    if Column == "HighMass":
        ReferenceSummary = Summary
        ReferenceLookup = Lookup
        ReferenceParameters = Parameters
        Data = Epochs.rename(columns={"M_SMBH_init": Column}).join(Summary[["logMh_z0"]], on="hid_z0", validate="many_to_one")
    else:
        if not Summary.index.equals(ReferenceSummary.index) or not np.allclose(Summary.logMh_z0, ReferenceSummary.logMh_z0, rtol=0, atol=1e-8) or not Lookup.equals(ReferenceLookup):
            raise ValueError(f"{RunDir}: host IDs, subhalos, or descendant masses differ from the reference.")
        if Parameters != ReferenceParameters:
            raise ValueError(f"{RunDir}: accretion/formation parameters differ from the reference.")
        Data = Data.join(Epochs.rename(columns={"M_SMBH_init": Column}), how="left", validate="one_to_one")

Data = Data.reset_index()
Data = Data[Data.logMh_z0.between(12, 14)]
if Data.empty:
    raise ValueError("No matched hosts in the descendant halo-mass interval 1e12–1e14 Msun.")
BinEdges = np.linspace(12, 14, 11)
BinnedEpochs = {}
for Redshift in Redshifts:
    Epoch = Data[Data.z_out.eq(Redshift)]
    if Epoch.HighMass.sum() <= 0:
        raise ValueError(f"No reference initial nuclear BH mass at z={Redshift}; loss fractions are undefined.")
    BinRows = []
    for Left, Right in zip(BinEdges[:-1], BinEdges[1:]):
        Group = Epoch[Epoch.logMh_z0.ge(Left) & (Epoch.logMh_z0.le(Right) if Right == 14 else Epoch.logMh_z0.lt(Right))]
        ReferenceMass = Group.HighMass.sum()
        # Sum the same hosts before division, retaining zero-reference hosts and
        # any signed mass differences. A zero bin denominator remains a gap.
        BinRows.append(dict(Center=(Left + Right) / 2, Count=len(Group), ReferenceMass=ReferenceMass,
                            Rez100Mass=(ReferenceMass - Group.Rez100Mass.sum()) / ReferenceMass if ReferenceMass > 0 else np.nan,
                            Rez300Mass=(ReferenceMass - Group.Rez300Mass.sum()) / ReferenceMass if ReferenceMass > 0 else np.nan))
    BinnedEpochs[Redshift] = pd.DataFrame(BinRows)
    print(f"z={Redshift}: {len(Epoch)} matched halos; {BinnedEpochs[Redshift].ReferenceMass.gt(0).sum()} finite mass bins")
    for Column in ["Rez100Mass", "Rez300Mass"]:
        print(f"{Column}: total initial-BH-mass-weighted loss {(Epoch.HighMass.sum() - Epoch[Column].sum()) / Epoch.HighMass.sum():.6%}")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 250})
Figure, Axis = plt.subplots(figsize=(9.2, 6.5))
Figure.subplots_adjust(left=0.11, right=0.97, bottom=0.12, top=0.97)
RedshiftNorm = matplotlib.colors.Normalize(vmin=0, vmax=10)
RunStyles = [("Rez100Mass", "-", "o", "TNG50virRez100"), ("Rez300Mass", "--", "^", "TNG50virRez300")]
for Redshift in Redshifts:
    Bins = BinnedEpochs[Redshift]
    Color = plt.get_cmap("jet")(RedshiftNorm(Redshift))
    for Column, LineStyle, Marker, Label in RunStyles:
        Axis.plot(10 ** Bins.Center, Bins[Column], color=Color, linestyle=LineStyle, marker=Marker, linewidth=1.6, markersize=3.5)
Axis.set_xscale("log")
Axis.set(xlim=(1e12, 1e14), ylim=(min(-0.025, min(Bins[["Rez100Mass", "Rez300Mass"]].min().min() for Bins in BinnedEpochs.values()) - 0.025), 1.025), xlabel=r"Descendant halo mass $M_{\rm halo}(z=0)\ [M_\odot]$", ylabel=r"Initial nuclear BH mass loss fraction $\Delta M_{\rm BH,init}/M_{\rm BH,init}$")
Axis.set_xticks(10 ** np.arange(12, 14.01, 0.5))
Axis.set_xticklabels([r"$10^{12}$", r"$10^{12.5}$", r"$10^{13}$", r"$10^{13.5}$", r"$10^{14}$"])
Axis.xaxis.set_minor_formatter(NullFormatter())
Axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
Axis.grid(alpha=0.20, linewidth=0.7)
Axis.set_axisbelow(True)
Axis.legend(handles=[Line2D([], [], color="0.25", linestyle=LineStyle, marker=Marker, linewidth=1.6, markersize=3.5, label=Label) for Column, LineStyle, Marker, Label in RunStyles], title="Reference: TNG50vir", loc="lower left", frameon=False, fontsize=9.4, title_fontsize=10, handlelength=2.8)
Colorbar = Figure.colorbar(matplotlib.cm.ScalarMappable(norm=RedshiftNorm, cmap="jet"), ax=Axis, orientation="vertical", pad=0.025, fraction=0.05, ticks=Redshifts)
Colorbar.set_label(r"Redshift $z$")
assert np.allclose(Axis.get_xlim(), [1e12, 1e14])
assert len(Axis.lines) == 22
assert not Figure.texts
assert not Axis.get_title()
PdfPath.parent.mkdir(parents=True, exist_ok=True)
Figure.savefig(PdfPath, format="pdf", metadata={"Title": "TNG50 initial nuclear BH mass loss across resolution runs", "Author": "Chuizheng Kong", "Subject": "Saved M_SMBH_init deficits relative to TNG50vir, excluding accretion; z=0–10 colored with jet; common 0.2-dex bins", "Keywords": "TNG50vir, Rez100, Rez300, initial nuclear BH mass loss, no accretion, integer redshift, jet"})
plt.close(Figure)
print("PDF", str(PdfPath))
