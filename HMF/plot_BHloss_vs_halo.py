#!/usr/bin/env python3
"""
Reproduce the current two-threshold central BH-loss scatter plot.

Usage:  /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/HMF/plot_BHloss_vs_halo.py
Author: Chuizheng Kong
Date:   2026-10-27

Read the saved z=1.9 TNG50 outputs and raw trees; no simulation rerun or
cached data table is needed. Include later accretion of excluded BH mass,
holding the recorded GC histories and fueling windows fixed.
"""

from pathlib import Path
from functools import lru_cache
import argparse
import json
import math

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter, NullFormatter


Parser = argparse.ArgumentParser(description="Reproduce the two-threshold TNG50 BH-loss plot.")
Parser.add_argument("--out-dir", "--out_dir", dest="OutDir", type=Path, default=Path("/lingshan/disk3/czkong/GC-BH_Model/TNG50_e5_Eddington3_Halo11-14_Min1e5_p2-7.0_p3-0.5_z1.9_Rantala+2026"), help="Finished episodic TNG50 output directory.")
Parser.add_argument("--output", dest="PdfPath", type=Path, default=Path.home() / "_plots/GC-BH_Model/BHloss_vs_halo.pdf", help="Destination PDF.")
Args = Parser.parse_args()
OutputDir = Args.OutDir.expanduser().resolve()
PdfPath = Args.PdfPath.expanduser().resolve()
Metadata = json.loads((OutputDir / "run_metadata.json").read_text())
assert Metadata["final_redshift"] == 1.9
assert Metadata["accretion_mode"] == "episodic"
Summary = pd.read_csv(OutputDir / "haloSummary.csv")
Lookup = pd.read_csv(OutputDir / "halo_tree_lookup.csv").set_index("hid_z0")
assert Lookup.index.is_unique
assert set(Lookup.index) == set(Summary.hid_z0)
assert Lookup.simulation.eq("TNG50-1-Dark").all()
Final = pd.read_csv(OutputDir / "finalGCs.dat", sep=r"\s+", comment="#", header=None, usecols=[0, 1, 2, 5, 12, 13], names=["HaloId", "Index", "Status", "Lookback", "Seed", "Entry"])
Formation = pd.read_csv(OutputDir / "allcat_s-0_p2-7_p3-0.5.txt", sep=r"\s+", comment="#", header=None, usecols=[0, 9], names=["HaloId", "Subfind"])
assert Final.HaloId.equals(Formation.HaloId)
Final["Subfind"] = Formation.Subfind
Sunk = Final[Final.Status.isin([-1, -2]) & Final.Entry.gt(0)]
SunkGroups = {int(Key): Group for Key, Group in Sunk.groupby("HaloId", sort=False)}
del Final, Formation, Sunk

Gyr = 1e9 * 365.25 * 24 * 3600
# Match the cosmology and radiative efficiency used by src/config.py.
TimeLambda = 2 / (3 * 67.97 * math.sqrt(0.693)) * 1e6 * 3.0856775814913673e16 / 1e3 / Gyr
EddingtonTime = 0.1 * 6.652458705162e-29 * 2.99792458e8 / (4 * math.pi * 6.6743015e-11 * 1.6726219259552e-27 * 0.9) / Gyr

@lru_cache(None)
def Age(*, Redshift):
    return TimeLambda * math.asinh(math.sqrt(0.693 / 0.307) / (1 + Redshift) ** 1.5)

def AnalyzeHalo(*, Halo):
    """Trace grown seed masses and exclude each at most once per cutoff."""
    Tree = pd.read_csv(Path(Metadata["tree_dir"]) / Lookup.loc[Halo.hid_z0, "fixed_tree_basename"], sep=r"\s+")
    Rows = Tree.to_dict("records")
    ById = {}
    BySubhalo = {}
    Groups = {}
    for Row in Rows:
        ById.setdefault(Row["subhalo_id"], Row)
        BySubhalo.setdefault(Row["subhalo_id"], []).append(Row)
        Groups.setdefault(int(Row["main_leaf_progenitor_id"]), []).append(Row)
    MainBranch = int(Tree.loc[Tree.log10_mhalo_msun.idxmax(), "main_leaf_progenitor_id"])
    Terminal = {Branch: min(Group, key=lambda Row: Row["redshift"]) for Branch, Group in Groups.items()}
    Edges = {}
    # Match the model's descendant lookup and main-branch fallback. The last
    # source row supplies the halo mass used for the merger cutoff.
    for Branch, Last in Terminal.items():
        if Branch == MainBranch:
            continue
        Candidates = [Row for Row in BySubhalo.get(Last["descendant_id"], []) if Row["main_leaf_progenitor_id"] != Branch]
        if len(Candidates) > 1:
            Before = [Row for Row in Candidates if Row["redshift"] <= Last["redshift"] + 1e-10]
            Candidates = sorted(Before, key=lambda Row: Row["redshift"], reverse=True)[:1] if Before else sorted(Candidates, key=lambda Row: abs(Row["redshift"] - Last["redshift"]))[:1]
        Recipient = int(Candidates[0]["main_leaf_progenitor_id"]) if Candidates else MainBranch
        Redshift = float(Candidates[0]["redshift"]) if Candidates else float(Last["redshift"])
        if Redshift >= Metadata["final_redshift"]:
            Edges[Branch] = (Recipient, Age(Redshift=Redshift), float(Last["log10_mhalo_msun"]))

    @lru_cache(None)
    def Episodes(*, Branch):
        """Merge fueling windows triggered by the recorded halo growth."""
        Stop = Edges[Branch][1] if Branch in Edges else End
        Windows = []
        for Row in Groups[Branch]:
            Progenitor = ById.get(Row["first_progenitor_id"])
            if Progenitor is None:
                continue
            EventTime = Age(Redshift=float(Row["redshift"]))
            if EventTime > Stop:
                continue
            DeltaTime = EventTime - Age(Redshift=float(Progenitor["redshift"]))
            assert DeltaTime > 0
            Growth = (10 ** Row["log10_mhalo_msun"] / 10 ** Progenitor["log10_mhalo_msun"] - 1) / DeltaTime
            if Growth > Metadata["p3"]:
                Windows.append((EventTime, min(EventTime + Metadata["accretion_duration_myr"] / 1e3, Stop)))
        Merged = []
        for Left, Right in sorted(set(Windows)):
            if Merged and (Left <= Merged[-1][1] or math.isclose(Left, Merged[-1][1], rel_tol=0, abs_tol=1e-12)):
                Merged[-1] = (Merged[-1][0], max(Merged[-1][1], Right))
            else:
                Merged.append((Left, Right))
        return Merged

    @lru_cache(None)
    def AfterMerge(*, Branch):
        # OR the cutoff flags along the path to avoid double-counting nested
        # mergers; growth after every transfer still belongs to the same seed.
        if Branch not in Edges:
            return Branch, 0.0, np.zeros(2, dtype=bool)
        Recipient, MergeTime, SourceLogMass = Edges[Branch]
        Stop = Edges[Recipient][1] if Recipient in Edges else End
        assert MergeTime <= Stop + 2e-8
        Root, LaterActive, LaterCut = AfterMerge(Branch=Recipient)
        Active = sum(max(min(Right, Stop) - max(Left, MergeTime), 0) for Left, Right in Episodes(Branch=Recipient))
        Cut = SourceLogMass < CutLogMass
        return Root, Active + LaterActive, Cut | LaterCut

    Total = 0.0
    Lost = np.zeros(2)
    for Seed in SunkGroups.get(int(Halo.hid_z0), EmptySeeds).itertuples():
        Branch = int(ById[Seed.Subfind]["main_leaf_progenitor_id"])
        SinkTime = Today - Seed.Lookback
        Visited = set()
        # A GC transported before sinking is not yet a central BH import.
        # The tolerance covers roundoff in the saved GC sink lookback times.
        while Branch in Edges and Edges[Branch][1] < SinkTime - 2e-8:
            assert Branch not in Visited
            Visited.add(Branch)
            Branch = Edges[Branch][0]
        Stop = Edges[Branch][1] if Branch in Edges else End
        assert SinkTime <= Stop + 2e-8
        Root, LaterActive, Cut = AfterMerge(Branch=Branch)
        if Root != MainBranch:
            continue
        Active = sum(max(min(Right, Stop) - max(Left, SinkTime), 0) for Left, Right in Episodes(Branch=Branch))
        Value = Seed.Entry * math.exp(Metadata["Eddington"] * (Active + LaterActive) / EddingtonTime)
        Total += Value
        Lost += Value * Cut
    RelativeError = Total / Halo.M_SMBH_final - 1
    assert abs(RelativeError) < 2e-7, (Halo.hid_z0, "reconstruction", RelativeError)

    Fraction = Lost / Total
    assert ((Fraction >= -1e-12) & (Fraction <= 1 + 1e-12)).all()
    assert Fraction[1] >= Fraction[0] - 1e-12
    return dict(LogHaloMass=Halo.logMh_z0, Reconstructed=Total, Lost=Lost[0], Fraction=Fraction[0], LostHigher=Lost[1], FractionHigher=Fraction[1], RelativeError=RelativeError)

End = Age(Redshift=Metadata["final_redshift"])
Today = Age(Redshift=0)
CutLogMass = np.log10(np.array([4.43e9, 3.49e10]))
EmptySeeds = pd.DataFrame()
# Only these halos contribute to the displayed 1e12--1e14 Msun interval.
Selected = Summary[Summary.M_SMBH_final.gt(0) & Summary.logMh_z0.ge(12) & Summary.logMh_z0.le(14)].sort_values("hid_z0")
if Selected.empty:
    raise ValueError("No TNG50 central BHs in the requested halo-mass range.")
Display = pd.DataFrame([AnalyzeHalo(Halo=Halo) for Halo in Selected.itertuples()])
print(f"{len(Display)} halos; maximum BH reconstruction error {Display.RelativeError.abs().max():.3g}")
for Cutoff, LossColumn in [(4.43e9, "Lost"), (3.49e10, "LostHigher")]:
    print(f"Cutoff {Cutoff:.3g} Msun: BH-mass-weighted loss {Display[LossColumn].sum() / Display.Reconstructed.sum():.6%}")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 250})
Figure, Axis = plt.subplots(figsize=(9.2, 6.5))
Figure.subplots_adjust(left=0.11, right=0.97, bottom=0.12, top=0.70)
ThresholdHandles = []
for Cutoff, Column, LossColumn, Color, Marker, Label in [
    (4.43e9, "Fraction", "Lost", "#2868a3", "o", r"$M_{\rm cut}=4.43\times10^9\,M_\odot$" + "\n500 particles: TNG100-1-Dark"),
    (3.49e10, "FractionHigher", "LostHigher", "#d26c1f", "^", r"$M_{\rm cut}=3.49\times10^{10}\,M_\odot$" + "\n500 particles: TNG300-1-Dark"),
]:
    Axis.scatter(10 ** Display.LogHaloMass, Display[Column], color=Color, marker=Marker, s=16, alpha=0.32, edgecolors="none", zorder=2)
    BinRows = []
    for Left in np.arange(12, 14, 0.5):
        Group = Display[Display.LogHaloMass.ge(Left) & Display.LogHaloMass.lt(Left + 0.5)]
        Q25, Median, Q75 = np.percentile(Group[Column], [25, 50, 75])
        assert Q25 <= Median <= Q75
        BinRows.append(dict(Cutoff=Cutoff, Left=Left, Right=Left + 0.5, Center=Left + 0.25, Count=len(Group), Q25=Q25, Median=Median, Q75=Q75, MassWeighted=Group[LossColumn].sum() / Group.Reconstructed.sum()))
    Bins = pd.DataFrame(BinRows)
    Axis.fill_between(10 ** Bins.Center, Bins.Q25, Bins.Q75, color=Color, alpha=0.15, linewidth=0, zorder=1)
    Axis.plot(10 ** Bins.Center, Bins.Median, color=Color, linewidth=2.2, marker=Marker, markersize=5, zorder=4)
    Axis.plot(10 ** Bins.Center, Bins.MassWeighted, color=Color, linewidth=1.9, linestyle="--", zorder=3)
    ThresholdHandles.append(Line2D([], [], color=Color, marker=Marker, linewidth=2, markersize=5, label=Label))
Axis.set_xscale("log")
Axis.set(xlim=(1e12, 1e14), ylim=(-0.025, 1.025), xlabel=r"Descendant halo mass $M_{\rm halo}(z=0)\ [M_\odot]$", ylabel=r"Central BH mass loss fraction $\Delta M_{\rm BH}/M_{\rm BH}$")
Axis.set_xticks(10 ** np.arange(12, 14.01, 0.5))
Axis.set_xticklabels([r"$10^{12}$", r"$10^{12.5}$", r"$10^{13}$", r"$10^{13.5}$", r"$10^{14}$"])
Axis.xaxis.set_minor_formatter(NullFormatter())
Axis.set_yticks(np.arange(0, 1.01, 0.2))
Axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
Axis.grid(alpha=0.20, linewidth=0.7)
Axis.set_axisbelow(True)
Figure.text(0.11, 0.94, "Central BH mass lost by excluding low-mass halo mergers", fontsize=14, weight="bold")
Figure.text(0.11, 0.884, r"TNG50  |  Central BH masses at $z=1.9$  |  Two source-halo mass cutoffs", fontsize=10.5)
Figure.legend(handles=ThresholdHandles, loc="upper left", bbox_to_anchor=(0.103, 0.851), ncol=2, frameon=False, fontsize=10.8, columnspacing=2.5, handlelength=2)
Figure.legend(handles=[
    Line2D([], [], color="0.25", linewidth=2, label="Median (0.5 dex bins)"),
    Patch(facecolor="0.65", alpha=0.35, edgecolor="none", label="25th–75th percentiles"),
    Line2D([], [], color="0.25", linewidth=1.9, linestyle="--", label="BH-mass-weighted fraction"),
], loc="upper left", bbox_to_anchor=(0.103, 0.785), ncol=3, frameon=False, fontsize=9.4, columnspacing=1.4, handlelength=2)
assert np.allclose(Axis.get_xlim(), [1e12, 1e14])
PdfPath.parent.mkdir(parents=True, exist_ok=True)
Figure.savefig(PdfPath, metadata={"Title": "TNG50 BH loss versus halo mass: two cutoffs", "Author": "Chuizheng Kong", "Subject": "Source-halo mass cutoffs 4.43e9 and 3.49e10 Msun; 25th-75th percentile scatter; z=1.9 BH masses", "Keywords": "TNG50, BH mass loss, full progenitor tree, 1e12-1e14 Msun"})
plt.close(Figure)
print("PDF", str(PdfPath))
