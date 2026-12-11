#!/usr/bin/env python3
"""
Compare all-halo mean BH--stellar growth paths from up to four model runs.

Usage:  /home/software/miniconda3/envs/Cha0s/bin/python '/home/czkong/GC-BH_Model/plot/plot_Kong&Li2026.py' --out_dir <Min3e4> <Rantala> <conservVergara> <optimisVergara>
Author: Chuizheng Kong
Date:   2026-12-02

Folders follow the label order above by default. For a subset, specify matching
--labels, e.g., --out_dir <run> --labels Rantala. Use --plot-dir to choose the
destination; the default is <first-run>/_plots_Kong&Li2026.
"""

import argparse
import os
from pathlib import Path
import sys

for EnvName in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(EnvName, str(min(64, max(1, os.cpu_count() or 1))))

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ProjRoot = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ProjRoot / "src"))
from config import Mstar_SMHM, parse_exact_int64, STD_DPI

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 14,
                     "axes.labelsize": 16, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 9, "mathtext.default": "regular",
                     "xtick.direction": "in", "ytick.direction": "in",
                     "text.usetex": True,
                     "text.latex.preamble": r"\usepackage{amsmath} \usepackage{bm}"})

def LoadMeanTrack(*, OutDir):
    """Use the same SMHM estimates and equal-halo arithmetic means as suite-a Fig. 6."""
    Summary = pd.read_csv(OutDir / "haloSummaryByZ.csv", dtype=str)
    Summary = Summary.rename(columns={Old: New for Old, New in {
        "hid_z0": "halo_id_z0", "z_out": "redshift",
        "logMh_z_msun": "log10_halo_mass_at_redshift",
        "M_SMBH_final": "central_bh_mass_final_msun",
    }.items() if Old in Summary and New not in Summary})
    Required = ["halo_id_z0", "redshift", "halo_mass_available",
                "log10_halo_mass_at_redshift", "central_bh_mass_final_msun"]
    if not set(Required).issubset(Summary.columns):
        raise ValueError(f"{OutDir}: missing columns {sorted(set(Required) - set(Summary.columns))}")
    Summary = Summary[Required].copy()
    # Read IDs as strings first to preserve integers larger than float64 can represent.
    Summary["halo_id_z0"] = [parse_exact_int64(Value, name="halo ID") for Value in Summary["halo_id_z0"]]
    Summary[Required[1:]] = Summary[Required[1:]].apply(pd.to_numeric, errors="raise")
    if (Summary["halo_id_z0"].lt(0).any()
            or not np.isfinite(Summary[["redshift", "central_bh_mass_final_msun"]]).all().all()
            or Summary[["redshift", "central_bh_mass_final_msun"]].lt(0.0).any().any()
            or not Summary["halo_mass_available"].isin([0, 1]).all()):
        raise ValueError(f"{OutDir}: invalid halo IDs, redshifts, BH masses, or availability flags")
    Summary = Summary.loc[Summary["redshift"].between(2.0, 10.0)].copy()
    if Summary.empty:
        raise ValueError(f"{OutDir}: no saved summary rows in 2 <= z <= 10")
    if Summary.duplicated(["halo_id_z0", "redshift"]).any():
        raise ValueError(f"{OutDir}: duplicate halo/redshift rows would bias equal-halo means")
    SavedRedshifts = np.sort(Summary["redshift"].unique())[::-1]
    # Missing host masses cannot supply a stellar estimate. Keep their epochs so an
    # empty epoch remains a gap, rather than joining its neighboring mean points.
    Summary = Summary.loc[Summary["halo_mass_available"].eq(1)
                          & np.isfinite(Summary["log10_halo_mass_at_redshift"])].copy()
    Summary["Stars"] = [Mstar_SMHM(Mhalo=10.0**LogMass, z=Redshift, scatter=False)
                        for LogMass, Redshift in zip(Summary["log10_halo_mass_at_redshift"], Summary["redshift"])]
    # Include zero-BH halos in BOTH means, without mass bins or volume weights.
    MeanTrack = Summary.groupby("redshift").agg(
        MeanStars=("Stars", "mean"), MeanBH=("central_bh_mass_final_msun", "mean"),
        HaloCount=("halo_id_z0", "size"),
    ).reindex(SavedRedshifts)
    MeanTrack["HaloCount"] = MeanTrack["HaloCount"].fillna(0).astype(int)
    return MeanTrack

def PlotMeanTracks(*, OutDirs, Labels, PlotDir):
    """Draw one mean track per folder, colored by redshift, with local scaling relations."""
    Fig, Ax = plt.subplots(figsize=(7.2, 7.2))
    Norm = mpl.colors.Normalize(vmin=2.0, vmax=10.0, clip=True)
    Cmap = mpl.cm.jet
    Styles = dict(zip(("Min3e4", "Rantala", "conservVergara", "optimisVergara"),
                      (("o", "--"), ("s", "-"), ("^", "-."), ("D", ":"))))
    Handles, XShown = [], []
    for OutDir, Label in zip(OutDirs, Labels):
        MeanTrack = LoadMeanTrack(OutDir=OutDir)
        MeanStars = MeanTrack["MeanStars"].to_numpy(dtype=float)
        MeanBH = MeanTrack["MeanBH"].to_numpy(dtype=float)
        MeanZ = MeanTrack.index.to_numpy(dtype=float)
        Valid = np.isfinite(MeanStars) & (MeanStars > 0.0) & np.isfinite(MeanBH) & (MeanBH > 0.0)
        if not Valid.any():
            raise ValueError(f"{OutDir}: no positive all-halo BH mean to show on log axes")
        Marker, LineStyle = Styles[Label]
        for Index in range(len(MeanTrack) - 1):
            if Valid[Index:Index + 2].all():
                Ax.plot(MeanStars[Index:Index + 2], MeanBH[Index:Index + 2],
                        color=Cmap(Norm(0.5 * (MeanZ[Index] + MeanZ[Index + 1]))),
                        linestyle=LineStyle, linewidth=2.2, zorder=5)
        Ax.scatter(MeanStars[Valid], MeanBH[Valid], c=MeanZ[Valid], norm=Norm, cmap=Cmap,
                   marker=Marker, s=80, edgecolors="none", linewidths=0, zorder=6)
        Handles.append(Line2D([], [], color="black", linestyle=LineStyle, linewidth=2.2,
                              marker=Marker, markersize=8, markeredgewidth=0,
                              label={"Min3e4": r"Rantala+2026($M_{\rm min}=3\times10^4\,M_\odot$)",
                                     "Rantala": "Rantala+2026",
                                     "conservVergara": "Vergara+2026(conserv.)",
                                     "optimisVergara": "Vergara+2026(optimis.)"}.get(Label, Label)))
        XShown.extend(np.log10(MeanStars[Valid]))
        print(f"{Label}: {OutDir}\n{MeanTrack.to_string()}")

    XRange = np.array([min(XShown) - 0.2, max(XShown) + 0.2])
    ReferenceStars = np.logspace(*XRange, 256)
    # Kormendy & Ho (2013), Eq. (10), https://arxiv.org/abs/1304.7762:
    # M_BH = 0.49e9 (M_bulge / 1e11)^1.16 Msun; intrinsic scatter 0.29 dex.
    # This is a BULGE relation. Its x coordinate assumes M_bulge = M_star;
    # the model uses total SMHM stellar mass, so no bulge decomposition is implied.
    # Greene et al. (2020), Table 9, https://arxiv.org/abs/1911.09678:
    # all galaxies, including upper limits: log10(M_BH) = 7.43 +
    # 1.61 log10(M_star / 3e10); intrinsic scatter 0.81 dex.
    # Reines & Volonteri (2015), Eq. (4), as in suite-a Fig. 6:
    # log10(M_BH) = 7.45 + 1.05 log10(M_star / 1e11); scatter 0.55 dex.
    for ReferenceBH, Scatter, Color, Label in (
        (0.49e9 * (ReferenceStars / 1.0e11)**1.16, 0.29, "#756bb1",
         r"Kormendy\&Ho2013"),
        (10.0**7.43 * (ReferenceStars / 3.0e10)**1.61, 0.81, "#238b45",
         "Greene+2020"),
        (10.0**7.45 * (ReferenceStars / 1.0e11)**1.05, 0.55, "#d95f02",
         r"Reines\&Volonteri2015"),
    ):
        Ax.fill_between(ReferenceStars, ReferenceBH / 10.0**Scatter, ReferenceBH * 10.0**Scatter,
                        color=Color, alpha=0.12, edgecolor="none", zorder=0)
        Ax.plot(ReferenceStars, ReferenceBH, color=Color, linewidth=1.8, zorder=1, label=Label)
    Ax.set_xscale("log")
    Ax.set_yscale("log")
    Ax.set_xlim(*(10.0**XRange))
    Ax.set_ylim(1.0e2, 1.0e6)
    Ax.set_xlabel(r"Stellar mass $M_\star$ [$M_\odot$]")
    Ax.set_ylabel(r"Nuclear BH mass $M_\bullet$ [$M_\odot$]")
    RedshiftBar = Fig.colorbar(mpl.cm.ScalarMappable(norm=Norm, cmap=Cmap), ax=Ax, pad=0.02, aspect=35)
    RedshiftBar.set_label(r"Redshift $z$")
    RedshiftBar.set_ticks(np.arange(2.0, 10.1, 1.0))
    Handles.extend(Ax.get_legend_handles_labels()[0])
    Ax.legend(handles=Handles, loc="lower right", frameon=False, fontsize=9)
    Ax.grid(alpha=0.2)
    Fig.tight_layout()
    PlotDir.mkdir(parents=True, exist_ok=True)
    # Preserve the square canvas in the PDF; tight cropping would change its ratio.
    Fig.savefig(PlotDir / "Fig.4_vary.pdf", dpi=STD_DPI)
    plt.close(Fig)
    print(f"Saved {PlotDir / 'Fig.4_vary.pdf'}")

Parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
Parser.add_argument("--out_dir", dest="OutDirs", nargs="+", type=Path, required=True,
                    help="One to four model output folders, in label order.")
Parser.add_argument("--labels", dest="Labels", nargs="+",
                    choices=("Min3e4", "Rantala", "conservVergara", "optimisVergara"),
                    help="Labels matching the folders; defaults to the first N labels in the order above.")
Parser.add_argument("--plot-dir", dest="PlotDir", type=Path,
                    help="Destination; default: <first-run>/_plots_Kong&Li2026.")
Args = Parser.parse_args()
if not 1 <= len(Args.OutDirs) <= 4:
    Parser.error("--out_dir requires one to four folders")
Labels = Args.Labels if Args.Labels is not None else ["Min3e4", "Rantala", "conservVergara", "optimisVergara"][:len(Args.OutDirs)]
if len(Labels) != len(Args.OutDirs) or len(set(Labels)) != len(Labels):
    Parser.error("supply one unique label per output folder")
OutDirs = [OutDir.resolve() for OutDir in Args.OutDirs]
if len(set(OutDirs)) != len(OutDirs):
    Parser.error("output folders must be distinct")
PlotMeanTracks(OutDirs=OutDirs, Labels=Labels,
               PlotDir=Args.PlotDir.resolve() if Args.PlotDir is not None else OutDirs[0] / "_plots_Kong&Li2026")
