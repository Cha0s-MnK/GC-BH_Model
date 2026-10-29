#!/usr/bin/env python3
"""
Plot the Kong & Li 2026a seed, central BH, and accretion diagnostics.

Usage:  /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/plot/plot_Kong&Li2026a.py
Author: Chuizheng Kong
Date:   2026-10-27
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
from urllib.parse import urlparse
import warnings

# CONFIGURE ENVIRONMENT
THREAD_CAP_DEFAULT = str(min(64, max(1, os.cpu_count() or 1)))
for env_name in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ.setdefault(env_name, THREAD_CAP_DEFAULT)

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Times New Roman",
                     # Readable text defaults apply to axes and colorbars throughout the suite.
                     "font.size": 14,
                     "axes.labelsize": 16,
                     "axes.titlesize": 16,
                     "xtick.labelsize": 12,
                     "ytick.labelsize": 12,
                     "legend.fontsize": 10,
                     "legend.title_fontsize": 11,
                     "mathtext.default": "regular",
                     "xtick.direction": "in",
                     "ytick.direction": "in",
                     #"xtick.top": True,
                     #"ytick.right": True,
                     #"axes.grid": False,
                     "text.usetex": True,
                     "text.latex.preamble": r"\usepackage{amsmath} \usepackage{bm}"})
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (  # noqa: E402
    BuildAccretionEpisodes,
    check_finite_non_negative,
    check_finite_positive,
    CosmicAge2Redshift,
    Eddington_time_Gyr,
    Eddington_varepsilon,
    fixed_tree_mpb_branch_id,
    Omega_m0,
    Omega_Lambda0,
    Mstar_SMHM,
    parse_exact_int64,
    Redshift2CosmicAge,
    STD_DPI,
)
from evo import read_haloevo_mpb  # noqa: E402

# input params
DATA_ROOT = PROJECT_ROOT / "data"
FIGURE_01_FILENAME = "Fig.01_Mbh-Mstar.pdf"
FIGURE_02_FILENAME = "Fig.02_BHseed_hist.pdf"
FIGURE_03_FILENAME = "Fig.03_BHMFs.pdf"
FIGURE_04_FILENAME = "Fig.04_AccretingBH_density.pdf"
MBH_MSTAR_DATA_PATH = DATA_ROOT / "Mbh-Mstar.csv"
BHMF_DATA_PATH = DATA_ROOT / "BHMFs" / "BHMFs.csv"
CHEN2026_FIG06_DATA_PATH = DATA_ROOT / "Chen+2026" / "chen2026_fig06_seeding_history.csv"
FIG02_CHEN_CURVE_ROLES = ("all_seeds", "popiii_subedd", "popiii_edd", "popii")
FIG02_CHEN_CURVE_LABELS = {
    "all_seeds": "All seeds",
    "popiii_subedd": "Pop-III (sub-Eddington)",
    "popiii_edd": "Pop-III (Eddington)",
    "popii": "Pop-II",
}
FIG02_DISPLAY_REDSHIFT_RANGE = (0.0, 50.0)
FIG02_XLIM_LOG1PZ = tuple(np.log10(1.0 + np.asarray(FIG02_DISPLAY_REDSHIFT_RANGE, dtype=float)))
FIG02_RATE_LOG1PZ_BIN_WIDTH = 0.02
FIG02_CHEN_REDSHIFT_ATOL = 1.0e-6
FIG02_MODEL_COLOUR = "#6a3d9a"
FIG02_MODEL_LINEWIDTH = 2.2
FIG02_REFERENCE_LINEWIDTH = 1.35
FIG02_FIGSIZE = (7.0, 7.0)
MBH_MSTAR_MARKER_STYLES = {
    "Carnall+2023": {"marker": "h", "marker_size": 7.0, "edgecolor": "#4682b4", "edgewidth": 0.0, "alpha": 1.0, "zorder": 7},
    "Ding+2023": {"marker": "X", "marker_size": 7.2, "edgecolor": "#ffd400", "edgewidth": 0.0, "alpha": 1.0, "zorder": 7},
    "Goulding+2023": {"marker": "P", "marker_size": 7.0, "edgecolor": "#0b84c9", "edgewidth": 0.0, "alpha": 1.0, "zorder": 7},
    "Harikane+2023": {"marker": "D", "marker_size": 6.4, "edgecolor": "#4b0082", "edgewidth": 0.0, "alpha": 1.0, "zorder": 7},
    "Ivey+2026": {"marker": "o", "marker_size": 6.5, "edgecolor": "white", "edgewidth": 0.7, "alpha": 1.0, "zorder": 7},
    "Juodzbalis+2025": {"marker": "o", "marker_size": 6.6, "edgecolor": "#ff9900", "edgewidth": 0.0, "alpha": 1.0, "zorder": 7},
    "Juodzbalis+2026": {"marker": "*", "marker_size": 11.0, "edgecolor": "black", "edgewidth": 0.7, "alpha": 1.0, "zorder": 9},
    "Kokorev+2023": {"marker": "^", "marker_size": 7.0, "edgecolor": "#191970", "edgewidth": 0.0, "alpha": 1.0, "zorder": 7},
    "Maiolino+2024": {"marker": "*", "marker_size": 8.0, "edgecolor": "#40d8cf", "edgewidth": 0.0, "alpha": 1.0, "zorder": 7},
    "Stone+2024": {"marker": "*", "marker_size": 7.6, "edgecolor": "#cd853f", "edgewidth": 0.0, "alpha": 1.0, "zorder": 7},
    "Ubler+2023": {"marker": "D", "marker_size": 6.4, "edgecolor": "#4169e1", "edgewidth": 0.0, "alpha": 1.0, "zorder": 7},
    "Yue+2024": {"marker": "^", "marker_size": 7.4, "edgecolor": "#dca51d", "edgewidth": 0.0, "alpha": 1.0, "zorder": 7},
}
PlotRedshiftNorm = mpl.colors.Normalize(vmin=3.0, vmax=10.0, clip=True)
PlotRedshiftCmap = mpl.cm.jet
HaloMassAxisRedshift = 6.0
TNG_H = 0.6774
TNG50_NATIVE_SIDE_CMPC_H = 35.0
TNG50_FULL_BOX_SIDE_CMPC = TNG50_NATIVE_SIDE_CMPC_H / TNG_H
BHMF_REFERENCE_SIDE_CMPC = TNG50_FULL_BOX_SIDE_CMPC
BHMF_REFERENCE_VOLUME_CMPC3 = BHMF_REFERENCE_SIDE_CMPC**3
FIG03_BIN_EDGES = np.arange(4.0, 9.1, 0.25)
Fig03MinModelRedshift = 2.0
TNG_TARGET_MANIFEST_FILENAME = "target_manifest_dark.csv"
TNG_TARGET_METADATA_FILENAME = "targets_z0_dark.json"
TNG_TREE_LOOKUP_FILENAME = "halo_tree_lookup.csv"
TNG_ORIGINAL_LOOKUP_FILENAME = "id_lookup_original.csv"
TNG_SHIFTED_LOOKUP_FILENAME = "id_lookup_large_dark.csv"
TNG_SUITE_KEYS = ("tng50_1_dark", "tng100_1_dark")
TNG100_HALO_ID_OFFSET = 1_000_000
BH_TO_STELLAR_MASS_RATIOS = (0.01, 0.1, 1.0)
REINES_VOLONTERI_2015_NORM = 7.45
REINES_VOLONTERI_2015_SLOPE = 1.05
REINES_VOLONTERI_2015_SCATTER_DEX = 0.55


# HELPER FUNCTION(S)
def _stellar_mass_from_halo_mass_at_redshift(halo_mass, redshift):
    mh = np.asarray(halo_mass, dtype=float)
    z = np.asarray(redshift, dtype=float)
    mh_b, z_b = np.broadcast_arrays(mh, z)
    out = np.full(mh_b.shape, np.nan, dtype=float)
    for i, (mass, z_val) in enumerate(zip(mh_b.ravel(), z_b.ravel())):
        if np.isfinite(mass) and mass > 0.0 and np.isfinite(z_val) and z_val >= 0.0:
            out.ravel()[i] = Mstar_SMHM(float(mass), float(z_val), scatter=False)
    if np.isscalar(halo_mass) and np.isscalar(redshift):
        return float(out.reshape(-1)[0])
    return out
def _regular_log_bin_edges(values, step_dex):
    vals = np.asarray(list(values), dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.array([0.0, float(step_dex)], dtype=float)
    lo = float(step_dex) * math.floor(float(vals.min()) / float(step_dex))
    hi = float(step_dex) * math.ceil(float(vals.max()) / float(step_dex))
    if hi <= lo:
        hi = lo + float(step_dex)
    return np.arange(lo, hi + 0.5 * float(step_dex), float(step_dex), dtype=float)
def _bin_track(track, edges, x_log_col):
    x_log = track[x_log_col].to_numpy(dtype=float)
    y = track["M_SMBH_final"].to_numpy(dtype=float)
    rows = []
    for idx, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        mask = np.isfinite(x_log) & np.isfinite(y) & (x_log >= left)
        mask &= x_log <= right if idx == len(edges) - 2 else x_log < right
        if np.any(mask):
            y_sel = y[mask]
            rows.append({"logx_center": 0.5 * (left + right), "mean_mass": float(np.mean(y_sel)), "std_mass": float(np.std(y_sel))})
    return pd.DataFrame(rows)
def _row_text(row, name, default=""):
    value = row.get(name, default)
    if pd.isna(value):
        return default
    return str(value).strip()
def _reines_volonteri_2015_mbh(mstar_msun):
    return np.power(10.0, REINES_VOLONTERI_2015_NORM + REINES_VOLONTERI_2015_SLOPE * np.log10(np.asarray(mstar_msun) / 1.0e11))
def _read_comment_columns(path):
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                text = line[1:].strip()
                if text:
                    return text.split()
    raise ValueError(f"Cannot find header columns in {path}")
def _read_headered_whitespace_table(path):
    columns = _read_comment_columns(path)
    raw = pd.read_csv(path, sep=r"\s+", comment="#", header=None, dtype=str, engine="python")
    raw = raw.iloc[:, : len(columns)].copy()
    raw.columns = columns[: raw.shape[1]]
    return raw


def _integer_values(values, name, non_negative=False):
    raw = np.asarray(values, dtype=object).reshape(-1)
    parsed = []
    for index, value in enumerate(raw):
        integer = parse_exact_int64(value, name=f"{name}[{index}]")
        if non_negative and integer < 0:
            raise ValueError(f"{name}[{index}] must be non-negative; got {integer}.")
        parsed.append(integer)
    return np.asarray(parsed, dtype=np.int64)
def _final_gcs_path(out_dir):
    path = Path(out_dir).resolve() / "finalGCs.dat"
    if not path.exists():
        raise FileNotFoundError(f"Missing final-GC catalogue: {path}")
    return path
def _halo_summary_by_z_path(out_dir):
    path = Path(out_dir).resolve() / "haloSummaryByZ.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing redshift-resolved halo summary: {path}")
    return path
def _rename_existing_columns(table, mapping):
    return table.rename(columns={old: new for old, new in mapping.items() if old in table.columns and new not in table.columns})
def _add_aliases(table, aliases):
    out = table.copy()
    for alias, source in aliases.items():
        if source in out.columns and alias not in out.columns:
            out[alias] = out[source]
    return out
def load_run_metadata(out_dir):
    path = Path(out_dir).resolve() / "run_metadata.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
def load_halo_summary_by_z(out_dir):
    mapping = {
        "hid_z0": "halo_id_z0",
        "z_out": "redshift",
        "logMh_z_msun": "log10_halo_mass_at_redshift",
        "M_NSC": "nsc_mass_msun",
        "M_SMBH_init": "central_bh_mass_init_msun",
        "M_SMBH_final": "central_bh_mass_final_msun",
        "z_depos_sampled": "deposit_sample_redshift",
        "lookback_depos_sampled_gyr": "deposit_sample_lookback_gyr",
        "depos_time_match_delta_gyr": "deposit_sample_time_delta_gyr",
    }
    table = _rename_existing_columns(pd.read_csv(_halo_summary_by_z_path(out_dir), dtype=str), mapping)
    required = ["halo_id_z0", "redshift", "halo_mass_available", "log10_halo_mass_at_redshift", "central_bh_mass_final_msun"]
    missing = [name for name in required if name not in table.columns]
    if missing:
        raise ValueError(f"haloSummaryByZ is missing required columns after normalisation: {missing}")
    table["halo_id_z0"] = _integer_values(table["halo_id_z0"], "haloSummaryByZ halo IDs", non_negative=True)
    for col in table.columns:
        if col != "halo_id_z0":
            table[col] = pd.to_numeric(table[col], errors="coerce")
    if table[["halo_id_z0", "redshift", "central_bh_mass_final_msun"]].isna().any().any():
        raise ValueError("haloSummaryByZ contains non-finite halo IDs, redshifts, or central BH masses.")
    bh = table["central_bh_mass_final_msun"].to_numpy(dtype=float)
    if np.any(bh < 0.0):
        raise ValueError("haloSummaryByZ contains negative central BH masses.")
    available = table["halo_mass_available"].to_numpy(dtype=float) == 1.0
    logmh = table["log10_halo_mass_at_redshift"].to_numpy(dtype=float)
    table["halo_mass_at_redshift_msun"] = np.nan
    valid = available & np.isfinite(logmh)
    table.loc[valid, "halo_mass_at_redshift_msun"] = np.power(10.0, logmh[valid])
    mstar = _stellar_mass_from_halo_mass_at_redshift(table["halo_mass_at_redshift_msun"].to_numpy(dtype=float), table["redshift"].to_numpy(dtype=float))
    table["mstar_z_smhm_msun"] = mstar
    table["logMstar_z_smhm_msun"] = np.where(np.isfinite(mstar) & (mstar > 0.0), np.log10(mstar), np.nan)
    return _add_aliases(
        table,
        {
            "hid_z0": "halo_id_z0",
            "z_out": "redshift",
            "logMh_z_msun": "log10_halo_mass_at_redshift",
            "M_NSC": "nsc_mass_msun",
            "M_SMBH_init": "central_bh_mass_init_msun",
            "M_SMBH_final": "central_bh_mass_final_msun",
            "z_depos_sampled": "deposit_sample_redshift",
            "lookback_depos_sampled_gyr": "deposit_sample_lookback_gyr",
            "depos_time_match_delta_gyr": "deposit_sample_time_delta_gyr",
        },
    )
def load_final_gc(out_dir):
    mapping = {
        "M_IMBH_final": "imbh_mass_final_msun",
        "halo_id_z0": "halo_id_z0",
        "status": "status",
    }
    table = _rename_existing_columns(_read_headered_whitespace_table(_final_gcs_path(out_dir)), mapping)
    table = _add_aliases(table, {"M_IMBH_final": "imbh_mass_final_msun"})
    missing = [name for name in ["status", "M_IMBH_final"] if name not in table.columns]
    if missing:
        raise ValueError(f"Final-GC table is missing required columns: {missing}")
    if "halo_id_z0" in table.columns:
        table["halo_id_z0"] = _integer_values(table["halo_id_z0"], "finalGCs halo IDs", non_negative=True)
    status = _integer_values(table["status"], "finalGCs statuses")
    table["status"] = status
    table["M_IMBH_final"] = pd.to_numeric(table["M_IMBH_final"], errors="coerce")
    if table["M_IMBH_final"].isna().any() or (table["M_IMBH_final"] < 0.0).any():
        raise ValueError("Final-GC table contains non-finite or negative M_IMBH_final values.")
    return table
def _read_tng_lookup(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing TNG lookup: {path}")
    lookup = pd.read_csv(path, dtype=str)
    required = [
        "file_index",
        "simulation",
        "simulation_key",
        "halo_id_z0",
        "subhalo_id_z0",
        "label",
        "raw_tree_basename",
        "fixed_tree_basename",
    ]
    missing = [name for name in required if name not in lookup.columns]
    if missing:
        raise ValueError(f"{path} is missing TNG lookup columns: {missing}")
    for column in ("file_index", "halo_id_z0", "subhalo_id_z0"):
        lookup[column] = _integer_values(lookup[column], f"{path} {column}", non_negative=True)
    for column in ("simulation", "simulation_key", "label", "raw_tree_basename", "fixed_tree_basename"):
        lookup[column] = lookup[column].fillna("").astype(str).str.strip()
        if lookup[column].eq("").any():
            raise ValueError(f"{path} contains empty {column} values.")
    if not set(lookup["simulation_key"]).issubset(set(TNG_SUITE_KEYS)):
        raise ValueError(f"{path} contains an unsupported TNG suite.")
    if lookup.duplicated(["simulation_key", "fixed_tree_basename"]).any():
        raise ValueError(f"{path} contains duplicate suite/fixed-tree provenance keys.")
    return lookup

def _load_tng_catalogue_provenance(*, TreeDir):
    # The same tree basename can identify different halos in different catalogues.
    CatalogueRoot = TreeDir.parent
    manifest_path = CatalogueRoot / TNG_TARGET_MANIFEST_FILENAME
    metadata_path = CatalogueRoot / TNG_TARGET_METADATA_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing TNG target manifest: {manifest_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing TNG target metadata: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    simulations = metadata.get("simulations")
    full_box = metadata.get("full_box_selection")
    if not isinstance(simulations, dict) or not isinstance(full_box, dict):
        raise ValueError("TNG metadata must contain simulations and full_box_selection.")
    if full_box.get("geometry") != "native_full_simulation_box" or bool(full_box.get("coordinate_filter_applied")) or bool(full_box.get("periodic_wrapping")):
        raise ValueError("TNG metadata does not describe unfiltered native full-box selection.")

    SuiteKeys = tuple(simulations)
    if not SuiteKeys or not set(SuiteKeys).issubset(set(TNG_SUITE_KEYS)):
        raise ValueError(f"{metadata_path} contains no supported suites or an unsupported TNG suite.")
    volume_by_suite = {}
    for simulation_key in SuiteKeys:
        spec = simulations.get(simulation_key)
        if not isinstance(spec, dict):
            raise ValueError(f"TNG metadata is missing {simulation_key}.")
        h = float(spec.get("h", np.nan))
        box_size_ckpc_h = float(spec.get("box_size_ckpc_h", np.nan))
        if not np.isfinite(h) or h <= 0.0 or not np.isfinite(box_size_ckpc_h) or box_size_ckpc_h <= 0.0:
            raise ValueError(f"TNG metadata has invalid h or box size for {simulation_key}.")
        side_native = box_size_ckpc_h / 1000.0
        side_physical = side_native / h
        if not np.isclose(float(full_box["side_native_cmpc_h"][simulation_key]), side_native, rtol=0.0, atol=1.0e-10) or not np.isclose(float(full_box["side_physical_cmpc"][simulation_key]), side_physical, rtol=0.0, atol=1.0e-8):
            raise ValueError(f"TNG full-box side metadata is inconsistent for {simulation_key}.")
        if not np.isclose(float(full_box["volume_physical_cmpc3"][simulation_key]), side_physical**3, rtol=0.0, atol=1.0e-6):
            raise ValueError(f"TNG full-box physical volume metadata is inconsistent for {simulation_key}.")
        volume_by_suite[simulation_key] = float(full_box["volume_physical_cmpc3"][simulation_key])

    try:
        manifest = pd.read_csv(manifest_path, dtype=str)
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not read TNG target manifest: {manifest_path}") from error
    required_manifest = ["simulation", "simulation_key", "halo_id_z0", "subhalo_id_z0", "selection_rule", "raw_tree_basename", "fixed_tree_basename"]
    missing = [name for name in required_manifest if name not in manifest.columns]
    if missing:
        raise ValueError(f"{manifest_path} is missing TNG manifest columns: {missing}")
    manifest["simulation_key"] = manifest["simulation_key"].fillna("").astype(str).str.strip()
    manifest["selection_rule"] = manifest["selection_rule"].fillna("").astype(str).str.strip()
    manifest["fixed_tree_basename"] = manifest["fixed_tree_basename"].fillna("").astype(str).str.strip()
    manifest["raw_tree_basename"] = manifest["raw_tree_basename"].fillna("").astype(str).str.strip()
    manifest["halo_id_z0"] = _integer_values(manifest["halo_id_z0"], f"{manifest_path} halo_id_z0", non_negative=True)
    manifest["subhalo_id_z0"] = _integer_values(manifest["subhalo_id_z0"], f"{manifest_path} subhalo_id_z0", non_negative=True)
    if not set(manifest["simulation_key"]).issubset(set(SuiteKeys)):
        raise ValueError(f"{manifest_path} contains a TNG suite absent from its metadata.")
    if manifest.duplicated("fixed_tree_basename").any():
        raise ValueError(f"{manifest_path} contains duplicate fixed-tree basenames.")
    # Selection thresholds belong to the source catalogue, not the plotting script.
    if manifest["selection_rule"].eq("").any():
        raise ValueError(f"{manifest_path} contains empty selection rules.")
    metadata_counts = metadata.get("counts", {}).get("selected_by_simulation", {})
    manifest_counts = {key: int((manifest["simulation_key"] == key).sum()) for key in SuiteKeys}
    for key in SuiteKeys:
        if int(metadata_counts.get(key, -1)) != manifest_counts[key]:
            raise ValueError(f"TNG metadata and manifest counts disagree for {key}.")

    original = _read_tng_lookup(TreeDir / TNG_ORIGINAL_LOOKUP_FILENAME)
    shifted = _read_tng_lookup(TreeDir / TNG_SHIFTED_LOOKUP_FILENAME)
    expected = manifest.set_index(["simulation_key", "fixed_tree_basename"], drop=False)
    original = original.set_index(["simulation_key", "fixed_tree_basename"], drop=False)
    shifted = shifted.set_index(["simulation_key", "fixed_tree_basename"], drop=False)
    if len(original) != len(manifest) or len(shifted) != len(manifest) or set(original.index) != set(expected.index) or set(shifted.index) != set(expected.index):
        raise ValueError("TNG lookup files do not contain exactly one row per current manifest target.")
    final_ids = []
    for key in expected.index:
        manifest_row = expected.loc[key]
        original_row = original.loc[key]
        shifted_row = shifted.loc[key]
        if int(original_row["halo_id_z0"]) != int(manifest_row["halo_id_z0"]):
            raise ValueError(f"Original lookup halo ID disagrees with manifest for {key}.")
        required_shifted = int(manifest_row["halo_id_z0"]) + (TNG100_HALO_ID_OFFSET if key[0] == "tng100_1_dark" else 0)
        if int(shifted_row["halo_id_z0"]) != required_shifted:
            raise ValueError(f"Shifted lookup halo ID disagrees with the required offset for {key}.")
        final_ids.append(required_shifted)
    if len(final_ids) != len(set(final_ids)):
        raise ValueError("The model-facing TNG lookup contains duplicate final halo IDs.")
    # A TNG100-only catalogue still uses the existing TNG50-equivalent reference.
    # Its physical densities remain N100 / V100 after applying V50 / V100.
    ReferenceVolume = volume_by_suite.get("tng50_1_dark", TNG50_FULL_BOX_SIDE_CMPC**3)
    return {
        "catalogue_root": CatalogueRoot,
        "manifest": manifest.reset_index(drop=True),
        "metadata": metadata,
        "lookup_original": original.reset_index(drop=True),
        "lookup_final": shifted.reset_index(drop=True),
        "volume_tng50_cmpc3": ReferenceVolume,
        "volume_tng100_cmpc3": volume_by_suite.get("tng100_1_dark", np.nan),
        "tng100_weight": float(ReferenceVolume / volume_by_suite["tng100_1_dark"]) if "tng100_1_dark" in volume_by_suite else np.nan,
        "manifest_counts": manifest_counts,
    }

def _load_tng_tree_lookup(*, out_dir, catalogue):
    path = Path(out_dir).resolve() / TNG_TREE_LOOKUP_FILENAME
    lookup = pd.read_csv(path, dtype=str) if path.exists() else None
    if lookup is None:
        raise FileNotFoundError(f"Missing required TNG halo-tree lookup: {path}")
    if "halo_id_z0" not in lookup.columns and "hid_z0" in lookup.columns:
        lookup = lookup.rename(columns={"hid_z0": "halo_id_z0"})
    required = ["halo_id_z0", "simulation_key", "fixed_tree_basename"]
    missing = [name for name in required if name not in lookup.columns]
    if missing:
        raise ValueError(f"{path} is missing TNG halo-tree lookup columns: {missing}")
    lookup["halo_id_z0"] = _integer_values(lookup["halo_id_z0"], f"{path} halo IDs", non_negative=True)
    lookup["simulation_key"] = lookup["simulation_key"].fillna("").astype(str).str.strip()
    lookup["fixed_tree_basename"] = lookup["fixed_tree_basename"].fillna("").astype(str).str.strip()
    if (
        lookup.empty
        or not set(lookup["simulation_key"]).issubset(set(TNG_SUITE_KEYS))
        or lookup["fixed_tree_basename"].eq("").any()
        or lookup.duplicated(["simulation_key", "fixed_tree_basename"]).any()
        or lookup["halo_id_z0"].duplicated().any()
    ):
        raise ValueError(f"{path} contains invalid or duplicate halo IDs or suite/fixed-tree provenance.")
    catalogue_lookup = catalogue["lookup_final"][["simulation_key", "fixed_tree_basename", "halo_id_z0"]].rename(columns={"halo_id_z0": "catalogue_halo_id_z0"})
    joined = lookup.merge(catalogue_lookup, on=["simulation_key", "fixed_tree_basename"], how="left", validate="one_to_one")
    if joined["catalogue_halo_id_z0"].isna().any():
        missing_names = joined.loc[joined["catalogue_halo_id_z0"].isna(), "fixed_tree_basename"].tolist()
        raise ValueError(f"{path} contains fixed-tree names absent from the shifted catalogue lookup: {missing_names[:10]}")
    mismatch = joined["halo_id_z0"].to_numpy(dtype=np.int64) != joined["catalogue_halo_id_z0"].to_numpy(dtype=np.int64)
    if np.any(mismatch):
        raise ValueError("Model halo_tree_lookup.csv does not use the shifted catalogue halo-ID namespace.")
    return joined

def attach_tng_volume_weights(*, out_dir, summary_by_z, final_gc, Metadata):
    if not isinstance(Metadata.get("tree_dir"), str) or not Metadata["tree_dir"].strip():
        raise ValueError("run_metadata.json must contain the tree_dir used to create this run.")
    TreeDir = Path(Metadata["tree_dir"]).resolve()
    catalogue = _load_tng_catalogue_provenance(TreeDir=TreeDir)
    lookup = _load_tng_tree_lookup(out_dir=out_dir, catalogue=catalogue)
    summary_ids_int = _integer_values(summary_by_z["halo_id_z0"], "haloSummaryByZ IDs", non_negative=True)
    lookup_id_set = set(lookup["halo_id_z0"].tolist())
    missing_summary_ids = sorted(set(summary_ids_int.tolist()) - lookup_id_set)
    if missing_summary_ids:
        raise ValueError(f"TNG halo-tree lookup is missing haloSummaryByZ IDs: {missing_summary_ids[:10]}")

    weight_by_halo = dict(zip(lookup["halo_id_z0"].tolist(), np.where(lookup["simulation_key"].eq("tng100_1_dark"), catalogue["tng100_weight"], 1.0)))
    weighted_summary = summary_by_z.copy()
    weighted_summary["volume_weight_tng50"] = [float(weight_by_halo[int(halo_id)]) for halo_id in summary_ids_int]

    if "halo_id_z0" not in final_gc.columns:
        raise ValueError("finalGCs.dat must contain halo_id_z0 for strict TNG Satellite volume weighting.")
    final_ids_int = _integer_values(final_gc["halo_id_z0"], "finalGCs parent halo IDs", non_negative=True)
    missing_final_ids = sorted(set(final_ids_int.tolist()) - lookup_id_set)
    if missing_final_ids:
        raise ValueError(f"TNG halo-tree lookup is missing finalGCs.dat parent IDs: {missing_final_ids[:10]}")
    weighted_final_gc = final_gc.copy()
    weighted_final_gc["volume_weight_tng50"] = [float(weight_by_halo[int(halo_id)]) for halo_id in final_ids_int]

    output_counts = {key: int(value) for key, value in lookup["simulation_key"].value_counts().to_dict().items()}
    return weighted_summary, weighted_final_gc, {
        "catalogue_root": catalogue["catalogue_root"],
        "lookup": lookup,
        "manifest_counts": catalogue["manifest_counts"],
        "output_counts": output_counts,
        "volume_tng50_cmpc3": float(catalogue["volume_tng50_cmpc3"]),
        "volume_tng100_cmpc3": float(catalogue["volume_tng100_cmpc3"]),
        "tng100_weight": float(catalogue["tng100_weight"]),
    }

def _set_tng_volume_context(context):
    """Use the current full-box metadata for all physical-density figures."""

    global BHMF_REFERENCE_SIDE_CMPC, BHMF_REFERENCE_VOLUME_CMPC3
    volume_tng50 = float(context["volume_tng50_cmpc3"])
    if not np.isfinite(volume_tng50) or volume_tng50 <= 0.0:
        raise ValueError("TNG50 full-box volume must be finite and positive.")
    BHMF_REFERENCE_VOLUME_CMPC3 = volume_tng50
    BHMF_REFERENCE_SIDE_CMPC = float(volume_tng50 ** (1.0 / 3.0))
def _read_csv_required(path, required, numeric=()):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing required cached data file: {path}")
    table = pd.read_csv(path)
    missing = [name for name in required if name not in table.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    for col in numeric:
        table[col] = pd.to_numeric(table[col], errors="coerce")
    if numeric and table[list(numeric)].isna().any().any():
        raise ValueError(f"{path} contains non-finite numeric values in required columns.")
    return table
def _mbh_mstar_base_label(label):
    return str(label).split("(", 1)[0].strip()
def load_mbh_mstar_observations():
    required = ["Mbh [M☉]", "Mstar [M☉]", "z", "label", "ADSABS"]
    table = _read_csv_required(MBH_MSTAR_DATA_PATH, required, numeric=["Mbh [M☉]", "Mstar [M☉]", "z"])
    if list(table.columns) != required:
        raise ValueError(f"{MBH_MSTAR_DATA_PATH} must contain exactly these columns in this order: {required}.")
    table["label"] = table["label"].fillna("").astype(str).str.strip()
    table["ADSABS"] = table["ADSABS"].fillna("").astype(str).str.strip()
    if table["label"].eq("").any():
        raise ValueError(f"{MBH_MSTAR_DATA_PATH} contains blank observational labels.")
    table["base_label"] = table["label"].map(_mbh_mstar_base_label)
    unknown = sorted(set(table["base_label"]) - set(MBH_MSTAR_MARKER_STYLES))
    if unknown:
        raise ValueError(f"{MBH_MSTAR_DATA_PATH} contains labels without marker styles: {unknown}")
    urls = table["ADSABS"].to_numpy(dtype=str)
    invalid_urls = [url for url in urls if url and not (url.startswith("https://ui.adsabs.harvard.edu/abs/") or url.startswith("https://arxiv.org/abs/"))]
    if invalid_urls:
        raise ValueError(f"{MBH_MSTAR_DATA_PATH} contains malformed ADSABS/arXiv URLs: {invalid_urls}")
    mass_columns = ["Mbh [M☉]", "Mstar [M☉]"]
    for column in mass_columns:
        values = table[column].to_numpy(dtype=float)
        if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError(f"{MBH_MSTAR_DATA_PATH} contains non-finite or non-positive values in {column}.")
    redshifts = table["z"].to_numpy(dtype=float)
    if np.any(~np.isfinite(redshifts)) or np.any(redshifts < 0.0):
        raise ValueError(f"{MBH_MSTAR_DATA_PATH} contains non-finite or negative redshifts.")
    table["logMstar"] = np.log10(table["Mstar [M☉]"].to_numpy(dtype=float))
    table["logMBH"] = np.log10(table["Mbh [M☉]"].to_numpy(dtype=float))
    for name in ["marker", "marker_size", "edgecolor", "edgewidth", "alpha", "zorder"]:
        table[name] = table["base_label"].map(lambda label: MBH_MSTAR_MARKER_STYLES[label][name])
    return table
def load_bhmf_data():
    required = [
        "Phi [lgM☉⁻¹Mpc⁻³]", "sigma_Phi_low [lgM☉⁻¹Mpc⁻³]", "sigma_Phi_high [lgM☉⁻¹Mpc⁻³]",
        "Mbh [M☉]", "sigma_Mbh_low", "sigma_Mbh_high", "shape", "label", "z_low", "z_high", "ADSABS", "data",
    ]
    if not BHMF_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing BHMF catalogue: {BHMF_DATA_PATH}")
    table = pd.read_csv(BHMF_DATA_PATH, dtype=str, keep_default_na=False)
    if list(table.columns) != required:
        raise ValueError(f"BHMF catalogue columns must be exactly {required}, got {list(table.columns)}")
    for column in required:
        table[column] = table[column].astype(str).str.strip()
    numeric_columns = [
        "Phi [lgM☉⁻¹Mpc⁻³]", "sigma_Phi_low [lgM☉⁻¹Mpc⁻³]", "sigma_Phi_high [lgM☉⁻¹Mpc⁻³]",
        "Mbh [M☉]", "sigma_Mbh_low", "sigma_Mbh_high", "z_low", "z_high",
    ]
    for column in numeric_columns:
        table[column] = pd.to_numeric(table[column].replace("", np.nan), errors="coerce")
    if table.empty:
        raise ValueError("BHMF catalogue is empty.")
    phi = table["Phi [lgM☉⁻¹Mpc⁻³]"].to_numpy(dtype=float)
    mass = table["Mbh [M☉]"].to_numpy(dtype=float)
    if np.any(~np.isfinite(phi)):
        raise ValueError("BHMF catalogue contains non-finite logarithmic Phi values.")
    if np.any(~np.isfinite(mass)) or np.any(mass <= 0.0):
        raise ValueError("BHMF catalogue contains non-positive or non-finite Mbh values.")
    allowed_shapes = {"h", "s", "o", "^"}
    if not set(table["shape"]).issubset(allowed_shapes):
        raise ValueError(f"BHMF catalogue contains unsupported shapes: {sorted(set(table['shape']) - allowed_shapes)}")
    if table["label"].eq("").any():
        raise ValueError("BHMF catalogue contains an empty label.")
    if table["ADSABS"].eq("").any() or table["data"].eq("").any():
        raise ValueError("BHMF catalogue contains an empty provenance URL.")
    for column in ["ADSABS", "data"]:
        invalid = []
        for value in table[column]:
            parsed = urlparse(value)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                invalid.append(value)
        if invalid:
            raise ValueError(f"BHMF catalogue contains invalid {column} URLs: {invalid[:5]}")
    phi_low = table["sigma_Phi_low [lgM☉⁻¹Mpc⁻³]"].to_numpy(dtype=float)
    phi_high = table["sigma_Phi_high [lgM☉⁻¹Mpc⁻³]"].to_numpy(dtype=float)
    mass_low = table["sigma_Mbh_low"].to_numpy(dtype=float)
    mass_high = table["sigma_Mbh_high"].to_numpy(dtype=float)
    if np.any(~np.isfinite(phi_low)) or np.any(phi_low < 0.0) or np.any(~np.isfinite(phi_high)) or np.any(phi_high < 0.0):
        raise ValueError("BHMF catalogue contains invalid logarithmic Phi uncertainties.")
    if np.any(~np.isfinite(mass_low)) or np.any(~np.isfinite(mass_high)) or np.any(mass_low < 0.0) or np.any(mass_high < 0.0):
        raise ValueError("BHMF catalogue contains invalid non-negative Mbh uncertainties in dex.")
    z_low = table["z_low"].to_numpy(dtype=float)
    z_high = table["z_high"].to_numpy(dtype=float)
    if np.any(~np.isfinite(z_low)) or np.any(~np.isfinite(z_high)) or np.any(z_low < 0.0) or np.any(z_low >= z_high):
        raise ValueError("BHMF catalogue contains invalid redshift limits.")
    expected_counts = {"Fei+2026": 4, "Matthee+2024": 2, "He+2024": 11, "Taylor+2025": 4}
    counts = table["label"].value_counts().to_dict()
    if len(table) != 21 or counts != expected_counts:
        raise ValueError(f"BHMF catalogue counts must total 21 with {expected_counts}, got {counts}")
    return table
def load_chen2026_fig06_seed_history():
    """Load and validate the four retained Chen+2026 Fig. 6a/6d curves."""

    required = [
        "curve_id", "curve_label", "curve_role", "panel", "quantity",
        "x_log10_1pz", "redshift", "value_mpc3", "colour", "linestyle", "source",
    ]
    if not CHEN2026_FIG06_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing Chen+2026 Fig. 6 reference table: {CHEN2026_FIG06_DATA_PATH}")
    table = pd.read_csv(CHEN2026_FIG06_DATA_PATH, dtype=str, keep_default_na=False)
    if list(table.columns) != required:
        raise ValueError(f"Chen+2026 Fig. 6 columns must be exactly {required}, got {list(table.columns)}")
    if table.empty:
        raise ValueError("Chen+2026 Fig. 6 reference table is empty.")
    for column in required:
        table[column] = table[column].astype(str).str.strip()
    for column in ["curve_id", "curve_label", "curve_role", "panel", "quantity", "colour", "linestyle", "source"]:
        if table[column].eq("").any():
            raise ValueError(f"Chen+2026 Fig. 6 contains empty {column} values.")

    numeric = ["x_log10_1pz", "redshift", "value_mpc3"]
    for column in numeric:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    numeric_values = table[numeric].to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise ValueError("Chen+2026 Fig. 6 contains non-finite numeric values.")
    if np.any(table["value_mpc3"].to_numpy(dtype=float) <= 0.0):
        raise ValueError("Chen+2026 Fig. 6 reference values must be finite and positive.")
    if set(table["panel"]) != {"a", "d"}:
        raise ValueError(f"Chen+2026 Fig. 6 panels must be exactly ['a', 'd'], got {sorted(set(table['panel']))}")
    if set(table["curve_role"]) != set(FIG02_CHEN_CURVE_ROLES):
        raise ValueError(
            f"Chen+2026 Fig. 6 visible curve roles must be exactly {FIG02_CHEN_CURVE_ROLES}, "
            f"got {sorted(set(table['curve_role']))}. Fast/LW rows cannot be plotted."
        )
    if table.duplicated(["curve_id", "panel", "x_log10_1pz"]).any():
        raise ValueError("Chen+2026 Fig. 6 contains duplicate curve-coordinate rows.")
    valid_linestyles = {"-", "--", "-.", ":", "None", "none", "solid", "dashed", "dashdot", "dotted"}
    invalid_colours = [value for value in table["colour"].unique() if not mpl.colors.is_color_like(value)]
    invalid_linestyles = sorted(set(table["linestyle"]) - valid_linestyles)
    if invalid_colours:
        raise ValueError(f"Chen+2026 Fig. 6 contains invalid colours: {invalid_colours}")
    if invalid_linestyles:
        raise ValueError(f"Chen+2026 Fig. 6 contains invalid line styles: {invalid_linestyles}")

    by_panel = {panel: {} for panel in ("a", "d")}
    expected_quantity = {"a": "rate", "d": "cumulative"}
    for panel in ("a", "d"):
        panel_rows = table.loc[table["panel"].eq(panel)]
        if set(panel_rows["curve_role"]) != set(FIG02_CHEN_CURVE_ROLES):
            raise ValueError(f"Chen+2026 Fig. 6 panel {panel} does not contain exactly the four visible roles.")
        if set(panel_rows["quantity"]) != {expected_quantity[panel]}:
            raise ValueError(f"Chen+2026 Fig. 6 panel {panel} must have quantity={expected_quantity[panel]!r}.")
        for role in FIG02_CHEN_CURVE_ROLES:
            rows = panel_rows.loc[panel_rows["curve_role"].eq(role)].reset_index(drop=True)
            if len(rows) < 2:
                raise ValueError(f"Chen+2026 Fig. 6 curve {panel}/{role} has fewer than two vertices.")
            if rows["curve_label"].nunique() != 1 or rows["curve_label"].iloc[0] != FIG02_CHEN_CURVE_LABELS[role]:
                raise ValueError(f"Chen+2026 Fig. 6 label for {panel}/{role} is missing or unexpected.")
            if rows["curve_id"].nunique() != 1:
                raise ValueError(f"Chen+2026 Fig. 6 curve {panel}/{role} must have one curve identifier.")
            x_values = rows["x_log10_1pz"].to_numpy(dtype=float)
            if np.any(np.diff(x_values) <= 0.0):
                raise ValueError(f"Chen+2026 Fig. 6 curve {panel}/{role} is not strictly increasing in x.")
            if rows["colour"].nunique() != 1 or rows["linestyle"].nunique() != 1 or rows["source"].nunique() != 1:
                raise ValueError(f"Chen+2026 Fig. 6 curve {panel}/{role} has inconsistent plotting metadata.")
            expected_redshift = np.power(10.0, x_values) - 1.0
            if not np.allclose(rows["redshift"].to_numpy(dtype=float), expected_redshift, rtol=0.0, atol=FIG02_CHEN_REDSHIFT_ATOL):
                raise ValueError(f"Chen+2026 Fig. 6 redshift calibration disagrees with x for {panel}/{role}.")
            by_panel[panel][role] = rows

    sorted_table = table.sort_values(["panel", "curve_role", "x_log10_1pz"]).reset_index(drop=True)
    return {
        "table": sorted_table,
        "by_panel": by_panel,
        "roles": FIG02_CHEN_CURVE_ROLES,
        "panels": ("a", "d"),
        "redshift_atol": FIG02_CHEN_REDSHIFT_ATOL,
    }
def _plot_mbh_mstar_observations(*, ax, observations, norm, cmap, LogMassAxes=False):
    seen_labels = set()
    for _, row in observations.iterrows():
        log_mstar = float(row["logMstar"])
        log_mbh = float(row["logMBH"])
        colour = cmap(norm(float(row["z"])))
        label_base = _row_text(row, "label")
        label = None if label_base in seen_labels else label_base
        seen_labels.add(label_base)
        x = log_mstar if LogMassAxes else 10.0**log_mstar
        y = log_mbh if LogMassAxes else 10.0**log_mbh
        ax.plot(x, y, marker=row["marker"], linestyle="None", ms=float(row["marker_size"]), mfc=colour, mec=row["edgecolor"], mew=float(row["edgewidth"]), color=colour, alpha=float(row["alpha"]), label=label, zorder=int(row["zorder"]))

def AddHaloMassAxis(*, Ax, LogMassAxes=False):
    """Label a reference SMHM conversion, rather than individual measured halo masses."""
    LogHaloTicks = np.arange(8.0, 16.1, 1.0)
    LogStellarTicks = np.log10([
        Mstar_SMHM(Mhalo=10.0**Value, z=HaloMassAxisRedshift, scatter=False)
        for Value in LogHaloTicks
    ])
    LogLimits = np.asarray(Ax.get_xlim()) if LogMassAxes else np.log10(Ax.get_xlim())
    Indices = []
    for Index in np.flatnonzero((LogStellarTicks >= LogLimits.min()) & (LogStellarTicks <= LogLimits.max())):
        # Avoid crowded high-mass labels where the SMHM relation becomes shallow.
        if not Indices or LogStellarTicks[Index] - LogStellarTicks[Indices[-1]] >= 0.08 * np.ptp(LogLimits):
            Indices.append(Index)
    Top = Ax.twiny()
    Top.set_xscale(Ax.get_xscale())
    Top.set_xlim(Ax.get_xlim())
    Top.set_xticks(LogStellarTicks[Indices] if LogMassAxes else 10.0**LogStellarTicks[Indices],
                  labels=[f"{Value:g}" for Value in LogHaloTicks[Indices]])
    Top.set_xlabel(rf"$\log_{{10}}(M_{{\rm h}}/M_\odot)$ (SMHM, $z={HaloMassAxisRedshift:g}$)")
    Top.minorticks_off()
    Top.tick_params(direction="in", which="both")

def plot_fig01_mbh_mstar(*, summary_by_z, observations, mass_bin_width_dex):
    plot_rows = summary_by_z[np.isfinite(summary_by_z["logMstar_z_smhm_msun"].to_numpy(dtype=float)) & np.isfinite(summary_by_z["M_SMBH_final"].to_numpy(dtype=float))].copy()
    if len(plot_rows) == 0:
        raise ValueError("No finite rows are available for Fig. 01.")
    z_values = np.sort(plot_rows["z_out"].unique())
    edges = _regular_log_bin_edges(plot_rows["logMstar_z_smhm_msun"], mass_bin_width_dex)
    x_limit_values = plot_rows["logMstar_z_smhm_msun"].to_numpy(dtype=float)
    if observations is not None and len(observations) > 0:
        x_limit_values = np.concatenate([x_limit_values, observations["logMstar"].to_numpy(dtype=float)])
    x_limit_edges = _regular_log_bin_edges(x_limit_values, mass_bin_width_dex)
    norm = mpl.colors.Normalize(vmin=2.0, vmax=10.0, clip=True)
    cmap = PlotRedshiftCmap

    fig, ax = plt.subplots(1, 1, constrained_layout=True, dpi=STD_DPI, figsize=(6.8, 4.8))
    n_tracks = 0
    for z_out in z_values:
        if z_out < 2.0:
            continue
        track = plot_rows[plot_rows["z_out"] == float(z_out)].copy()
        # Retain the existing all-row mean and scatter; no BH-mass threshold is applied.
        binned = _bin_track(track, edges, "logMstar_z_smhm_msun")
        if len(binned) == 0:
            continue
        mean_mass = binned["mean_mass"].to_numpy(dtype=float)
        valid = np.isfinite(mean_mass) & (mean_mass > 0.0)
        if not np.any(valid):
            continue
        x = np.power(10.0, binned.loc[valid, "logx_center"].to_numpy(dtype=float))
        mean_mass = mean_mass[valid]
        std_mass = binned.loc[valid, "std_mass"].to_numpy(dtype=float)
        colour = cmap(norm(float(z_out)))
        ax.fill_between(x, np.maximum(mean_mass - std_mass, mean_mass * 1.0e-3), np.maximum(mean_mass + std_mass, mean_mass * 1.0e-3), color=colour, alpha=0.18, edgecolor="none")
        ax.plot(x, mean_mass, c=colour, ls="-", lw=1.5, zorder=2)
        n_tracks += 1
    if n_tracks == 0:
        raise ValueError("All binned central-BH tracks are empty or non-positive for Fig. 01.")
    ax.plot([], [], c="black", ls="-", lw=1.5, label="Model")

    colour_bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, aspect=30, pad=0.0)
    colour_bar.set_label(r"Redshift $z$")
    colour_bar.set_ticks(np.arange(2.0, 10.1, 1.0))
    x_line = np.logspace(x_limit_edges[0], x_limit_edges[-1], 256)
    rv15 = _reines_volonteri_2015_mbh(x_line)
    rv15_scatter = 10.0**REINES_VOLONTERI_2015_SCATTER_DEX
    ax.fill_between(x_line, rv15 / rv15_scatter, rv15 * rv15_scatter, color="#2ca25f", alpha=0.16, edgecolor="none", label="Reines+Volonteri 2015", zorder=0)
    ax.plot(x_line, rv15, c="#238b45", lw=1.8, zorder=1)
    for ratio in BH_TO_STELLAR_MASS_RATIOS:
        ax.plot(x_line, ratio * x_line, c="#31a354", ls="--", lw=1.0, alpha=0.75, zorder=2)
        label_x = 10.0**max(min(6.0, float(x_limit_edges[-1]) - 0.35), float(x_limit_edges[0]) + 0.45)
        label_y = ratio * label_x
        if 1.0e2 < label_y < 1.0e11:
            ax.text(label_x, label_y, rf"$M_{{\rm BH}}/M_\ast={ratio:g}$", color="#31a354", fontsize=10, rotation=33.0, ha="center", va="bottom", clip_on=True, zorder=3)
    if observations is not None and len(observations) > 0:
        _plot_mbh_mstar_observations(ax=ax, observations=observations, norm=norm, cmap=cmap)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Stellar mass $M_\star (z)$ [$M_\odot$]")
    ax.set_ylabel(r"Nuclear BH mass $M_\bullet$ [$M_{\odot}$]")
    ax.set_xlim(left=10.0**5, right=10.0**x_limit_edges[-1])
    ax.set_ylim(bottom=1.0e2, top=1.0e10)
    ax.grid(True, alpha=0.3, linestyle=":", which="both")
    ax.legend(loc="upper left", fontsize=9, frameon=False, framealpha=0.85, ncol=2)
    ax.tick_params(direction="in", right=True, top=True, which="both")
    AddHaloMassAxis(Ax=ax)
    return fig

def _weighted_density_inputs(masses, weights):
    masses = np.asarray(masses, dtype=float)
    if weights is None:
        weights = np.ones(len(masses), dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)
    if masses.ndim != 1 or weights.ndim != 1 or len(masses) != len(weights):
        raise ValueError("BH density masses and volume weights must be one-dimensional arrays with equal lengths.")
    if np.any(~np.isfinite(masses)) or np.any(masses <= 0.0):
        raise ValueError("BH density masses must be finite and positive after population selection.")
    if np.any(~np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("BH density volume weights must be finite and non-negative.")
    return masses, weights
def _bhmf_density_per_dex(masses, weights=None):
    masses, weights = _weighted_density_inputs(masses, weights)
    counts, _ = np.histogram(masses, bins=10.0 ** FIG03_BIN_EDGES, weights=weights)
    bin_width_dex = np.diff(FIG03_BIN_EDGES)
    return counts.astype(float) / (BHMF_REFERENCE_VOLUME_CMPC3 * bin_width_dex)
def _fig03_project_densities(summary_by_z):
    required = ["z_out", "M_SMBH_final", "volume_weight_tng50"]
    missing = [name for name in required if name not in summary_by_z.columns]
    if missing:
        raise ValueError(f"Fig. 03 haloSummaryByZ is missing required columns: {missing}")
    z_out = pd.to_numeric(summary_by_z["z_out"], errors="coerce").to_numpy(dtype=float)
    if np.any(~np.isfinite(z_out)):
        raise ValueError("Fig. 03 requires finite z_out values in haloSummaryByZ.")
    retained = z_out >= Fig03MinModelRedshift
    z_values = np.sort(np.unique(z_out[retained]))
    if len(z_values) == 0:
        raise ValueError(f"Fig. 03 has no model output redshifts at or above z={Fig03MinModelRedshift:g}.")

    this_work_by_z = {}
    positive_raw_by_z = {}
    positive_effective_by_z = {}
    invalid_mass_by_z = {}
    out_of_range_raw_by_z = {}
    out_of_range_effective_by_z = {}
    omitted_no_positive_redshifts = []
    omitted_no_visible_density_redshifts = []
    lower_log_mass = float(FIG03_BIN_EDGES[0])
    upper_log_mass = float(FIG03_BIN_EDGES[-1])
    for z_out_value in z_values:
        rows = summary_by_z.loc[z_out == float(z_out_value)]
        masses_all = pd.to_numeric(rows["M_SMBH_final"], errors="coerce").to_numpy(dtype=float)
        weights_all = pd.to_numeric(rows["volume_weight_tng50"], errors="coerce").to_numpy(dtype=float)
        if np.any(~np.isfinite(weights_all)) or np.any(weights_all <= 0.0):
            raise ValueError(f"Fig. 03 volume weights must be finite and positive at z={float(z_out_value):.6g}.")
        positive = np.isfinite(masses_all) & (masses_all > 0.0)
        masses = masses_all[positive]
        weights = weights_all[positive]
        positive_raw_by_z[float(z_out_value)] = int(len(masses))
        positive_effective_by_z[float(z_out_value)] = float(np.sum(weights))
        invalid_mass_by_z[float(z_out_value)] = int(np.count_nonzero(~positive))
        if len(masses) == 0:
            omitted_no_positive_redshifts.append(float(z_out_value))
            continue

        log_masses = np.log10(masses)
        in_range = (log_masses >= lower_log_mass) & (log_masses <= upper_log_mass)
        out_of_range = ~in_range
        out_of_range_raw_by_z[float(z_out_value)] = int(np.count_nonzero(out_of_range))
        out_of_range_effective_by_z[float(z_out_value)] = float(np.sum(weights[out_of_range]))
        if not np.any(in_range):
            omitted_no_visible_density_redshifts.append(float(z_out_value))
            continue

        density = _bhmf_density_per_dex(masses[in_range], weights[in_range])
        if not np.any(density > 0.0):
            omitted_no_visible_density_redshifts.append(float(z_out_value))
            continue
        this_work_by_z[float(z_out_value)] = density

    inventory = {
        "this_work_by_z": positive_raw_by_z,
        "this_work_effective_by_z": positive_effective_by_z,
        "invalid_mass_by_z": invalid_mass_by_z,
        "out_of_range_raw_by_z": out_of_range_raw_by_z,
        "out_of_range_effective_by_z": out_of_range_effective_by_z,
        "omitted_no_positive_redshifts": np.asarray(omitted_no_positive_redshifts, dtype=float),
        "omitted_no_visible_density_redshifts": np.asarray(omitted_no_visible_density_redshifts, dtype=float),
    }
    return 0.5 * (FIG03_BIN_EDGES[:-1] + FIG03_BIN_EDGES[1:]), this_work_by_z, inventory
def _fig02_project_bhseed_events(final_gc, volume_cmpc3):
    """Return every final-GC row with a positive initial IMBH seed mass."""

    if not isinstance(final_gc, pd.DataFrame):
        raise ValueError("Fig. 02 seed-event projection requires finalGCs.dat as a pandas DataFrame.")
    required = ["M_IMBH_init", "lookback_time_init_gyr", "volume_weight_tng50", "halo_id_z0", "status"]
    missing = [name for name in required if name not in final_gc.columns]
    if missing:
        raise ValueError(f"Fig. 02 finalGCs.dat is missing required columns: {missing}")
    if len(final_gc) == 0:
        raise ValueError("Fig. 02 cannot project an empty finalGCs.dat catalogue.")

    initial_mass = pd.to_numeric(final_gc["M_IMBH_init"], errors="coerce").to_numpy(dtype=float)
    lookback_init = pd.to_numeric(final_gc["lookback_time_init_gyr"], errors="coerce").to_numpy(dtype=float)
    weights = pd.to_numeric(final_gc["volume_weight_tng50"], errors="coerce").to_numpy(dtype=float)
    status = _integer_values(final_gc["status"], "Fig. 02 finalGCs statuses")
    halo_id = _integer_values(final_gc["halo_id_z0"], "Fig. 02 finalGCs parent halo IDs", non_negative=True)
    if np.any(~np.isfinite(initial_mass)) or np.any(initial_mass < 0.0):
        raise ValueError("Fig. 02 M_IMBH_init values must be finite and non-negative.")
    if np.any(~np.isfinite(lookback_init)) or np.any(lookback_init < 0.0):
        raise ValueError("Fig. 02 initial lookback times must be finite and non-negative.")
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("Fig. 02 inherited volume weights must be finite and strictly positive.")
    volume_cmpc3 = float(volume_cmpc3)
    if not np.isfinite(volume_cmpc3) or volume_cmpc3 <= 0.0:
        raise ValueError("Fig. 02 reference volume must be finite and strictly positive.")
    t0 = float(Redshift2CosmicAge(0.0, time_unit="Gyr"))
    formation_time = t0 - lookback_init
    if np.any(~np.isfinite(formation_time)) or np.any(formation_time <= 0.0) or np.any(formation_time > t0):
        raise ValueError("Fig. 02 contains a cosmic formation time outside 0 < t_form <= t_0.")
    formation_redshift = np.asarray(
        [CosmicAge2Redshift(float(value), time_unit="Gyr") for value in formation_time],
        dtype=float,
    )
    if np.any(~np.isfinite(formation_redshift)) or np.any(formation_redshift < 0.0):
        raise ValueError("Fig. 02 formation-time conversion produced an invalid formation redshift.")
    formation_x = np.log10(1.0 + formation_redshift)
    if np.any(~np.isfinite(formation_x)) or np.any(formation_x < 0.0):
        raise ValueError("Fig. 02 formation redshift conversion produced an invalid log10(1+z).")

    positive = initial_mass > 0.0
    if not np.any(positive):
        raise ValueError("Fig. 02 found no positive M_IMBH_init seed masses.")
    positive_indices = np.flatnonzero(positive)
    positive_status = status[positive]
    positive_weights = weights[positive]
    positive_x = formation_x[positive]
    positive_redshift = formation_redshift[positive]
    status_raw_counts = {
        int(code): int(np.count_nonzero(positive_status == code))
        for code in np.unique(positive_status)
    }
    status_effective_counts = {
        int(code): float(np.sum(positive_weights[positive_status == code]))
        for code in np.unique(positive_status)
    }
    display_mask = (positive_x >= FIG02_XLIM_LOG1PZ[0]) & (positive_x <= FIG02_XLIM_LOG1PZ[1])
    outside_low_mask = positive_x < FIG02_XLIM_LOG1PZ[0]
    outside_high_mask = positive_x > FIG02_XLIM_LOG1PZ[1]
    if np.any(display_mask & (outside_low_mask | outside_high_mask)):
        raise ValueError("Fig. 02 display-window event masks overlap unexpectedly.")
    return {
        "positive_indices": positive_indices,
        "M_IMBH_init": initial_mass[positive],
        "formation_time_gyr": formation_time[positive],
        "formation_redshift": positive_redshift,
        "formation_x": positive_x,
        "weights": positive_weights,
        "status": positive_status,
        "halo_id_z0": halo_id[positive],
        "volume_cmpc3": volume_cmpc3,
        "raw_positive_count": int(np.count_nonzero(positive)),
        "effective_positive_count": float(np.sum(positive_weights)),
        "status_raw_counts": status_raw_counts,
        "status_effective_counts": status_effective_counts,
        "display_mask": display_mask,
        "outside_low_mask": outside_low_mask,
        "outside_high_mask": outside_high_mask,
        "display_raw_count": int(np.count_nonzero(display_mask)),
        "display_effective_count": float(np.sum(positive_weights[display_mask])),
        "outside_low_raw_count": int(np.count_nonzero(outside_low_mask)),
        "outside_low_effective_count": float(np.sum(positive_weights[outside_low_mask])),
        "outside_high_raw_count": int(np.count_nonzero(outside_high_mask)),
        "outside_high_effective_count": float(np.sum(positive_weights[outside_high_mask])),
    }
def _plot_values(values):
    out = np.asarray(values, dtype=float).copy()
    out[~np.isfinite(out) | (out <= 0.0)] = np.nan
    return out
def _log10_plot_values(values):
    out = _plot_values(values)
    valid = np.isfinite(out)
    out[valid] = np.log10(out[valid])
    return out

def plot_fig03_bhmfs(bhmf_data, summary_by_z):
    required = [
        "Phi [lgM☉⁻¹Mpc⁻³]", "sigma_Phi_low [lgM☉⁻¹Mpc⁻³]", "sigma_Phi_high [lgM☉⁻¹Mpc⁻³]",
        "Mbh [M☉]", "sigma_Mbh_low", "sigma_Mbh_high", "shape", "label", "z_low", "z_high",
    ]
    missing = [name for name in required if name not in bhmf_data.columns]
    if missing:
        raise ValueError(f"Fig. 03 BHMF table is missing required columns: {missing}")
    x_project, this_work_by_z, inventory = _fig03_project_densities(summary_by_z)
    marker_rows = bhmf_data.copy()
    model_redshifts = np.asarray(sorted(this_work_by_z), dtype=float)
    observation_redshifts = 0.5 * (
        marker_rows["z_low"].to_numpy(dtype=float) + marker_rows["z_high"].to_numpy(dtype=float)
    )
    colour_redshifts = np.unique(np.concatenate((model_redshifts, observation_redshifts)))
    cmap = mpl.cm.jet
    if len(colour_redshifts) == 1:
        norm = mpl.colors.Normalize(vmin=float(colour_redshifts[0]) - 0.5, vmax=float(colour_redshifts[0]) + 0.5)
    else:
        norm = mpl.colors.Normalize(vmin=float(colour_redshifts.min()), vmax=float(colour_redshifts.max()))

    model_plot_values = {
        float(redshift): _log10_plot_values(density)
        for redshift, density in this_work_by_z.items()
    }
    AverageRedshifts = np.sort(summary_by_z.loc[summary_by_z["z_out"].between(3.0, 7.0), "z_out"].unique())
    if len(AverageRedshifts) > 0:
        # Give each saved redshift equal weight in linear density, including zero-count bins.
        # An entirely empty snapshot contributes zeros even when its individual curve is omitted.
        AverageDensities = np.asarray([
            this_work_by_z.get(float(Redshift), np.zeros_like(x_project))
            for Redshift in AverageRedshifts
        ])
        MeanDensity = np.mean(AverageDensities, axis=0)
        ScatterDensity = np.std(AverageDensities, axis=0, ddof=0)
        inventory["average_redshifts"] = AverageRedshifts
        inventory["average_density"] = MeanDensity
        inventory["scatter_density"] = ScatterDensity
    else:
        warnings.warn("Fig. 03 has no saved redshifts in 3 <= z <= 7; the mean BHMF is omitted.")
    y_values = [values[np.isfinite(values)] for values in model_plot_values.values()]
    if len(AverageRedshifts) > 0:
        y_values.append(_log10_plot_values(MeanDensity + ScatterDensity))
    for _, row in marker_rows.iterrows():
        phi = float(row["Phi [lgM☉⁻¹Mpc⁻³]"])
        sigma_low = float(row["sigma_Phi_low [lgM☉⁻¹Mpc⁻³]"])
        sigma_high = float(row["sigma_Phi_high [lgM☉⁻¹Mpc⁻³]"])
        y_values.append(np.asarray([phi, phi + sigma_high], dtype=float))
        if np.isfinite(sigma_low):
            y_values.append(np.asarray([phi - sigma_low], dtype=float))
    finite_y_values = np.concatenate([values[np.isfinite(values)] for values in y_values if len(values) > 0])
    if len(finite_y_values) == 0:
        raise ValueError("Fig. 03 cannot determine finite logarithmic density limits.")
    # This axis stores log10(Phi), so -8 corresponds to a density of 1e-8.
    y_min = -8.0
    y_max = float(np.ceil((np.max(finite_y_values) + 0.25) * 10.0) / 10.0)
    x_min = min(4.2, float(np.min(x_project)))

    fig, ax = plt.subplots(1, 1, constrained_layout=True, dpi=STD_DPI, figsize=(6.8, 5.0))
    plotted_labels = set()
    this_work_label_used = False
    for z_out, density in sorted(this_work_by_z.items()):
        ax.plot(
            x_project,
            model_plot_values[float(z_out)],
            c=cmap(norm(float(z_out))),
            lw=1.5,
            alpha=0.9,
            label="This work" if not this_work_label_used else None,
            zorder=2,
        )
        this_work_label_used = True
    if len(AverageRedshifts) > 0:
        # Clip nonpositive lower bounds to the display floor before taking log10.
        ax.fill_between(
            x_project,
            np.log10(np.maximum(MeanDensity - ScatterDensity, 10.0**y_min)),
            _log10_plot_values(MeanDensity + ScatterDensity),
            where=MeanDensity > 0.0, color="black", alpha=0.16, edgecolor="none", zorder=1,
        )
        ax.plot(
            x_project, _log10_plot_values(MeanDensity), color="black", lw=2.5,
            label=r"Mean $3\leq z\leq 7$ ($\pm1\sigma$)", zorder=4,
        )
    for _, row in marker_rows.iterrows():
        label = str(row["label"])
        marker_label = label if label not in plotted_labels else None
        plotted_labels.add(label)
        x_value = float(np.log10(float(row["Mbh [M☉]"])))
        phi = float(row["Phi [lgM☉⁻¹Mpc⁻³]"])
        sigma_phi_low = float(row["sigma_Phi_low [lgM☉⁻¹Mpc⁻³]"])
        sigma_phi_high = float(row["sigma_Phi_high [lgM☉⁻¹Mpc⁻³]"])
        sigma_mbh_low = float(row["sigma_Mbh_low"])
        sigma_mbh_high = float(row["sigma_Mbh_high"])
        z_mid = 0.5 * (float(row["z_low"]) + float(row["z_high"]))
        colour = cmap(norm(z_mid))
        finite_sigma_phi_low = sigma_phi_low if np.isfinite(sigma_phi_low) else 0.0
        ax.errorbar(
            x_value,
            phi,
            xerr=np.asarray([[sigma_mbh_low], [sigma_mbh_high]], dtype=float),
            yerr=np.asarray([[finite_sigma_phi_low], [sigma_phi_high]], dtype=float),
            fmt=str(row["shape"]),
            ms=6.0,
            color=colour,
            ecolor=colour,
            markerfacecolor=colour,
            markeredgecolor=colour,
            markeredgewidth=0.8,
            elinewidth=0.8,
            capsize=0.0,
            label=marker_label,
            zorder=7,
        )
        if np.isposinf(sigma_phi_low):
            ax.plot([x_value, x_value], [phi, y_min], color=colour, lw=0.8, solid_capstyle="butt", zorder=6)

    colour_bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, aspect=30, pad=0.0)
    colour_bar.set_label(r"Redshift $z$")
    if len(colour_redshifts) == 1:
        colour_bar.set_ticks([float(colour_redshifts[0])])
    ax.set_xlim(x_min, 10.0)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel(r"$\log_{10}(M_{\rm BH}/M_{\odot})$")
    ax.set_ylabel(r"$\log \Phi\ [M_{\odot}^{-1}\,\mathrm{Mpc}^{-3}\,\mathrm{dex}^{-1}]$")
    ax.grid(True, alpha=0.3, linestyle=":", which="both")
    ax.legend(frameon=False, loc="lower left", fontsize=10, ncol=2)
    ax.tick_params(direction="in", right=True, top=True, which="both")
    inventory["model_redshifts"] = model_redshifts
    inventory["observational_redshift_midpoints"] = observation_redshifts
    inventory["colour_redshifts"] = colour_redshifts
    inventory["plot_y_limits"] = (y_min, y_max)
    inventory["infinite_lower_count"] = int(np.count_nonzero(np.isposinf(marker_rows["sigma_Phi_low [lgM☉⁻¹Mpc⁻³]"].to_numpy(dtype=float))))
    return fig, inventory

def plot_fig02_bhseed_history(chen_data, final_gc, volume_cmpc3=BHMF_REFERENCE_VOLUME_CMPC3):
    """Plot the unpartitioned final-GC IMBH-seed formation history."""

    if not isinstance(chen_data, dict) or "by_panel" not in chen_data:
        raise ValueError("Fig. 02 requires the structured output of load_chen2026_fig06_seed_history().")
    for panel in ("a", "d"):
        if panel not in chen_data["by_panel"]:
            raise ValueError(f"Fig. 02 Chen+2026 data is missing panel {panel!r}.")
        missing_roles = [role for role in FIG02_CHEN_CURVE_ROLES if role not in chen_data["by_panel"][panel]]
        if missing_roles:
            raise ValueError(f"Fig. 02 Chen+2026 panel {panel} is missing curve roles: {missing_roles}")

    events = _fig02_project_bhseed_events(final_gc, volume_cmpc3)
    volume_cmpc3 = float(events["volume_cmpc3"])
    display_x = events["formation_x"][events["display_mask"]]
    display_weights = events["weights"][events["display_mask"]]
    if len(display_x) == 0:
        raise ValueError("Fig. 02 has no positive IMBH seeds in the requested 0 <= z <= 50 display range.")

    x_left, x_right = map(float, FIG02_XLIM_LOG1PZ)
    rate_edges = np.arange(x_left, x_right, FIG02_RATE_LOG1PZ_BIN_WIDTH, dtype=float)
    if len(rate_edges) == 0 or not np.isclose(rate_edges[0], x_left, rtol=0.0, atol=1.0e-12):
        raise RuntimeError("Fig. 02 rate grid failed to start at the requested lower x limit.")
    if rate_edges[-1] < x_right - 1.0e-12:
        rate_edges = np.append(rate_edges, x_right)
    else:
        rate_edges[-1] = x_right
    if np.any(np.diff(rate_edges) <= 0.0):
        raise RuntimeError("Fig. 02 rate grid is not strictly increasing.")
    rate_bin_widths = np.diff(rate_edges)
    rate_x = 0.5 * (rate_edges[:-1] + rate_edges[1:])
    weighted_counts, _ = np.histogram(display_x, bins=rate_edges, weights=display_weights)
    raw_counts, _ = np.histogram(display_x, bins=rate_edges)
    if int(np.sum(raw_counts)) != int(events["display_raw_count"]):
        raise ValueError("Fig. 02 rate histogram dropped positive seed events in the display range.")
    rate_density = weighted_counts.astype(float) / (volume_cmpc3 * rate_bin_widths)
    rate_integral = float(np.sum(rate_density * rate_bin_widths))
    expected_rate_integral = float(events["display_effective_count"] / volume_cmpc3)
    if not np.isclose(rate_integral, expected_rate_integral, rtol=1.0e-12, atol=1.0e-15):
        raise ValueError("Fig. 02 weighted rate integral does not equal the displayed effective seed density.")

    # The survival count uses all positive events before the display cut and the
    # strict convention z_form > z, implemented equivalently in x.
    order = np.argsort(events["formation_x"], kind="mergesort")
    sorted_x = events["formation_x"][order]
    sorted_weights = events["weights"][order]
    suffix_weights = np.cumsum(sorted_weights[::-1], dtype=float)[::-1]
    survival_index = np.searchsorted(sorted_x, rate_x, side="right")
    cumulative_density = np.zeros_like(rate_x, dtype=float)
    has_survivors = survival_index < len(sorted_x)
    cumulative_density[has_survivors] = suffix_weights[survival_index[has_survivors]] / volume_cmpc3
    if np.any(~np.isfinite(cumulative_density)) or np.any(cumulative_density < 0.0):
        raise ValueError("Fig. 02 cumulative seed density is not finite and non-negative.")
    if np.any(np.diff(cumulative_density) > 1.0e-12 * max(1.0, float(np.max(cumulative_density)))):
        raise ValueError("Fig. 02 cumulative seed density is not non-increasing with redshift.")

    # Count a seeded GC once, at its first 1 pc sink on any branch.
    ArrivedRows = final_gc.iloc[events["positive_indices"]]
    for Name in ("gc_index_halo", "lookback_time_final_gyr"):
        if Name not in ArrivedRows:
            raise ValueError(f"Fig. 02 first arrivals require {Name}.")
    ArrivalKeys = pd.DataFrame({
        "Halo": events["halo_id_z0"],
        "GC": _integer_values(ArrivedRows["gc_index_halo"], "Fig. 02 arrival GC indices", non_negative=True),
    })
    if ArrivalKeys.duplicated().any():
        raise ValueError("Fig. 02 contains duplicate seed identities.")
    ArrivalMask = np.isin(events["status"], [-1, -2])
    PresentAgeGyr = float(Redshift2CosmicAge(z=0.0, time_unit="Gyr"))
    ArrivalAgeGyr = PresentAgeGyr - pd.to_numeric(
        ArrivedRows["lookback_time_final_gyr"], errors="raise",
    ).to_numpy(dtype=float)[ArrivalMask]
    FormationAgeGyr = events["formation_time_gyr"][ArrivalMask]
    if (
        np.any(~np.isfinite(ArrivalAgeGyr))
        or np.any(ArrivalAgeGyr <= 0.0)
        or np.any(ArrivalAgeGyr > PresentAgeGyr + 1.0e-8)
        or np.any(ArrivalAgeGyr < FormationAgeGyr - 1.0e-8)
    ):
        raise ValueError("Fig. 02 contains invalid or pre-birth first-sink times.")
    ArrivalAgeGyr = np.clip(ArrivalAgeGyr, FormationAgeGyr, PresentAgeGyr)
    ArrivalX = np.log10(1.0 + np.asarray([
        CosmicAge2Redshift(t=float(Age), time_unit="Gyr") for Age in ArrivalAgeGyr
    ], dtype=float))
    ArrivalWeights = events["weights"][ArrivalMask]
    ArrivalCounts = np.histogram(ArrivalX, bins=rate_edges, weights=ArrivalWeights)[0]
    ArrivalRate = ArrivalCounts / (volume_cmpc3 * rate_bin_widths)
    ArrivalCumulative = np.asarray([
        np.sum(ArrivalWeights[ArrivalX > Value]) / volume_cmpc3 for Value in rate_x
    ])
    ArrivalDisplay = (ArrivalX >= x_left) & (ArrivalX <= x_right)
    if not np.isclose(
        np.sum(ArrivalRate * rate_bin_widths),
        np.sum(ArrivalWeights[ArrivalDisplay]) / volume_cmpc3, rtol=1.0e-12, atol=1.0e-15,
    ):
        raise ValueError("Fig. 02 first-arrival density normalization failed.")

    reference_values = {"a": [], "d": []}
    for panel in ("a", "d"):
        for role in FIG02_CHEN_CURVE_ROLES:
            reference_values[panel].append(chen_data["by_panel"][panel][role]["value_mpc3"].to_numpy(dtype=float))
    top_values = np.concatenate(reference_values["a"] + [rate_density[rate_density > 0.0], ArrivalRate[ArrivalRate > 0.0]])
    bottom_values = np.concatenate(reference_values["d"] + [cumulative_density[cumulative_density > 0.0], ArrivalCumulative[ArrivalCumulative > 0.0]])
    if len(top_values) == 0 or len(bottom_values) == 0:
        raise ValueError("Fig. 02 cannot determine finite positive y-axis limits.")
    top_values = top_values[np.isfinite(top_values) & (top_values > 0.0)]
    bottom_values = bottom_values[np.isfinite(bottom_values) & (bottom_values > 0.0)]
    if len(top_values) == 0 or len(bottom_values) == 0:
        raise ValueError("Fig. 02 has no finite positive values for logarithmic axes.")
    top_y_min = 10.0 ** (math.floor(math.log10(float(np.min(top_values)))) - 0.25)
    top_y_max = 10.0 ** (math.ceil(math.log10(float(np.max(top_values)))) + 0.25)
    bottom_y_min = 10.0 ** (math.floor(math.log10(float(np.min(bottom_values)))) - 0.25)
    bottom_y_max = 10.0 ** (math.ceil(math.log10(float(np.max(bottom_values)))) + 0.25)

    fig, axes = plt.subplots(2, 1, sharex=True, constrained_layout=True, dpi=STD_DPI, figsize=FIG02_FIGSIZE)
    axes = np.asarray(axes).reshape(-1)
    for panel, ax, quantity, model_x, model_values in (
        ("a", axes[0], "rate", rate_x, rate_density),
        ("d", axes[1], "cumulative", rate_x, cumulative_density),
    ):
        for role in FIG02_CHEN_CURVE_ROLES:
            curve = chen_data["by_panel"][panel][role]
            x_curve = curve["x_log10_1pz"].to_numpy(dtype=float)
            y_curve = curve["value_mpc3"].to_numpy(dtype=float)
            # Extend only the panel-d plotting arrays with the native endpoint value.
            if panel == "d" and x_curve[0] > x_left:
                x_curve = np.concatenate(([x_left], x_curve))
                y_curve = np.concatenate(([y_curve[0]], y_curve))
            colour = str(curve["colour"].iloc[0])
            linestyle = str(curve["linestyle"].iloc[0])
            ax.plot(x_curve, y_curve, c=colour, ls=linestyle, lw=FIG02_REFERENCE_LINEWIDTH, zorder=3)
        model_plot_values = np.where(model_values > 0.0, model_values, np.nan)
        ax.plot(
            model_x,
            model_plot_values,
            c=FIG02_MODEL_COLOUR,
            lw=FIG02_MODEL_LINEWIDTH,
            drawstyle="steps-mid" if panel == "a" else "default",
            label="_nolegend_",
            zorder=5,
        )
        ArrivalValues = ArrivalRate if panel == "a" else ArrivalCumulative
        ax.plot(model_x, np.where(ArrivalValues > 0.0, ArrivalValues, np.nan),
                color="#e66101", linestyle="--", linewidth=FIG02_MODEL_LINEWIDTH,
                drawstyle="steps-mid" if panel == "a" else "default", zorder=6)
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3, linestyle=":", which="both")
        ax.tick_params(direction="in", right=True, top=True, which="both")
        ax.text(0.965, 0.965, panel, transform=ax.transAxes, ha="right", va="top", fontsize=12, fontweight="bold")

    axes[0].set_ylim(top_y_min, top_y_max)
    axes[1].set_ylim(bottom_y_min, bottom_y_max)
    axes[0].set_ylabel(r"$d n_{\rm seed}/d\log_{10}(1+z)\ [\mathrm{Mpc}^{-3}\,\mathrm{dex}^{-1}]$")
    axes[1].set_ylabel(r"$n_{\rm seed}(>z)\ [\mathrm{Mpc}^{-3}]$")
    axes[1].set_xlabel(r"$\log_{10}(1+z)$")
    axes[0].set_xlim(x_left, x_right)
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xticks(np.arange(0.0, 1.61, 0.2))

    source_handles = {}
    for role in FIG02_CHEN_CURVE_ROLES:
        curve = chen_data["by_panel"]["a"][role]
        source_handles[role] = Line2D(
            [], [], color=str(curve["colour"].iloc[0]), ls=str(curve["linestyle"].iloc[0]),
            lw=FIG02_REFERENCE_LINEWIDTH, label=FIG02_CHEN_CURVE_LABELS[role],
        )
    axes[0].legend(
        handles=[source_handles[role] for role in FIG02_CHEN_CURVE_ROLES[:3]] + [
            Line2D([], [], color="#e66101", ls="--", lw=FIG02_MODEL_LINEWIDTH, label="First arrival at 1 pc"),
        ],
        title="Chen+2026", frameon=False, fontsize=10, title_fontsize=11,
        loc="best", ncol=1, borderaxespad=0.25,
    )
    axes[1].legend(
        handles=[source_handles["popii"], Line2D([], [], color=FIG02_MODEL_COLOUR, lw=FIG02_MODEL_LINEWIDTH, label="This work"),
                 Line2D([], [], color="#e66101", ls="--", lw=FIG02_MODEL_LINEWIDTH, label="First arrival at 1 pc")],
        title="Chen+2026 / model", frameon=False, fontsize=10, title_fontsize=11,
        loc="best", ncol=1, borderaxespad=0.25,
    )

    secondary_axis = axes[0].secondary_xaxis(
        "top",
        functions=(lambda x: np.power(10.0, x) - 1.0, lambda z: np.log10(1.0 + z)),
    )
    secondary_axis.set_xticks([0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    secondary_axis.set_xticklabels(["0", "5", "10", "20", "30", "40", "50"])
    secondary_axis.set_xlabel(r"Redshift $z$")
    secondary_axis.tick_params(direction="in", which="both")

    return fig, {
        **events,
        "rate_x": rate_x,
        "rate_bin_edges": rate_edges,
        "rate_bin_widths": rate_bin_widths,
        "rate_density": rate_density,
        "cumulative_x": rate_x.copy(),
        "cumulative_density": cumulative_density,
        "rate_integral": rate_integral,
        "expected_rate_integral": expected_rate_integral,
        "rate_bin_width": float(FIG02_RATE_LOG1PZ_BIN_WIDTH),
        "cumulative_boundary": "strict z_form > z",
        "arrival_raw_count": int(ArrivalMask.sum()),
        "arrival_effective_count": float(ArrivalWeights.sum()),
        "arrival_x": ArrivalX,
        "arrival_weights": ArrivalWeights,
        "arrival_rate_density": ArrivalRate,
        "arrival_cumulative_density": ArrivalCumulative,
    }

def FirstFig04ThresholdTime(*, MassThreshold, EventTimes, EventMasses, ActiveAtEvents, Episodes, ActiveEdges, GrowthRate):
    """Find the first crossing, preserving both accretion growth and import jumps."""
    if MassThreshold == 0.0:
        Positive = np.flatnonzero(EventMasses > 0.0)
        return float(EventTimes[Positive[0]]) if len(Positive) else np.inf
    Index = int(np.searchsorted(EventMasses, MassThreshold, side="left"))
    JumpTime = float(EventTimes[Index]) if Index < len(EventTimes) else np.inf
    if Index == 0 or EventMasses[Index - 1] <= 0.0 or GrowthRate <= 0.0:
        return JumpTime
    # Before the next sufficient post-event state, growth may cross the threshold.
    NeededActiveTime = ActiveAtEvents[Index - 1] + math.log(MassThreshold / EventMasses[Index - 1]) / GrowthRate
    EpisodeIndex = int(np.searchsorted(ActiveEdges[1:], NeededActiveTime, side="left"))
    if EpisodeIndex == len(Episodes):
        return JumpTime
    GrowthTime = Episodes[EpisodeIndex, 0] + NeededActiveTime - ActiveEdges[EpisodeIndex]
    return min(JumpTime, float(GrowthTime))

def BuildFig04BinnedDensity(*, OutDir, Data, Metadata, VolumeContext, EpisodesByHalo, SnapshotRedshifts):
    """Integrate active, luminosity-selected MPB contributions over redshift shells."""
    # Reuse the validated event reconstruction for nearby native snapshots in Fig. 05.
    SnapshotData = Data.drop_duplicates("halo_id_z0")[["halo_id_z0", "volume_weight_tng50"]].merge(
        pd.DataFrame({"redshift": SnapshotRedshifts}), how="cross",
    )
    SnapshotData["central_bh_mass_final_msun"] = 0.0
    SnapshotData["OpenFuelingWindow"] = False
    SnapshotTimes = np.asarray([Redshift2CosmicAge(z=float(Z), time_unit="Gyr") for Z in SnapshotRedshifts])
    Events = pd.read_csv(Path(OutDir) / "central_events.csv", dtype={"halo_id_z0": str})
    Required = ["halo_id_z0", "t_cosmic_gyr", "M_SMBH_current"]
    if not set(Required).issubset(Events.columns):
        raise ValueError("Fig. 04 requires central_events.csv with post-event BH states.")
    Events["halo_id_z0"] = _integer_values(Events["halo_id_z0"], "Fig. 04 event halo IDs", non_negative=True)
    for Name in Required[1:]:
        Events[Name] = pd.to_numeric(Events[Name], errors="raise")
    if (
        not np.isfinite(Events[Required[1:]].to_numpy(dtype=float)).all()
        or (Events[Required[1:]] < 0.0).any().any()
        or not set(Events["halo_id_z0"]).issubset(set(Data["halo_id_z0"]))
    ):
        raise ValueError("Fig. 04 has invalid or unmatched central events.")
    FinalZ = float(Metadata["final_redshift"])
    FinalTime = float(Redshift2CosmicAge(z=FinalZ, time_unit="Gyr"))
    EddingtonRatio = float(Metadata["Eddington"])
    Efficiency = float(Metadata.get("Eddington_varepsilon", Eddington_varepsilon))
    if not np.isfinite(Efficiency) or not 0.0 < Efficiency < 1.0:
        raise ValueError("Fig. 04 requires a radiative efficiency between zero and one.")
    GrowthRate = EddingtonRatio / (
        Eddington_time_Gyr * Efficiency / (1.0 - Efficiency)
        / (Eddington_varepsilon / (1.0 - Eddington_varepsilon))
    )
    # Standard unit-z bins; clip the lowest edge at the actual run termination.
    BinEdges = np.r_[FinalZ, np.arange(math.floor(FinalZ) + 0.5, float(Data["redshift"].max()) + 0.51, 1.0)]
    BinEdges = np.unique(BinEdges[BinEdges >= FinalZ])
    if len(BinEdges) < 2:
        raise ValueError("Fig. 04 needs a nonempty redshift interval above final_redshift.")
    Requests = []
    for Series, LogLMin in [("all", -np.inf), ("L44", 44.0), ("L45", 45.0)]:
        for LowZ, HighZ in zip(BinEdges[:-1], BinEdges[1:]):
            Requests.append({
                "Series": Series, "RedshiftLow": LowZ, "RedshiftHigh": HighZ,
                "redshift": 0.5 * (LowZ + HighZ), "LogLMin": LogLMin, "LogLMax": np.inf,
                "NumberDensityCMpc3": 0.0,
            })
    Observed = pd.read_csv(DATA_ROOT / "AGN_LF/Akins+2025/COSMOS-Web_LRDs_bol_LF.dat", sep=r"\s+")
    Centers = pd.to_numeric(Observed["logLbol"], errors="raise").to_numpy(dtype=float)
    if len(Centers) < 2 or not np.isfinite(Centers).all() or np.any(np.diff(Centers) <= 0.0):
        raise ValueError("Fig. 04 requires an increasing finite LF luminosity grid.")
    BinWidth = float(Centers[1] - Centers[0])
    if not np.allclose(np.diff(Centers), BinWidth, rtol=0.0, atol=1.0e-8):
        raise ValueError("Fig. 04 requires regular observed luminosity bins.")
    for LowZ, HighZ in [(5.0, 7.0), (7.0, 9.0)]:
        if LowZ < BinEdges[0] or HighZ > BinEdges[-1]:
            print(f"Fig. 04 omits the full Akins interval {LowZ:g}<z<{HighZ:g}: outside model display support.")
            continue
        Values = Observed[[f"logphi_z{LowZ:g}-{HighZ:g}_{Name}" for Name in ["med", "l68", "u68"]]].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
        Keep = np.isfinite(Values).all(axis=1) & np.all(Values != -99.0, axis=1)
        if not Keep.any() or not np.allclose(np.diff(Centers[Keep]), BinWidth, rtol=0.0, atol=1.0e-8):
            raise ValueError("Fig. 04 needs contiguous valid Akins LF bins.")
        Values = Values[Keep]
        if np.any(Values[:, 1] > Values[:, 0]) or np.any(Values[:, 2] < Values[:, 0]):
            raise ValueError("Fig. 04 has inconsistent observed LF envelopes.")
        Requests.append({
            "Series": "Akins", "RedshiftLow": LowZ, "RedshiftHigh": HighZ,
            "redshift": 0.5 * (LowZ + HighZ),
            "LogLMin": float(Centers[Keep][0] - 0.5 * BinWidth),
            "LogLMax": float(Centers[Keep][-1] + 0.5 * BinWidth),
            "NumberDensityCMpc3": 0.0,
            "ObservedDensityCMpc3": float(np.sum(10.0 ** Values[:, 0]) * BinWidth),
            "ObservedEnvelopeLowCMpc3": float(np.sum(10.0 ** Values[:, 1]) * BinWidth),
            "ObservedEnvelopeHighCMpc3": float(np.sum(10.0 ** Values[:, 2]) * BinWidth),
        })
    # Relative shell volumes only: distance normalization cancels in each ratio.
    GridZ = np.linspace(0.0, BinEdges[-1], 32769)
    InverseExpansion = 1.0 / np.sqrt(Omega_m0 * (1.0 + GridZ) ** 3 + Omega_Lambda0)
    Distance = np.r_[0.0, np.cumsum(np.diff(GridZ) * (InverseExpansion[:-1] + InverseExpansion[1:]) / 2.0)]
    GridTime = np.asarray([Redshift2CosmicAge(z=float(Z), time_unit="Gyr") for Z in GridZ])[::-1]
    ShellAtTime = Distance[::-1] ** 3
    EventGroups = {int(HaloId): Group for HaloId, Group in Events.groupby("halo_id_z0", sort=False)}
    for HaloId, Group in Data.groupby("halo_id_z0"):
        Episodes = np.asarray(EpisodesByHalo[int(HaloId)], dtype=float).reshape(-1, 2)
        SnapshotMask = SnapshotData["halo_id_z0"].eq(HaloId)
        SnapshotInWindow = np.zeros(len(SnapshotTimes), dtype=bool)
        for StartGyr, EndGyr in Episodes:
            SnapshotInWindow |= (SnapshotTimes >= StartGyr) & (SnapshotTimes < EndGyr)
        SnapshotData.loc[SnapshotMask, "OpenFuelingWindow"] = SnapshotInWindow
        Records = EventGroups.get(int(HaloId))
        if Records is None or Records.empty:
            if Group["PositiveCentralBH"].any():
                raise ValueError(f"Fig. 04 is missing positive-center events for halo {HaloId}.")
            continue
        EventTimes = Records["t_cosmic_gyr"].to_numpy(dtype=float)
        EventMasses = Records["M_SMBH_current"].to_numpy(dtype=float)
        # CSV order is the exported post-event order; the last tied row wins.
        if np.any(np.diff(EventTimes) < 0.0) or np.any(np.diff(EventMasses) < 0.0) or EventTimes[-1] > FinalTime + 1.0e-10:
            raise ValueError(f"Fig. 04 has inconsistent event history for halo {HaloId}.")
        if len(Episodes):
            ActiveEdges = np.r_[0.0, np.cumsum(Episodes[:, 1] - Episodes[:, 0])]
            ActiveCoordinates = np.column_stack([ActiveEdges[:-1], ActiveEdges[1:]]).ravel()
            ActiveAtEvents = np.interp(EventTimes, Episodes.ravel(), ActiveCoordinates)
        else:
            ActiveEdges = np.array([0.0])
            ActiveAtEvents = np.zeros(len(EventTimes))
        Times = np.concatenate((
            np.asarray([Redshift2CosmicAge(z=float(Z), time_unit="Gyr") for Z in Group["redshift"]]),
            SnapshotTimes,
        ))
        Latest = np.searchsorted(EventTimes, Times + 1.0e-10, side="right") - 1
        Reconstructed = np.zeros(len(Times))
        Valid = Latest >= 0
        ActiveAtTimes = np.interp(Times, Episodes.ravel(), ActiveCoordinates) if len(Episodes) else np.zeros(len(Times))
        Reconstructed[Valid] = EventMasses[Latest[Valid]] * np.exp(GrowthRate * np.maximum(0.0, ActiveAtTimes[Valid] - ActiveAtEvents[Latest[Valid]]))
        if not np.allclose(Reconstructed[:len(Group)], Group["central_bh_mass_final_msun"].to_numpy(dtype=float), rtol=1.0e-6, atol=1.0e-6):
            raise ValueError(f"Fig. 04 event/window reconstruction disagrees with saved masses for halo {HaloId}.")
        SnapshotData.loc[SnapshotMask, "central_bh_mass_final_msun"] = Reconstructed[len(Group):]
        if EddingtonRatio == 0.0 or not len(Episodes):
            continue
        Weight = float(Group["volume_weight_tng50"].iloc[0])
        if not np.allclose(Group["volume_weight_tng50"], Weight, rtol=0.0, atol=0.0):
            raise ValueError(f"Fig. 04 has inconsistent parent volume weights for halo {HaloId}.")
        Crossings = {}
        for LogL in {-np.inf, np.inf} | {Request[Name] for Request in Requests for Name in ["LogLMin", "LogLMax"]}:
            Crossings[LogL] = FirstFig04ThresholdTime(
                MassThreshold=0.0 if LogL == -np.inf else 10.0 ** LogL / (1.26e38 * EddingtonRatio),
                EventTimes=EventTimes, EventMasses=EventMasses, ActiveAtEvents=ActiveAtEvents,
                Episodes=Episodes, ActiveEdges=ActiveEdges, GrowthRate=GrowthRate,
            ) if LogL != np.inf else np.inf
        for Request in Requests:
            Left = np.maximum(Episodes[:, 0], max(
                Redshift2CosmicAge(z=float(Request["RedshiftHigh"]), time_unit="Gyr"), Crossings[Request["LogLMin"]],
            ))
            Right = np.minimum(Episodes[:, 1], min(
                Redshift2CosmicAge(z=float(Request["RedshiftLow"]), time_unit="Gyr"), Crossings[Request["LogLMax"]],
            ))
            Keep = Right > Left
            Shell = np.interp(Left[Keep], GridTime, ShellAtTime) - np.interp(Right[Keep], GridTime, ShellAtTime)
            ShellVolume = np.interp(Request["RedshiftHigh"], GridZ, Distance ** 3) - np.interp(Request["RedshiftLow"], GridZ, Distance ** 3)
            Request["NumberDensityCMpc3"] += Weight * float(Shell.sum()) / (float(VolumeContext["volume_tng50_cmpc3"]) * ShellVolume)
    return pd.DataFrame(Requests), SnapshotData

def BuildFig04AccretingBHDensity(*, OutDir, SummaryByZ, Metadata, VolumeContext):
    """Keep snapshot rows for Fig. 05 and integrate shell averages for Fig. 04."""
    if Metadata.get("accretion_mode") != "episodic":
        raise ValueError("Fig. 04 requires episodic accretion metadata.")
    EddingtonRatio = check_finite_non_negative(Metadata["Eddington"], name="Fig. 04 Eddington ratio")
    DurationMyr = check_finite_positive(Metadata["accretion_duration_myr"], name="Fig. 04 accretion episode duration [Myr]")
    VolumeCMpc3 = check_finite_positive(VolumeContext["volume_tng50_cmpc3"], name="Fig. 04 TNG50 volume")
    Data = SummaryByZ[["halo_id_z0", "redshift", "central_bh_mass_final_msun", "volume_weight_tng50"]].copy()
    if Data.empty or Data.duplicated(["halo_id_z0", "redshift"]).any():
        raise ValueError("Fig. 04 needs nonempty, unique halo/redshift records.")
    if (
        not np.isfinite(Data[["redshift", "central_bh_mass_final_msun", "volume_weight_tng50"]].to_numpy(dtype=float)).all()
        or (Data["redshift"] < 0.0).any()
        or (Data["central_bh_mass_final_msun"] < 0.0).any()
        or (Data["volume_weight_tng50"] <= 0.0).any()
    ):
        raise ValueError("Fig. 04 received invalid redshifts, central masses, or volume weights.")
    TreeNames = VolumeContext["lookup"].set_index("halo_id_z0")["fixed_tree_basename"]
    if not TreeNames.index.is_unique:
        raise ValueError("Fig. 04 lookup contains duplicate parent halo IDs.")
    FinalTimeGyr = float(Redshift2CosmicAge(z=float(Metadata["final_redshift"]), time_unit="Gyr"))
    Data["OpenFuelingWindow"] = False
    EpisodesByHalo = {}
    SnapshotRedshifts = set()
    for HaloId, Group in Data.groupby("halo_id_z0"):
        # Full exact-ID rows retain the first progenitors, including triggers without GC draws.
        TreeRows = read_haloevo_mpb(Path(Metadata["tree_dir"]) / TreeNames.loc[HaloId], KeepTreeIds=True)
        SnapshotRedshifts.update(np.asarray(TreeRows[:, 5], dtype=float))
        Episodes = BuildAccretionEpisodes(
            TreeRows=TreeRows,
            BranchId=fixed_tree_mpb_branch_id(TreeRows[:, 0], TreeRows[:, 3]),
            P3=float(Metadata["p3"]),
            FinalTimeGyr=FinalTimeGyr, DurationMyr=DurationMyr,
        )
        EpisodesByHalo[int(HaloId)] = Episodes
        TimesGyr = np.asarray([Redshift2CosmicAge(z=float(Redshift), time_unit="Gyr") for Redshift in Group["redshift"]])
        InWindow = np.zeros(len(Group), dtype=bool)
        for StartGyr, EndGyr in Episodes:
            # Half-open windows count overlaps once and exclude the instant fueling ends.
            InWindow |= (TimesGyr >= StartGyr) & (TimesGyr < EndGyr)
        Data.loc[Group.index, "OpenFuelingWindow"] = InWindow
    Data["PositiveCentralBH"] = Data["central_bh_mass_final_msun"] > 0.0
    Data["ActiveCentralBH"] = Data["OpenFuelingWindow"] & Data["PositiveCentralBH"] & (EddingtonRatio > 0.0)
    Data["ActiveWeight"] = np.where(Data["ActiveCentralBH"], Data["volume_weight_tng50"], 0.0)
    SnapshotRedshifts = sorted(
        Z for Z in SnapshotRedshifts
        if max(2.0, float(Data["redshift"].min())) <= Z <= min(10.0, float(Data["redshift"].max()))
        and not np.isclose(Z, Data["redshift"].unique(), rtol=0.0, atol=1.0e-6).any()
    )
    Inventory, SnapshotData = BuildFig04BinnedDensity(
        OutDir=OutDir, Data=Data, Metadata=Metadata,
        VolumeContext=VolumeContext, EpisodesByHalo=EpisodesByHalo, SnapshotRedshifts=SnapshotRedshifts,
    )
    SnapshotData["PositiveCentralBH"] = SnapshotData["central_bh_mass_final_msun"] > 0.0
    SnapshotData["ActiveCentralBH"] = SnapshotData["OpenFuelingWindow"] & SnapshotData["PositiveCentralBH"] & (EddingtonRatio > 0.0)
    SnapshotData["ActiveWeight"] = np.where(SnapshotData["ActiveCentralBH"], SnapshotData["volume_weight_tng50"], 0.0)
    return Inventory, pd.concat([Data, SnapshotData], ignore_index=True)

def PlotFig04AccretingBHDensity(*, Inventory):
    """Show volume-averaged activity above the displayed density floor."""
    LRD = pd.read_csv(DATA_ROOT / "LRDdensity.csv")
    Names = [
        "x_value [dimensionless]", "x_lower_bound [dimensionless]", "x_upper_bound [dimensionless]",
        "y_value [Mpc^-3]", "y_lower_bound [Mpc^-3]", "y_upper_bound [Mpc^-3]",
    ]
    if not set(Names + ["colour", "shape", "label", "SciX"]).issubset(LRD.columns):
        raise ValueError("LRDdensity.csv has an unexpected schema.")
    Values = LRD[Names].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if np.any(~np.isfinite(Values)) or np.any(Values < 0.0) or np.any(Values[:, 3] <= 0.0):
        raise ValueError("LRD density coordinates must be finite and nonnegative, with positive densities.")
    Markers = {
        "filled circle": "o", "filled triangle up": "^", "cross": "x",
        "filled hexagon": "h", "filled pentagon": "p", "filled square": "s",
        "filled plus": "P", "filled diamond": "D", "filled triangle down": "v",
    }
    if not set(LRD["shape"]).issubset(Markers):
        raise ValueError("Unknown LRD marker shape.")
    Fig, Ax = plt.subplots(figsize=(12.0, 8.0))
    for Series, Color, Label in [
        ("all", "0.5", "All active MPB centers"),
        ("L44", "#6a3d9a", r"Active MPBs, $L_{\rm bol}\geq10^{44}$ erg/s"),
        ("L45", "#1b9e77", r"Active MPBs, $L_{\rm bol}\geq10^{45}$ erg/s"),
    ]:
        Curve = Inventory.loc[Inventory["Series"].eq(Series)].sort_values("RedshiftLow")
        if not Curve.empty:
            Ax.stairs(
                Curve["NumberDensityCMpc3"].to_numpy(dtype=float),
                np.r_[Curve["RedshiftLow"].to_numpy(dtype=float), float(Curve["RedshiftHigh"].iloc[-1])],
                color=Color, linewidth=1.8, label=Label,
            )
    Seen = set()
    for Row, (X, XLow, XHigh, Y, YLow, YHigh) in zip(LRD.itertuples(index=False), Values):
        Label = str(getattr(Row, "label"))
        Color = str(getattr(Row, "colour"))
        Marker = Markers[str(getattr(Row, "shape"))]
        XError = None
        if XLow != 0.0 or XHigh != 0.0:
            if not XLow <= X <= XHigh:
                raise ValueError(f"Invalid redshift interval for {Label}.")
            XError = np.asarray([[X - XLow], [XHigh - X]])
        LowerLimit = "[lower limit]" in Label
        UpperLimit = "[upper limit]" in Label
        YError = None
        if LowerLimit or UpperLimit:
            YError = np.asarray([[0.35 * Y], [0.35 * Y]])
        elif YLow != 0.0 or YHigh != 0.0:
            if not YLow <= Y <= YHigh:
                raise ValueError(f"Invalid density interval for {Label}.")
            YError = np.asarray([[Y - YLow], [YHigh - Y]])
        Ax.errorbar(
            [X], [Y], xerr=XError, yerr=YError, fmt=Marker, color=Color,
            markersize=4.0, elinewidth=0.7, capsize=1.5,
            lolims=LowerLimit, uplims=UpperLimit,
            label=Label if Label not in Seen else "_nolegend_",
        )
        Seen.add(Label)
    # The positive display floor clips zeros without changing the density inventory.
    Ax.set_yscale("log")
    Ax.set_ylim(bottom=1.0e-8)
    Ax.set_xlim(0.0, max(float(Values[:, 2].max()), float(Values[:, 0].max()), float(Inventory["RedshiftHigh"].max())) + 0.25)
    Ax.set_xlabel(r"Redshift $z$")
    Ax.set_ylabel(r"Number density $[{\rm cMpc}^{-3}]$")
    Ax.set_title("Volume-averaged selected-MPB activity")
    Ax.text(0.02, 0.98, "Luminosity cuts only; observed LRD selections differ", transform=Ax.transAxes, va="top", fontsize=11)
    Ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.85, fontsize=9)
    Fig.tight_layout()
    return Fig

def PlotFig08ResolutionBirthHalo(*, OutDir, FinalGC, Lookup):
    Paths = sorted(Path(OutDir).glob("allcat_s-*.txt"))
    if len(Paths) != 1:
        raise ValueError(f"Fig. 08 requires exactly one allcat_s-*.txt in {OutDir}.")
    Formed = _read_headered_whitespace_table(Paths[0])
    for Name in ("hid_z0", "logMh_form", "logM_form"):
        if Name not in Formed:
            raise ValueError(f"Fig. 08 allcat is missing {Name}.")
    for Name in ("halo_id_z0", "gc_index_halo", "status", "M_IMBH_init", "M_GC_final", "m_init_msun"):
        if Name not in FinalGC:
            raise ValueError(f"Fig. 08 finalGCs is missing {Name}.")
    if len(Formed) != len(FinalGC):
        raise ValueError("Fig. 08 allcat and finalGCs have different row counts.")

    HaloIds = _integer_values(Formed["hid_z0"], "Fig. 08 allcat halo IDs", non_negative=True)
    FinalIds = _integer_values(FinalGC["halo_id_z0"], "Fig. 08 final halo IDs", non_negative=True)
    ExpectedIndex = pd.Series(HaloIds).groupby(HaloIds, sort=False).cumcount().to_numpy(dtype=np.int64) + 1
    FinalIndex = _integer_values(FinalGC["gc_index_halo"], "Fig. 08 GC index", non_negative=True)
    if not np.array_equal(HaloIds, FinalIds) or not np.array_equal(ExpectedIndex, FinalIndex):
        raise ValueError("Fig. 08 finalGCs/allcat row or GC index mismatch.")

    def Numeric(*, Table, Name):
        Values = pd.to_numeric(Table[Name], errors="raise").to_numpy(dtype=float)
        if np.any(~np.isfinite(Values)):
            raise ValueError(f"Fig. 08 has non-finite {Name}.")
        return Values

    BirthMass = 10.0 ** Numeric(Table=Formed, Name="logMh_form")
    InitialGC = 10.0 ** Numeric(Table=Formed, Name="logM_form")
    if np.any(BirthMass <= 0.0) or np.any(InitialGC <= 0.0):
        raise ValueError("Fig. 08 requires positive birth-halo and GC masses.")
    if not np.allclose(InitialGC, Numeric(Table=FinalGC, Name="m_init_msun"), rtol=1.0e-6, atol=0.0):
        raise ValueError("Fig. 08 initial GC masses disagree between output tables.")
    InitialIMBH = Numeric(Table=FinalGC, Name="M_IMBH_init")
    FinalStars = Numeric(Table=FinalGC, Name="M_GC_final")
    if np.any(InitialIMBH < 0.0) or np.any(FinalStars < 0.0):
        raise ValueError("Fig. 08 requires nonnegative final-stellar and seed masses.")
    Status = _integer_values(FinalGC["status"], "Fig. 08 status")
    if np.any(~np.isin(Status, [-2, -1, 0, 1, 2])):
        raise ValueError("Fig. 08 has invalid GC status codes.")

    Suite = pd.Series(HaloIds).map(Lookup.set_index("halo_id_z0")["simulation_key"])
    if Suite.isna().any():
        raise ValueError("Fig. 08 missing TNG suite provenance for some halos.")
    Suite = Suite.to_numpy(dtype=str)
    Channels = (
        ("Initial GC mass", InitialGC, "#555555"),
        ("Delivered IMBH seed mass", np.where(np.isin(Status, [-1, -2]), InitialIMBH, 0.0), "#bd3d42"),
        ("Sink-delivered stars (lower bound)", np.where(Status == -1, FinalStars, 0.0), "#287aa1"),
    )
    Specs = (
        ("tng50_1_dark", "TNG50-1-Dark", 5.384e5),
        ("tng100_1_dark", "TNG100-1-Dark", 8.857e6),
    )
    Grid = np.linspace(6.0, 14.0, 161)
    ThresholdMass = 10.0 ** Grid
    Fig, Axes = plt.subplots(1, 2, figsize=(11.0, 6.0), sharey=True)
    Diagnostics = {}
    for Ax, (Key, Label, ParticleMass) in zip(Axes, Specs):
        Mask = Suite == Key
        Ax.set_title(Label)
        for ChannelLabel, Weights, Color in Channels:
            Mass = BirthMass[Mask]
            Weight = Weights[Mask]
            Total = float(np.sum(Weight))
            if Total <= 0.0:
                Diagnostics[(Key, ChannelLabel)] = None
                continue
            Order = np.argsort(Mass)
            SortedMass = Mass[Order]
            Cumulative = np.r_[0.0, np.cumsum(Weight[Order], dtype=float)]
            Position = np.searchsorted(SortedMass, ThresholdMass, side="left")
            Fraction = np.clip((Total - Cumulative[Position]) / Total, 0.0, 1.0)
            Ax.plot(Grid, Fraction, lw=2.0, color=Color, label=ChannelLabel)
            Diagnostics[(Key, ChannelLabel)] = {
                Count: float(np.sum(Weight[Mass >= Count * ParticleMass]) / Total)
                for Count in (100, 500)
            }
        for Count, LineStyle in ((100, ":"), (500, "--")):
            Ax.axvline(np.log10(Count * ParticleMass), color="black", ls=LineStyle,
                       lw=1.0, label=f"{Count} DM particles")
        Ax.set_xlim(6.0, 14.0)
        Ax.set_ylim(0.0, 1.02)
        Ax.set_xlabel(r"$\log_{10}(M_{\rm h,form}/M_\odot)$")
        Ax.grid(alpha=0.15)
    Axes[0].set_ylabel(r"Fraction from birth halos with $M_{\rm h}\geq M$")
    Axes[0].legend(loc="best", fontsize=11)
    Fig.tight_layout()
    return Fig, Diagnostics

# MAIN FUNCTION
def _save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=STD_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


parser = argparse.ArgumentParser(description="Plot Kong & Li 2026 suite a (MBH--stellar-mass, seed-history, BHMF, accreting central-BH density, first nuclear arrivals, AGN LF, BH-stellar growth paths, seed-birth atlas, and birth-halo resolution) from one High-z SMBH Seeds output directory.")
parser.add_argument("--out_dir", type=Path, required=True, help="Model output directory.")
parser.add_argument("--plot-dir", type=Path, default=None, help="Output plot directory. Default: <out_dir>/_plots_Kong&Li2026a.")
parser.add_argument("--mass-bin-width-dex", type=float, default=0.5, help="Log10 stellar-mass bin width for suite-a Fig. 01.")
args = parser.parse_args()

out_dir = args.out_dir.resolve()
plot_dir = args.plot_dir.resolve() if args.plot_dir is not None else out_dir / "_plots_Kong&Li2026a"
plot_dir.mkdir(parents=True, exist_ok=True)

metadata = load_run_metadata(out_dir)
FinalZ = check_finite_non_negative(metadata.get("final_redshift", 0.0), name="Run final redshift")
if "N_S" not in metadata:
    raise ValueError(f"run_metadata.json is missing required N_S: {out_dir / 'run_metadata.json'}")
n_s = float(metadata["N_S"])
if not np.isfinite(n_s) or n_s <= 0.0:
    raise ValueError(f"run_metadata N_S must be finite and positive, got {metadata['N_S']!r}.")
summary_by_z = load_halo_summary_by_z(out_dir)
final_gc = load_final_gc(out_dir)
summary_by_z, final_gc, tng_volume_context = attach_tng_volume_weights(out_dir=out_dir, summary_by_z=summary_by_z, final_gc=final_gc, Metadata=metadata)
_set_tng_volume_context(tng_volume_context)
print(
    f"TNG volume normalisation: catalogue={tng_volume_context['catalogue_root']}, "
    f"manifest_counts={tng_volume_context['manifest_counts']}, "
    f"output_counts={tng_volume_context['output_counts']}, "
    f"V_TNG50={tng_volume_context['volume_tng50_cmpc3']:.12g} cMpc^3, "
    f"V_TNG100={tng_volume_context['volume_tng100_cmpc3']:.12g} cMpc^3, "
    f"w100={tng_volume_context['tng100_weight']:.12g}."
)

observations = load_mbh_mstar_observations()
fig01 = plot_fig01_mbh_mstar(summary_by_z=summary_by_z, observations=observations, mass_bin_width_dex=float(args.mass_bin_width_dex))
_save_figure(fig01, plot_dir / FIGURE_01_FILENAME)

if np.log10(1.0 + FinalZ) >= FIG02_XLIM_LOG1PZ[1]:
    print("Fig. 02 skipped: final_z lies outside its seed-history display interval.")
else:
    chen_fig02_data = load_chen2026_fig06_seed_history()
    fig02, inventory02 = plot_fig02_bhseed_history(
        chen_fig02_data,
        final_gc,
        volume_cmpc3=tng_volume_context["volume_tng50_cmpc3"],
    )
    status_inventory02 = ", ".join(
        f"status {int(status)}: raw={int(inventory02['status_raw_counts'][status])}, "
        f"effective={float(inventory02['status_effective_counts'][status]):.6g}"
        for status in sorted(inventory02["status_raw_counts"])
    )
    print(
        f"Fig. 02 This work positive IMBH-seed inventory: raw={int(inventory02['raw_positive_count'])}, "
        f"effective={float(inventory02['effective_positive_count']):.12g}; {status_inventory02}."
    )
    print(
        f"Fig. 02 display z range={FIG02_DISPLAY_REDSHIFT_RANGE[0]:g}--{FIG02_DISPLAY_REDSHIFT_RANGE[1]:g}: "
        f"raw={int(inventory02['display_raw_count'])}, effective={float(inventory02['display_effective_count']):.12g}; "
        f"outside low-z raw/effective={int(inventory02['outside_low_raw_count'])}/{float(inventory02['outside_low_effective_count']):.12g}, "
        f"outside high-z raw/effective={int(inventory02['outside_high_raw_count'])}/{float(inventory02['outside_high_effective_count']):.12g}; "
        f"unsmoothed Δlog10(1+z)={FIG02_RATE_LOG1PZ_BIN_WIDTH:g}."
    )
    native_first_d = ", ".join(
        f"{role}: x={float(chen_fig02_data['by_panel']['d'][role]['x_log10_1pz'].iloc[0]):.12g}, "
        f"y={float(chen_fig02_data['by_panel']['d'][role]['value_mpc3'].iloc[0]):.12g}"
        for role in FIG02_CHEN_CURVE_ROLES
    )
    print(
        f"Fig. 02 cumulative model grid/value summary: N={len(inventory02['cumulative_x'])}, "
        f"x={float(inventory02['cumulative_x'][0]):.12g}--{float(inventory02['cumulative_x'][-1]):.12g}, "
        f"n={float(inventory02['cumulative_density'][0]):.12g}--{float(inventory02['cumulative_density'][-1]):.12g}, "
        f"boundary={inventory02['cumulative_boundary']}; "
        f"Chen+2026 panel d native first points [{native_first_d}], "
        "endpoint-constant plotting extension to x=0; native CSV values unchanged."
    )
    if FinalZ > 0.0:
        # Counts remain valid at z >= final_z; hide the unevolved interval.
        for Ax02 in fig02.axes[:2]:
            Ax02.set_xlim(left=np.log10(1.0 + FinalZ))
    _save_figure(fig02, plot_dir / FIGURE_02_FILENAME)

bhmf_data = load_bhmf_data()
fig03, inventory03 = plot_fig03_bhmfs(bhmf_data, summary_by_z)
counts03 = ", ".join(f"z={z:.6g}: {n}" for z, n in sorted(inventory03["this_work_by_z"].items()))
effective_counts03 = ", ".join(f"z={z:.6g}: {n:.6g}" for z, n in sorted(inventory03["this_work_effective_by_z"].items()))
invalid_counts03 = ", ".join(f"z={z:.6g}: {n}" for z, n in sorted(inventory03["invalid_mass_by_z"].items()) if n > 0)
out_of_range_counts03 = ", ".join(
    f"z={z:.6g}: raw={inventory03['out_of_range_raw_by_z'][z]}, effective={inventory03['out_of_range_effective_by_z'][z]:.6g}"
    for z in sorted(inventory03["out_of_range_raw_by_z"])
    if inventory03["out_of_range_raw_by_z"][z] > 0
)
summary_z_values03 = pd.to_numeric(summary_by_z["z_out"], errors="coerce").to_numpy(dtype=float)
low_redshifts03 = np.sort(np.unique(summary_z_values03[summary_z_values03 < Fig03MinModelRedshift]))
omitted_no_positive03 = ", ".join(f"{float(z):.6g}" for z in inventory03["omitted_no_positive_redshifts"])
omitted_no_visible03 = ", ".join(f"{float(z):.6g}" for z in inventory03["omitted_no_visible_density_redshifts"])
print(f"Fig. 03 excluded model output redshifts z<{Fig03MinModelRedshift:g}: [{', '.join(f'{float(z):.6g}' for z in low_redshifts03)}].")
print(f"Fig. 03 This work positive-BH inventory: {counts03}.")
print(f"Fig. 03 This work effective inventory: {effective_counts03}.")
print(f"Fig. 03 invalid M_SMBH_final rows omitted: [{invalid_counts03}].")
print(f"Fig. 03 positive masses outside plotted mass range: [{out_of_range_counts03}].")
print(f"Fig. 03 omitted redshifts with no positive mass: [{omitted_no_positive03}].")
print(f"Fig. 03 omitted redshifts with no visible density: [{omitted_no_visible03}].")
_save_figure(fig03, plot_dir / FIGURE_03_FILENAME)

if metadata.get("accretion_mode") == "episodic":
    Inventory04, ActiveCentralBHRows = BuildFig04AccretingBHDensity(
        OutDir=out_dir, SummaryByZ=summary_by_z, Metadata=metadata, VolumeContext=tng_volume_context,
    )
    Fig04 = PlotFig04AccretingBHDensity(Inventory=Inventory04)
    for Row04 in Inventory04.itertuples(index=False):
        print(
            f"Fig. 04 {Row04.Series}, {Row04.RedshiftLow:g}<z<{Row04.RedshiftHigh:g}: "
            f"logL=[{Row04.LogLMin:g}, {Row04.LogLMax:g}), "
            f"volume-averaged selected-MPB contribution={Row04.NumberDensityCMpc3:.12g} cMpc^-3."
        )
    _save_figure(Fig04, plot_dir / FIGURE_04_FILENAME)
else:
    print("Fig. 04 skipped: episodic accretion metadata is required.")
    ActiveCentralBHRows = summary_by_z[[
        "halo_id_z0", "redshift", "central_bh_mass_final_msun", "volume_weight_tng50",
    ]].copy()
    ActiveCentralBHRows["ActiveCentralBH"] = (
        ActiveCentralBHRows["central_bh_mass_final_msun"].gt(0.0)
        & (check_finite_non_negative(metadata["Eddington"], name="Model Eddington ratio") > 0.0)
    )

# LUMINOSITY, BH-STELLAR GROWTH PATHS, AND SEED-BIRTH ATLAS
# Reuse the weighted tables and output directory already loaded above.
def PlotFig05AGNBolometricLF(*, ActiveRows, Metadata, VolumeCMpc3, PlotDir):
    """Compare the activity-selected MPB sample with the compiled published AGN LFs."""
    if not np.isfinite(VolumeCMpc3) or VolumeCMpc3 <= 0.0:
        raise ValueError("Fig. 05 requires a positive reference volume.")
    EddingtonRatio = check_finite_non_negative(Metadata["Eddington"], name="Fig. 05 Eddington ratio")
    Observed = pd.read_csv(DATA_ROOT / "AGNbolLF.csv")
    Required = [
        "x_value [erg s^-1]", "x_lower_bound [erg s^-1]", "x_upper_bound [erg s^-1]",
        "y_value [cMpc^-3 dex^-1]", "y_lower_bound [cMpc^-3 dex^-1]", "y_upper_bound [cMpc^-3 dex^-1]",
        "colour", "shape", "label", "SciX",
    ]
    if Observed.columns.tolist() != Required or Observed.empty:
        raise ValueError("Fig. 05 requires the ten-column AGNbolLF.csv schema and at least one row.")
    # Labels encode either a single redshift or a range; exclude bins crossing below z=2.
    RedshiftLower = pd.to_numeric(Observed["label"].str.extract(r"\|\s*(?:z\s*=\s*)?(\d+(?:\.\d+)?)", expand=False), errors="raise")
    if RedshiftLower.isna().any():
        raise ValueError("Fig. 05 requires an explicit redshift in every observation label.")
    Observed = Observed.loc[RedshiftLower >= 2.0].copy()
    print(f"Fig. 05 observations: retained={len(Observed)}, excluded below z=2={int((RedshiftLower < 2.0).sum())}.")
    if Observed.empty:
        raise ValueError("Fig. 05 has no observations entirely at z >= 2.")
    Observed[Required[:6]] = Observed[Required[:6]].apply(pd.to_numeric, errors="raise")
    Values = Observed[Required[:6]].to_numpy(dtype=float)
    if not np.isfinite(Values).all() or np.any(Values < 0.0) or np.any(Values[:, [0, 3]] <= 0.0):
        raise ValueError("Fig. 05 requires finite positive observations and nonnegative bounds.")
    for Center, LowerBound, UpperBound in [(0, 1, 2), (3, 4, 5)]:
        if np.any((Values[:, LowerBound] != 0.0) & (Values[:, LowerBound] > Values[:, Center])) or np.any(
            (Values[:, UpperBound] != 0.0) & (Values[:, UpperBound] < Values[:, Center])
        ):
            raise ValueError("Fig. 05 has inconsistent absolute uncertainty bounds.")
    if Observed[Required[6:]].isna().any().any() or Observed[Required[6:]].apply(
        lambda Column: Column.astype(str).str.strip().eq("")
    ).any().any():
        raise ValueError("Fig. 05 requires marker styles, series labels, and source links.")
    Samples = {}
    # Include known bin edges when choosing the shared log-luminosity display range.
    LogSamples = [np.log10(Values[:, :3][Values[:, :3] > 0.0])]
    RedshiftNorm = mpl.colors.Normalize(vmin=2.0, vmax=10.0, clip=True)
    for RequestedRedshift in range(2, 11):
        Redshift = float(RequestedRedshift)
        if RequestedRedshift in (3, 5):
            # Short fueling windows can miss an integer z; use the closest populated snapshot.
            NearbyRedshifts = ActiveRows.loc[
                ActiveRows["ActiveCentralBH"] & (ActiveRows["central_bh_mass_final_msun"] > 0.0) & (EddingtonRatio > 0.0),
                "redshift",
            ].unique()
            if len(NearbyRedshifts):
                Redshift = float(min(NearbyRedshifts, key=lambda Z: (abs(Z - RequestedRedshift), Z)))
            if Redshift != RequestedRedshift:
                print(f"Fig. 05 requested z={RequestedRedshift:g}: using nearest populated output z={Redshift:.12g}.")
        if Redshift in Samples:
            print(f"Fig. 05 requested z={RequestedRedshift:g} shares an already plotted output z={Redshift:g}.")
            continue
        Rows = ActiveRows.loc[np.isclose(ActiveRows["redshift"], Redshift, rtol=0.0, atol=1.0e-6)]
        if Rows.empty:
            print(f"Fig. 05 z={Redshift:g} skipped: no saved halo rows.")
            continue
        if Rows["halo_id_z0"].duplicated().any():
            raise ValueError(f"Fig. 05 needs unique saved halo rows at z={Redshift:g}.")
        Mass = Rows["central_bh_mass_final_msun"].to_numpy(dtype=float)
        Weight = Rows["volume_weight_tng50"].to_numpy(dtype=float)
        if np.any(~np.isfinite(Mass)) or np.any(Mass < 0.0) or np.any(~np.isfinite(Weight)) or np.any(Weight <= 0.0):
            raise ValueError("Fig. 05 has invalid masses or parent weights.")
        Keep = Rows["ActiveCentralBH"].to_numpy(dtype=bool) & (Mass > 0.0) & (EddingtonRatio > 0.0)
        LogL = np.log10(1.26e38) + np.log10(EddingtonRatio) + np.log10(Mass[Keep]) if EddingtonRatio > 0.0 else np.array([])
        Samples[Redshift] = (LogL, Weight[Keep], int(len(Rows)), int(np.count_nonzero(Keep)))
        LogSamples.append(LogL)
    if not Samples:
        print("Fig. 05 skipped: no saved halo rows at integer redshifts 2 through 10.")
        return
    AllLogL = np.concatenate(LogSamples)
    if not np.isfinite(AllLogL).all():
        raise ValueError("Fig. 05 contains non-finite luminosities.")
    Lower = np.floor(float(AllLogL.min()) / 0.25) * 0.25
    Upper = (np.floor(float(AllLogL.max()) / 0.25) + 1.0) * 0.25
    Edges = np.arange(Lower, Upper + 0.125, 0.25)
    Centers = 0.5 * (Edges[:-1] + Edges[1:])
    Fig, Ax = plt.subplots(figsize=(16.0, 13.0), constrained_layout=True)
    for Index, (Redshift, (LogL, Weight, Available, Active)) in enumerate(Samples.items()):
        Counts = np.histogram(LogL, bins=Edges)[0]
        Weighted = np.histogram(LogL, bins=Edges, weights=Weight)[0]
        Phi = Weighted / (VolumeCMpc3 * np.diff(Edges))
        if int(Counts.sum()) != Active or not np.isclose(np.sum(Phi * np.diff(Edges)), np.sum(Weight) / VolumeCMpc3):
            raise ValueError("Fig. 05 lost active objects or failed density normalization.")
        Ax.plot(Centers, np.where(Phi > 0.0, np.log10(np.where(Phi > 0.0, Phi, 1.0)), np.nan),
                color=PlotRedshiftCmap(RedshiftNorm(Redshift)), linewidth=2.5, marker="o", markersize=5.0,
                label=f"Active MPBs, z={Redshift:g}" + (" (no active BHs)" if Active == 0 else ""))
        print(f"Fig. 05 z={Redshift:g}: saved={Available}, active={Active}, weighted={np.sum(Weight):.12g}, n={np.sum(Weight)/VolumeCMpc3:.12g}.")
    Markers = {
        "circle": "o", "square": "s", "diamond": "D", "triangle": "^", "triangle up": "^",
        "triangle down": "v", "triangle left": "<", "triangle right": ">", "star": "*",
        "cross": "x", "plus": "+", "pentagon": "p", "hexagon": "h",
    }
    for (Label, Colour, Shape), Group in Observed.groupby(["label", "colour", "shape"], sort=False):
        # Keep provenance in the CSV; the legend needs only the source, redshift, and sample.
        LabelParts = Label.split(" | ")
        SampleLabel = LabelParts[2].split(";")[0] if len(LabelParts) > 2 else ""
        if LabelParts[0] == "Ma+2026":
            SampleLabel = "LRD candidates"
        elif LabelParts[0] == "Matthee+2024":
            SampleLabel = "Broad Halpha"
        PlotLabel = " | ".join(LabelParts[:2]) + ("\n" + SampleLabel if SampleLabel else "")
        # The TeX text font otherwise turns plain comparison and separator characters into other glyphs.
        PlotLabel = PlotLabel.replace("|", r"$|$").replace("<", r"$<$").replace(">", r"$>$")
        if not mpl.colors.is_color_like(Colour):
            raise ValueError(f"Fig. 05 has an invalid observation colour: {Colour}.")
        Shape = Shape.lower().strip()
        IsOpen = Shape.startswith("open ")
        Marker = Shape.removeprefix("open ").removeprefix("filled ")
        Data = Group.sort_values(Required[0])[Required[:6]].to_numpy(dtype=float)
        LogX, LogY = np.log10(Data[:, 0]), np.log10(Data[:, 3])
        if Shape in ("solid line", "dashed line"):
            Ax.plot(LogX, LogY, color=Colour, linestyle="-" if Shape == "solid line" else "--", label=PlotLabel)
            Complete = (Data[:, 4] > 0.0) & (Data[:, 5] > 0.0)
            Ax.fill_between(LogX, np.log10(np.where(Complete, Data[:, 4], np.nan)),
                            np.log10(np.where(Complete, Data[:, 5], np.nan)), color=Colour, alpha=0.12)
            print(f"Fig. 05 observations {Label}: {len(Data)} curve samples.")
            continue
        if Marker not in Markers:
            raise ValueError(f"Fig. 05 has an unsupported observation shape: {Shape}.")
        for Index, (X, XL, XU, Y, YL, YU) in enumerate(Data):
            LogXValue, LogYValue = np.log10(X), np.log10(Y)
            # Zero denotes an unavailable endpoint; a true-zero case is also tagged in the CSV label.
            XErr = [[LogXValue - np.log10(XL)], [np.log10(XU) - LogXValue]] if XL > 0.0 and XU > 0.0 else None
            YErr = [[LogYValue - np.log10(YL)], [np.log10(YU) - LogYValue]] if YL > 0.0 and YU > 0.0 else None
            Ax.errorbar(LogXValue, LogYValue, xerr=XErr, yerr=YErr, fmt=Markers[Marker], color=Colour,
                        markerfacecolor="none" if IsOpen else Colour, markersize=4, capsize=2, alpha=0.35,
                        label=PlotLabel if Index == 0 else "_nolegend_")
            # Retain a known arm even when the opposite endpoint is unavailable.
            for Endpoint in ([XL, XU] if XErr is None else []):
                if Endpoint > 0.0:
                    Ax.plot([LogXValue, np.log10(Endpoint)], [LogYValue, LogYValue], color=Colour, linewidth=1, alpha=0.35)
            for Endpoint in ([YL, YU] if YErr is None else []):
                if Endpoint > 0.0:
                    Ax.plot([LogXValue, LogXValue], [LogYValue, np.log10(Endpoint)], color=Colour, linewidth=1, alpha=0.35)
            if "[upper limit]" in Label or "[lower limit]" in Label:
                # This is a visual limit indicator, not an invented uncertainty interval.
                Direction = -1.0 if "[upper limit]" in Label else 1.0
                Ax.annotate("", xy=(LogXValue, LogYValue + 0.25 * Direction), xytext=(LogXValue, LogYValue),
                            arrowprops={"arrowstyle": "->", "color": Colour, "linewidth": 1.0, "alpha": 0.35})
        print(f"Fig. 05 observations {Label}: {len(Data)} points.")
    Ax.set_xlim(Edges[0], Edges[-1])
    # This axis stores log10(Phi), so -8 is the requested density floor of 1e-8.
    Ax.set_ylim(bottom=-8.0)
    Ax.set_xlabel(r"$\log_{10}(L_{\rm bol}/[{\rm erg\,s^{-1}}])$")
    Ax.set_ylabel(r"$\log_{10}(\Phi/[{\rm cMpc^{-3}\,dex^{-1}}])$")
    # A figure-level bottom legend preserves the plotting width and includes every series.
    Handles, Labels = Ax.get_legend_handles_labels()
    LegendEntries = dict(zip(Labels, Handles))
    Fig.legend(LegendEntries.values(), LegendEntries.keys(), frameon=False, fontsize=11,
               ncol=6, mode="expand", loc="outside lower center", columnspacing=2.0, labelspacing=0.7)
    Ax.grid(alpha=0.2)
    RedshiftBar = Fig.colorbar(mpl.cm.ScalarMappable(norm=RedshiftNorm, cmap=PlotRedshiftCmap), ax=Ax)
    RedshiftBar.set_label(r"Redshift $z$")
    RedshiftBar.set_ticks(np.arange(2.0, 10.1, 1.0))
    _save_figure(Fig, PlotDir / "Fig.05_AGN_bolometric_LF.pdf")

def PlotFig06BHStellarGrowthPaths(*, OutDir, SummaryByZ, Observations, PlotDir):
    """Paper-Fig.-8-style paths using the model's existing SMHM stellar estimates."""
    # The formation catalogue retains descendant masses even without z=0 evolution output.
    Paths = sorted(Path(OutDir).glob("allcat_s-*.txt"))
    if len(Paths) != 1:
        raise ValueError("Fig. 06 requires exactly one formation catalogue.")
    Formed = _read_headered_whitespace_table(Paths[0])
    if not {"hid_z0", "logMh_z0"}.issubset(Formed.columns):
        raise ValueError("Fig. 06 formation catalogue is missing descendant halo masses.")
    Formed = Formed[["hid_z0", "logMh_z0"]].copy()
    Formed["hid_z0"] = _integer_values(Formed["hid_z0"], "Fig. 06 descendant halo IDs", non_negative=True)
    Formed["logMh_z0"] = pd.to_numeric(Formed["logMh_z0"], errors="raise")
    if np.any(~np.isfinite(Formed["logMh_z0"])) or Formed.groupby("hid_z0")["logMh_z0"].nunique().gt(1).any():
        raise ValueError("Fig. 06 has non-finite or inconsistent descendant halo masses.")
    HostMass = Formed.drop_duplicates("hid_z0").set_index("hid_z0")["logMh_z0"].sort_index()
    SummaryByZ = SummaryByZ.loc[SummaryByZ["redshift"].between(2.0, 10.0)].copy()
    if SummaryByZ.empty:
        print("Fig. 06 skipped: no saved summary rows in 2 <= z <= 10.")
        return
    # Select only halos with at least one drawable point, so an empty track cannot fill a bin.
    Eligible = (
        SummaryByZ["halo_mass_available"].eq(1)
        & np.isfinite(SummaryByZ["mstar_z_smhm_msun"]) & SummaryByZ["mstar_z_smhm_msun"].gt(0.0)
        & np.isfinite(SummaryByZ["central_bh_mass_final_msun"]) & SummaryByZ["central_bh_mass_final_msun"].gt(0.0)
    )
    MissingIds = set(SummaryByZ.loc[Eligible, "halo_id_z0"]) - set(HostMass.index)
    if MissingIds:
        raise ValueError(f"Fig. 06 formation catalogue is missing descendant masses for halos: {sorted(MissingIds)[:10]}")
    HostMass = HostMass.loc[HostMass.between(11.0, 14.0) & HostMass.index.isin(SummaryByZ.loc[Eligible, "halo_id_z0"])]
    # Use 128 equal log-mass bins; choose the closest mass to each center within that bin.
    # Empty bins stay empty. Ascending halo IDs make equal-distance ties reproducible.
    Edges = np.linspace(11.0, 14.0, 129)
    SelectedIds = []
    for Index, (Left, Right) in enumerate(zip(Edges[:-1], Edges[1:])):
        InBin = HostMass.loc[(HostMass >= Left) & ((HostMass <= Right) if Index == 127 else (HostMass < Right))]
        if not InBin.empty:
            SelectedIds.append((InBin - 0.5 * (Left + Right)).abs().idxmin())
    HostMass = HostMass.loc[SelectedIds]
    if HostMass.empty:
        print("Fig. 06 skipped: no drawable halos in 1e11 <= M_h(z=0) <= 1e14 Msun and 2 <= z <= 10.")
        return
    Norm = mpl.colors.Normalize(vmin=11.0, vmax=14.0)
    Fig, Ax = plt.subplots(figsize=(9.2, 6.2))
    XShown, YShown = [], []
    Plotted = 0
    for HaloId, Track in SummaryByZ.groupby("halo_id_z0", sort=True):
        if HaloId not in HostMass:
            continue
        Track = Track.sort_values("redshift", ascending=False)
        Stars = Track["mstar_z_smhm_msun"].to_numpy(dtype=float)
        BH = Track["central_bh_mass_final_msun"].to_numpy(dtype=float)
        Valid = (Track["halo_mass_available"].to_numpy(dtype=int) == 1) & np.isfinite(Stars) & (Stars > 0.0) & np.isfinite(BH) & (BH > 0.0)
        if not Valid.any():
            continue
        X = np.full(Stars.shape, np.nan)
        Y = np.full(BH.shape, np.nan)
        X[Valid], Y[Valid] = np.log10(Stars[Valid]), np.log10(BH[Valid])
        Ax.plot(X, Y, color=mpl.colormaps["viridis"](Norm(float(HostMass.loc[HaloId]))),
                linewidth=0.7, alpha=0.45, marker=".", markersize=2)
        XShown.extend(X[Valid])
        YShown.extend(Y[Valid])
        Plotted += 1
    if not Plotted:
        plt.close(Fig)
        print("Fig. 06 skipped: no positive BH/stellar-mass track points in 2 <= z <= 10.")
        return
    if Observations is not None:
        Observations = Observations.loc[Observations["z"].between(2.0, 10.0)]
    ObservedRedshiftNorm = mpl.colors.Normalize(vmin=2.0, vmax=10.0, clip=True)
    if Observations is not None and len(Observations) > 0:
        _plot_mbh_mstar_observations(
            ax=Ax, observations=Observations, norm=ObservedRedshiftNorm,
            cmap=PlotRedshiftCmap, LogMassAxes=True,
        )
        XShown.extend(Observations["logMstar"].to_numpy(dtype=float))
        YShown.extend(Observations["logMBH"].to_numpy(dtype=float))
    XRange = np.array([min(XShown) - 0.2, max(XShown) + 0.2])
    for Ratio in BH_TO_STELLAR_MASS_RATIOS:
        Ax.plot(XRange, XRange + np.log10(Ratio), color="#31a354", linestyle="--",
                linewidth=1.0, alpha=0.75,
                label=rf"$M_\bullet/M_\star={Ratio:g}$")
    Ax.set_xlim(*XRange)
    Ax.set_ylim(min(YShown) - 0.2, max(YShown) + 0.2)
    Ax.set_xlabel(r"$\log_{10}(M_\star/M_\odot)$ (model: SMHM)")
    Ax.set_ylabel(r"$\log_{10}(M_\bullet/M_\odot)$")
    # Keep the reference halo-mass axis below the horizontal colorbar.
    Fig.colorbar(
        mpl.cm.ScalarMappable(norm=Norm, cmap="viridis"), ax=Ax,
        location="top", orientation="horizontal", pad=0.18, fraction=0.06, aspect=40,
        label=r"$\log_{10}(M_{{\rm h},z=0}/M_\odot)$",
    )
    if Observations is not None and len(Observations) > 0:
        RedshiftBar = Fig.colorbar(
            mpl.cm.ScalarMappable(norm=ObservedRedshiftNorm, cmap=PlotRedshiftCmap),
            ax=Ax, pad=0.02, aspect=35,
        )
        RedshiftBar.set_label(r"Observed redshift $z$")
        RedshiftBar.set_ticks(np.arange(2.0, 10.1, 1.0))
    Ax.legend(fontsize=9, frameon=False, ncol=2, loc="upper left")
    AddHaloMassAxis(Ax=Ax, LogMassAxes=True)
    Ax.grid(alpha=0.2)
    Fig.tight_layout()
    print(f"Fig. 06 tracks={Plotted}/{len(HostMass)}, up to 128 log-mass bins over 1e11-1e14 Msun; 2 <= z <= 10; stellar masses are SMHM estimates.")
    _save_figure(Fig, PlotDir / "Fig.06_bh_growth_tracks.pdf")

def PlotFig07SeedBirthAtlas(*, OutDir, FinalGC, SummaryByZ, PlotDir):
    """Show GC-born seeds in the coordinates of the reference paper's Fig. 7a."""
    Paths = sorted(Path(OutDir).glob("allcat_s-*.txt"))
    if len(Paths) != 1:
        raise ValueError("Fig. 07 requires exactly one formation catalogue.")
    Formed = _read_headered_whitespace_table(Paths[0])
    Required = ["hid_z0", "logMh_form", "zform", "M_IMBH_init"]
    if not set(Required).issubset(Formed) or len(Formed) != len(FinalGC):
        raise ValueError("Fig. 07 formation/final-GC schema or row-count mismatch.")
    HaloIds = _integer_values(Formed["hid_z0"], "Fig. 07 formation halo IDs", non_negative=True)
    LocalIndex = pd.Series(HaloIds).groupby(HaloIds, sort=False).cumcount().to_numpy(dtype=np.int64) + 1
    if (
        not np.array_equal(HaloIds, _integer_values(FinalGC["halo_id_z0"], "Fig. 07 final halo IDs", non_negative=True))
        or not np.array_equal(LocalIndex, _integer_values(FinalGC["gc_index_halo"], "Fig. 07 GC indices", non_negative=True))
    ):
        raise ValueError("Fig. 07 formation/final row identities disagree.")
    Birth = Formed[["logMh_form", "zform", "M_IMBH_init"]].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    FinalSeed = pd.to_numeric(FinalGC["M_IMBH_init"], errors="raise").to_numpy(dtype=float)
    if (
        np.any(~np.isfinite(Birth)) or np.any(Birth[:, 1:] < 0.0)
        or not np.allclose(Birth[:, 2], FinalSeed, rtol=1.0e-6, atol=1.0e-8)
    ):
        raise ValueError("Fig. 07 contains invalid or inconsistent birth data.")
    Keep = (Birth[:, 2] > 0.0) & (Birth[:, 1] >= 2.0) & (Birth[:, 1] <= 13.0)
    if not Keep.any():
        print("Fig. 07 skipped: no positive IMBH seed births in 2 <= z <= 13.")
        return
    PresentAgeGyr = float(Redshift2CosmicAge(z=0.0, time_unit="Gyr"))
    Fig, Ax = plt.subplots(figsize=(7.0, 5.5))
    # Select actual background MPB tracks at the lowest saved redshift in the fixed window.
    SummaryByZ = SummaryByZ.loc[SummaryByZ["redshift"].between(2.0, 13.0)].copy()
    ReferenceRedshift = float(SummaryByZ["redshift"].min())
    Descendants = SummaryByZ.loc[np.isclose(SummaryByZ["redshift"], ReferenceRedshift, rtol=0.0, atol=1.0e-6)]
    if Descendants["halo_id_z0"].duplicated().any():
        raise ValueError(f"Fig. 07 requires unique reference halo rows at z={ReferenceRedshift:g}.")
    Descendants = Descendants.loc[Descendants["halo_mass_available"].eq(1) & np.isfinite(Descendants["log10_halo_mass_at_redshift"])].sort_values("log10_halo_mass_at_redshift")
    Indices = np.unique(np.linspace(0, max(len(Descendants) - 1, 0), min(12, len(Descendants))).astype(int))
    for HaloId in Descendants.iloc[Indices]["halo_id_z0"]:
        Track = SummaryByZ.loc[SummaryByZ["halo_id_z0"].eq(HaloId)].sort_values("redshift")
        Track = Track.loc[(Track["halo_mass_available"] == 1) & np.isfinite(Track["log10_halo_mass_at_redshift"])]
        LookbackGyr = [
            PresentAgeGyr - Redshift2CosmicAge(z=float(Z), time_unit="Gyr")
            for Z in Track["redshift"]
        ]
        Ax.plot(LookbackGyr, Track["log10_halo_mass_at_redshift"],
                color="black", alpha=0.2, linewidth=0.6, zorder=1)
    BirthLookbackGyr = [
        PresentAgeGyr - Redshift2CosmicAge(z=float(Z), time_unit="Gyr")
        for Z in Birth[Keep, 1]
    ]
    Mesh = Ax.scatter(BirthLookbackGyr, Birth[Keep, 0], c=np.log10(Birth[Keep, 2]),
                      cmap="jet", s=5.0, alpha=0.65, rasterized=True, zorder=2)
    Ax.set_xlabel("Lookback time to z=0 [Gyr]")
    # Lookback times remain referenced to z=0; no z=0 model output is required.
    Ax.set_xlim(*[PresentAgeGyr - Redshift2CosmicAge(z=Z, time_unit="Gyr") for Z in (2.0, 13.0)])
    Ax.set_ylabel(r"$\log_{10}(M_{\rm h,birth}/M_\odot)$")
    Fig.colorbar(Mesh, ax=Ax, label=r"$\log_{10}(M_{\rm IMBH,init}/M_\odot)$")
    # Forward-only reference ticks avoid inverse-transform probes outside the cosmic-age domain.
    RedshiftTicks = [2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 13.0]
    Top = Ax.twiny()
    Top.set_xlim(Ax.get_xlim())
    Top.set_xticks(
        [PresentAgeGyr - Redshift2CosmicAge(z=Z, time_unit="Gyr") for Z in RedshiftTicks],
        labels=[f"{Z:g}" for Z in RedshiftTicks],
    )
    Top.set_xlabel("Seeding redshift")
    Ax.grid(alpha=0.2)
    Fig.tight_layout()
    print(f"Fig. 07 selected-sample seed births={int(Keep.sum())} in 2 <= z <= 13; seed masses at GC formation.")
    _save_figure(Fig, PlotDir / "Fig.07_seed_birth_atlas.pdf")

# The replacement diagnostics use existing per-GC sink times and saved halo summaries.
PlotFig05AGNBolometricLF(
    ActiveRows=ActiveCentralBHRows, Metadata=metadata,
    VolumeCMpc3=float(tng_volume_context["volume_tng50_cmpc3"]), PlotDir=plot_dir,
)
PlotFig06BHStellarGrowthPaths(OutDir=out_dir, SummaryByZ=summary_by_z, Observations=observations, PlotDir=plot_dir)
PlotFig07SeedBirthAtlas(OutDir=out_dir, FinalGC=final_gc, SummaryByZ=summary_by_z, PlotDir=plot_dir)

Fig08, Inventory08 = PlotFig08ResolutionBirthHalo(
    OutDir=out_dir, FinalGC=final_gc, Lookup=tng_volume_context["lookup"],
)
for (Suite, Channel), Fractions in Inventory08.items():
    if Fractions is None:
        print(f"Fig. 08 {Suite}: {Channel}: zero total, no curve.")
    else:
        print(f"Fig. 08 {Suite}: {Channel}: above 100 particles "
              f"{Fractions[100]:.3f}; above 500 particles {Fractions[500]:.3f}.")
_save_figure(Fig08, plot_dir / "Fig.08_resolution_birth_halo.pdf")
