#!/usr/bin/env python3
"""
Plot the Kong & Li 2026a seed, central BH, and cluster migration diagnostics.

Usage:  /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/plot/plot_Kong&Li2026a.py
Author: Chuizheng Kong
Date:   2026-12-10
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
# Some installations provide the latex executable without a usable format.
from matplotlib.texmanager import TexManager
try:
    TexManager.make_dvi("test", 10)
except (RuntimeError, OSError):
    plt.rcParams.update({"text.usetex": False, "font.family": "DejaVu Serif"})

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (  # noqa: E402
    calcRe,
    check_finite_non_negative,
    check_finite_positive,
    CosmicAge2Redshift,
    Mstar_SMHM,
    parse_exact_int64,
    Redshift2CosmicAge,
    ReducedH0,
    STD_DPI,
)
from evo import read_haloevo_mpb  # noqa: E402

# input params
DATA_ROOT = PROJECT_ROOT / "data"
FIGURE_01_FILENAME = "Fig.1_Mbh-Mstar.pdf"
FIGURE_02_FILENAME = "Fig.2_BHseed_hist.pdf"
FIGURE_03_FILENAME = "Fig.03_BHMFs.pdf"
MBH_MSTAR_DATA_PATH = DATA_ROOT / "Mbh-Mstar.csv"
BHMF_DATA_PATH = DATA_ROOT / "BHMFs" / "BHMFs.csv"
Chen2026Fig06DataPaths = {Panel: DATA_ROOT / "Chen+2026" / f"chen2026_fig06{Panel}_total.csv" for Panel in ("a", "d")}
FIG02_CHEN_CURVE_ROLES = ("all_seeds",)
FIG02_CHEN_CURVE_LABELS = {"all_seeds": "All seeds"}
FIG02_DISPLAY_REDSHIFT_RANGE = (0.0, 80.0)
FIG02_XLIM_LOG1PZ = tuple(np.log10(1.0 + np.asarray(FIG02_DISPLAY_REDSHIFT_RANGE, dtype=float)))
FIG02_RATE_LOG1PZ_BIN_WIDTH = 0.02
FIG02_CHEN_REDSHIFT_ATOL = 1.0e-6
FIG02_MODEL_COLOUR = "#6a3d9a"
FIG02_MODEL_LINEWIDTH = 2.2
FIG02_REFERENCE_LINEWIDTH = 1.35
FIG02_FIGSIZE = (6.8, 9.0)
MbhMstarMarkers = {
    "circle": "o", "square": "s", "diamond": "D", "star": "*",
    "triangle": "^", "triangle up": "^", "triangle down": "v",
    "pentagon": "p", "hexagon": "h", "cross": "x", "plus": "+",
    "thick cross": "X", "thick plus": "P",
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
TNG_SUITE_KEYS = ("tng50_1_dark", "tng100_1_dark", "tng300_1_dark")
TNG_CONVERSION_SUMMARY_FILENAME = "conversion_summary.json"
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
    # Conversion metadata defines the model halo-ID namespace.
    ConversionPath = TreeDir / TNG_CONVERSION_SUMMARY_FILENAME
    with ConversionPath.open("r", encoding="utf-8") as Stream:
        Conversion = json.load(Stream)
    HaloIdOffsets = Conversion.get("halo_id_offsets")
    if HaloIdOffsets is None:
        # Older TNG50/TNG100 converters exported only the TNG100 offset.
        HaloIdOffsets = {"tng50_1_dark": 0}
        if "tng100_1_dark" in SuiteKeys:
            HaloIdOffsets["tng100_1_dark"] = Conversion.get("tng100_halo_id_offset")
    if not isinstance(HaloIdOffsets, dict) or not set(SuiteKeys).issubset(HaloIdOffsets):
        raise ValueError(f"{ConversionPath} is missing halo-ID offsets for catalogue suites.")
    HaloIdOffsets = {
        Key: parse_exact_int64(HaloIdOffsets[Key], name=f"{ConversionPath} {Key} halo-ID offset")
        for Key in SuiteKeys
    }
    if any(Value < 0 for Value in HaloIdOffsets.values()):
        raise ValueError(f"{ConversionPath} contains negative halo-ID offsets.")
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
        required_shifted = int(manifest_row["halo_id_z0"]) + HaloIdOffsets[key[0]]
        if int(shifted_row["halo_id_z0"]) != required_shifted:
            raise ValueError(f"Shifted lookup halo ID disagrees with the required offset for {key}.")
        final_ids.append(required_shifted)
    if len(final_ids) != len(set(final_ids)):
        raise ValueError("The model-facing TNG lookup contains duplicate final halo IDs.")
    # Keep the TNG50-equivalent reference even when only a larger box is present.
    # For every suite, weight/reference_volume = 1/native_suite_volume.
    ReferenceVolume = volume_by_suite.get("tng50_1_dark", TNG50_FULL_BOX_SIDE_CMPC**3)
    return {
        "catalogue_root": CatalogueRoot,
        "manifest": manifest.reset_index(drop=True),
        "metadata": metadata,
        "lookup_original": original.reset_index(drop=True),
        "lookup_final": shifted.reset_index(drop=True),
        "volume_tng50_cmpc3": ReferenceVolume,
        "volume_by_suite": volume_by_suite,
        "weight_by_suite": {Key: ReferenceVolume / Volume for Key, Volume in volume_by_suite.items()},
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

    weight_by_halo = dict(zip(
        lookup["halo_id_z0"].tolist(),
        lookup["simulation_key"].map(catalogue["weight_by_suite"]).to_numpy(dtype=float),
    ))
    if any(not np.isfinite(Weight) or Weight <= 0.0 for Weight in weight_by_halo.values()):
        raise ValueError("TNG halo-tree lookup contains missing or invalid native-volume weights.")
    # Keep exported nuclear BH masses unchanged; only attach native-volume weights.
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
        "volume_by_suite": catalogue["volume_by_suite"],
        "weight_by_suite": catalogue["weight_by_suite"],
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

def load_mbh_mstar_observations():
    Required = [
        "x_value [M☉]", "x_lower_bound [M☉]", "x_upper_bound [M☉]",
        "y_value [M☉]", "y_lower_bound [M☉]", "y_upper_bound [M☉]",
        "redshift", "shape", "label", "SciX",
    ]
    Table = _read_csv_required(MBH_MSTAR_DATA_PATH, Required, numeric=Required[:7])
    if list(Table.columns) != Required or Table.empty:
        raise ValueError(f"{MBH_MSTAR_DATA_PATH} must contain nonempty data with columns {Required}.")
    for Name in ["shape", "label", "SciX"]:
        Table[Name] = Table[Name].fillna("").astype(str).str.strip()
        if Table[Name].eq("").any():
            raise ValueError(f"{MBH_MSTAR_DATA_PATH} contains blank {Name} values.")
    for Axis in ["x", "y"]:
        Values = Table[f"{Axis}_value [M☉]"].to_numpy(dtype=float)
        if np.any(~np.isfinite(Values)) or np.any(Values <= 0.0):
            raise ValueError(f"Invalid {Axis}-axis masses in {MBH_MSTAR_DATA_PATH}.")
        for Side in ["lower", "upper"]:
            Bounds = Table[f"{Axis}_{Side}_bound [M☉]"].to_numpy(dtype=float)
            Known = Bounds != 0.0
            if np.any(~np.isfinite(Bounds)) or np.any(Bounds < 0.0):
                raise ValueError(f"Invalid {Axis} {Side} bounds in {MBH_MSTAR_DATA_PATH}.")
            Invalid = Bounds[Known] > Values[Known] if Side == "lower" else Bounds[Known] < Values[Known]
            if np.any(Invalid):
                raise ValueError(f"{Axis} {Side} bounds do not bracket the mass.")
    Redshifts = Table["redshift"].to_numpy(dtype=float)
    if np.any(~np.isfinite(Redshifts)) or np.any(Redshifts < 0.0):
        raise ValueError(f"{MBH_MSTAR_DATA_PATH} contains invalid redshifts.")
    for Url in Table["SciX"]:
        Parsed = urlparse(Url)
        if Parsed.scheme != "https" or Parsed.hostname not in {"scixplorer.org", "www.scixplorer.org", "arxiv.org"} or not Parsed.path.startswith("/abs/"):
            raise ValueError(f"Invalid SciX/arXiv source URL: {Url}")
    if Table.groupby("SciX")["label"].nunique().gt(1).any() or Table.groupby("label")["SciX"].nunique().gt(1).any():
        raise ValueError("Each source must have one label and one canonical URL.")
    # A suffix on shape records a limit without adding a column or changing the label.
    for Shape in Table["shape"]:
        Parts = [Part.strip() for Part in Shape.lower().split(";")]
        if not Parts[0].startswith(("filled ", "open ")):
            raise ValueError(f"Specify a filled/open marker: {Shape}")
        Flags = set(Parts[1:])
        if Parts[0].split(" ", 1)[1] not in MbhMstarMarkers or not Flags.issubset({"x_upper_limit", "x_lower_limit", "y_upper_limit", "y_lower_limit"}):
            raise ValueError(f"Unknown marker or limit flag: {Shape}")
        for Axis in ["x", "y"]:
            if {f"{Axis}_upper_limit", f"{Axis}_lower_limit"}.issubset(Flags):
                raise ValueError(f"Conflicting limit directions: {Shape}")
    # Preserve the internal columns consumed by Fig. 1 and Fig. 6.
    Table["z"] = Redshifts
    Table["logMstar"] = np.log10(Table["x_value [M☉]"].to_numpy(dtype=float))
    Table["logMBH"] = np.log10(Table["y_value [M☉]"].to_numpy(dtype=float))
    return Table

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
    """Load journal-paper total curves, including their physical zero-valued vertices."""
    Tables = []
    ByPanel = {}
    for Panel, Unit, Quantity in (("a", "Mpc^-3 dex^-1", "rate"), ("d", "Mpc^-3", "cumulative")):
        Columns = [
            "x_value [dimensionless]", "x_lower_bound [dimensionless]", "x_upper_bound [dimensionless]",
            f"y_value [{Unit}]", f"y_lower_bound [{Unit}]", f"y_upper_bound [{Unit}]",
            "colour", "shape", "label", "SciX",
        ]
        Table = pd.read_csv(Chen2026Fig06DataPaths[Panel], dtype=str, keep_default_na=False)
        if list(Table.columns) != Columns or len(Table) < 2:
            raise ValueError(f"Chen+2026 Fig. 6{Panel} requires the ten-column total-curve table.")
        Numeric = Table[Columns[:6]].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
        if (
            not np.isfinite(Numeric).all() or np.any(Numeric[:, 0] < 0.0)
            or np.any(Numeric[:, 0] > FIG02_DISPLAY_REDSHIFT_RANGE[1])
            or np.any(np.diff(Numeric[:, 0]) <= 0.0) or np.any(Numeric[:, 3] < 0.0)
            or not np.any(Numeric[:, 3] > 0.0)
            or np.any(Numeric[:, [1, 2, 4, 5]] != 0.0)
        ):
            raise ValueError(f"Chen+2026 Fig. 6{Panel} has invalid coordinates or invented uncertainty bounds.")
        if (
            not Table["colour"].eq("#000000").all() or not Table["shape"].eq("solid line").all()
            or not Table["label"].eq("All seeds").all()
            or not Table["SciX"].eq("https://doi.org/10.1093/mnras/stag2138").all()
        ):
            raise ValueError(f"Chen+2026 Fig. 6{Panel} must contain only the source's black All-seeds curve.")
        Rows = pd.DataFrame({
            "curve_id": f"all_seeds_{Panel}", "curve_label": "All seeds", "curve_role": "all_seeds",
            "panel": Panel, "quantity": Quantity, "x_log10_1pz": np.log10(1.0 + Numeric[:, 0]),
            "redshift": Numeric[:, 0], "value_mpc3": Numeric[:, 3],
            "colour": "#000000", "linestyle": "-", "source": Table["SciX"].to_numpy(),
        })
        Tables.append(Rows)
        ByPanel[Panel] = {"all_seeds": Rows}
    return {
        "table": pd.concat(Tables, ignore_index=True), "by_panel": ByPanel,
        "roles": FIG02_CHEN_CURVE_ROLES, "panels": ("a", "d"),
        "redshift_atol": FIG02_CHEN_REDSHIFT_ATOL,
    }

def _plot_mbh_mstar_observations(*, ax, observations, norm, cmap, LogMassAxes=False):
    Seen = set()
    for _, Row in observations.iterrows():
        Colour = cmap(norm(float(Row["z"])))
        Parts = [Part.strip() for Part in Row["shape"].lower().split(";")]
        IsOpen = Parts[0].startswith("open ")
        Marker = MbhMstarMarkers[Parts[0].split(" ", 1)[1]]
        Flags = set(Parts[1:])
        Values, Errors = [], []
        for Axis in ["x", "y"]:
            Value = float(Row[f"{Axis}_value [M☉]"])
            Lower = float(Row[f"{Axis}_lower_bound [M☉]"])
            Upper = float(Row[f"{Axis}_upper_bound [M☉]"])
            Values.append(np.log10(Value) if LogMassAxes else Value)
            if Flags & {f"{Axis}_upper_limit", f"{Axis}_lower_limit"} or (Lower == 0.0 and Upper == 0.0):
                Errors.append(None)
            elif LogMassAxes:
                Errors.append([[np.log10(Value / Lower) if Lower else 0.0], [np.log10(Upper / Value) if Upper else 0.0]])
            else:
                Errors.append([[Value - Lower if Lower else 0.0], [Upper - Value if Upper else 0.0]])
        Label = Row["label"]
        ax.errorbar(
            *Values, xerr=Errors[0], yerr=Errors[1], fmt=Marker,
            ms=10.0 if Marker == "*" else 6.5, mfc="none" if IsOpen else Colour,
            mec=Colour, color=Colour, mew=0.8, elinewidth=0.7, capsize=0,
            label=Label if Label not in Seen else "_nolegend_", zorder=7,
        )
        Seen.add(Label)
        # Limit arrows have a 0.25-dex display length; this is not an uncertainty.
        for Flag in Flags:
            Index = 0 if Flag.startswith("x_") else 1
            Offset = -0.25 if "upper" in Flag else 0.25
            Tip = list(Values)
            Tip[Index] = Tip[Index] + Offset if LogMassAxes else Tip[Index] * 10.0**Offset
            ax.annotate("", xy=Tip, xytext=Values,
                        arrowprops={"arrowstyle": "->", "color": Colour, "lw": 0.9}, zorder=7)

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
        raise ValueError(f"Fig. 02 has no positive IMBH seeds in the requested {FIG02_DISPLAY_REDSHIFT_RANGE} redshift range.")

    x_left, x_right = map(float, FIG02_XLIM_LOG1PZ)
    # Births occur at saved tree snapshots. A fixed bin narrower than their
    # spacing can be empty; this does not imply that existing seeds disappear.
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
    top_y_min = 0.0
    top_y_max = 10.0 ** (math.ceil(math.log10(float(np.max(top_values)))) + 0.25)
    bottom_y_min = 0.0
    bottom_y_max = 10.0 ** (math.ceil(math.log10(float(np.max(bottom_values)))) + 0.25)

    fig, axes = plt.subplots(2, 1, sharex=True, layout="compressed", dpi=STD_DPI, figsize=FIG02_FIGSIZE)
    axes = np.asarray(axes).reshape(-1)
    for panel, ax, quantity, model_x, model_values in (
        ("a", axes[0], "rate", rate_x, rate_density),
        ("d", axes[1], "cumulative", rate_x, cumulative_density),
    ):
        ax.set_box_aspect(2.0 / 3.0)
        for role in FIG02_CHEN_CURVE_ROLES:
            curve = chen_data["by_panel"][panel][role]
            x_curve = curve["x_log10_1pz"].to_numpy(dtype=float)
            y_curve = curve["value_mpc3"].to_numpy(dtype=float)
            colour = str(curve["colour"].iloc[0])
            linestyle = str(curve["linestyle"].iloc[0])
            ax.plot(x_curve, y_curve, c=colour, ls=linestyle, lw=FIG02_REFERENCE_LINEWIDTH,
                    label="Chen+2026", zorder=3)
        # Skip zero bins only when drawing, connecting neighboring positive bins.
        # Keep the full arrays above for counting, integration, and validation.
        ModelPositive = model_values > 0.0
        ax.plot(
            model_x[ModelPositive],
            model_values[ModelPositive],
            c=FIG02_MODEL_COLOUR,
            lw=FIG02_MODEL_LINEWIDTH,
            label="all",
            zorder=5,
        )
        ArrivalValues = ArrivalRate if panel == "a" else ArrivalCumulative
        ArrivalPositive = ArrivalValues > 0.0
        ax.plot(model_x[ArrivalPositive], ArrivalValues[ArrivalPositive],
                color="#e66101", linestyle="--", linewidth=FIG02_MODEL_LINEWIDTH,
                label="nuclear", zorder=6)
        # A small linear region displays zero-count bins while preserving the positive log dynamic range.
        ax.set_yscale("symlog", linthresh=1.0e-6 if panel == "a" else 1.0e-9, linscale=0.5)
        ax.grid(True, alpha=0.3, linestyle=":", which="both")
        ax.tick_params(direction="in", right=True, top=True, which="both", labelsize=14)

    axes[0].set_ylim(top_y_min, top_y_max)
    axes[1].set_ylim(bottom_y_min, bottom_y_max)
    axes[0].set_ylabel(r"$d n_{\rm seed}/d\log_{10}(1+z)\ [\mathrm{cMpc}^{-3}\,\mathrm{dex}^{-1}]$", fontsize=18)
    axes[1].set_ylabel(r"$n_{\rm seed}(>z)\ [\mathrm{cMpc}^{-3}]$", fontsize=18)
    axes[1].set_xlabel(r"$\log_{10}(1+z)$", fontsize=18)
    axes[0].set_xlim(x_right, x_left)
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xticks(np.arange(x_left, x_right, 0.2))

    for Ax in axes:
        Ax.legend(frameon=False, fontsize=12, loc="best")

    secondary_axis = axes[0].secondary_xaxis(
        "top",
        functions=(lambda x: np.power(10.0, x) - 1.0, lambda z: np.log10(1.0 + z)),
    )
    # Fewer high-redshift labels keep the larger text from overlapping.
    secondary_axis.set_xticks([80.0, 60.0, 40.0, 20.0, 10.0, 5.0, 0.0])
    secondary_axis.set_xticklabels(["80", "60", "40", "20", "10", "5", "0"])
    secondary_axis.set_xlabel(r"Redshift $z$", fontsize=18)
    secondary_axis.tick_params(direction="in", which="both", labelsize=14)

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

# MAIN FUNCTION
def _save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=STD_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


parser = argparse.ArgumentParser(description="Plot Kong & Li 2026 suite a (MBH--stellar-mass, seed-history, BHMF, first nuclear arrivals, BH-stellar growth paths, BH seed mass functions, and cluster migration diagnostics) from one High-z SMBH Seeds output directory.")
parser.add_argument("--out_dir", type=Path, required=True, help="Model output directory.")
parser.add_argument("--plot-dir", type=Path, default=None, help="Output plot directory. Default: <out_dir>/_plots_Kong&Li2026a.")
parser.add_argument("--mass-bin-width-dex", type=float, default=0.5, help="Compatibility option; Fig. 01 now uses descendant halo-mass groups.")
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
    f"native_volumes_cmpc3={tng_volume_context['volume_by_suite']}, "
    f"volume_weights={tng_volume_context['weight_by_suite']}."
)

observations = load_mbh_mstar_observations()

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
        "journal-paper total-curve data include physical zero bins; "
        "the already-zero high-redshift tail is displayed to z=80."
    )
    if FinalZ > 0.0:
        # Counts remain valid at z >= final_z; hide the unevolved interval.
        for Ax02 in fig02.axes[:2]:
            Ax02.set_xlim(right=np.log10(1.0 + FinalZ))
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
# BH-STELLAR GROWTH PATHS AND SEED-BIRTH ATLAS
# Reuse the weighted tables and output directory already loaded above.
def PlotFig01BHStellarGrowthPaths(*, OutDir, SummaryByZ, Observations, PlotDir):
    """Paper-Fig.-8-style paths using the model's existing SMHM stellar estimates."""
    # The formation catalogue retains descendant masses even without z=0 evolution output.
    Paths = sorted(Path(OutDir).glob("allcat_s-*.txt"))
    if len(Paths) != 1:
        raise ValueError("Fig. 01 requires exactly one formation catalogue.")
    Formed = _read_headered_whitespace_table(Paths[0])
    if not {"hid_z0", "logMh_z0"}.issubset(Formed.columns):
        raise ValueError("Fig. 01 formation catalogue is missing descendant halo masses.")
    Formed = Formed[["hid_z0", "logMh_z0"]].copy()
    Formed["hid_z0"] = _integer_values(Formed["hid_z0"], "Fig. 01 descendant halo IDs", non_negative=True)
    Formed["logMh_z0"] = pd.to_numeric(Formed["logMh_z0"], errors="raise")
    if np.any(~np.isfinite(Formed["logMh_z0"])) or Formed.groupby("hid_z0")["logMh_z0"].nunique().gt(1).any():
        raise ValueError("Fig. 01 has non-finite or inconsistent descendant halo masses.")
    HostMass = Formed.drop_duplicates("hid_z0").set_index("hid_z0")["logMh_z0"].sort_index()
    SummaryByZ = SummaryByZ.loc[SummaryByZ["redshift"].between(2.0, 10.0)].copy()
    if SummaryByZ.empty:
        print("Fig. 01 skipped: no saved summary rows in 2 <= z <= 10.")
        return
    # Average all available input halos before subsampling the gray tracks.
    # Include zero-BH halos in both means; zero mean epochs remain gaps on log axes.
    MeanEligible = (
        SummaryByZ["halo_mass_available"].eq(1)
        & np.isfinite(SummaryByZ["mstar_z_smhm_msun"]) & SummaryByZ["mstar_z_smhm_msun"].gt(0.0)
        & np.isfinite(SummaryByZ["central_bh_mass_final_msun"]) & SummaryByZ["central_bh_mass_final_msun"].ge(0.0)
    )
    if SummaryByZ.loc[MeanEligible].duplicated(["halo_id_z0", "redshift"]).any():
        raise ValueError("Fig. 01 requires one row per halo and saved redshift for equal-halo averaging.")
    MeanRows = SummaryByZ.loc[MeanEligible].copy()
    # Keep each halo in its descendant-mass group for the entire growth path.
    MeanRows["MeanLogHaloMass"] = MeanRows["halo_id_z0"].map(HostMass)
    if MeanRows["MeanLogHaloMass"].isna().any():
        raise ValueError("Fig. 01 mean groups require descendant masses for every eligible halo.")
    SavedRedshifts = np.sort(SummaryByZ["redshift"].unique())[::-1]
    # Select only halos with at least one drawable point, so an empty track cannot fill a bin.
    Eligible = (
        SummaryByZ["halo_mass_available"].eq(1)
        & np.isfinite(SummaryByZ["mstar_z_smhm_msun"]) & SummaryByZ["mstar_z_smhm_msun"].gt(0.0)
        & np.isfinite(SummaryByZ["central_bh_mass_final_msun"]) & SummaryByZ["central_bh_mass_final_msun"].gt(0.0)
    )
    MissingIds = set(SummaryByZ.loc[Eligible, "halo_id_z0"]) - set(HostMass.index)
    if MissingIds:
        raise ValueError(f"Fig. 01 formation catalogue is missing descendant masses for halos: {sorted(MissingIds)[:10]}")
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
    Norm = mpl.colors.Normalize(vmin=11.0, vmax=14.0)
    HaloGreyCmap = mpl.colors.LinearSegmentedColormap.from_list("HaloGrey", ["0.8", "0.2"])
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
        Ax.plot(10.0**X, 10.0**Y, color=HaloGreyCmap(Norm(float(HostMass.loc[HaloId]))),
                linewidth=0.7, alpha=0.45, marker=".", markersize=2)
        XShown.extend(X[Valid])
        YShown.extend(Y[Valid])
        Plotted += 1
    if Observations is not None:
        Observations = Observations.loc[Observations["z"].between(2.0, 10.0)]
    ObservedRedshiftNorm = mpl.colors.Normalize(vmin=2.0, vmax=10.0, clip=True)
    for Left, Right, Marker, Label in (
        (-np.inf, 12.0, "s", r"$M_{{\rm h},0}<10^{12}\,M_\odot$"),
        (12.0, 13.0, "^", r"$10^{12}\leq M_{{\rm h},0}<10^{13}\,M_\odot$"),
        (13.0, np.inf, "D", r"$M_{{\rm h},0}\geq10^{13}\,M_\odot$"),
    ):
        MeanTrack = MeanRows.loc[
            MeanRows["MeanLogHaloMass"].ge(Left) & MeanRows["MeanLogHaloMass"].lt(Right)
        ].groupby("redshift").agg(
            MeanStars=("mstar_z_smhm_msun", "mean"),
            MeanBH=("central_bh_mass_final_msun", "mean"),
            HaloCount=("halo_id_z0", "size"),
        ).reindex(SavedRedshifts)
        MeanTrack["HaloCount"] = MeanTrack["HaloCount"].fillna(0).astype(int)
        MeanStars = MeanTrack["MeanStars"].to_numpy(dtype=float)
        MeanBH = MeanTrack["MeanBH"].to_numpy(dtype=float)
        MeanZ = MeanTrack.index.to_numpy(dtype=float)
        MeanValid = np.isfinite(MeanStars) & (MeanStars > 0.0) & np.isfinite(MeanBH) & (MeanBH > 0.0)
        # Reindexing preserves an empty epoch as a gap instead of joining across it.
        for Index in range(len(MeanTrack) - 1):
            if MeanValid[Index:Index + 2].all():
                Ax.plot(MeanStars[Index:Index + 2], MeanBH[Index:Index + 2],
                        color=PlotRedshiftCmap(ObservedRedshiftNorm(0.5 * (MeanZ[Index] + MeanZ[Index + 1]))),
                        linewidth=2.6, zorder=5)
        Ax.scatter(MeanStars[MeanValid], MeanBH[MeanValid], c=MeanZ[MeanValid],
                   norm=ObservedRedshiftNorm, cmap=PlotRedshiftCmap, marker=Marker, s=32, zorder=6)
        if MeanValid.any():
            Ax.plot([], [], color="black", linewidth=2.6, marker=Marker, markersize=5,
                    label=Label)
            XShown.extend(np.log10(MeanStars[MeanValid]))
            YShown.extend(np.log10(MeanBH[MeanValid]))
        print(f"Fig. 01 equal-halo arithmetic means for {Label}:\n" + MeanTrack.to_string())
    if Observations is not None and len(Observations) > 0:
        _plot_mbh_mstar_observations(
            ax=Ax, observations=Observations, norm=ObservedRedshiftNorm,
            cmap=PlotRedshiftCmap,
        )
        XShown.extend(Observations["logMstar"].to_numpy(dtype=float))
        YShown.extend(Observations["logMBH"].to_numpy(dtype=float))
    if not XShown or not YShown:
        plt.close(Fig)
        print("Fig. 01 skipped: no drawable tracks, means, or observations in 2 <= z <= 10.")
        return
    XRange = np.array([min(XShown) - 0.2, max(XShown) + 0.2])
    ReferenceStars = np.logspace(XRange[0], XRange[1], 256)
    ReferenceBH = _reines_volonteri_2015_mbh(ReferenceStars)
    Ax.fill_between(ReferenceStars, ReferenceBH / 10.0**REINES_VOLONTERI_2015_SCATTER_DEX,
                    ReferenceBH * 10.0**REINES_VOLONTERI_2015_SCATTER_DEX,
                    color="#2ca25f", alpha=0.16, edgecolor="none", zorder=0)
    Ax.plot(ReferenceStars, ReferenceBH, color="#238b45", linewidth=1.8, zorder=1)
    for Ratio in BH_TO_STELLAR_MASS_RATIOS:
        Ax.plot(10.0**XRange, Ratio * 10.0**XRange, color="#31a354", linestyle="--",
                linewidth=1.0, alpha=0.75, zorder=1)
    Ax.set_xscale("log")
    Ax.set_yscale("log")
    Ax.set_xlim(*(10.0**XRange))
    Ax.set_ylim(10.0**(min(YShown) - 0.2), 10.0**(max(YShown) + 0.2))
    Ax.set_xlabel(r"Stellar mass $M_\star$ [$M_\odot$]")
    Ax.set_ylabel(r"Nuclear BH mass $M_\bullet$ [$M_{\odot}$]")
    RedshiftBar = Fig.colorbar(
        mpl.cm.ScalarMappable(norm=ObservedRedshiftNorm, cmap=PlotRedshiftCmap),
        ax=Ax, pad=0.02, aspect=35,
    )
    RedshiftBar.set_label(r"Redshift $z$")
    RedshiftBar.set_ticks(np.arange(2.0, 10.1, 1.0))
    Ax.legend(fontsize=9, frameon=False, ncol=2, loc="upper left")
    Ax.grid(alpha=0.2)
    Fig.tight_layout()
    YRange = np.log10(Ax.get_ylim())
    # Rotate labels along the guides; keep labels below data and above guide lines.
    for Label, Color, Slope, Offset in [
        (r"Reines\&Volonteri2015", "#238b45", REINES_VOLONTERI_2015_SLOPE,
         REINES_VOLONTERI_2015_NORM - 11.0 * REINES_VOLONTERI_2015_SLOPE),
        *[(rf"$M_\bullet/M_\star={Ratio:g}$", "#31a354", 1.0, np.log10(Ratio))
          for Ratio in BH_TO_STELLAR_MASS_RATIOS],
    ]:
        LabelLeft = max(XRange[0] + 0.1 * np.ptp(XRange),
                        (YRange[0] + 0.1 * np.ptp(YRange) - Offset) / Slope)
        LabelRight = min(XRange[1] - 0.1 * np.ptp(XRange),
                         (YRange[1] - 0.1 * np.ptp(YRange) - Offset) / Slope)
        if LabelLeft < LabelRight:
            LabelX = LabelLeft + 0.4 * (LabelRight - LabelLeft)
            Ax.text(10.0**LabelX, 10.0**(Slope * LabelX + Offset), Label, color=Color,
                    rotation=np.degrees(np.arctan2(Slope * Ax.bbox.height / np.ptp(YRange),
                                                   Ax.bbox.width / np.ptp(XRange))),
                    rotation_mode="anchor", fontsize=9, ha="center", va="center", clip_on=True,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=1.5)
    # Attach after layout so the bar stays exactly as wide as the final plot axis.
    HaloBar = Fig.colorbar(
        mpl.cm.ScalarMappable(norm=Norm, cmap=HaloGreyCmap),
        cax=Ax.inset_axes([0.0, 1.02, 1.0, 0.035]), orientation="horizontal",
    )
    HaloBar.set_label(r"$\log_{10}(M_{{\rm h},0}/M_\odot)$")
    HaloBar.ax.xaxis.set_ticks_position("top")
    HaloBar.ax.xaxis.set_label_position("top")
    print(f"Fig. 01 tracks={Plotted}/{len(HostMass)}, up to 128 log-mass bins over 1e11-1e14 Msun; 2 <= z <= 10; stellar masses are SMHM estimates.")
    _save_figure(Fig, PlotDir / FIGURE_01_FILENAME)
    # Remove legacy names only after the replacement has been saved successfully.
    (PlotDir / "Fig.01_Mbh-Mstar.pdf").unlink(missing_ok=True)
    (PlotDir / "Fig.6_BHgrowth.pdf").unlink(missing_ok=True)

def PlotFig07BHSeedMassFunction(*, FinalGC, VolumeCMpc3, PlotDir):
    """Plot all/nuclear seed birth-mass functions at z=10 and z=2 in Fig. 09 style."""
    Events = _fig02_project_bhseed_events(FinalGC, VolumeCMpc3)
    VolumeCMpc3 = float(Events["volume_cmpc3"])
    SeedRows = FinalGC.iloc[Events["positive_indices"]]
    for Name in ("gc_index_halo", "lookback_time_final_gyr"):
        if Name not in SeedRows:
            raise ValueError(f"Fig. 07 first arrivals require {Name}.")
    SeedKeys = pd.DataFrame({
        "Halo": Events["halo_id_z0"],
        "GC": _integer_values(SeedRows["gc_index_halo"], "Fig. 07 seed indices", non_negative=True),
    })
    if SeedKeys.duplicated().any():
        raise ValueError("Fig. 07 contains duplicate seed identities.")
    HasSunk = np.isin(Events["status"], [-1, -2])
    PresentAgeGyr = float(Redshift2CosmicAge(z=0.0, time_unit="Gyr"))
    ArrivalAgeGyr = PresentAgeGyr - pd.to_numeric(
        SeedRows["lookback_time_final_gyr"], errors="raise",
    ).to_numpy(dtype=float)[HasSunk]
    FormationAgeGyr = Events["formation_time_gyr"][HasSunk]
    if (
        np.any(~np.isfinite(ArrivalAgeGyr)) or np.any(ArrivalAgeGyr <= 0.0)
        or np.any(ArrivalAgeGyr > PresentAgeGyr + 1.0e-8)
        or np.any(ArrivalAgeGyr < FormationAgeGyr - 1.0e-8)
    ):
        raise ValueError("Fig. 07 contains invalid or pre-birth first-sink times.")
    # Match Fig. 02: only absorb tolerated time-rounding differences, not invalid events.
    SinkAgeGyr = np.full(Events["M_IMBH_init"].shape, np.inf)
    SinkAgeGyr[HasSunk] = np.clip(ArrivalAgeGyr, FormationAgeGyr, PresentAgeGyr)
    LogMass = np.log10(Events["M_IMBH_init"])
    LogEdges = _regular_log_bin_edges(LogMass, 0.1)
    MassEdges = 10.0**LogEdges
    BinWidths = np.diff(LogEdges)
    Fig, Ax = plt.subplots(figsize=(7.0, 5.5), constrained_layout=True, dpi=STD_DPI)
    PositiveDensity = []
    for Redshift, Color, Style in [(10.0, "#301060", "-"), (2.0, "#ff7f32", "-.")]:
        EpochAgeGyr = float(Redshift2CosmicAge(z=float(Redshift), time_unit="Gyr"))
        # Strict before-epoch cuts match the z_form > z convention in Fig. 02.
        Born = Events["formation_time_gyr"] < EpochAgeGyr
        Sunk = Born & HasSunk & (SinkAgeGyr < EpochAgeGyr)
        if not Born.any():
            print(f"Fig. 07 z={Redshift:g}: no seeds formed before this epoch.")
            continue
        for Label, Mask, Nuclear in (("all", Born, False), ("nuclear", Sunk, True)):
            Counts = np.histogram(LogMass[Mask], bins=LogEdges, weights=Events["weights"][Mask])[0]
            Density = Counts / (VolumeCMpc3 * BinWidths)
            if not np.isclose(
                np.sum(Density * BinWidths), np.sum(Events["weights"][Mask]) / VolumeCMpc3,
                rtol=1.0e-12, atol=1.0e-15,
            ):
                raise ValueError(f"Fig. 07 {Label} mass histogram dropped weighted seed events.")
            # Match Fig. 09 using actual bin edges and filled nuclear subsets; keep zero-bin gaps.
            Ax.stairs(_plot_values(Density), MassEdges, baseline=0.0 if Nuclear else None,
                      fill=Nuclear, color=Color, alpha=0.45 if Nuclear else 1.0,
                      linestyle="-" if Nuclear else Style, linewidth=1.3)
            PositiveDensity.extend(Density[Density > 0.0])
        print(f"Fig. 07 z={Redshift:g}: all seeds={int(Born.sum())}, first-sunk={int(Sunk.sum())}; "
              f"effective all={float(np.sum(Events['weights'][Born])):.12g}, "
              f"effective first-sunk={float(np.sum(Events['weights'][Sunk])):.12g}.")
    if not PositiveDensity:
        plt.close(Fig)
        print("Fig. 07 skipped: no seeds formed before the selected saved epochs.")
        return
    Ax.set_xscale("log")
    Ax.set_yscale("log")
    Ax.set_xlim(MassEdges[0], MassEdges[-1])
    Ax.set_ylim(10.0**(math.floor(math.log10(min(PositiveDensity))) - 0.25),
                10.0**(math.ceil(math.log10(max(PositiveDensity))) + 0.25))
    Ax.set_xlabel(r"BH seed birth mass $M_{\rm seed}$ [$M_\odot$]")
    Ax.set_ylabel(r"Seed mass function $\Phi$ [$\mathrm{cMpc}^{-3}\,\mathrm{dex}^{-1}$]")
    for Axis in (Ax.xaxis, Ax.yaxis):
        Axis.set_major_locator(mpl.ticker.LogLocator(base=10.0, subs=(1.0,)))
        Axis.set_major_formatter(mpl.ticker.LogFormatterMathtext(base=10.0, labelOnlyBase=True))
        Axis.set_minor_formatter(mpl.ticker.NullFormatter())
    Ax.legend(handles=[
        Line2D([], [], color="#301060", linewidth=1.3, label=r"$z=10$ (all)"),
        Line2D([], [], color="#ff7f32", linestyle="-.", linewidth=1.3, label=r"$z=2$ (all)"),
        Patch(facecolor="#301060", alpha=0.45, label=r"$z=10$ (nuclear)"),
        Patch(facecolor="#ff7f32", alpha=0.45, label=r"$z=2$ (nuclear)"),
    ], loc="upper left", ncol=2, frameon=False)
    Ax.grid(True, alpha=0.3, linestyle=":", which="both")
    Ax.tick_params(direction="in", right=True, top=True, which="both")
    _save_figure(Fig, PlotDir / "Fig.7_BHseedMF.pdf")
PlotFig01BHStellarGrowthPaths(OutDir=out_dir, SummaryByZ=summary_by_z, Observations=observations, PlotDir=plot_dir)
PlotFig07BHSeedMassFunction(
    FinalGC=final_gc,
    VolumeCMpc3=float(tng_volume_context["volume_tng50_cmpc3"]), PlotDir=plot_dir,
)

# CLUSTER MIGRATION: Torniamenti et al. (2026), Figures 1--3.
def BuildClusterMigrationCatalogue(*, OutDir, FinalGC, Metadata):
    """Align birth hosts with final outcomes and recover their birth effective radii."""
    Paths = sorted(Path(OutDir).glob("allcat_s-*.txt"))
    if len(Paths) != 1:
        raise ValueError("Figures 8--10 require exactly one formation catalogue.")
    Columns = _read_comment_columns(Paths[0])
    Names = ["hid_z0", "subfind_form", "logMh_z0", "logMh_form", "logMstar_form", "logM_form", "zform", "isMPB", "r_galaxy_kpc"]
    # Read only the required columns as numbers to keep the large catalog economical.
    Formed = pd.read_csv(Paths[0], sep=r"\s+", comment="#", header=None, names=Columns,
                         usecols=Names, dtype={"hid_z0": str, "subfind_form": str})
    if len(Formed) != len(FinalGC) or Formed.empty:
        raise ValueError("Figures 8--10 require matching, nonempty birth and final GC row sets.")
    for Name in ("hid_z0", "subfind_form"):
        Formed[Name] = _integer_values(Formed[Name], f"Migration {Name}", non_negative=True)
    if not np.isfinite(Formed[Names].to_numpy(dtype=float)).all() or not Formed["isMPB"].isin([0, 1]).all():
        raise ValueError("Migration birth properties must be finite, with binary isMPB flags.")
    Data = pd.DataFrame({
        "HaloId": Formed["hid_z0"],
        "LogHostMass": Formed["logMstar_form"],
        "LogHaloMassZ0": Formed["logMh_z0"],
        "InitialMass": 10.0**Formed["logM_form"],
        "BirthRadiusKpc": Formed["r_galaxy_kpc"],
        "MainBranch": Formed["isMPB"].eq(1),
        "Status": FinalGC["status"].to_numpy(dtype=int),
        "FinalMass": pd.to_numeric(FinalGC["M_GC_final"], errors="raise").to_numpy(dtype=float),
        "Weight": pd.to_numeric(FinalGC["volume_weight_tng50"], errors="raise").to_numpy(dtype=float),
    })
    if Data.groupby("HaloId")["LogHaloMassZ0"].nunique().gt(1).any():
        raise ValueError("Migration catalog has inconsistent z=0 descendant halo masses.")
    # The public catalogs promise identical row order; verify identities and birth masses.
    if (
        not np.array_equal(Data["HaloId"], FinalGC["halo_id_z0"])
        or not np.array_equal(Formed.groupby("hid_z0", sort=False).cumcount().to_numpy() + 1,
                              _integer_values(FinalGC["gc_index_halo"], "Migration GC indices", non_negative=True))
        or not np.allclose(Data["InitialMass"], pd.to_numeric(FinalGC["m_init_msun"], errors="raise"), rtol=2.0e-5, atol=0.0)
    ):
        raise ValueError("Migration birth/final GC identities or birth masses do not align.")
    if (
        not np.isfinite(Data[["InitialMass", "BirthRadiusKpc", "FinalMass", "Weight"]]).all().all()
        or (Data[["InitialMass", "BirthRadiusKpc", "Weight"]] <= 0.0).any().any()
        or Data["FinalMass"].lt(0.0).any() or Formed["zform"].lt(0.0).any()
        or not Data["Status"].isin([-2, -1, 0, 1, 2]).all()
    ):
        raise ValueError("Migration catalog contains invalid masses, radii, weights, redshifts, or statuses.")
    # A naked BH arrival (-2) is not a migrating stellar cluster in the reference figures.
    Data["Migrated"] = Data["Status"].eq(-1)
    InitialLookback = pd.to_numeric(FinalGC["lookback_time_init_gyr"], errors="raise").to_numpy(dtype=float)
    FinalLookback = pd.to_numeric(FinalGC["lookback_time_final_gyr"], errors="raise").to_numpy(dtype=float)
    FinalRedshift = check_finite_non_negative(Metadata.get("final_redshift", 0.0), name="Migration final redshift")
    PresentAge = float(Redshift2CosmicAge(z=0.0, time_unit="Gyr"))
    BirthLookback = PresentAge - np.asarray([
        Redshift2CosmicAge(z=float(Redshift), time_unit="Gyr") for Redshift in Formed["zform"].unique()
    ])[pd.Index(Formed["zform"].unique()).get_indexer(Formed["zform"])]
    if (
        not np.isfinite(InitialLookback).all() or not np.isfinite(FinalLookback).all()
        or not np.allclose(InitialLookback, BirthLookback, rtol=0.0, atol=1.0e-7)
        or np.any(FinalLookback > InitialLookback + 1.0e-7)
        or np.any(FinalLookback < PresentAge - Redshift2CosmicAge(z=FinalRedshift, time_unit="Gyr") - 1.0e-7)
    ):
        raise ValueError("Migration catalog has inconsistent birth or terminal lookback times.")
    # Absorb only the public table's time-rounding tolerance; do not invent friction times.
    Data["ArrivalTimeMyr"] = np.maximum(0.0, InitialLookback - FinalLookback) * 1.0e3
    Lookup = pd.read_csv(Path(OutDir) / TNG_TREE_LOOKUP_FILENAME, dtype=str)
    HaloColumn = "halo_id_z0" if "halo_id_z0" in Lookup else "hid_z0"
    Lookup[HaloColumn] = _integer_values(Lookup[HaloColumn], "Migration tree halo IDs", non_negative=True)
    if Lookup[HaloColumn].duplicated().any():
        raise ValueError("Migration tree lookup contains duplicate halo IDs.")
    Lookup = Lookup.set_index(HaloColumn)["fixed_tree_basename"]
    Data["EffectiveRadiusKpc"] = np.nan
    for HaloId, BirthRows in Formed.groupby("hid_z0", sort=False):
        if HaloId not in Lookup:
            raise ValueError(f"Migration tree lookup is missing halo {HaloId}.")
        TreeRows = read_haloevo_mpb(Path(Metadata["tree_dir"]) / Lookup.loc[HaloId], KeepTreeIds=True)
        Tree = pd.DataFrame(TreeRows, columns=["LogHaloMass", "FirstProgenitor", "SubhaloId", "BranchId", "Descendant", "Redshift", "SpinX", "SpinY", "SpinZ"])
        if Tree["SubhaloId"].duplicated().any():
            raise ValueError(f"Migration birth tree contains duplicate subhalo IDs for halo {HaloId}.")
        Tree = Tree.set_index("SubhaloId")
        BirthNodes = BirthRows.drop_duplicates("subfind_form").set_index("subfind_form")
        Nodes = Tree.reindex(BirthNodes.index)
        if (
            Nodes.isna().any().any()
            or not np.allclose(Nodes["Redshift"].to_numpy(dtype=float), BirthNodes["zform"], rtol=0.0, atol=1.0e-8)
            or not np.allclose(Nodes["LogHaloMass"].to_numpy(dtype=float), BirthNodes["logMh_form"], rtol=0.0, atol=1.0e-5)
        ):
            raise ValueError(f"Migration birth hosts do not match the exact tree nodes for halo {HaloId}.")
        EffectiveRadii = {}
        for Node in Nodes.itertuples():
            # Same spin units, Gao radius formula, and placement limits as src/main.py.
            EffectiveRadii[Node.Index] = np.clip(calcRe(
                Mhalo_1e9Msun=10.0**float(Node.LogHaloMass) / 1.0e9,
                t_Gyr=Redshift2CosmicAge(z=float(Node.Redshift), time_unit="Gyr"),
                j=float(np.linalg.norm([Node.SpinX, Node.SpinY, Node.SpinZ])) * 1.0e3 / ReducedH0,
            ), 1.0e-3, 1.0e4)
        Data.loc[BirthRows.index, "EffectiveRadiusKpc"] = BirthRows["subfind_form"].map(EffectiveRadii)
    if not np.isfinite(Data["EffectiveRadiusKpc"]).all() or Data["EffectiveRadiusKpc"].le(0.0).any():
        raise ValueError("Migration birth effective radii must be finite and positive.")
    print(f"Figures 8--10: {len(Data)} birth hosts matched; stellar cluster arrivals={int(Data['Migrated'].sum())}; "
          f"BH-only arrivals={int(Data['Status'].eq(-2).sum())} excluded from cluster migration; final z={FinalRedshift:g}.")
    return Data

def PlotFig08ClusterFate(*, Data, FinalRedshift, PlotDir, PhysicalUnits=False):
    """Plot normalized Fig. 8, or delegate the physical-unit sunk fractions to Fig. 12."""
    if PhysicalUnits:
        return PlotFig12ClusterSunkFraction(Data=Data, FinalRedshift=FinalRedshift, PlotDir=PlotDir)
    FigureNumber = 8
    LogRadius = np.log10(Data["BirthRadiusKpc"] / Data["EffectiveRadiusKpc"])
    LogMassRatio = np.log10(Data["InitialMass"]) - Data["LogHostMass"]
    RadiusEdges = _regular_log_bin_edges(LogRadius, 0.05)
    MassEdges = _regular_log_bin_edges(LogMassRatio, 0.05)
    Counts = np.histogram2d(LogRadius, LogMassRatio, bins=[RadiusEdges, MassEdges], weights=Data["Weight"])[0]
    if not np.isclose(Counts.sum(), Data["Weight"].sum(), rtol=1.0e-12, atol=1.0e-10):
        raise ValueError(f"Fig. {FigureNumber:02d} density map dropped clusters.")
    # Count density is per dex squared in the displayed log-radius/log-mass coordinates.
    Density = Counts / (np.diff(RadiusEdges)[:, None] * np.diff(MassEdges)[None, :])
    Fig, Ax = plt.subplots(figsize=(8.0, 6.5), constrained_layout=True)
    DensityMap = Ax.pcolormesh(10.0**RadiusEdges, 10.0**MassEdges,
                               np.ma.masked_less_equal(Density.T, 0.0), cmap="Greys",
                               norm=mpl.colors.LogNorm(), shading="flat", rasterized=True)
    FateHandles = []
    for Status, Color, Style, Label in [(-1, "#0072B2", "-", "Sunk GC"), (-2, "#D55E00", "--", "Sunk BH")]:
        Mask = Data["Status"].eq(Status)
        Counts = np.histogram2d(LogRadius[Mask], LogMassRatio[Mask], bins=[RadiusEdges, MassEdges],
                                weights=Data.loc[Mask, "Weight"])[0]
        if not np.isclose(Counts.sum(), Data.loc[Mask, "Weight"].sum(), rtol=1.0e-12, atol=1.0e-10):
            raise ValueError(f"Fig. {FigureNumber:02d} {Label} density map dropped objects.")
        if not Mask.any():
            print(f"Fig. {FigureNumber:02d} {Label}: no objects.")
            continue
        SortedCounts = np.sort(Counts[Counts > 0.0])[::-1]
        # Equal log-space cells make descending cell counts a highest-density ranking.
        # Retain all tied cells at the threshold; enclosed fractions can exceed the target.
        for Fraction in (0.5, 0.9):
            Threshold = SortedCounts[np.searchsorted(np.cumsum(SortedCounts), Fraction * Counts.sum())]
            Region = Counts >= Threshold
            Ax.contour(10.0**(0.5 * (RadiusEdges[:-1] + RadiusEdges[1:])),
                       10.0**(0.5 * (MassEdges[:-1] + MassEdges[1:])),
                       Region.T.astype(float), levels=[0.5], colors=[Color],
                       linestyles=Style, linewidths=1.8 if Fraction == 0.5 else 1.0)
            print(f"Fig. {FigureNumber:02d} {Label}: raw={int(Mask.sum())}, effective={Counts.sum():.12g}, "
                  f"target={Fraction:.0%}, enclosed={Counts[Region].sum() / Counts.sum():.6%}.")
        FateHandles.append(Line2D([], [], color=Color, linestyle=Style, linewidth=1.8,
                                  label=f"{Label} ({int(Mask.sum()):,})"))
    Ax.set_xscale("log")
    Ax.set_yscale("log")
    Ax.set_xlim(10.0**RadiusEdges[0], 10.0**RadiusEdges[-1])
    Ax.set_ylim(10.0**MassEdges[0], 10.0**MassEdges[-1])
    Ax.set_xlabel(r"$R_{\rm g,0}/R_{\rm e,host}$")
    Ax.set_ylabel(r"$M_{\rm sc,0}/M_{\star,\rm host}$")
    Ax.set_title(rf"Cluster fate by $z={FinalRedshift:g}$; all birth branches", fontsize=14)
    Ax.tick_params(which="both", top=True, right=True)
    Ax.legend(handles=FateHandles, loc="upper left", frameon=False)
    Ax.text(0.03, 0.03, r"Contours: 50\% and 90\% of each sunk population",
            transform=Ax.transAxes, fontsize=10, ha="left", va="bottom")
    DensityBar = Fig.colorbar(DensityMap, ax=Ax, pad=0.02)
    DensityBar.set_label(r"All clusters: TNG50-weighted count density [dex$^{-2}$]")
    print(f"Fig. {FigureNumber:02d} all branches: raw={len(Data)}, effective={Data['Weight'].sum():.12g}; bins=0.05 dex by 0.05 dex.")
    _save_figure(Fig, PlotDir / "Fig.8_cluster_fate.pdf")

def PlotFig12ClusterSunkFraction(*, Data, FinalRedshift, PlotDir):
    """Plot the local sunk/total number ratio in birth mass and physical birth radius."""
    LogMass = np.log10(Data["InitialMass"])
    LogRadius = np.log10(Data["BirthRadiusKpc"])
    MassEdges = _regular_log_bin_edges(LogMass, 0.05)
    RadiusEdges = _regular_log_bin_edges(LogRadius, 0.05)
    Total = np.histogram2d(LogMass, LogRadius, bins=[MassEdges, RadiusEdges], weights=Data["Weight"])[0]
    # Both stellar-cluster arrivals (-1) and naked-BH arrivals (-2) count as sunk.
    Sunk = Data["Status"].isin([-1, -2])
    Nuclear = np.histogram2d(LogMass[Sunk], LogRadius[Sunk], bins=[MassEdges, RadiusEdges],
                             weights=Data.loc[Sunk, "Weight"])[0]
    if (
        not np.isclose(Total.sum(), Data["Weight"].sum(), rtol=1.0e-12, atol=1.0e-10)
        or not np.isclose(Nuclear.sum(), Data.loc[Sunk, "Weight"].sum(), rtol=1.0e-12, atol=1.0e-10)
        or np.any(Nuclear > Total + 1.0e-10)
    ):
        raise ValueError("Fig. 12 sunk/total bin counts are inconsistent.")
    # Divide within each bin: a crowded birth-radius bin alone cannot raise the ratio.
    # Empty bins have no measured fraction; populated bins with no arrivals are zero.
    Fraction = np.ma.masked_invalid(np.divide(Nuclear, Total, out=np.full(Total.shape, np.nan), where=Total > 0.0))
    Fig, Ax = plt.subplots(figsize=(8.0, 6.5), constrained_layout=True)
    FractionMap = Ax.pcolormesh(10.0**MassEdges, 10.0**RadiusEdges, Fraction.T,
                                cmap="viridis", vmin=0.0, vmax=1.0, shading="flat", rasterized=True)
    Handles = []
    for Level, Style in [(0.5, "-"), (0.9, "--")]:
        # These are fixed ratio levels, not contours enclosing a fraction of all arrivals.
        # Four measured neighboring bins are required to avoid bridging empty bins.
        if min(Fraction.shape) >= 2 and Fraction.min() < Level < Fraction.max():
            Ax.contour(10.0**(0.5 * (MassEdges[:-1] + MassEdges[1:])),
                       10.0**(0.5 * (RadiusEdges[:-1] + RadiusEdges[1:])),
                       Fraction.T, levels=[Level], colors=["#D55E00"], linestyles=Style,
                       linewidths=1.8, corner_mask=False)
        else:
            print(f"Fig. 12: no {Level:.0%} contour; ratio level is not crossed on the 2D grid.")
        Handles.append(Line2D([], [], color="#D55E00", linestyle=Style, linewidth=1.8,
                              label=rf"$f_{{\rm sink}}={100 * Level:.0f}\%$"))
    Ax.set_xscale("log")
    Ax.set_yscale("log")
    Ax.set_xlim(10.0**MassEdges[0], 10.0**MassEdges[-1])
    Ax.set_ylim(10.0**RadiusEdges[0], 10.0**RadiusEdges[-1])
    Ax.set_xlabel(r"Cluster birth mass $M_{\rm sc,0}$ [$M_\odot$]")
    Ax.set_ylabel(r"Birth galactocentric radius $R_{\rm g,0}$ [kpc]")
    Ax.set_title(rf"Cluster fate by $z={FinalRedshift:g}$; all birth branches", fontsize=14)
    Ax.tick_params(which="both", top=True, right=True)
    Ax.legend(handles=Handles, loc="upper right", frameon=True)
    Fig.colorbar(FractionMap, ax=Ax, pad=0.02).set_label(
        r"TNG50-weighted sunk fraction: $(N_{\rm sunk\,GC}+N_{\rm sunk\,BH})/N_{\rm all}$")
    print(f"Fig. 12 all branches: raw={len(Data)}, sunk={int(Sunk.sum())}, "
          f"weighted sunk fraction={Nuclear.sum() / Total.sum():.12g}; bins=0.05 dex by 0.05 dex; no smoothing.")
    _save_figure(Fig, PlotDir / "Fig.12_cluster_fate.pdf")

def PlotFig09ClusterMassDistributions(*, Data, FinalRedshift, PlotDir):
    """Reference Fig. 2: birth/final masses and the stellar-arrival subsets."""
    LogEdges = _regular_log_bin_edges(np.log10(np.concatenate([
        Data["InitialMass"].to_numpy(), Data.loc[Data["FinalMass"].gt(0.0), "FinalMass"].to_numpy(),
    ])), 0.1)
    Fig, Ax = plt.subplots(figsize=(7.0, 5.5), constrained_layout=True)
    # Pool all birth hosts in one distribution, without a stellar-mass split.
    for Column, Color, Style, Label in [
        ("InitialMass", "#301060", "-", r"$M_0$"),
        ("FinalMass", "#ff7f32", "-.", r"$M_f$"),
    ]:
        Positive = Data[Column].gt(0.0)
        for Nuclear in [False, True]:
            Mask = Positive & (Data["Migrated"] if Nuclear else True)
            Counts = np.histogram(np.log10(Data.loc[Mask, Column]), bins=LogEdges,
                                  weights=Data.loc[Mask, "Weight"])[0]
            if not np.isclose(Counts.sum(), Data.loc[Mask, "Weight"].sum(), rtol=1.0e-12, atol=1.0e-10):
                raise ValueError("Fig. 09 histogram dropped cluster masses.")
            Ax.stairs(_plot_values(Counts), 10.0**LogEdges, baseline=0.0 if Nuclear else None,
                      fill=Nuclear, color=Color, alpha=0.45 if Nuclear else 1.0,
                      linestyle="-" if Nuclear else Style, linewidth=1.3,
                      label=Label.replace("$", "") + r" (nuclear)" if Nuclear else Label)
    Ax.set_xscale("log")
    Ax.set_yscale("log")
    Ax.set_ylim(bottom=0.7)
    Ax.set_ylabel(r"$N$ per 0.1 dex (TNG50-weighted)")
    Ax.set_xlim(left=100.0)
    Ax.tick_params(which="both", top=True, right=True)
    print(f"Fig. 09 all birth hosts: all={len(Data)}, "
          f"positive final masses={int(Data['FinalMass'].gt(0.0).sum())}, "
          f"stellar arrivals={int(Data['Migrated'].sum())}, zero final masses={int(Data['FinalMass'].eq(0.0).sum())}.")
    Ax.legend(handles=[Line2D([], [], color="#301060", label=r"$M_0$"),
                       Line2D([], [], color="#ff7f32", linestyle="-.", label=r"$M_f$"),
                       Patch(facecolor="#301060", alpha=0.45, label=r"$M_{0,\rm nucl}$"),
                       Patch(facecolor="#ff7f32", alpha=0.45, label=r"$M_{f,\rm nucl}$")],
              loc="upper right", frameon=False)
    Ax.set_xlabel(r"Star cluster mass $M_{\rm sc}$ [$M_\odot$]")
    Fig.suptitle(rf"Stellar cluster arrivals by $z={FinalRedshift:g}$; hosts at birth", fontsize=14)
    _save_figure(Fig, PlotDir / "Fig.9_cluster_mass_distr.pdf")

def PlotFig10ClusterMigrationFraction(*, Data, FinalRedshift, PlotDir):
    """Reference Fig. 3: cluster-number sunk fractions in z=0 descendant halo mass bins."""
    HostEdges = _regular_log_bin_edges(Data["LogHaloMassZ0"], 0.25)
    ClusterEdges = _regular_log_bin_edges(np.log10(Data["InitialMass"]), 0.5)
    Norm = mpl.colors.LogNorm(vmin=10.0**ClusterEdges[0], vmax=10.0**ClusterEdges[-1])
    Cmap = mpl.colormaps["viridis"].resampled(len(ClusterEdges) - 1)
    Fig, Ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    for Index, (Left, Right) in enumerate(zip(ClusterEdges[:-1], ClusterEdges[1:])):
        LogMass = np.log10(Data["InitialMass"])
        InBin = (LogMass >= Left) & ((LogMass <= Right) if Index == len(ClusterEdges) - 2 else (LogMass < Right))
        Rows = Data.loc[InBin]
        Total = np.histogram(Rows["LogHaloMassZ0"], bins=HostEdges, weights=Rows["Weight"])[0]
        Nuclear = np.histogram(Rows.loc[Rows["Migrated"], "LogHaloMassZ0"], bins=HostEdges,
                               weights=Rows.loc[Rows["Migrated"], "Weight"])[0]
        if (
            not np.isclose(Total.sum(), Rows["Weight"].sum(), rtol=1.0e-12, atol=1.0e-10)
            or not np.isclose(Nuclear.sum(), Rows.loc[Rows["Migrated"], "Weight"].sum(), rtol=1.0e-12, atol=1.0e-10)
            or np.any(Nuclear > Total + 1.0e-10)
        ):
            raise ValueError("Fig. 10 migration bin counts are inconsistent.")
        Fraction = np.divide(Nuclear, Total, out=np.full(Total.shape, np.nan), where=Total > 0.0)
        # Empty and zero-arrival bins remain gaps on the log axis, with no artificial floor.
        Ax.plot(10.0**(0.5 * (HostEdges[:-1] + HostEdges[1:])), _plot_values(Fraction),
                color=Cmap(Norm(10.0**(0.5 * (Left + Right)))),
                linestyle=[":", "--", "-", "-."][Index % 4], marker=".", markersize=4, linewidth=1.6)
        print(f"Fig. 10 logMsc=[{Left:g}, {Right:g}{']' if Index == len(ClusterEdges) - 2 else ')'}: "
              f"all={len(Rows)}, stellar arrivals={int(Rows['Migrated'].sum())}, "
              f"populated host bins={int((Total > 0.0).sum())}, zero-arrival bins={int(((Total > 0.0) & (Nuclear == 0.0)).sum())}.")
    Ax.set_xscale("log")
    Ax.set_yscale("log")
    Ax.set_ylim(top=1.3)
    Ax.set_xlabel(r"$z=0$ descendant halo mass $M_{\rm h,0}$ [$M_\odot$]")
    Ax.set_ylabel(r"Stellar cluster migration fraction $f_{\rm migr}$")
    Ax.set_title(rf"Arrivals by $z={FinalRedshift:g}$; cluster birth-mass bins: 0.5 dex", fontsize=14)
    Ax.tick_params(which="both", top=True, right=True)
    MassBar = Fig.colorbar(mpl.cm.ScalarMappable(norm=Norm, cmap=Cmap), ax=Ax, pad=0.02)
    MassBar.set_label(r"Cluster birth mass $M_{\rm sc,0}$ [$M_\odot$]")
    _save_figure(Fig, PlotDir / "Fig.10_cluster_sunk_fraction.pdf")

def BuildFig11ClusterFateCatalogue(*, OutDir, FinalGC, Metadata):
    """Match both public catalogs and retain every initially formed cluster."""
    if "final_redshift" not in Metadata:
        raise ValueError("Fig. 11 requires final_redshift in run_metadata.json.")
    FinalRedshift = check_finite_non_negative(Metadata["final_redshift"], name="Fig. 11 final redshift")
    Paths = sorted(Path(OutDir).glob("allcat_*.txt"))
    if len(Paths) != 1:
        raise ValueError("Fig. 11 requires exactly one formation catalog.")
    Columns = _read_comment_columns(Paths[0])
    Names = ["hid_z0", "logMh_form", "logMstar_form", "logM_form", "zform",
             "isMPB", "r_galaxy_kpc", "gc_radius_pc", "M_IMBH_init"]
    if len(set(Columns)) != len(Columns) or not set(Names).issubset(Columns):
        raise ValueError("Fig. 11 formation header is missing required or unique columns.")
    FinalColumns = _read_comment_columns(_final_gcs_path(OutDir))
    SavedSchema = Metadata.get("plot_schema", {}).get("finalGCs")
    if SavedSchema is not None and list(SavedSchema) != FinalColumns:
        raise ValueError("Fig. 11 final-GC header disagrees with the metadata schema.")
    Required = ["halo_id_z0", "gc_index_halo", "status", "m_init_msun", "M_GC_final",
                "r_final_kpc", "M_IMBH_init", "M_IMBH_final", "volume_weight_tng50", "lookback_time_init_gyr"]
    if not set(Required).issubset(FinalGC.columns):
        raise ValueError("Fig. 11 final-GC table is missing required columns or volume weights.")
    if Metadata.get("initial_imbh_mass_column", "M_IMBH_init") != "M_IMBH_init":
        raise ValueError("Fig. 11 does not recognize this run's initial-seed column.")
    Formed = pd.read_csv(Paths[0], sep=r"\s+", comment="#", header=None, names=Columns,
                         usecols=Names, dtype={"hid_z0": str})
    if len(Formed) != len(FinalGC) or Formed.empty:
        raise ValueError("Fig. 11 requires matching, nonempty formation and final catalogs.")
    Formed["hid_z0"] = _integer_values(Formed["hid_z0"], "Fig. 11 birth halo IDs", non_negative=True)
    if (
        not np.array_equal(Formed["hid_z0"], _integer_values(FinalGC["halo_id_z0"], "Fig. 11 final halo IDs", non_negative=True))
        or not np.array_equal(Formed.groupby("hid_z0", sort=False).cumcount().to_numpy() + 1,
                              _integer_values(FinalGC["gc_index_halo"], "Fig. 11 GC ordering", non_negative=True))
    ):
        raise ValueError("Fig. 11 formation/final halo identities or within-halo ordering disagree.")
    Numeric = Formed[Names[1:]].apply(pd.to_numeric, errors="raise")
    FinalValues = FinalGC[["m_init_msun", "M_GC_final", "r_final_kpc", "M_IMBH_init",
                           "M_IMBH_final", "volume_weight_tng50", "lookback_time_init_gyr"]].apply(pd.to_numeric, errors="raise")
    if (
        not np.isfinite(Numeric).all().all() or not np.isfinite(FinalValues).all().all()
        or not Numeric["isMPB"].isin([0, 1]).all()
        or Numeric[["r_galaxy_kpc", "gc_radius_pc"]].le(0.0).any().any()
        or Numeric["M_IMBH_init"].lt(0.0).any() or Numeric["zform"].lt(FinalRedshift - 1.0e-6).any()
        or FinalValues.lt(0.0).any().any() or FinalValues["volume_weight_tng50"].le(0.0).any()
    ):
        raise ValueError("Fig. 11 contains invalid birth/final properties or volume weights.")
    InitialMass = 10.0**Numeric["logM_form"].to_numpy(dtype=float)
    SeedMass = FinalValues["M_IMBH_init"].to_numpy(dtype=float)
    # Public log GC masses have five decimals; seed masses have eight significant digits.
    if (
        not np.isfinite(InitialMass).all() or np.any(InitialMass <= 0.0)
        or not np.allclose(InitialMass, FinalValues["m_init_msun"], rtol=2.0e-5, atol=0.0)
        or not np.allclose(Numeric["M_IMBH_init"], SeedMass, rtol=1.0e-7, atol=0.0)
        or not np.array_equal(Numeric["M_IMBH_init"].gt(0.0), SeedMass > 0.0)
    ):
        raise ValueError("Fig. 11 formation/final initial GC or IMBH masses disagree.")
    FinalTimeGyr = Redshift2CosmicAge(z=FinalRedshift, time_unit="Gyr")
    # Use age at the common final epoch for every fate, including terminated clusters.
    ClusterAgeGyr = FinalTimeGyr - Numeric["zform"].map({
        Redshift: Redshift2CosmicAge(z=float(Redshift), time_unit="Gyr") for Redshift in Numeric["zform"].unique()
    }).to_numpy(dtype=float)
    SavedAgeGyr = FinalValues["lookback_time_init_gyr"].to_numpy(dtype=float) - (
        Redshift2CosmicAge(z=float(Metadata["lookback_time_origin_redshift"]), time_unit="Gyr") - FinalTimeGyr
    )
    if np.any(ClusterAgeGyr < 0.0) or not np.allclose(ClusterAgeGyr, SavedAgeGyr, rtol=1.0e-7, atol=1.0e-8):
        raise ValueError("Fig. 11 formation redshifts and saved birth times give inconsistent cluster ages.")
    Status = _integer_values(FinalGC["status"], "Fig. 11 statuses")
    StellarMass = FinalValues["M_GC_final"].to_numpy(dtype=float)
    Radius = FinalValues["r_final_kpc"].to_numpy(dtype=float)
    # Check stored carrier/sink properties against the available evo.py status convention.
    SinkRadius = check_finite_positive(Metadata["min_rad_kpc"], name="Fig. 11 sink radius")
    if (
        np.any(np.isin(Status, [-1, 1]) & (StellarMass <= 0.0))
        or np.any(np.isin(Status, [0, -2, 2]) & (StellarMass > 0.0))
        or np.any(np.isin(Status, [-2, 2]) & (SeedMass <= 0.0))
        or np.any(np.isin(Status, [-1, -2]) & (Radius > SinkRadius * (1.0 + 1.0e-7)))
        or np.any(np.isin(Status, [1, 2]) & (Radius <= SinkRadius * (1.0 - 1.0e-7)))
    ):
        raise ValueError("Fig. 11 statuses disagree with stored carrier masses or sink radii; investigate the run's status convention.")
    Data = pd.DataFrame({
        "InitialMass": InitialMass,
        "BirthRadiusKpc": Numeric["r_galaxy_kpc"].to_numpy(dtype=float),
        "ClusterAgeGyr": ClusterAgeGyr,
        "SeedMass": SeedMass,
        "Weight": FinalValues["volume_weight_tng50"].to_numpy(dtype=float),
        "Status": Status,
        "MainBranch": Numeric["isMPB"].to_numpy(dtype=int),
    })
    if (
        len(Data) != len(Formed)
        or not np.isclose(Data["SeedMass"].sum(), Numeric["M_IMBH_init"].sum(), rtol=1.0e-7)
    ):
        raise ValueError("Fig. 11 full cluster count or birth seed-mass accounting disagrees.")
    print(f"Fig. 11 matched and retained all {len(Data)} initially formed clusters, "
          f"birth seed mass={Data['SeedMass'].sum():.12g} Msun; z={FinalRedshift:g}, fit={Metadata.get('fit', 'unspecified')}.")
    return Data

def BuildFig11ClusterFateStatistics(*, Data):
    """Tabulate full-population fate counts, with optional birth-seed mass diagnostics."""
    if Data.empty or not np.isfinite(Data[["InitialMass", "BirthRadiusKpc", "ClusterAgeGyr", "SeedMass", "Weight"]]).all().all():
        raise ValueError("Fig. 11 requires finite, nonempty cluster data.")
    if Data[["InitialMass", "BirthRadiusKpc", "Weight"]].le(0.0).any().any() or Data["SeedMass"].lt(0.0).any():
        raise ValueError("Fig. 11 cluster masses, birth radii, and weights must be positive; seed masses may be zero.")
    if Data["ClusterAgeGyr"].lt(0.0).any():
        raise ValueError("Fig. 11 cluster ages must be nonnegative.")
    Status = _integer_values(Data["Status"], "Fig. 11 cluster statuses")
    Fates = [(-1, "sunk cluster", "#2166AC", "SunkGC"), (-2, "sunk IMBH", "#67A9CF", "SunkBH"),
             (2, "wandering IMBH", "#E69F00", "WanderingBH"), (1, "surviving cluster", "#BDBDBD", "SurvivingGC"),
             (0, "disrupted/exhausted cluster", "#CC79A7", "Status0")]
    for Code in sorted(set(Status) - {-1, -2, 2, 1, 0}):
        Label = f"Unresolved (status {Code})"
        Fates.append((Code, Label, "#CC79A7", f"Status{Code}"))
        warnings.warn(f"Fig. 11 retains {int((Status == Code).sum())} status {Code} clusters as {Label}; "
                      f"initial GC mass={Data.loc[Status == Code, 'InitialMass'].sum():.12g} Msun, "
                      f"initial seed mass={Data.loc[Status == Code, 'SeedMass'].sum():.12g} Msun. "
                      "This is outside the five expected cluster fates; investigate the run implementation.")
    Weight = Data["Weight"].to_numpy(dtype=float)
    SeedMass = Data["SeedMass"].to_numpy(dtype=float)
    Statistics = []
    for Quantity, Unit, Values, Limits in [
        ("InitialGCMass", "Msun", Data["InitialMass"], ()),
        ("BirthGalactocentricDistance", "kpc", Data["BirthRadiusKpc"], (-3.0, 2.0)),
        ("ClusterAge", "Gyr", Data["ClusterAgeGyr"], ()),
    ]:
        BinValues = Values.to_numpy(dtype=float)
        if Quantity == "ClusterAge":
            # Linear 0.1 Gyr bins retain newborn clusters and stop at the sample's upper edge.
            BinEdges = np.arange(0.0, max(0.1, math.ceil(BinValues.max() / 0.1) * 0.1) + 0.05, 0.1)
        else:
            BinValues = np.log10(BinValues)
            BinEdges = _regular_log_bin_edges(np.concatenate([BinValues, Limits]), 0.25)
        # Assign the rightmost edge to the final bin, as in numpy.histogram.
        BinIndex = np.searchsorted(BinEdges, BinValues, side="right") - 1
        BinIndex[BinValues == BinEdges[-1]] = len(BinEdges) - 2
        if np.any(BinIndex < 0) or np.any(BinIndex >= len(BinEdges) - 1):
            raise ValueError("Fig. 11 bins do not contain every initially formed cluster.")
        Totals = [np.bincount(BinIndex, weights=Weights, minlength=len(BinEdges) - 1)
                  for Weights in (None, Weight, SeedMass, Weight * SeedMass)]
        Populated = Totals[0] > 0
        Table = pd.DataFrame({
            "Population": "AllInitiallyFormedClusters", "Quantity": Quantity, "Unit": Unit,
            "BinLower": BinEdges[:-1] if Quantity == "ClusterAge" else 10.0**BinEdges[:-1],
            "BinUpper": BinEdges[1:] if Quantity == "ClusterAge" else 10.0**BinEdges[1:],
            "RawTotal": Totals[0], "WeightedTotal": Totals[1],
            "SeedMassTotalMsun": Totals[2], "WeightedSeedMassTotalMsun": Totals[3],
            "Populated": Populated, "LowCount": Populated & (Totals[0] < 30),
        })
        CategoryTotals = []
        for Code, Label, Color, Key in Fates:
            Mask = Status == Code
            Binned = [np.bincount(BinIndex[Mask], weights=Weights[Mask] if Weights is not None else None,
                                  minlength=len(BinEdges) - 1)
                      for Weights in (None, Weight, SeedMass, Weight * SeedMass)]
            CategoryTotals.append(Binned)
            for Name, ValuesByBin in zip(
                [f"RawCount{Key}", f"WeightedCount{Key}", f"SeedMass{Key}Msun", f"WeightedSeedMass{Key}Msun"], Binned,
            ):
                Table[Name] = ValuesByBin
            for Prefix, Numerator, Denominator in [
                ("NumberFraction", Binned[1], Totals[1]), ("SeedMassFraction", Binned[3], Totals[3]),
            ]:
                # Unseeded clusters count in f_N; seed-mass fractions require nonzero seed mass.
                Valid = Denominator > 0.0
                Fraction = np.divide(Numerator, Denominator, out=np.full(len(Populated), np.nan), where=Valid)
                if np.any((Fraction[Valid] < 0.0) | (Fraction[Valid] > 1.0 + 1.0e-12)):
                    raise ValueError("Fig. 11 contains a fate fraction outside [0, 1].")
                Table[Prefix + Key] = Fraction
                # Integrate fractions using their own denominators, not an unweighted mean.
                if Valid.any() and not np.isclose(np.sum(Fraction[Valid] * Denominator[Valid]) / Denominator.sum(),
                                  Numerator.sum() / Denominator.sum(), rtol=1.0e-12, atol=1.0e-14):
                    raise ValueError("Fig. 11 integrated fate fractions disagree.")
        if not np.allclose(np.sum(CategoryTotals, axis=0), Totals, rtol=1.0e-12, atol=1.0e-8):
            raise ValueError("Fig. 11 categories do not partition the full cluster population.")
        for Index, DirectWeights in enumerate((np.ones(len(Data)), Weight, SeedMass, Weight * SeedMass)):
            if not np.isclose(Totals[Index].sum(), DirectWeights.sum(), rtol=1.0e-12, atol=1.0e-8):
                raise ValueError("Fig. 11 binned count or seed mass disagrees with the input total.")
            for FateIndex, (Code, Label, Color, Key) in enumerate(Fates):
                if not np.isclose(np.sum(CategoryTotals[FateIndex][Index]), DirectWeights[Status == Code].sum(),
                                  rtol=1.0e-12, atol=1.0e-8):
                    raise ValueError("Fig. 11 binned fate totals disagree with direct global statistics.")
        for Prefix in ("NumberFraction", "SeedMassFraction"):
            Fractions = Table[[Prefix + Key for Code, Label, Color, Key in Fates]].to_numpy(dtype=float)
            Valid = Populated if Prefix == "NumberFraction" else Table["WeightedSeedMassTotalMsun"].gt(0.0).to_numpy()
            if not np.allclose(Fractions[Valid].sum(axis=1), 1.0, rtol=1.0e-12, atol=1.0e-12):
                raise ValueError("Fig. 11 stacked fractions do not sum to unity.")
            Table["Sink" + Prefix] = Table[Prefix + "SunkGC"] + Table[Prefix + "SunkBH"]
        Statistics.append(Table)
    for Code, Label, Color, Key in Fates:
        Mask = Status == Code
        print(f"Fig. 11 {Label}: raw={int(Mask.sum())}, weighted={Weight[Mask].sum():.12g}, "
              f"seed mass={SeedMass[Mask].sum():.12g} Msun, weighted seed mass={(Weight[Mask] * SeedMass[Mask]).sum():.12g} Msun.")
    Sink = np.isin(Status, [-1, -2])
    print(f"Fig. 11 global nuclear delivery: number={Weight[Sink].sum() / Weight.sum():.12g}, "
          f"seed mass={(Weight[Sink] * SeedMass[Sink]).sum() / (Weight * SeedMass).sum() if np.any(SeedMass > 0.0) else np.nan:.12g}.")
    return pd.concat(Statistics, ignore_index=True), Fates

def PlotFig11GCBHFateFractions(*, OutDir, FinalGC, Metadata, PlotDir):
    """Plot number fractions for branch-local nuclear delivery and competing final fates."""
    Data = BuildFig11ClusterFateCatalogue(OutDir=OutDir, FinalGC=FinalGC, Metadata=Metadata)
    Statistics, Fates = BuildFig11ClusterFateStatistics(Data=Data)
    Statistics.insert(1, "FinalRedshift", float(Metadata["final_redshift"]))
    Fig, Axes = plt.subplots(1, 3, figsize=(16.5, 5.8), sharey=True, layout="compressed")
    Fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.01)
    for Column, Quantity in enumerate(("InitialGCMass", "BirthGalactocentricDistance", "ClusterAge")):
        Table = Statistics.loc[Statistics["Quantity"].eq(Quantity)]
        Edges = np.r_[Table["BinLower"].to_numpy(), Table["BinUpper"].iloc[-1]]
        Ax = Axes[Column]
        Ax.set_box_aspect(1)
        Lower = np.where(Table["Populated"], 0.0, np.nan)
        for Code, Label, Color, Key in Fates:
            Upper = Lower + Table["NumberFraction" + Key].to_numpy(dtype=float)
            # The actual edges and NaNs preserve measured steps and empty-bin gaps.
            Ax.stairs(Upper, Edges, baseline=Lower, fill=True, color=Color, linewidth=0.3)
            Lower = Upper
        Ax.stairs(Table["SinkNumberFraction"].to_numpy(dtype=float), Edges, baseline=None,
                  color="black", linewidth=1.7, zorder=3)
        for Bin in Table.loc[Table["LowCount"]].itertuples(index=False):
            Ax.axvspan(Bin.BinLower, Bin.BinUpper, facecolor="none", edgecolor="0.3",
                       hatch="////", linewidth=0.0, alpha=0.5, zorder=4)
        Ax.set_xscale("linear" if Quantity == "ClusterAge" else "log")
        Ax.set_xlim(Edges[0], Edges[-1])
        Ax.set_ylim(0.0, 1.0)
        Ax.set_yticks(np.linspace(0.0, 1.0, 6))
        Ax.tick_params(which="both", top=True, right=True)
        Ax.text(0.03, 0.95, f"({chr(97 + Column)})", transform=Ax.transAxes,
                va="top", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2})
    Axes[0].set_xlabel(r"$M_{\rm GC,init}\ (M_\odot)$")
    Axes[1].set_xlabel(r"$r_{\rm form}\ ({\rm kpc})$")
    Axes[2].set_xlabel(r"Cluster age $t_{\rm age}\ ({\rm Gyr})$")
    Axes[0].set_ylabel(r"Number fraction, $f_N$")
    Fig.suptitle(rf"All initially formed cluster fates at $z={float(Metadata['final_redshift']):g}$"
                 "\nNuclear arrival on any evolutionary branch", fontsize=15)
    LegendHandles = [
        *[Patch(facecolor=Color, label=Label) for Code, Label, Color, Key in Fates],
        Line2D([], [], color="black", linewidth=1.7, label=r"sunk faction, $f_{\rm sink}$"),
        Patch(facecolor="none", edgecolor="0.3", hatch="////", label=r"$N<30$"),
    ]
    # Split the key evenly across all three panels while keeping it inside the axes.
    for Ax, Handles in zip(Axes, np.array_split(LegendHandles, len(Axes))):
        Ax.legend(handles=list(Handles), loc="upper right", framealpha=0.85, edgecolor="none")
    PlotDir.mkdir(parents=True, exist_ok=True)
    Statistics.to_csv(PlotDir / "GC_BH_Fate_Fractions.csv", index=False, float_format="%.12g")
    print(f"Saved {PlotDir / 'GC_BH_Fate_Fractions.csv'}")
    _save_figure(Fig, PlotDir / "Fig.11_GC-BH_fate.pdf")
    return Statistics


MigrationData = BuildClusterMigrationCatalogue(OutDir=out_dir, FinalGC=final_gc, Metadata=metadata)
PlotFig08ClusterFate(Data=MigrationData, FinalRedshift=FinalZ, PlotDir=plot_dir)
PlotFig09ClusterMassDistributions(Data=MigrationData, FinalRedshift=FinalZ, PlotDir=plot_dir)
PlotFig10ClusterMigrationFraction(Data=MigrationData, FinalRedshift=FinalZ, PlotDir=plot_dir)
PlotFig11GCBHFateFractions(OutDir=out_dir, FinalGC=final_gc, Metadata=metadata, PlotDir=plot_dir)
PlotFig08ClusterFate(Data=MigrationData, FinalRedshift=FinalZ, PlotDir=plot_dir, PhysicalUnits=True)
