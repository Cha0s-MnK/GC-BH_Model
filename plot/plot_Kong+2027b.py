#!/usr/bin/env python3
"""
Kong et al. 2027 suite b figures for the High-z SMBH Seeds project.

Run without arguments for the paper and LRD references. Use --out_dir RUN for the simulation suite. See --help for archive replays.
Author: Chuizheng Kong
Date:   2026-12-10
"""
# Licensed under BSD-3-Clause License - see LICENSE

import argparse
import json
import math
import os
from pathlib import Path
import sys
import warnings

THREAD_CAP_DEFAULT = str(min(64, max(1, os.cpu_count() or 1)))
for env_name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(env_name, THREAD_CAP_DEFAULT)

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "mathtext.default": "regular",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "text.usetex": False,
    "text.latex.preamble": r"\usepackage{amsmath} \usepackage{bm}",
})
import numpy as np
import pandas as pd
from scipy import special
from tempfile import TemporaryDirectory
from scipy.special import gammainc
from matplotlib.backends.backend_pdf import PdfPages
from scipy.integrate import cumulative_trapezoid
from matplotlib.ticker import MultipleLocator
import gzip
import shutil
from collections import defaultdict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import *
from evo import STAT_SUNK_GC, read_haloevo_mpb  # noqa: E402
from run import (  # noqa: E402
    VALID_EVOLUTION_STATUS,
    _interpolate_mpb_logmh_at_redshift,
    _mpb_branch_id,
    _read_full_tree_numeric,
)

DATA_ROOT = PROJECT_ROOT / "data"
FSPS_ROOT = PROJECT_ROOT / "FSPS"
FIGURE_01_FILENAME = "Fig.01_RotationCurve.pdf"
FIGURE_02_FILENAME = "Fig.02_UVmag.pdf"
FIGURE_03_FILENAME = "Fig.03_distr.pdf"
FIGURE_04_FILENAME = "Fig.04_assembly.pdf"
SCORE_COLUMNS = (
    "halo_id_z0", "redshift", "nsc_mass_msun", "log10_nsc_mass",
    "central_bh_mass_msun", "log10_central_bh_mass", "formed_mass_6pc_msun",
    "weighted_age_gyr", "weighted_feh", "m1450_per_msun", "M_UV",
    "rotation_score", "rotation_n_points", "n_gc_contributors",
    "n_uv_valid_contributors", "n_uv_age_nearest_grid", "n_uv_feh_nearest_grid",
    "n_uv_any_nearest_grid", "min_raw_age_gyr", "max_raw_age_gyr",
    "min_raw_feh", "max_raw_feh", "min_eval_age_gyr", "max_eval_age_gyr",
    "min_eval_feh", "max_eval_feh", "missing_reason",
)

FIG01_SERSIC_INDEX = 2.2
FIG01_REDSHIFT_ATOL = 0.1
FIG01_MATCH_RADIUS_RANGE_PC = (10.0, 160.0)
FIG01_SCATTER_PERCENTILES = (16.0, 84.0)
FIG01_VELOCITY_SIN_I = np.sin(np.radians(52.0))
FIG01_RADIUS_MAX_PC = 160.0
FIG01_HALO_MASS_WINDOW_DEX = 0.1
FIG01_MOKA3D_LOG_MASS = 7.7
QSO1_MUV_AB = -16.98
QSO1_MUV_2026_AB = -15.60
QSO1_NSC_APERTURE_PC = 6.0
UV_APERTURES_PC = np.arange(1.0, 11.0, 1.0)
UV_MODEL_SPECS = (("BC03 (stage 2)", DATA_ROOT / 'lrd/bc03.csv'),)
UV_CALIBRATION_COLUMNS = ("age_gyr", "log10_age_gyr", "feh", "z_ratio", "M1450_AB_per_Msun")
FIG03_DISTR_BIN_WIDTH_DEX = 0.5
FIG04_TARGET_REDSHIFT = 7.0
FIG04_REDSHIFT_ROW_ATOL = 1.0e-10
FIG04_MAX_PANELS = 9
FIG04_SATELLITE_CMAP = "jet"
TNG_TARGET_MANIFEST_FILENAME = "target_manifest_dark.csv"
TNG_TARGET_METADATA_FILENAME = "targets_z0_dark.json"
TNG_TREE_LOOKUP_FILENAME = "halo_tree_lookup.csv"
TNG_FIXED_TREE_ROOT = DATA_ROOT / "fixed_trees"

def _integer_values(values, name, non_negative=False):
    raw = np.asarray(values, dtype=object).reshape(-1)
    parsed = []
    for index, value in enumerate(raw):
        integer = parse_exact_int64(value, name=f"{name}[{index}]")
        if non_negative and integer < 0:
            raise ValueError(f"{name}[{index}] must be non-negative; got {integer}.")
        parsed.append(integer)
    return np.asarray(parsed, dtype=np.int64)


def _read_headered_whitespace_table(path):
    columns = None
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") and line[1:].strip():
                columns = line[1:].strip().split()
                break
    if columns is None:
        raise ValueError(f"Cannot find header columns in {path}")
    raw = pd.read_csv(path, sep=r"\s+", comment="#", header=None, dtype=str, engine="python")
    raw = raw.iloc[:, :len(columns)].copy()
    raw.columns = columns[:raw.shape[1]]
    return raw


def _lookback_to_z0_gyr(redshift):
    return Redshift2CosmicAge(0.0) - Redshift2CosmicAge(float(redshift))


def interpolate_formed_mass_inside_aperture(deposit_profile, halo_id, aperture_pc=QSO1_NSC_APERTURE_PC):
    if "cumulative_formed_mass_msun" not in deposit_profile:
        return np.nan
    halo_ids = _integer_values(deposit_profile["halo_ids"], "deposit halo IDs", non_negative=True)
    matches = np.flatnonzero(halo_ids == np.int64(parse_exact_int64(halo_id, name="deposit lookup halo ID")))
    if len(matches) != 1:
        return np.nan
    index = int(matches[0])
    radius = np.asarray(deposit_profile["r_outer_kpc"][index], dtype=float) * 1.0e3
    cumulative = np.asarray(deposit_profile["cumulative_formed_mass_msun"][index], dtype=float)
    if (len(radius) == 0 or len(radius) != len(cumulative) or np.any(~np.isfinite(radius))
            or np.any(~np.isfinite(cumulative)) or np.any(cumulative < 0.0)
            or np.any(np.diff(radius) <= 0.0) or float(aperture_pc) < radius[0]
            or float(aperture_pc) > radius[-1]):
        return np.nan
    return float(np.interp(float(aperture_pc), radius, cumulative))


def select_qso1_gc_contributors(final_gc, halo_id, lookback_qso1_gyr):
    required = [
        "halo_id_z0", "status", "M_GC_final", "m_init_msun",
        "lookback_time_final_gyr", "lookback_time_init_gyr", "feh",
    ]
    missing = [name for name in required if name not in final_gc.columns]
    if missing:
        return final_gc.iloc[0:0].copy(), f"final-GC catalogue missing {missing}"
    halo_ids = _integer_values(final_gc["halo_id_z0"], "final-GC parent halo IDs", non_negative=True)
    wanted = np.int64(parse_exact_int64(halo_id, name="QSO1 final-GC halo ID"))
    rows = final_gc.loc[halo_ids == wanted].copy()
    if len(rows) == 0:
        return rows, "no final-GC rows for halo"
    status = _integer_values(rows["status"], "selected final-GC statuses")
    lookback_final = pd.to_numeric(rows["lookback_time_final_gyr"], errors="coerce").to_numpy(dtype=float)
    lookback_init = pd.to_numeric(rows["lookback_time_init_gyr"], errors="coerce").to_numpy(dtype=float)
    mask = (
        (status == STAT_SUNK_GC) & np.isfinite(lookback_final) & np.isfinite(lookback_init)
        & (lookback_final >= float(lookback_qso1_gyr))
        & (lookback_init >= float(lookback_qso1_gyr))
    )
    contributors = rows.loc[mask].copy()
    if len(contributors) == 0:
        return contributors, "no clean STAT_SUNK_GC contributors before QSO1"
    return contributors, ""


def estimate_old_nsc_uv_mag(formed_mass_msun, contributors, lookback_eval_gyr, uv_calibration):
    formed_mass = float(formed_mass_msun) if np.isfinite(formed_mass_msun) else np.nan
    result = {
        "formed_mass_msun": formed_mass,
        "weighted_age_gyr": np.nan,
        "weighted_feh": np.nan,
        "m1450_per_msun": np.nan,
        "M_UV": np.nan,
        "n_contributors": int(len(contributors)),
        "n_uv_valid_contributors": 0,
        "n_uv_age_nearest_grid": 0,
        "n_uv_feh_nearest_grid": 0,
        "n_uv_any_nearest_grid": 0,
        "min_raw_age_gyr": np.nan,
        "max_raw_age_gyr": np.nan,
        "min_raw_feh": np.nan,
        "max_raw_feh": np.nan,
        "min_eval_age_gyr": np.nan,
        "max_eval_age_gyr": np.nan,
        "min_eval_feh": np.nan,
        "max_eval_feh": np.nan,
        "uv_table_path": str(uv_calibration["path"]),
        "uv_mode": str(uv_calibration["uv_mode"]),
        "missing_reason": "",
    }
    if not (np.isfinite(formed_mass_msun) and float(formed_mass_msun) > 0.0):
        result["missing_reason"] = "formed aperture mass unavailable"
        return result
    if len(contributors) == 0:
        result["missing_reason"] = "no usable GC-origin age weights"
        return result

    age = pd.to_numeric(contributors["lookback_time_init_gyr"], errors="coerce").to_numpy(dtype=float) - float(lookback_eval_gyr)
    weights = pd.to_numeric(contributors["M_GC_final"], errors="coerce").to_numpy(dtype=float)
    fallback = pd.to_numeric(contributors["m_init_msun"], errors="coerce").to_numpy(dtype=float)
    weights = weights.copy()
    bad_weights = ~np.isfinite(weights) | (weights <= 0.0)
    weights[bad_weights] = fallback[bad_weights]
    feh = pd.to_numeric(contributors["feh"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(age) & (age > 0.0) & np.isfinite(feh) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(valid):
        result["missing_reason"] = "no finite positive GC-origin UV age, [Fe/H], and weight tuples"
        return result

    age, feh, weights = age[valid], feh[valid], weights[valid]
    age_grid = np.asarray(uv_calibration["age_gyr"], dtype=float)
    log_age_grid = np.asarray(uv_calibration["log10_age_gyr"], dtype=float)
    feh_grid = np.asarray(uv_calibration["feh"], dtype=float)
    m1450_grid = np.asarray(uv_calibration["m1450_grid"], dtype=float)
    age_nearest = (age < age_grid[0]) | (age > age_grid[-1])
    feh_nearest = (feh < feh_grid[0]) | (feh > feh_grid[-1])
    if np.any(feh_nearest):
        warnings.warn(
            f"{uv_calibration['uv_mode']} UV metallicity outside native grid clipped to {feh_grid[0]:.2f} <= feh <= {feh_grid[-1]:.2f}.",
            RuntimeWarning,
            stacklevel=2,
        )
    eval_age = np.clip(age, age_grid[0], age_grid[-1])
    eval_feh = np.clip(feh, feh_grid[0], feh_grid[-1])
    log_age = np.log10(eval_age)
    m1450 = np.full(age.shape, np.nan, dtype=float)
    for index, (x, y) in enumerate(zip(log_age, eval_feh)):
        i = int(np.clip(np.searchsorted(log_age_grid, x, side="right") - 1, 0, len(log_age_grid) - 2))
        j = int(np.clip(np.searchsorted(feh_grid, y, side="right") - 1, 0, len(feh_grid) - 2))
        x0, x1 = log_age_grid[i], log_age_grid[i + 1]
        y0, y1 = feh_grid[j], feh_grid[j + 1]
        tx = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
        ty = 0.0 if y1 == y0 else (y - y0) / (y1 - y0)
        m1450[index] = ((1.0 - tx) * (1.0 - ty) * m1450_grid[i, j]
                        + tx * (1.0 - ty) * m1450_grid[i + 1, j]
                        + (1.0 - tx) * ty * m1450_grid[i, j + 1]
                        + tx * ty * m1450_grid[i + 1, j + 1])
    valid = np.isfinite(m1450)
    if not np.any(valid):
        result["missing_reason"] = "non-finite FSPS UV interpolation"
        return result
    age, feh, weights = age[valid], feh[valid], weights[valid]
    eval_age, eval_feh = eval_age[valid], eval_feh[valid]
    age_nearest, feh_nearest = age_nearest[valid], feh_nearest[valid]
    m1450 = m1450[valid]
    luminosity = np.power(10.0, -0.4 * m1450)
    weighted_luminosity = float(np.average(luminosity, weights=weights))
    if not (np.isfinite(weighted_luminosity) and weighted_luminosity > 0.0):
        result["missing_reason"] = "non-finite composite stellar UV luminosity"
        return result
    m1450_per_msun = float(-2.5 * np.log10(weighted_luminosity))
    result.update({
        "weighted_age_gyr": float(np.average(age, weights=weights)),
        "weighted_feh": float(np.average(feh, weights=weights)),
        "m1450_per_msun": m1450_per_msun,
        "M_UV": float(m1450_per_msun - 2.5 * np.log10(float(formed_mass_msun))),
        "n_uv_valid_contributors": int(len(age)),
        "n_uv_age_nearest_grid": int(np.sum(age_nearest)),
        "n_uv_feh_nearest_grid": int(np.sum(feh_nearest)),
        "n_uv_any_nearest_grid": int(np.sum(age_nearest | feh_nearest)),
        "min_raw_age_gyr": float(np.min(age)),
        "max_raw_age_gyr": float(np.max(age)),
        "min_raw_feh": float(np.min(feh)),
        "max_raw_feh": float(np.max(feh)),
        "min_eval_age_gyr": float(np.min(eval_age)),
        "max_eval_age_gyr": float(np.max(eval_age)),
        "min_eval_feh": float(np.min(eval_feh)),
        "max_eval_feh": float(np.max(eval_feh)),
    })
    return result


def estimate_uv_magnitude_apertures(deposit_profile, final_gc, halo_id, uv_calibrations):
    selection_lookback = _lookback_to_z0_gyr(7.04)
    age_lookback = _lookback_to_z0_gyr(7.04)
    contributors, reason = select_qso1_gc_contributors(final_gc, halo_id, selection_lookback)
    if reason:
        raise ValueError(f"Fig. 02 selected halo {int(halo_id)} has no usable 7.04-selected UV contributors: {reason}.")
    rows = []
    for aperture_pc in UV_APERTURES_PC:
        formed_mass = interpolate_formed_mass_inside_aperture(deposit_profile, halo_id, float(aperture_pc))
        if not np.isfinite(formed_mass) or formed_mass <= 0.0:
            raise ValueError(f"Fig. 02 selected halo {int(halo_id)} has no positive initially formed mass at R_UV={float(aperture_pc):.1f} pc.")
        row = {"aperture_pc": float(aperture_pc), "formed_mass_msun": float(formed_mass)}
        for uv_calibration in uv_calibrations:
            uv = estimate_old_nsc_uv_mag(formed_mass, contributors, age_lookback, uv_calibration)
            if uv["missing_reason"] or not np.isfinite(float(uv["M_UV"])):
                raise ValueError(f"Fig. 02 selected halo {int(halo_id)} cannot evaluate {uv_calibration['uv_mode']} at R_UV={float(aperture_pc):.1f} pc: {uv['missing_reason'] or 'non-finite UV magnitude'}.")
            row[uv_calibration["uv_mode"]] = float(uv["M_UV"])
        rows.append(row)
    return pd.DataFrame(rows)


def _velocity_profile_data(deposit_profile, z_rows, background_by_halo, best_halo_id=None):
    profile_halo_ids = _integer_values(deposit_profile["halo_ids"], "Fig. 01 profile halo IDs", non_negative=True)
    if best_halo_id is not None:
        mass = pd.to_numeric(z_rows["log10_halo_mass_at_redshift"], errors="coerce").to_numpy(dtype=float)
        ids = _integer_values(z_rows["halo_id_z0"], "Fig. 01 velocity-profile halo IDs", non_negative=True)
        matches = np.flatnonzero(ids == np.int64(parse_exact_int64(best_halo_id, name="Fig. 01 best halo ID")))
        if len(matches) != 1:
            raise ValueError(f"Fig. 01 best halo_id_z0={int(best_halo_id)} is not unique in z_rows.")
        best_index = int(matches[0])
        available = pd.to_numeric(z_rows.get("halo_mass_available", 1.0), errors="coerce").to_numpy(dtype=float) == 1.0
        if not available[best_index] or not np.isfinite(mass[best_index]):
            raise ValueError(f"Fig. 01 best halo_id_z0={int(best_halo_id)} has no valid redshift-resolved halo mass.")
        keep = available & np.isfinite(mass) & (np.abs(mass - mass[best_index]) <= FIG01_HALO_MASS_WINDOW_DEX)
        z_rows = z_rows.loc[keep].copy()
        profile_keep = np.isin(profile_halo_ids, _integer_values(z_rows["halo_id_z0"], "Fig. 01 filtered halo IDs", non_negative=True))
        if not np.any(profile_keep):
            raise ValueError("Fig. 01 halo-mass filter removed every deposit profile.")
        deposit_profile = dict(deposit_profile)
        deposit_profile["halo_ids"] = profile_halo_ids[profile_keep]
        for name in ("r_outer_kpc", "cumulative_mass_msun", "cumulative_formed_mass_msun"):
            if name in deposit_profile:
                deposit_profile[name] = [value for value, keep_value in zip(deposit_profile[name], profile_keep) if keep_value]

    selected_ids = _integer_values(z_rows["halo_id_z0"], "Fig. 01 selected halo IDs", non_negative=True)
    bh_by_halo = dict(zip(selected_ids, pd.to_numeric(z_rows["central_bh_mass_final_msun"], errors="coerce").to_numpy(dtype=float)))
    profile_halo_ids = _integer_values(deposit_profile["halo_ids"], "Fig. 01 profile halo IDs", non_negative=True)
    if set(bh_by_halo) != set(int(value) for value in profile_halo_ids):
        raise ValueError("Fig. 01 deposit-profile halo IDs do not match selected redshift rows.")
    first_radii = [float(value[0]) * 1.0e3 for value in deposit_profile["r_outer_kpc"]]
    last_radii = [float(value[-1]) * 1.0e3 for value in deposit_profile["r_outer_kpc"]]
    radius_min = max(1.0, max(first_radii))
    radius_max = min(FIG01_RADIUS_MAX_PC, min(last_radii))
    if radius_max < FIG01_MATCH_RADIUS_RANGE_PC[1]:
        raise ValueError(f"Fig. 01 deposit radial coverage is insufficient: {radius_min:.6g}-{radius_max:.6g} pc.")
    radius_pc = np.unique(np.concatenate([np.geomspace(radius_min, radius_max, 256), FIG01_MATCH_RADIUS_RANGE_PC]))
    component_profiles = {name: [] for name in ("deposited_stars", "sersic_stars", "nfw", "central_bh")}
    velocity_profiles = []
    for halo_id, outer_kpc, cumulative in zip(deposit_profile["halo_ids"], deposit_profile["r_outer_kpc"], deposit_profile["cumulative_mass_msun"]):
        outer_pc = np.asarray(outer_kpc, dtype=float) * 1.0e3
        deposited = np.asarray(cumulative, dtype=float)
        stellar = np.interp(radius_pc, outer_pc, deposited)
        parameters = background_by_halo[int(halo_id)]
        halo_mass = float(parameters["halo_mass_msun"])
        stellar_mass = float(parameters["mstar_msun"])
        effective_radius_pc = float(parameters["r_e_kpc"]) * 1.0e3
        scale_radius_pc = float(parameters["r_s_kpc"]) * 1.0e3
        c_vir = float(parameters["c_vir"])
        nfw_denominator = np.log1p(c_vir) - c_vir / (1.0 + c_vir)
        radius_over_scale = radius_pc / scale_radius_pc
        nfw = halo_mass * (np.log1p(radius_over_scale) - radius_over_scale / (1.0 + radius_over_scale)) / nfw_denominator
        sersic_p, sersic_b = Sersic_coefs(FIG01_SERSIC_INDEX)
        sersic_shape = FIG01_SERSIC_INDEX * (3.0 - sersic_p)
        sersic_argument = sersic_b * (radius_pc / effective_radius_pc) ** (1.0 / FIG01_SERSIC_INDEX)
        sersic = stellar_mass * special.gammainc(sersic_shape, sersic_argument)
        central_bh = float(bh_by_halo[int(halo_id)])
        # One enclosed-mass budget for both the ranking and the plotted curve.
        # Each component is in Msun; radius_pc and G_Arepo use pc.
        masses = {"deposited_stars": stellar, "sersic_stars": sersic,
                  "nfw": nfw, "central_bh": np.full_like(radius_pc, central_bh)}
        if set(masses) != set(component_profiles) or not np.all(np.isfinite(nfw) & (nfw > 0)):
            raise ValueError(f"Missing or invalid rotation component for halo {halo_id}")
        total = sum(masses.values())
        velocity = FIG01_VELOCITY_SIN_I * np.sqrt(G_Arepo * total / radius_pc)
        for name, values in masses.items():
            component_profiles[name].append(FIG01_VELOCITY_SIN_I * np.sqrt(G_Arepo * values / radius_pc))
        v2 = sum(component_profiles[k][-1] ** 2
                 for k in ("central_bh", "deposited_stars", "sersic_stars", "nfw"))
        if not np.all(np.isfinite(velocity)) or not np.allclose(velocity ** 2, v2, rtol=1e-12, atol=1e-12):
            raise ValueError(f"Rotation curve failed four-component closure for halo {halo_id}")
        velocity_profiles.append(velocity)
    return {"halo_ids": profile_halo_ids, "radius_pc": radius_pc, "velocity_profiles": np.asarray(velocity_profiles, dtype=float), "component_velocity_profiles": {name: np.asarray(values, dtype=float) for name, values in component_profiles.items()}}


def score_fig01_candidate_haloes(z_rows, deposit_profile, final_gc, uv_calibration, background_by_halo):
    if len(z_rows) == 0:
        return pd.DataFrame(columns=SCORE_COLUMNS), None
    profile = _velocity_profile_data(deposit_profile, z_rows, background_by_halo)
    Moka3dVelocityKmS = FIG01_VELOCITY_SIN_I * np.sqrt(
        G_Arepo * 10.0 ** FIG01_MOKA3D_LOG_MASS / profile["radius_pc"]
    )
    np.savez_compressed(plot_dir/'allprofiles.npz',r=profile['radius_pc'],h=profile['halo_ids'],v=profile['velocity_profiles'],ref=Moka3dVelocityKmS,**profile['component_velocity_profiles'])
    rotation_scores = {}
    # The log-spaced grid gives the RMS equal weight per interval in log radius.
    for halo_id, velocity in zip(profile["halo_ids"], profile["velocity_profiles"]):
        valid = np.isfinite(velocity) & np.isfinite(Moka3dVelocityKmS)
        if not np.all(valid):
            rotation_scores[int(halo_id)] = {
                "rotation_score": np.nan,
                "rotation_n_points": int(np.sum(valid)),
                "missing_reason": "non-finite model/MOKA3D velocity",
            }
            continue
        residual = velocity - Moka3dVelocityKmS
        rotation_scores[int(halo_id)] = {
            "rotation_score": float(np.sqrt(np.mean(residual ** 2))),
            "rotation_n_points": len(residual),
            "missing_reason": "",
        }

    lookback_qso1 = _lookback_to_z0_gyr(7.04)
    rows = []
    gc_groups = final_gc.groupby("halo_id_z0", sort=False)
    for row in z_rows.sort_values("halo_id_z0").itertuples(index=False):
        halo_id = int(row.halo_id_z0)
        nsc_mass = float(row.nsc_mass_msun)
        central_bh = float(row.central_bh_mass_final_msun)
        formed_mass = interpolate_formed_mass_inside_aperture(deposit_profile, halo_id)
        halo_gc = gc_groups.get_group(halo_id) if halo_id in gc_groups.indices else final_gc.iloc[:0]
        contributors, contributor_reason = select_qso1_gc_contributors(halo_gc, halo_id, lookback_qso1)
        uv = estimate_old_nsc_uv_mag(formed_mass, contributors, lookback_qso1, uv_calibration)
        missing = []
        if not np.isfinite(formed_mass) or formed_mass <= 0.0:
            missing.append("formed 6 pc mass unavailable")
        if contributor_reason:
            missing.append(contributor_reason)
        if uv["missing_reason"]:
            missing.append(uv["missing_reason"])
        M_UV = float(uv["M_UV"])
        uv_faint = np.isfinite(M_UV) and M_UV > QSO1_MUV_AB
        if np.isfinite(M_UV) and not uv_faint:
            missing.append(f"M_UV={M_UV:.2f} is not fainter than {QSO1_MUV_AB:.2f}")
        rotation_score = rotation_scores.get(halo_id, {"rotation_score": np.nan, "rotation_n_points": 0, "missing_reason": "MOKA3D rotation score unavailable"})
        if rotation_score["missing_reason"]:
            missing.append(rotation_score["missing_reason"])
        rows.append({
            "halo_id_z0": halo_id, "redshift": float(row.redshift), "nsc_mass_msun": nsc_mass,
            "log10_nsc_mass": float(np.log10(nsc_mass)) if np.isfinite(nsc_mass) and nsc_mass > 0.0 else np.nan,
            "central_bh_mass_msun": central_bh,
            "log10_central_bh_mass": float(np.log10(central_bh)) if np.isfinite(central_bh) and central_bh > 0.0 else np.nan,
            "formed_mass_6pc_msun": float(uv["formed_mass_msun"]), "weighted_age_gyr": float(uv["weighted_age_gyr"]),
            "weighted_feh": float(uv["weighted_feh"]) if np.isfinite(uv["weighted_feh"]) else np.nan,
            "m1450_per_msun": float(uv["m1450_per_msun"]) if np.isfinite(uv["m1450_per_msun"]) else np.nan,
            "M_UV": M_UV,
            "rotation_score": float(rotation_score["rotation_score"]),
            "rotation_n_points": int(rotation_score["rotation_n_points"]),
            "n_gc_contributors": int(uv["n_contributors"]), "n_uv_valid_contributors": int(uv["n_uv_valid_contributors"]),
            "n_uv_age_nearest_grid": int(uv["n_uv_age_nearest_grid"]), "n_uv_feh_nearest_grid": int(uv["n_uv_feh_nearest_grid"]),
            "n_uv_any_nearest_grid": int(uv["n_uv_any_nearest_grid"]), "min_raw_age_gyr": float(uv["min_raw_age_gyr"]),
            "max_raw_age_gyr": float(uv["max_raw_age_gyr"]), "min_raw_feh": float(uv["min_raw_feh"]),
            "max_raw_feh": float(uv["max_raw_feh"]), "min_eval_age_gyr": float(uv["min_eval_age_gyr"]),
            "max_eval_age_gyr": float(uv["max_eval_age_gyr"]), "min_eval_feh": float(uv["min_eval_feh"]),
            "max_eval_feh": float(uv["max_eval_feh"]), "missing_reason": "; ".join(dict.fromkeys(missing)),
        })
    score_table = pd.DataFrame(rows, columns=SCORE_COLUMNS)
    score_table.to_csv(plot_dir/"scores.csv",index=False)
    rotation = score_table["rotation_score"].to_numpy(dtype=float)
    m_uv = score_table["M_UV"].to_numpy(dtype=float)
    finite = np.isfinite(rotation) & np.isfinite(m_uv) & (m_uv > QSO1_MUV_AB)
    if not np.any(finite):
        return score_table, None
    best = score_table.loc[finite].sort_values(["rotation_score", "halo_id_z0"], ascending=[True, True]).iloc[0].to_dict()
    return score_table, best


def plot_fig01_rotation_curve(points, curves, z_rows, deposit_profile, best, background_by_halo):
    profile = _velocity_profile_data(deposit_profile, z_rows, background_by_halo, best_halo_id=int(best["halo_id_z0"]))
    halo_ids, radius_pc, velocities = profile["halo_ids"], profile["radius_pc"], profile["velocity_profiles"]
    matches = np.flatnonzero(halo_ids == int(best["halo_id_z0"]))
    if len(matches) != 1:
        raise ValueError(f"Fig. 01 rotation-score best halo {int(best['halo_id_z0'])} is not present in the velocity-profile grid.")
    best_index = int(matches[0])
    pd.DataFrame(dict(r_pc=radius_pc,total=velocities[best_index],reference=FIG01_VELOCITY_SIN_I*np.sqrt(G_Arepo*10**FIG01_MOKA3D_LOG_MASS/radius_pc),**{k:v[best_index] for k,v in profile['component_velocity_profiles'].items()})).to_csv(plot_dir/'rotation.csv',index=False)
    np.savez_compressed(plot_dir/'profiles.npz',r=radius_pc,h=profile['halo_ids'],v=velocities,**profile['component_velocity_profiles'])
    low_velocity, high_velocity = np.percentile(velocities, FIG01_SCATTER_PERCENTILES, axis=0)
    fig, ax = plt.subplots(1, 1, constrained_layout=True, dpi=STD_DPI, figsize=(5.4, 4.4))
    for curve_name, label, kwargs in (
        ("point_mass_keplerian", r"Keplerian point mass $\log M_\bullet = 6.75$", {"color": "black", "linewidth": 1.7, "zorder": 4}),
        ("mw_nsc", "MW-like NSC model", {"color": "0.45", "linestyle": "dashdot", "linewidth": 1.5, "zorder": 3}),
    ):
        used_label = False
        for sign in (-1.0, 1.0):
            rows = curves.loc[curves["curve"].eq(curve_name) & (np.sign(curves["r_pc"].to_numpy(dtype=float)) == sign)].sort_values("r_pc")
            if len(rows):
                ax.plot(rows["r_pc"].to_numpy(dtype=float), rows["v_km_s"].to_numpy(dtype=float), label=label if not used_label else None, **kwargs)
                used_label = True
    Moka3dRadiusPc = np.geomspace(1.0, FIG01_RADIUS_MAX_PC, 256)
    Moka3dVelocityKmS = FIG01_VELOCITY_SIN_I * np.sqrt(G_Arepo * 10.0 ** FIG01_MOKA3D_LOG_MASS / Moka3dRadiusPc)
    ax.plot(*SignedCurve(radius=Moka3dRadiusPc, speed=Moka3dVelocityKmS),
            color="black", linestyle="--", linewidth=1.7,
            label=r"Projected $10^{7.7} M_\odot$ point mass", zorder=4)
    with np.load(plot_dir / "allprofiles.npz") as all_profiles:
        RotationComparison(points=points, profile=all_profiles,
                           selected=int(best["halo_id_z0"]), output=plot_dir)
    for component, colour, marker, size, label in (
        ("resolved_kinematics", "tab:blue", "o", 5.0, "Resolved kinematics"),
        ("spectroastrometry", "magenta", "X", 6.0, "Spectroastrometry"),
        ("spectroastrometry_fine", "orchid", "P", 5.5, "Spectroastrometry, fine split"),
    ):
        rows = points.loc[points["component"].eq(component)]
        if len(rows) == 0:
            continue
        xerr = rows[["r_err_low_pc", "r_err_high_pc"]].to_numpy(dtype=float).T
        yerr = rows[["v_err_low_km_s", "v_err_high_km_s"]].to_numpy(dtype=float).T
        ax.errorbar(rows["r_pc"], rows["v_km_s"], xerr=np.where(np.isfinite(xerr), xerr, 0.0), yerr=np.where(np.isfinite(yerr), yerr, 0.0), fmt=marker, ms=size, color=colour, ecolor=colour, elinewidth=1.0, markeredgecolor=colour, markerfacecolor=colour, capsize=0.0, linestyle="none", label=label, zorder=6)
    if len(halo_ids)>1: ax.fill_between(radius_pc, low_velocity, high_velocity, color="tab:green", alpha=0.16, linewidth=0.0, label=r"$z \simeq 7$ stack 16-84%")
    if len(halo_ids)>1: ax.fill_between(-radius_pc[::-1], -high_velocity[::-1], -low_velocity[::-1], color="tab:green", alpha=0.16, linewidth=0.0)
    signed_radius, signed_best = SignedCurve(radius=radius_pc, speed=velocities[best_index])
    for component, colour, linestyle, label in (
        ("central_bh", "tab:purple", "--", "Central BH only"),
        ("deposited_stars", "tab:blue", ":", "Deposited stars only"),
        ("sersic_stars", "tab:orange", "-.", "Sérsic stars only"),
        ("nfw", "tab:brown", (0, (5, 1, 1, 1)), "Dark matter (NFW)"),
    ):
        component_velocity = profile["component_velocity_profiles"][component][best_index]
        ax.plot(*SignedCurve(radius=radius_pc, speed=component_velocity), color=colour, linewidth=1.0, linestyle=linestyle, label=label, zorder=2)
    ax.plot(signed_radius, signed_best, color="tab:red", linewidth=1.5, label="Total (including DM)")
    ax.axhline(0.0, color="0.75", linewidth=0.8, linestyle=":")
    ax.axvline(0.0, color="0.75", linewidth=0.8, linestyle=":")
    ax.set_xlim(-193, 193)
    ax.set_ylim(-122, 122)
    ax.set_xlabel(r"Projected radius $r$ [pc]")
    ax.set_ylabel(r"Line-of-sight velocity $v$ [km/s]")
    ax.grid(True, alpha=0.25, linestyle=":")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5,-.14), fontsize=7.5, ncol=2)
    ax.tick_params(direction="in", right=True, top=True, which="both")
    return fig


def plot_fig02_uvmag(aperture_table):
    model_names = [name for name, _ in UV_MODEL_SPECS]
    required = ["aperture_pc"] + model_names
    missing = [name for name in required if name not in aperture_table.columns]
    if missing:
        raise ValueError(f"Fig. 02 aperture table is missing required columns: {missing}")
    aperture_pc = aperture_table["aperture_pc"].to_numpy(dtype=float)
    if len(aperture_pc) != len(UV_APERTURES_PC) or np.any(~np.isfinite(aperture_pc)):
        raise ValueError("Fig. 02 aperture table must contain the requested finite aperture values.")
    fig, ax = plt.subplots(1, 1, constrained_layout=True, dpi=STD_DPI, figsize=(6.4, 4.7))
    magnitudes = [QSO1_MUV_AB, QSO1_MUV_2026_AB]
    for uv_mode in model_names:
        m_uv = aperture_table[uv_mode].to_numpy(dtype=float)
        if np.any(~np.isfinite(m_uv)):
            raise ValueError(f"Fig. 02 aperture table must contain the requested finite UV-magnitude values for {uv_mode}.")
        magnitudes.extend(m_uv.tolist())
        ax.plot(aperture_pc, m_uv, marker="o", ms=5.5, label=uv_mode)
    ax.axhline(QSO1_MUV_AB, c="black", ls=":", label=rf"QSO1 $M_{{\rm UV}}$ (2024) = {QSO1_MUV_AB:.2f}")
    ax.axhline(QSO1_MUV_2026_AB, c="black", ls="--", label=rf"QSO1 $M_{{\rm UV}}$ (2026) = {QSO1_MUV_2026_AB:.2f}")
    ax.set_xlabel(r"UV aperture $R_{\rm UV}$ [pc]")
    ax.set_ylabel(r"Rest-frame $1450\,\AA$ absolute AB magnitude $M_{\rm UV}$")
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks(UV_APERTURES_PC)
    y_min, y_max = min(magnitudes), max(magnitudes)
    y_span = max(y_max - y_min, 0.5)
    ax.set_ylim(y_min - 0.08 * y_span, y_max + 0.08 * y_span)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, linestyle=":", which="both")
    ax.legend(frameon=False, loc="best", ncol=1)
    ax.tick_params(direction="in", right=True, top=True, which="both")
    return fig


def plot_fig03_halo_distribution(summary_by_z, best):
    table = summary_by_z.loc[:, ["halo_id_z0", "redshift", "halo_mass_available", "log10_halo_mass_at_redshift"]].copy()
    table["halo_id_z0"] = _integer_values(table["halo_id_z0"], "Fig. 03 haloSummaryByZ IDs", non_negative=True)
    for column in ("redshift", "halo_mass_available", "log10_halo_mass_at_redshift"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    halo_ids = table["halo_id_z0"].to_numpy(dtype=np.int64)
    redshifts = table["redshift"].to_numpy(dtype=float)
    available = table["halo_mass_available"].to_numpy(dtype=float) == 1.0
    log_mass = table["log10_halo_mass_at_redshift"].to_numpy(dtype=float)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        halo_mass = np.power(10.0, log_mass)
    valid_mass = available & np.isfinite(log_mass) & np.isfinite(halo_mass) & (halo_mass > 0.0)
    values = log_mass[valid_mass]
    if len(values) == 0:
        raise ValueError("Fig. 03 cannot plot a halo distribution because no valid MPB halo masses remain.")
    lo = FIG03_DISTR_BIN_WIDTH_DEX * math.floor(float(values.min()) / FIG03_DISTR_BIN_WIDTH_DEX)
    hi = FIG03_DISTR_BIN_WIDTH_DEX * math.ceil(float(values.max()) / FIG03_DISTR_BIN_WIDTH_DEX)
    if hi <= lo:
        hi = lo + FIG03_DISTR_BIN_WIDTH_DEX
    log_edges = np.arange(lo, hi + 0.5 * FIG03_DISTR_BIN_WIDTH_DEX, FIG03_DISTR_BIN_WIDTH_DEX)
    distributions, empty_redshifts = [], []
    for redshift in np.sort(np.unique(redshifts)):
        valid = (redshifts == float(redshift)) & valid_mass
        if not np.any(valid):
            empty_redshifts.append(float(redshift))
            continue
        counts, _ = np.histogram(log_mass[valid], bins=log_edges)
        distributions.append({"redshift": float(redshift), "counts": counts.astype(int), "halo_mass_msun": halo_mass[valid]})
    best_id = int(parse_exact_int64(best["halo_id_z0"], name="Fig. 03 best halo_id_z0"))
    best_track, missing_best = [], []
    for redshift in np.sort(np.unique(redshifts)):
        selected = (halo_ids == best_id) & (redshifts == float(redshift))
        if not np.any(selected) or not valid_mass[np.flatnonzero(selected)[0]]:
            missing_best.append(float(redshift))
            continue
        index = int(np.flatnonzero(selected)[0])
        best_track.append({"redshift": float(redshift), "halo_mass_msun": float(halo_mass[index])})
    if not best_track:
        raise ValueError(f"Fig. 03 best halo_id_z0={best_id} has no valid MPB halo mass at any output redshift.")
    mass_edges = np.power(10.0, log_edges)
    unique_redshifts = np.unique(redshifts)
    norm = mpl.colors.Normalize(vmin=float(redshifts.min()) - 0.5, vmax=float(redshifts.max()) + 0.5) if len(unique_redshifts) == 1 else mpl.colors.Normalize(vmin=float(redshifts.min()), vmax=float(redshifts.max()))
    cmap = mpl.cm.jet
    fig, ax = plt.subplots(1, 1, constrained_layout=True, dpi=STD_DPI, figsize=(6.8, 4.8))
    maximum_count = 0
    for item in distributions:
        maximum_count = max(maximum_count, int(np.max(item["counts"])))
        ax.stairs(item["counts"], mass_edges, baseline=0.0, fill=False, color=cmap(norm(item["redshift"])), lw=1.35, alpha=0.92, zorder=2)
    for track in best_track:
        ax.axvline(track["halo_mass_msun"], color=cmap(norm(track["redshift"])), ls="--", lw=1.0, alpha=0.45, zorder=5)
    ax.plot([], [], color="0.35", lw=1.5, label="Tracked halo distribution")
    ax.plot([], [], color="0.20", ls="--", lw=1.0, alpha=0.45, label=r"Best halo $M_{\rm h}(z)$")
    ax.set_xscale("log")
    ax.set_xlim(float(mass_edges[0]), float(mass_edges[-1]))
    ax.set_ylim(0.0, max(1.0, 1.15 * maximum_count))
    ax.set_xlabel(r"Halo mass $M_{\rm h}(z)$ [$M_{\odot}$]")
    ax.set_ylabel("Halo number per mass bin")
    ax.text(0.03, 0.96, rf"Tracked MPB final-halo sample; best $h_{{z=0}}$={best_id}" + "\n" + r"coloured dashed lines: selected halo $M_{\rm h}(z)$", transform=ax.transAxes, ha="left", va="top", fontsize=7.2, color="0.20")
    ax.grid(True, alpha=0.3, linestyle=":", which="both")
    ax.legend(frameon=False, loc="upper right", fontsize=7.4, ncol=1)
    ax.tick_params(direction="in", right=True, top=True, which="both")
    colour_bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, aspect=30, pad=0.0)
    colour_bar.set_label("Redshift z")
    if len(distributions) == 1:
        colour_bar.set_ticks([float(distributions[0]["redshift"])])
    return fig, {"redshifts": np.asarray([item["redshift"] for item in distributions]), "empty_redshifts": np.asarray(empty_redshifts), "best_halo_id_z0": best_id, "best_halo_track": best_track, "best_halo_missing_redshifts": np.asarray(missing_best), "excluded_unavailable_rows": int(np.count_nonzero(~available))}


def plot_fig04_assembly(out_dir, summary_by_z, final_gc, context, score_table, best):
    """Select raw-tree histories and draw the shifted Fig. 05 assembly figure."""
    best_id = int(parse_exact_int64(best["halo_id_z0"], name="Fig. 04 best halo ID"))
    target_scores = score_table.loc[np.abs(score_table["redshift"].to_numpy(dtype=float) - FIG04_TARGET_REDSHIFT) <= FIG04_REDSHIFT_ROW_ATOL]
    scores_by_halo = {}
    for row in target_scores.itertuples(index=False):
        rotation = float(row.rotation_score)
        scores_by_halo[int(row.halo_id_z0)] = {"score_rotation": rotation, "score_rotation_available": bool(np.isfinite(rotation))}
    allcat_paths = sorted(Path(out_dir).resolve().glob("allcat_*.txt"))
    if len(allcat_paths) != 1:
        raise ValueError(f"Fig. 04 requires exactly one allcat_*.txt catalogue in {out_dir}, found {len(allcat_paths)}")
    allcat_path = allcat_paths[0]
    header = None
    with allcat_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                fields = line[1:].strip().split()
                if {"hid_z0", "isMPB", "subfind_form"}.issubset(fields):
                    header = fields
                    break
    required = ["hid_z0", "logMh_form", "zform", "isMPB", "subfind_form"]
    formation = pd.read_csv(allcat_path, sep=r"\s+", comment="#", header=None, names=header, usecols=required, dtype=str)
    formation_halo = _integer_values(formation["hid_z0"], "allcat halo IDs", non_negative=True)
    formation_logmh = formation["logMh_form"].to_numpy(dtype=float)
    formation_z = formation["zform"].to_numpy(dtype=float)
    formation_mpb = formation["isMPB"].to_numpy(dtype=np.int64)
    formation_subfind = _integer_values(formation["subfind_form"], "allcat subfind_form", non_negative=True)
    formation_status = _integer_values(final_gc["status"], "finalGCs statuses")
    exact = np.isclose(summary_by_z["redshift"].to_numpy(dtype=float), FIG04_TARGET_REDSHIFT, rtol=0.0, atol=FIG04_REDSHIFT_ROW_ATOL)
    exact_table = summary_by_z.loc[exact, ["halo_id_z0", "redshift", "halo_mass_available", "log10_halo_mass_at_redshift"]].copy()
    exact_table = exact_table.rename(columns={"redshift": "catalogue_redshift", "halo_mass_available": "catalogue_mass_available", "log10_halo_mass_at_redshift": "catalogue_log10_halo_mass"})
    exact_table["halo_id_z0"] = _integer_values(exact_table["halo_id_z0"], "Fig. 04 catalogue halo IDs", non_negative=True)
    exact_table["catalogue_halo_mass_msun"] = np.power(10.0, exact_table["catalogue_log10_halo_mass"].to_numpy(dtype=float))
    exact_table["catalogue_mass_valid"] = (exact_table["catalogue_mass_available"].to_numpy(dtype=float) == 1.0) & np.isfinite(exact_table["catalogue_halo_mass_msun"])
    lookup = context["lookup"].copy()
    lookup["halo_id_z0"] = _integer_values(lookup["halo_id_z0"], "Fig. 04 TNG lookup halo IDs", non_negative=True)
    candidate_table = exact_table.merge(lookup[["halo_id_z0", "simulation_key", "simulation", "fixed_tree_basename"]], on="halo_id_z0", how="left", validate="one_to_one")
    comparisons = candidate_table.loc[candidate_table["catalogue_mass_valid"] & (candidate_table["halo_id_z0"] != best_id)].copy()
    best_mass = float(candidate_table.loc[candidate_table["halo_id_z0"] == best_id, "catalogue_halo_mass_msun"].iloc[0])
    comparisons["mass_delta_msun"] = np.abs(comparisons["catalogue_halo_mass_msun"] - best_mass)
    comparisons = comparisons.sort_values(["mass_delta_msun", "halo_id_z0", "fixed_tree_basename"], kind="mergesort")
    histories, rejected = [], []
    candidate_rows = pd.concat([candidate_table.loc[candidate_table["halo_id_z0"] == best_id], comparisons])
    for _, candidate_row in candidate_rows.iterrows():
        if len(histories) >= FIG04_MAX_PANELS:
            break
        halo_id = int(candidate_row["halo_id_z0"])
        try:
            basename = str(candidate_row["fixed_tree_basename"]).strip()
            tree_path = (TNG_FIXED_TREE_ROOT / basename).resolve()
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Malformed fixed-tree row .*row=log10_mhalo_msun first_progenitor_id.*", category=RuntimeWarning)
                tree_rows = _read_full_tree_numeric(tree_path)
            mpb_branch = int(_mpb_branch_id(tree_rows))
            mpb_rows = np.asarray(read_haloevo_mpb(tree_path), dtype=float)
            logmh, redshift = mpb_rows[:, 0], mpb_rows[:, 1]
            exact_mpb = np.flatnonzero(np.abs(redshift - FIG04_TARGET_REDSHIFT) <= FIG04_REDSHIFT_ROW_ATOL)
            if len(exact_mpb):
                endpoint_logmh = float(logmh[int(exact_mpb[0])])
            else:
                endpoint_logmh, available_mpb = _interpolate_mpb_logmh_at_redshift(mpb_rows, FIG04_TARGET_REDSHIFT)
                if int(available_mpb) != 1:
                    raise ValueError(f"raw MPB cannot be interpolated to z={FIG04_TARGET_REDSHIFT:g}")
            visible = redshift >= FIG04_TARGET_REDSHIFT
            if len(exact_mpb):
                visible[int(exact_mpb[0])] = False
            visible_logmh, visible_redshift = logmh[visible], redshift[visible]
            visible_time = np.asarray([Redshift2CosmicAge(float(value), time_unit="Gyr") for value in visible_redshift])
            order = np.argsort(visible_time, kind="mergesort")
            visible_logmh, visible_redshift, visible_time = visible_logmh[order], visible_redshift[order], visible_time[order]
            t0 = float(Redshift2CosmicAge(0.0, time_unit="Gyr"))
            endpoint_x = t0 - float(Redshift2CosmicAge(FIG04_TARGET_REDSHIFT, time_unit="Gyr"))
            main = {"x_gyr": np.concatenate([t0 - visible_time, [endpoint_x]]), "redshift": np.concatenate([visible_redshift, [FIG04_TARGET_REDSHIFT]]), "halo_mass_msun": np.power(10.0, np.concatenate([visible_logmh, [endpoint_logmh]])), "endpoint_log10_halo_mass": endpoint_logmh}
            rows = np.flatnonzero(formation_halo == halo_id)
            branch_ids = np.empty(len(rows), dtype=np.int64)
            candidates_by_subfind = {}
            for tree_row in tree_rows:
                candidates_by_subfind.setdefault(int(tree_row[2]), []).append((int(tree_row[3]), float(tree_row[5]), float(tree_row[0])))
            for local_index, source_index in enumerate(rows):
                options = candidates_by_subfind.get(int(formation_subfind[source_index]), [])
                scored = sorted((abs(z - formation_z[source_index]) + abs(mass - formation_logmh[source_index]), branch, z, mass) for branch, z, mass in options)
                if not scored or scored[0][0] > 1.0e-3:
                    raise ValueError(f"formation subfind_form={int(formation_subfind[source_index])} is absent from the raw tree")
                branch_ids[local_index] = scored[0][1]
            expected_mpb = branch_ids == mpb_branch
            if len(rows) and not np.array_equal(formation_mpb[rows].astype(bool), expected_mpb):
                raise ValueError(f"allcat isMPB disagrees with raw-tree branch membership for halo {halo_id}")
            tree_branch = np.asarray(tree_rows[:, 3], dtype=np.int64)
            tree_logmh, tree_redshift = np.asarray(tree_rows[:, 0], dtype=float), np.asarray(tree_rows[:, 5], dtype=float)
            tree_mass = np.power(10.0, tree_logmh)
            high_z = np.isin(formation_status[rows], np.asarray(sorted(VALID_EVOLUTION_STATUS))) & (formation_z[rows] >= FIG04_TARGET_REDSHIFT)
            satellites = []
            for branch in sorted(set(int(value) for value in tree_branch if int(value) != mpb_branch)):
                visible = (tree_branch == branch) & (tree_redshift >= FIG04_TARGET_REDSHIFT)
                if not np.any(visible):
                    continue
                satellite_logmh, satellite_redshift, satellite_mass = tree_logmh[visible], tree_redshift[visible], tree_mass[visible]
                satellite_time = np.asarray([Redshift2CosmicAge(float(value), time_unit="Gyr") for value in satellite_redshift])
                order = np.argsort(satellite_time, kind="mergesort")
                satellite_logmh, satellite_redshift, satellite_mass, satellite_time = satellite_logmh[order], satellite_redshift[order], satellite_mass[order], satellite_time[order]
                maximum = float(np.max(satellite_logmh))
                marker = int(np.flatnonzero(satellite_logmh == maximum)[-1])
                satellites.append({"n_gc_high_z": int(np.count_nonzero(high_z & (branch_ids == branch))), "x_gyr": t0 - satellite_time, "redshift": satellite_redshift, "halo_mass_msun": satellite_mass, "marker_x_gyr": float(t0 - satellite_time[marker]), "marker_halo_mass_msun": float(satellite_mass[marker])})
            history = candidate_row.to_dict()
            history.update({"halo_id_z0": halo_id, "suite_label": {"tng50_1_dark": "TNG50", "tng100_1_dark": "TNG100"}.get(str(candidate_row["simulation_key"]), str(candidate_row["simulation_key"])), "catalogue_log10_halo_mass": float(candidate_row["catalogue_log10_halo_mass"]), "main": main, "satellites": satellites, "n_satellites": len(satellites)})
            history.update(scores_by_halo.get(halo_id, {"score_rotation": np.nan, "score_rotation_available": False}))
            histories.append(history)
        except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError, OverflowError, IndexError) as error:
            if halo_id == best_id:
                raise
            rejected.append({"halo_id_z0": halo_id, "reason": str(error)})
    if not histories or histories[0]["halo_id_z0"] != best_id:
        raise ValueError(f"Fig. 04 best halo {best_id} could not be loaded as the first assembly panel.")

    t0 = float(Redshift2CosmicAge(0.0, time_unit="Gyr"))
    x_right = t0 - float(Redshift2CosmicAge(FIG04_TARGET_REDSHIFT, time_unit="Gyr"))
    x_left = max(float(np.max(history["main"]["x_gyr"])) for history in histories)
    mass_values = [history["main"]["halo_mass_msun"] for history in histories] + [satellite["halo_mass_msun"] for history in histories for satellite in history["satellites"]]
    all_mass = np.concatenate(mass_values)
    mass_min, mass_max = float(np.min(all_mass)), float(np.max(all_mass))
    if mass_min == mass_max:
        mass_min, mass_max = float(np.nextafter(mass_min, 0.0)), float(np.nextafter(mass_max, np.inf))
    maximum_redshift = max(FIG04_TARGET_REDSHIFT, *(float(np.max(history["main"]["redshift"])) for history in histories))
    standard_ticks = np.asarray([7.0, 8.0, 9.0, 10.0, 12.0, 15.0, 20.0, 30.0, 40.0, 50.0, 75.0, 100.0])
    redshift_ticks = standard_ticks[standard_ticks <= maximum_redshift + FIG04_REDSHIFT_ROW_ATOL]
    if len(redshift_ticks) == 0:
        redshift_ticks = np.asarray([FIG04_TARGET_REDSHIFT])
    redshift_x = np.asarray([t0 - Redshift2CosmicAge(float(value), time_unit="Gyr") for value in redshift_ticks])
    keep_ticks = (redshift_x >= x_right - FIG04_REDSHIFT_ROW_ATOL) & (redshift_x <= x_left + FIG04_REDSHIFT_ROW_ATOL)
    redshift_ticks, redshift_x = redshift_ticks[keep_ticks], redshift_x[keep_ticks]
    if len(redshift_ticks) == 0:
        redshift_ticks, redshift_x = np.asarray([FIG04_TARGET_REDSHIFT]), np.asarray([x_right])
    counts = [int(satellite["n_gc_high_z"]) for history in histories for satellite in history["satellites"]]
    satellite_norm = mpl.colors.Normalize(vmin=0.0, vmax=max(1.0, float(max(counts, default=0))))
    satellite_cmap = plt.get_cmap(FIG04_SATELLITE_CMAP)
    mappable = mpl.cm.ScalarMappable(norm=satellite_norm, cmap=satellite_cmap)
    mappable.set_array(np.asarray(counts, dtype=float))
    fig, axes = plt.subplots(3, 3, constrained_layout=True, dpi=STD_DPI, figsize=(14.2, 11.2), sharex=True, sharey=True)
    axes = np.asarray(axes).reshape(3, 3)
    legend_handles = [Line2D([], [], color="black", lw=1.35, label="Main progenitor")]
    if any(history["satellites"] for history in histories):
        legend_handles.extend([Line2D([], [], color="0.35", lw=0.9, label="Satellite branch"), Line2D([], [], marker="o", color="0.35", markerfacecolor="0.35", markeredgecolor="none", lw=0.0, label="Satellite maximum")])
    visible_index = 0
    for panel_index, ax in enumerate(axes.flat):
        row_index, column_index = divmod(panel_index, 3)
        if visible_index >= len(histories):
            ax.set_visible(False)
            continue
        history = histories[visible_index]
        visible_index += 1
        ax.plot(history["main"]["x_gyr"], history["main"]["halo_mass_msun"], color="black", lw=1.35, zorder=4)
        for satellite in history["satellites"]:
            colour = satellite_cmap(satellite_norm(float(satellite["n_gc_high_z"])))
            ax.plot(satellite["x_gyr"], satellite["halo_mass_msun"], color=colour, lw=0.9, zorder=3)
            ax.plot(satellite["marker_x_gyr"], satellite["marker_halo_mass_msun"], marker="o", color=colour, markerfacecolor=colour, markeredgecolor="none", ms=3.8, linestyle="none", zorder=5)
        ax.set_xscale("linear")
        ax.set_yscale("log")
        ax.set_xlim(x_left, x_right)
        ax.set_ylim(mass_min, mass_max)
        ax.set_xticks(redshift_x)
        ax.set_xticklabels([f"{float(value):g}" for value in redshift_ticks])
        ax.tick_params(direction="in", right=True, top=False, which="both", labelbottom=(row_index == 2), bottom=True)
        if row_index == 0:
            ax.tick_params(labeltop=False)
            lookback_axis = ax.twiny()
            lookback_axis.set_xlim(x_left, x_right)
            lookback_axis.set_xticks(redshift_x)
            lookback_axis.set_xticklabels([f"{float(value):.2f}" for value in redshift_x])
            lookback_axis.set_xlabel(r"Lookback time $t_{\rm lookback}$ [Gyr]")
            lookback_axis.tick_params(direction="in", top=True, bottom=False, which="both")
        if row_index == 2:
            ax.set_xlabel(r"Redshift $z$")
        if column_index == 0:
            ax.set_ylabel(r"Halo mass $M_{\rm h}$ [$M_{\odot}$]")
        score = history
        score_rotation = rf"$S_{{\rm rot}}={float(score['score_rotation']):.2f}$" if score["score_rotation_available"] else r"$S_{\rm rot}$=n/a"
        score_annotation = score_rotation
        ax.text(0.04, 0.96, f"{history['suite_label']}; $h_{{z=0}}$={int(history['halo_id_z0'])}\n$\\log_{{10}}[M_{{\\rm h,cat}}(z=7)/M_{{\\odot}}]={float(history['catalogue_log10_halo_mass']):.2f}$; $N_{{\\rm sat}}={int(history['n_satellites'])}$\n{score_annotation}", transform=ax.transAxes, ha="left", va="top", fontsize=6.4, linespacing=1.0, color="0.15")
        if visible_index == 1:
            ax.legend(handles=legend_handles, frameon=False, fontsize=7.0, loc="lower right", ncol=1)
        ax.grid(True, alpha=0.3, linestyle=":", which="both")
    colour_bar = fig.colorbar(mappable, ax=axes, orientation="vertical", fraction=0.05, pad=0.025, aspect=25)
    colour_bar.set_label(r"GC count $N_{\rm GC}(z_{\rm form}\geq 7)$")
    colour_bar.locator = mpl.ticker.MaxNLocator(integer=True, nbins=6)
    colour_bar.update_ticks()
    return fig, {"histories": histories, "rejected": rejected}


def SaveFigure(*, Fig, Path):
    Path.parent.mkdir(parents=True, exist_ok=True)
    Fig.savefig(Path, dpi=STD_DPI, bbox_inches="tight")
    plt.close(Fig)
    print(f"Saved {Path}")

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
    for lo in [4.5,6.5]:
        if lo < FinalZ: continue
        for x in np.arange(40,49):
            Requests.append(dict(Series='LF',RedshiftLow=lo,RedshiftHigh=lo+2,redshift=lo+1,LogLMin=x-.5,LogLMax=x+.5,NumberDensityCMpc3=0.))
        for name,limit in [('allWide',-np.inf),('brightWide',44.)]:
            Requests.append(dict(Series=name,RedshiftLow=lo,RedshiftHigh=lo+2,redshift=lo+1,LogLMin=limit,LogLMax=np.inf,NumberDensityCMpc3=0.))
    OriginalCount = len(Requests)
    for label,low,high,centers,width,shift in [
        ('Akins',5,7,np.arange(40,48.1,.5),.5,0),('Akins',7,9,np.arange(40,48.1,.5),.5,0),
        ('Taylor',7,9.5,np.arange(3.25,9,.5),.5,np.log10(1.26e38*max(EddingtonRatio,1.e-100))),
        ('Greene',4,6,np.arange(40,49),1.,0),('Greene',6,9,np.arange(40,49),1.,0)]:
        if low < FinalZ or (label == 'Taylor' and EddingtonRatio == 0):
            continue
        for x in centers:
            Requests.append(dict(Series=label,RedshiftLow=low,RedshiftHigh=high,redshift=(low+high)/2,LogLMin=x+shift-width/2,LogLMax=x+shift+width/2,NumberDensityCMpc3=0.))
    contributions=[]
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
        # Reconstruct masses and luminosity crossings from exported post-event masses.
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
            contributions.append([HaloId,Request['Series'],Request['RedshiftLow'],Request['LogLMin'],Weight,float(Shell.sum())/(float(VolumeContext['volume_tng50_cmpc3'])*ShellVolume)])
    pd.DataFrame(contributions,columns='h series zlo lower weight density'.split()).to_csv(plot_dir/'contributions.csv',index=False)
    return pd.DataFrame(Requests[:OriginalCount]), SnapshotData

def BuildFig04AccretingBHDensity(*, OutDir, SummaryByZ, Metadata, VolumeContext):
    """Keep snapshot rows for Fig. 05 and integrate shell averages for Fig. 04."""
    if Metadata.get("accretion_mode") != "episodic":
        raise ValueError("Fig. 04 requires episodic accretion metadata.")
    EddingtonRatio = check_finite_non_negative(Metadata["Eddington"], name="Fig. 04 Eddington ratio")
    DurationModel = Metadata.get("accretion_duration_model")
    if "accretion_time" in Metadata:
        AccretionTime = check_finite_positive(Metadata["accretion_time"], name="Fig. 04 accretion time")
    else:
        if DurationModel != "halo_dynamical_time":
            raise ValueError("Fig. 04 requires accretion-time metadata; use matching code for older fixed-duration runs.")
        AccretionTime = check_finite_positive(Metadata["accretion_dynamical_fraction"], name="Fig. 04 legacy dynamical-time fraction")
        # Old fraction values above 1 must never be reinterpreted as fixed Myr.
        if AccretionTime > 1.0:
            raise ValueError("Fig. 04 legacy fractions above 1 require matching earlier code.")
    if DurationModel != ("halo_dynamical_time" if AccretionTime <= 1.0 else "fixed_myr"):
        raise ValueError("Fig. 04 accretion time disagrees with its duration model.")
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
            FinalTimeGyr=FinalTimeGyr, AccretionTime=AccretionTime,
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

    Names = [
        "x_value [dimensionless]", "x_lower_bound [dimensionless]", "x_upper_bound [dimensionless]",
        "y_value [Mpc^-3]", "y_lower_bound [Mpc^-3]", "y_upper_bound [Mpc^-3]",
    ]
    data=pd.read_csv(DATA_ROOT/'lrd/obs.csv').query("type=='n'")
    LRD=pd.DataFrame([[r.x,r.zl,r.zh,r.phi,r.low,r.high,{'NEXUS':'#15685f','Ma26 photometric':'navy','Ma26 calibrated':'firebrick'}[r.survey],'filled square' if r.survey=='NEXUS' else 'filled circle',r.survey+(' broad H-alpha' if r.survey=='NEXUS' else ''),r.source] for r in data.itertuples()],columns=Names+['colour','shape','label','SciX'])
    if not set(Names + ["colour", "shape", "label", "SciX"]).issubset(LRD.columns):
        raise ValueError("LRD density data has an unexpected schema.")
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

def PlotFig05AGNBolometricLF(*, ActiveRows, Metadata, VolumeCMpc3, PlotDir):
    """Compare the activity-selected MPB sample with the compiled published AGN LFs."""
    if not np.isfinite(VolumeCMpc3) or VolumeCMpc3 <= 0.0:
        raise ValueError("Fig. 05 requires a positive reference volume.")
    EddingtonRatio = check_finite_non_negative(Metadata["Eddington"], name="Fig. 05 Eddington ratio")

    Required = [
        "x_value [erg s^-1]", "x_lower_bound [erg s^-1]", "x_upper_bound [erg s^-1]",
        "y_value [cMpc^-3 dex^-1]", "y_lower_bound [cMpc^-3 dex^-1]", "y_upper_bound [cMpc^-3 dex^-1]",
        "colour", "shape", "label", "SciX",
    ]
    data=pd.read_csv(DATA_ROOT/'lrd/obs.csv').query("type=='bol'").fillna({'limit':'','low':0,'high':0})
    styles={'Kokorev24':('diamond','navy','firebrick'),'Greene24':('open square','#336499','#ca6f47'),'Greene25':('circle','#60278a','#b02479'),'Akins24':('open triangle','#17633e','#624521')}
    rows=[]
    for r in data.itertuples():
        marker,c1,c2=styles[r.survey]
        label=f'{r.survey} | {r.zl:g}-{r.zh:g} | LRD'+(f' [{r.limit} limit]' if r.limit else '')
        rows.append([10**r.x,0,0,r.phi,r.low,r.high,c1 if r.zl<6 else c2,marker,label,r.source])
    Observed=pd.DataFrame(rows,columns=Required)
    if Observed.columns.tolist() != Required or Observed.empty:
        raise ValueError("Fig. 05 requires the ten-column bolometric LF schema and at least one row.")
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
    for RequestedRedshift in [1.99 if np.isclose(Metadata["final_redshift"],1.99) else 2,*range(3,11)]:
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
        pd.DataFrame(dict(z=Redshift,logL=Centers,raw=Counts,weighted=Weighted,phi=Phi)).to_csv(PlotDir/f"LF-{Redshift:g}.csv",index=False)
        Ax.plot(Centers, np.where(Phi > 0.0, np.log10(np.where(Phi > 0.0, Phi, 1.0)), np.nan),
                color=mpl.cm.jet(RedshiftNorm(Redshift)), linewidth=2.5, marker="o", markersize=5.0,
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
                        markerfacecolor="none" if IsOpen else Colour, markersize=6, capsize=2, alpha=0.85,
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
    Ax.set_title("Instantaneous active MPBs at selected outputs (snapshot-phase sensitive)")
    Ax.set_ylim(bottom=-8.0)
    Ax.set_xlabel(r"$\log_{10}(L_{\rm bol}/[{\rm erg\,s^{-1}}])$")
    Ax.set_ylabel(r"$\log_{10}(\Phi/[{\rm cMpc^{-3}\,dex^{-1}}])$")
    # A figure-level bottom legend preserves the plotting width and includes every series.
    Handles, Labels = Ax.get_legend_handles_labels()
    LegendEntries = dict(zip(Labels, Handles))
    Fig.legend(LegendEntries.values(), LegendEntries.keys(), frameon=False, fontsize=11,
               ncol=3, mode="expand", loc="outside lower center", columnspacing=2.0, labelspacing=0.7)
    Ax.grid(alpha=0.2)
    RedshiftBar = Fig.colorbar(mpl.cm.ScalarMappable(norm=RedshiftNorm, cmap=mpl.cm.jet), ax=Ax)
    RedshiftBar.set_label(r"Redshift $z$")
    RedshiftBar.set_ticks(np.arange(2.0, 10.1, 1.0))
    SaveFigure(Fig=Fig, Path=PlotDir / "Fig.05_AGN_bolometric_LF.pdf")

LRD = DATA_ROOT / "lrd"


# QSO1 candidates, sampling and signed rotation curves
def PopulationWeights(*, manifest, lookup, path=None):
    def index(table):
        ids = pd.to_numeric(table["halo_id_z0"], errors="raise")
        if (
            ids.empty
            or (ids % 1 != 0).any()
            or ids.duplicated().any()
            or (ids < 0).any()
        ):
            raise ValueError("Expected unique nonnegative integer halo IDs")
        return table.set_index(ids.astype(int))

    catalog, sample = index(manifest), index(lookup)
    if not sample.index.isin(catalog.index).all():
        raise ValueError("Unknown halo in sample")
    for key in ("simulation_key", "fixed_tree_basename"):
        if not sample[key].equals(catalog.loc[sample.index, key]):
            raise ValueError(f"Sample {key} disagrees with the target manifest")
    if not catalog.simulation_key.eq("tng50_1_dark").all():
        raise ValueError("Expected a TNG50-1-Dark manifest")
    if path is None:
        return dict.fromkeys(sample.index, 1.0) if len(sample) == len(catalog) else None
    weights = index(pd.read_csv(path)).w.astype(float)
    if set(weights.index) != set(sample.index):
        raise ValueError("Weights must cover exactly the output halo IDs")
    if (
        not np.isfinite(weights).all()
        or (weights <= 0).any()
        or not np.isclose(weights.sum(), len(catalog))
    ):
        raise ValueError(
            "Weights must be finite, positive and sum to the parent sample size"
        )
    if len(sample) == len(catalog) and not np.allclose(weights, 1):
        raise ValueError("A census requires unit weights")
    return weights.to_dict()


Series = [
    ("resolved_kinematics", "o", "#175bc1", "Resolved gas"),
    ("spectroastrometry", "X", "#c60098", "Spectroastrometry"),
    ("spectroastrometry_fine", "P", "#c480dc", "Fine split"),
]


def SignedCurve(*, radius, speed):
    """Return two disjoint branches. A gap avoids drawing a line through r=0."""
    if np.any(np.diff(radius) <= 0) or radius[0] <= 0:
        raise ValueError("Use an increasing positive radius grid")
    return np.r_[-radius[::-1], np.nan, radius], np.r_[-speed[::-1], np.nan, speed]


def RotationComparison(*, points, profile, selected, output):
    radius = profile["r"]
    (idx,) = np.flatnonzero(profile["h"] == selected)
    actual = points["r_pc"].to_numpy()
    if points.groupby("component").size().to_dict() != dict(
        zip([x[0] for x in Series], [4, 2, 4])
    ):
        raise ValueError(
            "Expected four bins, two fiducial channels and four fine channels"
        )
    if not np.all(np.isfinite(points.select_dtypes(include="number"))):
        raise ValueError("Nonfinite measurement")
    if np.any((actual > -radius[0]) & (actual < radius[0])) or np.any(
        (actual < -radius[-1]) | (actual > radius[-1])
    ):
        raise ValueError("Observation beyond sampled radial range")
    pred = np.array(
        [
            np.interp(actual, np.r_[-radius[::-1], radius], np.r_[-v[::-1], v])
            for v in profile["v"]
        ]
    )
    diff = pred - points.v_km_s.to_numpy()
    table = points.copy()
    table["model_km_s"] = pred[idx]
    table["residual_km_s"] = diff[idx]
    table["fiducial"] = points.component != Series[2][0]
    table.to_csv(output / "signed_points.csv", index=False)
    stats = pd.DataFrame({"halo_id_z0": profile["h"]})
    for key, *_ in Series[:2]:
        stats[key] = np.sqrt(np.mean(diff[:, points.component.eq(key)] ** 2, axis=1))
    stats["max_rms"] = stats.iloc[:, 1:].max(axis=1)
    stats.to_csv(output / "signed_rms.csv", index=False)
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(7.35, 3.75),
        gridspec_kw={"width_ratios": [1.45, 1]},
        layout="constrained",
    )
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    a.axhline(0, color="0.7", lw=0.65, ls="--")
    a.axvline(0, color="0.7", lw=0.65, ls="--")
    for v, c, ls, name in [
        (profile["v"][idx], "#00756b", "-", "Total model"),
        (profile["ref"], "#5d6572", "--", r"$10^{7.7}\,M_\odot$, $52^\circ$"),
    ]:
        a.plot(*SignedCurve(radius=radius, speed=v), ls, color=c, lw=1.45, label=name)
    for key, marker, color, label in Series[::-1]:
        q = points.loc[points.component == key]
        a.errorbar(
            q.r_pc,
            q.v_km_s,
            xerr=q[["r_err_low_pc", "r_err_high_pc"]].values.T,
            yerr=q[["v_err_low_km_s", "v_err_high_km_s"]].values.T,
            fmt=marker,
            ms=5,
            color=color,
            lw=0.95,
            label=label,
            zorder=4,
        )
    a.set(
        xlim=(-193, 193),
        ylim=(-119, 119),
        xticks=range(-150, 151, 50),
        xlabel="Signed radius (pc)",
        ylabel=r"$v_{\rm los}$ (km s$^{-1}$)",
    )
    a.set_title("a   Projected rotation", loc="left", fontsize=10)
    a.legend(
        loc="upper left", fontsize=7, frameon=False, handlelength=1.5, labelspacing=0.24
    )
    for k, c, l in [
        ("deposited_stars", "#00756b", "Deposited stars"),
        ("sersic_stars", "#ce8a23", "Sérsic stars"),
        ("nfw", "#205493", "Dark matter"),
        ("central_bh", "#b74720", "Black hole"),
    ]:
        b.plot(
            radius,
            100 * (profile[k][idx] / profile["v"][idx]) ** 2,
            color=c,
            label=l,
            lw=1.5,
        )
    b.set(
        xlabel="Enclosed radius (pc)",
        ylabel=r"$v_i^2/v_{\rm tot}^2$ (%)",
        xlim=(0, 160),
        ylim=(-3, 105),
    )
    b.set_title("b   Mass fractions", loc="left", fontsize=10)
    b.legend(loc="upper right", frameon=False, fontsize=7)
    fig.savefig(output / "QSO1_signed.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


Data = Path(__file__).resolve().parents[1] / "data"
Key = "halo_id_z0"
Components = ["deposited_stars", "sersic_stars", "nfw", "central_bh"]


def Winners(*, table):
    good = table.loc[
        np.isfinite(table.M_UV)
        & (table.M_UV > -16.98)
        & np.isfinite(table.rotation_score)
        & np.isfinite(table.max_rms)
    ]
    return {
        metric: int(good.sort_values([metric, Key]).iloc[0][Key])
        for metric in ["rotation_score", "max_rms"]
    }


def Scan(*, source, output):
    output.mkdir(parents=True, exist_ok=True)
    points = pd.read_csv(Data / "Juodzbalis+2026Fig2/juodzbalis2026_fig2_points.csv")
    scores = pd.read_csv(source / "scores.csv")
    background = pd.read_csv(source / "background.csv")
    with np.load(source / "allprofiles.npz") as archive:
        profiles = dict(archive)
    r, h, v = (profiles[k] for k in ["r", "h", "v"])
    np.testing.assert_allclose(
        sum(profiles[k] ** 2 for k in Components), v**2, rtol=1e-11
    )
    if set(scores[Key]) != set(h) or set(background[Key]) != set(h):
        raise ValueError("Profile IDs must agree across input files")
    table = scores.merge(background, on=Key, validate="1:1")
    template = table.loc[
        np.isfinite(table.M_UV)
        & (table.M_UV > -16.98)
        & np.isfinite(table.rotation_score)
    ].sort_values(["rotation_score", Key])

    if template.empty:
        raise ValueError("No finite UV-faint candidate in these profiles")

    def evaluate(profile, selected, metric):
        with TemporaryDirectory(dir=output) as directory:
            work = Path(directory)
            RotationComparison(
                points=points, profile=profile, selected=selected, output=work
            )
            (work / "signed_points.csv").replace(output / f"{metric}_points.csv")
            (work / "QSO1_signed.pdf").replace(output / f"{metric}.pdf")
            return pd.read_csv(work / "signed_rms.csv")

    stats = evaluate(profiles, int(template.iloc[0][Key]), "rotation_score")
    table = table.merge(stats, on=Key, validate="1:1")
    winners = Winners(table=table)
    table["six_point_rms"] = np.sqrt(
        (2 * table.resolved_kinematics**2 + table.spectroastrometry**2) / 3
    )
    table["original63"] = table[Key].isin(
        pd.read_csv(Data / "lrd/reference/weights.csv")[Key]
    )
    table.to_csv(output / "candidates.csv", index=False)
    overlap = (
        Winners(table=table.loc[table.original63])
        if template[Key].isin(table.loc[table.original63, Key]).any()
        else {}
    )
    print("Overlap", overlap, "Expanded", winners)
    curves, checks = [], []
    direct = int(
        table.loc[table.M_UV.gt(-16.98) & np.isfinite(table.rotation_score)]
        .sort_values(["six_point_rms", Key])
        .iloc[0][Key]
    )
    for metric, selected in [
        ("max_rms", winners["max_rms"]),
        ("six_point_rms", direct),
    ]:
        idx = np.flatnonzero(h == selected)
        subset = {k: a if k in ("ref", "r") else a[idx] for k, a in profiles.items()}
        evaluate(subset, selected, metric)
    chosen = set(winners.values()) | set(overlap.values()) | {direct}
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(10, 4.3),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.4, 1]},
    )
    for key, marker, color, label in Series[:2]:
        q = points.loc[points.component == key]
        ax.errorbar(
            q.r_pc,
            q.v_km_s,
            xerr=q.r_err_low_pc,
            yerr=q.v_err_low_km_s,
            fmt=marker,
            color=color,
            ms=6,
            lw=1,
            label=label,
            zorder=5,
        )
    for halo, color, style in zip(
        sorted(chosen),
        ["#75808d", "#00766d", "#c55615", "#652c85", "#27627a"],
        ["--", "-", "-", "-.", ":"],
    ):
        (i,) = np.flatnonzero(h == halo)
        row = table.set_index(Key).loc[halo]
        ax.plot(*SignedCurve(radius=r, speed=v[i]), style, color=color, lw=1.6)
        bx.plot(
            r,
            100 * (profiles["sersic_stars"][i] / v[i]) ** 2,
            style,
            color=color,
            label=f"Halo {halo}",
            lw=1.8,
        )
        curves.append(
            pd.DataFrame(
                {
                    Key: halo,
                    "r_pc": r,
                    "total": v[i],
                    "reference": profiles["ref"],
                    **{k: profiles[k][i] for k in Components},
                }
            )
        )
        n = row.sersic_index
        shape = n * (3 - row.sersic_p)
        arg = row.sersic_b * (r / (1000 * row.r_e_kpc)) ** (1 / n)
        for scale in (1, 2):
            enclosed = gammainc(shape, arg / scale ** (1 / n))
            star2 = profiles["sersic_stars"][i] ** 2 * enclosed / gammainc(shape, arg)
            total2 = v[i] ** 2 - profiles["sersic_stars"][i] ** 2 + star2
            for radius in (6, 12, 50, 100, 160):
                checks.append(
                    [
                        halo,
                        scale,
                        radius,
                        np.interp(radius, r, row.mstar_msun * enclosed),
                        np.interp(radius, r, star2 / total2),
                    ]
                )
    ax.set(
        xlim=(-195, 195),
        ylim=(-120, 120),
        xlabel="Signed radius (pc)",
        ylabel=r"$v_{\rm los}$ (km/s)",
        title="Signed rotation curves",
    )
    bx.set(
        xlim=(0, 160),
        ylim=(0, None),
        xlabel="Radius (pc)",
        ylabel="Enclosed mass fraction (%)",
        title="Sérsic stellar contribution",
    )
    ax.axhline(0, color="0.7", lw=0.6)
    for panel in [ax, bx]:
        panel.spines[["right", "top"]].set_visible(False)
        panel.legend(loc="upper left", frameon=False, fontsize=9)
    fig.savefig(output / "comparison.pdf")
    plt.close(fig)
    pd.concat(curves).to_csv(output / "curves.csv", index=False)
    pd.DataFrame(
        checks, columns=[Key, "Re_factor", "r_pc", "sersic_msun", "sersic_fraction"]
    ).to_csv(output / "sensitivity.csv", index=False)


def check_dm(D, halo, out):
    from scipy.integrate import quad

    with np.load(D / "allprofiles.npz") as archive:
        p = dict(archive)
    r = p["r"]
    u = pd.read_csv(D / "background.csv").set_index("halo_id_z0").loc[p["h"]]

    def I(x):
        return quad(lambda t: t / (1 + t) ** 2, 0, x, epsabs=1.0e-21, epsrel=1.0e-11)[0]

    mass = np.array(
        [
            [
                row.halo_mass_msun
                * I(x * 0.001 * row.c_vir / row.r_v_kpc)
                / I(row.c_vir)
                for x in r
            ]
            for row in u.itertuples()
        ]
    )
    dm = np.sin(np.deg2rad(52)) * np.sqrt(4.300931494278067e-3 * mass / r)
    no_dm = np.sqrt(
        p["deposited_stars"] ** 2 + p["sersic_stars"] ** 2 + p["central_bh"] ** 2
    )
    v = p["v"]
    np.testing.assert_allclose(dm, p["nfw"], rtol=1e-10)
    np.testing.assert_allclose(v**2, no_dm**2 + dm**2, rtol=1e-10)
    q = (
        pd.read_csv(D / "scores.csv")
        .set_index("halo_id_z0")
        .loc[p["h"], ["M_UV", "rotation_score"]]
        .copy()
    )
    q["noDM"] = np.sqrt(((no_dm - p["ref"]) ** 2).mean(axis=1))
    for k, y in [("withDM10", v), ("noDM10", no_dm)]:
        q[k] = np.sqrt(((y - p["ref"])[:, r >= 10] ** 2).mean(axis=1))
    q.to_csv(out / "dm_ranks.csv")
    for k in q.columns[1:]:
        print(k, q.query("M_UV>-16.98")[k].nsmallest(2).to_dict())
    print(
        "max relative error in vDM", np.max(abs(dm / p["nfw"] - 1)), "samples", v.size
    )
    halo = halo if halo is not None else q.query("M_UV>-16.98").rotation_score.idxmin()
    i = list(p["h"]).index(halo)
    a = pd.DataFrame(
        dict(
            r_pc=r,
            withDM=v[i],
            withoutDM=no_dm[i],
            vDM=dm[i],
            DMmass=mass[i],
            DMfraction=(dm[i] / v[i]) ** 2,
        )
    )
    a.to_csv(out / f"dm{halo}.csv", index=False)
    t = pd.DataFrame(dict(r_pc=[1, 10, 12, 48, 100, 160]))
    for col in a.columns[1:]:
        t[col] = np.interp(t.r_pc, r, a[col])
    print(t.round(4).to_string(index=False))
    fig, (ax, b) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(7.2, 5.5),
        layout="constrained",
        height_ratios=[2.3, 1],
    )
    ax.plot(r, v[i], c="#ae391e", lw=2.2, label="Total including NFW")
    ax.plot(r, no_dm[i], "--", c="#1b5378", lw=2, label="Stars + central BH")
    ax.plot(r, dm[i], ":", c="#097a64", lw=2, label="NFW alone")
    ax.set(
        xlim=(10, 160),
        ylim=(0, max(105, 1.1 * v[i, r >= 10].max())),
        ylabel="Projected speed [km/s]",
        title=f"Halo {halo}   /   Dark matter contribution at z ≈ 7",
    )
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper right")
    b.plot(r, 100 * a.DMfraction, c="#097a64", lw=2)
    b.set(
        xlabel="Radius [pc]",
        ylabel="DM share of $v^2$ [%]",
        ylim=(0, max(30, 110 * a.DMfraction.max())),
        xticks=[10, 30, 50, 70, 90, 110, 130, 150, 160],
    )
    for ax in [ax, b]:
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / "Fig.08_DM.pdf")

    plt.close(fig)


def paper_figures(out):
    """Replay the tidal-release tables, including the four-panel LRD comparison."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.6,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": "#e7e9eb",
            "grid.linewidth": 0.5,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
        }
    )
    out.mkdir(exist_ok=True, parents=True)
    data = Path(__file__).resolve().parents[1] / "data"
    d = data / "lrd"
    reference = d / "tide"
    points = pd.read_csv(data / "Juodzbalis+2026Fig2/juodzbalis2026_fig2_points.csv")
    rotation = pd.read_csv(reference / "rotation.csv")
    halo = int(rotation.halo_id_z0.iloc[0])
    profile = dict(
        r=rotation.r_pc.values,
        v=rotation.total.values[None, :],
        ref=rotation.reference.values,
        h=np.array([halo]),
    )
    for key in ["nfw", "sersic_stars", "central_bh", "deposited_stars"]:
        profile[key] = rotation[key].values[None, :]
    RotationComparison(points=points, profile=profile, selected=halo, output=out)
    (out / "QSO1_signed.pdf").replace(out / "Fig.01_RotationCurve.pdf")

    def save(f, s):
        f.savefig(out / s, bbox_inches="tight", pad_inches=0.055)
        plt.close(f)

    blue = "#205493"
    red = "#b74720"
    teal = "#00756b"
    grey = "#586775"
    black = "#202a32"
    gold = "#ce8a23"
    f, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.95), layout="constrained")
    u = pd.read_csv(reference / "uv.csv")
    a.plot(u.aperture_pc, u.iloc[:, 2], "-o", ms=3, color=teal, label="Deposited stars")
    a.axhline(-15.60, color=red, ls="--", label="QSO1 (corrected)")
    a.set(
        title="a   Nuclear UV light",
        xlabel="Aperture radius (pc)",
        ylabel=r"$M_{1450}$ (AB mag)",
        ylim=(
            max(-15.6, u.iloc[:, 2].max()) + 0.04,
            min(-15.6, u.iloc[:, 2].min()) - 0.04,
        ),
        xticks=[1, 2, 4, 6, 8, 10],
    )
    a.legend(loc="center left")
    q = pd.read_csv(reference / "fractions.csv").query('sample=="selected"')
    x = np.arange(4)
    for z, col, offset in [(4.5, teal, -0.185), (6.5, blue, 0.185)]:
        y = (
            q[q.zlo == z]
            .set_index("band")
            .loc[["uv", "opt", "444", "bol"]]
            .luminosity_share.values
            * 100
        )
        bar = b.bar(x + offset, y, width=0.35, color=col, label=f"{z} < z < {z + 2}")
        b.bar_label(bar, fmt="%.0f", fontsize=7, padding=1)
    b.set(
        title="b   Field stars in selected galaxies",
        ylabel="Share of weighted light (%)",
        xticks=x,
        xticklabels=["1450 Å", "5500 Å", "F444W", "Bol."],
        ylim=(0, 96),
    )
    b.legend(loc="upper right")
    save(f, "Fig.02_UVmag.pdf")
    obs = pd.read_csv(d / "obs.csv")
    mod = pd.read_csv(reference / "model.csv")
    f, axes = plt.subplots(2, 2, figsize=(7.15, 5.65), layout="constrained")
    for ax, kind, typ, lo, hi, survey, title, xlabel, xrange in zip(
        axes.flat,
        ["Muv", "Muv", "Mopt", "intrinsic"],
        ["UV", "UV", "opt", "bol"],
        [4.5, 6.5, 4.5, 4.5],
        [6.5, 8.5, 4.9, 6.5],
        ["Kokorev24", "Kokorev24", "Ma25", "Kokorev24"],
        ["a   UV", "b   UV", "c   Optical", "d   Bolometric"],
        [r"$M_{1450}$ (AB mag)"] * 2
        + [r"$M_{5100}$ (AB mag)", r"$\log_{10}(L_{\rm bol} / {\rm erg\,s^{-1}})$"],
        [(-22.5, -16.5)] * 2 + [(-24.5, -17.5), (42.5, 47.5)],
    ):
        o = obs.query("survey==@survey and type==@typ and zl==@lo")
        t = o[o.limit.isna()]
        a = o[o.limit == "upper"]
        ax.errorbar(
            t.x,
            t.phi * 1e6,
            yerr=np.array([t.phi - t.low, t.high - t.phi]) * 1e6,
            fmt="o",
            color=black,
            ms=3.8,
            lw=1,
            capsize=2,
            label="Ma et al." if typ == "opt" else "Kokorev et al.",
            zorder=4,
        )
        ax.errorbar(
            a.x, a.phi * 1e6, yerr=a.phi * 6e5, uplims=True, fmt="_", color=black, lw=1
        )
        for j, c, ls, l in [
            ("Full", teal, "-", "Full"),
        ]:
            m = mod.query("type==@kind and zl==@lo and zh==@hi and model==@j").copy()
            m.loc[m.phi <= 0, "phi"] = np.nan
            ax.plot(
                m.x.where(m.x.between(*xrange)),
                m.phi * 1e6,
                ls,
                marker="s" if j == "Full" else "^",
                ms=3,
                color=c,
                label=l,
            )
            if j == "Full":
                ax.errorbar(
                    m.x, m.phi * 1e6, yerr=m.se * 1e6, fmt="none", lw=0.9, color=c
                )
        ax.set(
            yscale="log",
            xlim=xrange,
            ylim=(0.005, 250),
            title=f"{title}   {lo} < z < {hi}",
            xlabel=xlabel,
            ylabel=r"$\Phi$ ($10^{-6}$ cMpc$^{-3}$ "
            + ("dex" if typ == "bol" else "mag")
            + r"$^{-1}$)",
        )
        ax.xaxis.set_major_locator(MultipleLocator(1))
        if typ == "UV" and lo == 4.5:
            ax.legend(loc="lower right", fontsize=7)
        if typ == "opt":
            ax.text(
                0.95,
                0.08,
                "Data: Ma et al.",
                transform=ax.transAxes,
                ha="right",
                fontsize=8,
            )
    save(f, "Fig.03_LRD_LF.pdf")


def build_catalog(target):
    """Rebuild the observation catalogue in the output directory."""
    root = LRD

    rows = []

    def add(s, ref, kind, z, z2, x, y, lo, hi, limit=""):
        rows.append([s, ref, kind, z, z2, x, y, lo, hi, limit])

    def dex(s, ref, kind, z, z2, data):
        for x, y, p, m in data:
            add(
                s,
                ref,
                kind,
                z,
                z2,
                x,
                10**y,
                10 ** (y - m) if m else None,
                10 ** (y + p) if p else None,
                "upper" if p == 0 else "",
            )

    for r in pd.read_csv(root / "kokorev.csv").fillna({"limit": ""}).itertuples():
        add(
            "Kokorev24",
            "2401.09981v4 T2",
            r.type,
            r.zmin,
            r.zmax,
            r.x,
            10**r.logPhi,
            10 ** (r.logPhi - r.sig),
            10 ** (r.logPhi + r.sig),
            r.limit,
        )
    for z, uv, bol in [
        (
            4.5,
            [(-19.5, 30, 6), (-19, 21, 7), (-18.5, 21, 8)],
            [(44, 10, 4), (45, 42, 7), (46, 10, 6)],
        ),
        (6.5, [(-19, 13, 5), (-18, 26, 7), (-17, 40, 10)], [(45, 26, 5), (46, 13, 5)]),
    ]:
        for kind, arr in [("UV", uv), ("bol", bol)]:
            for x, y, e in arr:
                add(
                    "Greene24",
                    "2309.05714 T" + ("4" if kind == "UV" else "5"),
                    kind,
                    z,
                    z + 2,
                    x,
                    y * 1e-6,
                    (y - e) * 1e-6,
                    (y + e) * 1e-6,
                )
    for z, arr in [
        (
            5,
            [
                (45, -3.99, 1.31, 0.81),
                (45.5, -4.39, 0.65, 0.34),
                (46, -4.54, 0.31, 0.18),
                (46.5, -4.80, 0.22, 0.14),
                (47, -5.32, 0.19, 0.16),
            ],
        ),
        (
            7,
            [
                (45.5, -4.19, 1.30, 0.59),
                (46, -4.42, 0.58, 0.28),
                (46.5, -4.67, 0.26, 0.17),
                (47, -5.32, 0.29, 0.35),
            ],
        ),
    ]:
        dex("Akins24", "2406.10341 T3 full", "bol", z, z + 2, arr)
    # Vector coordinates on PDF page 9. The lowest error bars are clipped.
    for z, z2, y0, dy, pts in [
        (
            4,
            6,
            154.850,
            31.872,
            [
                (43, 154.026, 144.364, None),
                (44, 127.091, 122.403, 134.233),
                (45, 138.819, 132.365, 151.299),
            ],
        ),
        (
            6,
            9,
            154.234,
            32.130,
            [(43, 155.136, 144.823, None), (44, 130.134, 125.072, 138.159)],
        ),
    ]:

        def phi(y):
            return 10 ** (-5 + (y0 - y) / dy) if y else None

        for x, y, top, bot in pts:
            add(
                "Greene25",
                "2509.05434 F3 digitized",
                "bol",
                z,
                z2,
                x,
                phi(y),
                phi(bot),
                phi(top),
            )
    dex(
        "Ma25",
        "2509.02662 T2",
        "opt",
        4.5,
        4.9,
        [
            (-25, -7.53, 0, 0),
            (-24, -7.57, 0.52, 0.76),
            (-23, -5.85, 0.30, 0.76),
            (-22, -5.01, 0.15, 0.24),
            (-21, -4.49, 0.14, 0.11),
            (-20, -4.31, 0.20, 0.19),
            (-19, -4.72, 0.19, 0.23),
        ],
    )
    for name, pts in [
        (
            "phot",
            [
                (-20, -5.65, 0.16, 0.21),
                (-21, -5.84, 0.09, 0.10),
                (-22, -6.27, 0.07, 0.07),
                (-23, -7.55, 0.22, 0.30),
                (-24, -7.88, 0.30, 3.21),
            ],
        ),
        (
            "spec",
            [
                (-20, -6.16, 0.21, 0.21),
                (-21, -6.31, 0.11, 0.12),
                (-22, -6.75, 0.10, 0.11),
                (-23, -8.27, 0.33, 0.57),
            ],
        ),
    ]:
        dex("Ma26 " + name, "2611.26685 T2", "opt", 2.1, 2.55, pts)
    for x, y, e in [(-22.5, 6.04, 0), (-20.9, 3.53, 2.50), (-19.6, 7.81, 5.54)]:
        add(
            "Kapoor26",
            "2607.00084v2 T2 LRD",
            "opt",
            1.9,
            2.5,
            x,
            y * 1e-6,
            (y - e) * 1e-6,
            (y + e) * 1e-6,
            "upper" if not e else "",
        )
    for x, y, p, m in [
        (6.25, 17.7, 0, 0),
        (6.75, 19.1, 9.6, 12.5),
        (7.25, 17.1, 7.1, 5.9),
        (7.75, 6.36, 3.19, 3.58),
        (8.25, 0.84, 1.25, 0.73),
    ]:
        add(
            "Taylor26",
            "2610.37564 T2",
            "BH",
            7,
            9.5,
            x,
            y * 1e-6,
            (y - m) * 1e-6,
            (y + p) * 1e-6,
            "upper" if not p else "",
        )
    for s, ref, src in [
        ("NEXUS", "2606.09721 T4", "nexus"),
        ("Ma26", "2611.26685 S5.2", "ma2026"),
    ]:
        for a in pd.read_csv(root / (src + ".csv")).itertuples():
            y = a.n_per_million
            add(
                s + " " + getattr(a, "sample", ""),
                ref,
                "n",
                a.zlo,
                a.zhi,
                (a.zlo + a.zhi) / 2,
                y * 1e-6,
                (y - a.minus) * 1e-6,
                (y + a.plus) * 1e-6,
            )
    q = pd.DataFrame(
        rows, columns="survey source type zl zh x phi low high limit".split()
    )
    q.survey = q.survey.str.strip()
    assert (q.phi > 0).all() and not ((q.low > q.phi) | (q.high < q.phi)).any()
    q.to_csv(target, index=False)
    print(q.groupby("survey").size(), len(q))


def reduce_events(D, outdir):
    """Reduce the stage-2 event tables. These use the historical f_Edd = 2."""
    from astropy.cosmology import FlatLambdaCDM

    root = PROJECT_ROOT
    outdir.mkdir(exist_ok=True, parents=True)
    if outdir.resolve() in [D.resolve(), (root / "data/lrd/reference").resolve()]:
        raise ValueError("Choose a separate output directory")
    import config as c

    C = FlatLambdaCDM(c.H0, c.Omega_m0)

    def V(z):
        return C.comoving_distance(z).value ** 3

    W = pd.read_csv(D / "weights.csv").set_index("halo_id_z0")
    out = []

    def save(label, kind, z, hi, x, width, data):
        v = data.reindex(W.index, fill_value=0)
        var = 0
        for _, g in W.groupby("bin"):
            n = len(g)
            N = g.w.sum()
            var += N * N * (1 - n / N) * (v[g.index] / g.w).var() / n
        out.append(
            [
                label,
                kind,
                z,
                hi,
                x,
                width,
                data.sum() / width,
                np.sqrt(var) / width,
                data[data != 0].index.map(lambda i: i if i >= 0 else -i - 1).nunique(),
            ]
        )

    a = pd.read_csv(D / "opt.csv.gz")
    orig = pd.read_csv(D / "events.csv.gz").query("zlo>=4.5")
    np.testing.assert_allclose(a.weight, orig.weight)
    assert (a.selected.to_numpy() == orig.selected.to_numpy()).all()

    def mag(x):
        return 31.4 - 2.5 * np.log10(x * 1e32 / (4 * np.pi * (10 * c.pc * 100) ** 2))

    for label, flag, stars in [
        ("Full", "selected", ["field", "gc"]),
        ("YSC", "youngSel", ["young"]),
    ]:
        b = a[a[flag]].copy()
        for k in ["uv", "opt", "bol"]:
            b[k] = sum(b[k + s] for s in stars + ["ems", "bh"])
        b["Muv"] = mag(b.uv)
        b["Mopt"] = mag(b.opt)
        b["intrinsic"] = np.log10(b.bol)
        b["proxy"] = np.log10(5 * b.opt * 2.99792458e18 / 5100)
        b["nuclear"] = np.log10(np.maximum(b.bolbh, 1))
        for zl, zh in [(4.5, 6.5), (6.5, 8.5), (4.5, 4.9), (4.5, 6), (6, 8.5)]:
            d = b[(b.z >= zl) & (b.z < zh)].copy()
            d["w"] = (
                d.weight
                * np.where(d.zlo == 4.5, V(6.5) - V(4.5), V(8.5) - V(6.5))
                / (V(zh) - V(zl))
                * 1e-6
            )
            d["h"] = np.where(d.run == "rare", -d.h - 1, d.h)
            if zh - zl == 2:
                bright = d[(d.Muv >= -21.5) & (d.Muv < -18.5)]
                save(
                    label,
                    "brightUV",
                    zl,
                    zh,
                    (zl + zh) / 2,
                    1,
                    bright.groupby("h").w.sum(),
                )
            for k, centers in [
                ("Muv", range(-24, -11)),
                ("Mopt", range(-26, -13)),
                ("intrinsic", range(40, 49)),
                ("proxy", range(40, 49)),
                ("nuclear", range(40, 49)),
            ]:
                for x in centers:
                    m = d[(d[k] >= x - 0.5) & (d[k] < x + 0.5)]
                    save(label, k, zl, zh, x, 1, m.groupby("h").w.sum())
            if zh - zl == 2:
                for x in np.arange(-23, -14, 0.5):
                    m = d[(d.Muv >= x - 0.25) & (d.Muv < x + 0.25)]
                    save(label, "MuvHalf", zl, zh, x, 0.5, m.groupby("h").w.sum())
                save(
                    label, "selected", zl, zh, (zl + zh) / 2, 1, d.groupby("h").w.sum()
                )
                print(
                    label,
                    zl,
                    "n",
                    d.w.sum() * 1e6,
                    "max logbol",
                    d.intrinsic.max(),
                    "brightest",
                    d.Muv.min(),
                    "mean L5100 to true",
                    np.average(10 ** (d.proxy - d.intrinsic), weights=d.w),
                )
    t = pd.read_csv(D / "contributions.csv")
    for (k, z, lo), b in t.groupby(["series", "zlo", "lower"]):
        if k not in ["Taylor", "Akins", "Greene", "LF", "all", "L44", "L45"]:
            continue
        width = 0.5 if k in ["Taylor", "Akins"] else 1
        x = lo + width / 2 - (np.log10(2 * 1.26e38) if k == "Taylor" else 0)
        hi = z + (
            2.5
            if k == "Taylor"
            else 3
            if k == "Greene" and z == 6
            else 2
            if k in ["Akins", "Greene", "LF"]
            else 1
        )
        if k in ["all", "L44", "L45"]:
            if z == 1.99:
                hi = 2.5
            x = (z + hi) / 2
        save(
            "MPB",
            k,
            z,
            hi,
            round(x, 5),
            width,
            b.assign(y=b.weight * b.density).groupby("h").y.sum(),
        )
    m = pd.DataFrame(out, columns="model type zl zh x width phi se hosts".split())
    m.to_csv(outdir / "model.csv", index=False)

    df = pd.read_csv(D / "events.csv.gz")
    s = []
    ct = []
    parts = []
    for z, d in df.groupby("zlo"):
        l = d.bolems + d.bolbh
        print(z, len(d), d.weight[d.selected].sum(), d.weight[d.bright].sum())
        for variant in ["gc", "young", "new", "exotic"]:
            b = d[variant + "Bright"]
            u = d[variant + "Sel"]
            ct.append(
                [
                    z,
                    variant,
                    *[
                        d.weight[i].sum()
                        for i in [
                            d.bright,
                            b,
                            d.selected,
                            u,
                            u & d.selected,
                            d.selected & ~u,
                            u & ~d.selected,
                        ]
                    ],
                    d.loc[u, "h"].nunique(),
                ]
            )
        for label, mask in [
            ("selected", d.selected),
            ("bright", d.bright),
            ("active", l > 0),
            ("L44", l >= 1e44),
            ("selectedL44", d.selected & (l >= 1e44)),
            ("both", d.selected & (d.bolbh > 0) & (d.bolems > 0)),
            ("selectedBH", d.selected & (d.bolbh > 0)),
            ("youngSel", d.youngSel),
        ]:
            a = d[mask]
            if a.empty:
                continue
            w = a.weight.values

            def quant(f):
                ix = np.argsort(f)
                return f[ix][
                    np.searchsorted(
                        np.cumsum(w[ix]), np.array([0.16, 0.5, 0.84]) * w.sum()
                    )
                ]

            for band in ["bol", "uv", "opt", "Ks" if z == 2.1 else "444"]:
                F, G, Y, N, E, B = [
                    a[band + k].values
                    for k in ["field", "gc", "young", "new", "ems", "bh"]
                ]
                T = F + G + E + B
                f = F / T
                s.append(
                    [
                        z,
                        label,
                        band,
                        w.sum(),
                        a.h.nunique(),
                        *quant(f),
                        np.average(f, weights=w),
                        np.average(f, weights=T * w),
                        np.average(f < 0.1, weights=w),
                        np.average(f > 0.5, weights=w),
                        *[(w * x).sum() / (w * T).sum() for x in [G, Y, N, E, B]],
                        np.average((Y + E + B) / T, weights=w),
                        np.average((N + E + B) / T, weights=w),
                    ]
                )
                if label == "selected":
                    for h, p in a.assign(wL=w * T, wF=w * F).groupby("h"):
                        parts.append(
                            [z, band, h, p.weight.sum(), p.wF.sum(), p.wL.sum()]
                        )
    m = pd.DataFrame(
        s,
        columns="zlo sample band n hosts p16 median p84 mean luminosity_share below10 above50 gc_share young_share new_share ems_share bh_share young_kept_mean new_kept_mean".split(),
    )
    m.to_csv(outdir / "fractions.csv", index=False)
    pd.DataFrame(parts, columns="zlo band h n field_lum total_lum".split()).to_csv(
        outdir / "hosts.csv", index=False
    )
    c = pd.DataFrame(
        ct,
        columns="zlo variant bright_full bright_reduced selected_full selected_reduced retained lost gained hosts_reduced".split(),
    )
    c.to_csv(outdir / "counts.csv", index=False)
    print(c.round(4).to_string(index=False))
    print(
        m.query('sample=="selected" or sample=="L44" or sample=="bright" and zlo==2.1')
        .round(4)
        .to_string(index=False)
    )

    q = pd.read_csv(D / "funnel_hosts.csv")
    q.groupby(["zl", "sample"])[["F444", "red", "colour", "compact"]].sum().to_csv(
        outdir / "funnel.csv"
    )
    shutil.copyfile(D / "rare.csv", outdir / "rare.csv")
    x = df
    rows = []
    for z in [4.5, 6.5]:
        u = x[(x.zlo == z) & x.selected]
        for i, b in enumerate(["bol", "uv", "opt", "444"]):
            F, G, Y, E, B = [
                u[b + k].values for k in ["field", "gc", "young", "ems", "bh"]
            ]
            T = F + G + E + B
            w = u.weight.values

            def quant(v):
                order = np.argsort(v)
                return np.interp(
                    [0.16, 0.5, 0.84], w[order].cumsum() / w.sum(), v[order]
                )

            lost = (F + G - Y) / T
            cut = (Y + E + B) / T
            rows.append(
                [
                    z,
                    b,
                    *quant(lost),
                    *quant(-2.5 * np.log10(np.maximum(cut, 1.0e-100))),
                    np.average(cut, weights=T * w),
                ]
            )
    a = pd.DataFrame(
        rows,
        columns="zlo band loss16 loss50 loss84 dmag16 dmag50 dmag84 integrated_kept".split(),
    )
    a.to_csv(outdir / "young.csv", index=False)
    print(a.round(3).to_string(index=False))


def lrd_figures(D, out, obs_path):
    fig = ax = None
    out.mkdir(exist_ok=True, parents=True)
    print("Stage-2 comparison from tables in", D.resolve())
    obs = pd.read_csv(obs_path).fillna({"limit": ""})
    mod = pd.read_csv(D / "model.csv")
    rare = pd.read_csv(D / "rare.csv")
    teal = "#007970"
    blue = "#3455a1"
    red = "#c04320"
    purple = "#854688"
    gold = "#ae6900"
    grey = "#526275"
    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "pdf.fonttype": 42,
            "axes.labelcolor": "#172d40",
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "legend.fontsize": 8.7,
        }
    )
    pdf = PdfPages(out / "LRD-observations.pdf")
    seen = set()

    def page(title, sub):
        nonlocal fig, ax
        fig, ax = plt.subplots(1, 2, figsize=(11.8, 5.9))
        fig.subplots_adjust(
            left=0.088, right=0.969, bottom=0.206, top=0.763, wspace=0.255
        )
        fig.text(0.045, 0.917, title, fontsize=17, weight="bold", color="#132d43")
        fig.text(0.045, 0.858, sub, fontsize=10.3, color=grey)
        for a in ax:
            a.grid(axis="y", color="#e2e8ea", lw=0.7)
            a.set_axisbelow(True)

    def end(note):
        for a in ax:
            a.legend(
                frameon=False, loc="lower left", handlelength=2.35, labelspacing=0.37
            )
        fig.text(0.045, 0.045, note, fontsize=9, color=grey)
        pdf.savefig(fig)
        plt.close(fig)

    def dat(a, s, k, z, c, marker, name=None):
        t = obs[(obs.survey == s) & (obs.type == k) & (obs.zl == z)]
        assert len(t), (s, k, z)
        seen.update(t.index)
        for i, r in enumerate(t.itertuples()):
            y = np.log10(r.phi)
            err = [
                [y - np.log10(r.low) if r.low > 0 else 0],
                [np.log10(r.high) - y if r.high > 0 else 0],
            ]
            a.errorbar(
                r.x,
                y,
                yerr=0.25 if r.limit else err,
                fmt=marker,
                color=c,
                mfc="white",
                mew=1.3,
                ms=5.8,
                capsize=2,
                lw=1.0,
                uplims=r.limit == "upper",
                lolims=r.limit == "lower",
                label=(name or s) if not i else None,
                zorder=5,
            )

    def model(a, k, z, zh, which, c, ls, label):
        t = mod[
            (mod.type == k) & (mod.zl == z) & (mod.zh == zh) & (mod.model == which)
        ].sort_values("x")
        assert len(t), (k, z, zh)
        v = t.phi.where(t.phi > 0)
        a.plot(t.x, np.log10(v), ls, marker="o", ms=3.7, color=c, lw=1.75, label=label)
        if c == teal:
            a.fill_between(
                t.x,
                np.log10((v - t.se).where(v > t.se)),
                np.log10(v + t.se),
                color=c,
                alpha=0.12,
                lw=0,
            )

    def pair(a, k, z, zh):
        model(a, k, z, zh, "Full", teal, "-", "All components")

    mag = r"$\log_{10}\,\Phi$  [cMpc$^{-3}$ mag$^{-1}$]"
    dex = r"$\log_{10}\,\Phi$  [cMpc$^{-3}$ dex$^{-1}$]"
    lum = r"$\log_{10}(L_{\rm bol}\,/\,{\rm erg\,s^{-1}})$"
    page(
        "01   Rest-frame ultraviolet luminosity function",
        "The archived full sample passes colour, F444W and compactness cuts.",
    )
    for a, z in zip(ax, [4.5, 6.5]):
        pair(a, "Muv", z, z + 2)
        dat(a, "Kokorev24", "UV", z, red, "o", "Kokorev et al. 2024")
        dat(a, "Greene24", "UV", z, purple, "s", "Greene et al. 2024")
        a.set(
            title=f"{z} < z < {z + 2}",
            xlim=(-22.5, -13.7),
            ylim=(-8.15, -3.55),
            xlabel=r"$M_{1450}$  [AB mag]",
            ylabel=mag,
        )
    end(
        "Observed bins are 1 mag (Kokorev) and 0.5 mag (Greene). Teal shading shows sampling error only. Empty model bins are omitted."
    )
    page(
        "02   Optical continuum and the bright end",
        "The high-redshift model uses a 100 Å rest-frame window centred on 5100 Å. The lower-redshift panel shows observations only.",
    )
    a, b = ax
    pair(a, "Mopt", 4.5, 4.9)
    dat(a, "Ma25", "opt", 4.5, red, "s", "Ma et al. 2025, Table 2")
    a.set(
        title="4.5 < z < 4.9",
        xlabel=r"$M_{5100}$  [AB mag]",
        ylabel=mag,
        xlim=(-25.6, -17.4),
        ylim=(-9.55, -3.55),
    )
    dat(b, "Ma26 phot", "opt", 2.1, red, "o", "Ma et al. 2026, photometric")
    dat(b, "Ma26 spec", "opt", 2.1, purple, "s", "Ma et al. 2026, calibrated")
    dat(b, "Kapoor26", "opt", 1.9, gold, "^", "Kapoor et al. 2026, EIGER")
    b.set(
        title="1.9–2.5 and 2.10–2.55",
        xlabel="Reported optical absolute magnitude [AB]",
        ylabel=mag,
        xlim=(-24.65, -19),
        ylim=(-11.35, -4.4),
    )
    b.text(
        0.04,
        0.89,
        "No baseline candidates at 2.10 < z < 2.55",
        transform=b.transAxes,
        fontsize=9,
        color=teal,
    )
    end(
        "Ma 2026 uses 5500 Å in the text and 5100 Å in Table 2. EIGER uses 5100 Å. Values are shown as published, with no colour conversion."
    )
    page(
        "03   Bolometric luminosity functions by emission component",
        "Teal and blue include stellar light from selected candidates. Grey counts all active main-progenitor nuclei, without a colour cut.",
    )
    for a, z in zip(ax, [4.5, 6.5]):
        pair(a, "intrinsic", z, z + 2)
        model(a, "LF", z, z + 2, "MPB", grey, ":", "Active BHs only")
        dat(a, "Kokorev24", "bol", z, red, "o", "Kokorev et al. 2024")
        dat(a, "Greene24", "bol", z, purple, "s", "Greene et al. 2024")
        a.set(
            title=f"{z} < z < {z + 2}",
            xlabel=lum,
            ylabel=dex,
            xlim=(40.55, 47.55),
            ylim=(-8.95, -3.25),
        )
    end(
        "Published luminosities are inferred from SED fits or emission lines. The model uses intrinsic power. AGN and galaxy luminosities have different definitions."
    )
    page(
        "04   Sensitivity to the bolometric correction",
        "The 5100 Å estimate applies a factor of five to the entire selected continuum. This tests the estimator on the model SED.",
    )
    for a, z, zh, z1, z2 in zip(ax, [4, 6], [6, 9], [4.5, 6], [6, 8.5]):
        model(a, "intrinsic", z1, z2, "Full", teal, "-", "Intrinsic galaxy luminosity")
        model(
            a, "proxy", z1, z2, "Full", blue, "--", r"$5\,\lambda L_\lambda(5100\,\AA)$"
        )
        model(a, "Greene", z, zh, "MPB", grey, ":", "Active BHs only")
        dat(a, "Greene25", "bol", z, red, "o", "Greene et al. 2025, Fig. 3")
        a.set(
            title=f"Observed {z}–{zh}   /   selected model {z1}–{z2}",
            xlabel=lum,
            ylabel=dex,
            xlim=(40.6, 46),
            ylim=(-8.5, -3.25),
        )
    end(
        "The active BH curve uses the full observed redshift interval. Purple data in the original figure were digitized. Lower errors at log L = 43 are clipped there."
    )
    page(
        "05   Bright AGN in COSMOS-Web",
        "Akins et al. infer high intrinsic AGN luminosities from reddened SEDs. Points show their full sample. Model curves use 0.5 dex bins.",
    )
    for a, z in zip(ax, [5, 7]):
        model(a, "Akins", z, z + 2, "MPB", teal, "-", "Active main-progenitor BHs")
        dat(a, "Akins24", "bol", z, red, "s", "Akins et al. 2024, Table 3")
        a.set(
            title=f"{z} < z < {z + 2}",
            xlabel=lum,
            ylabel=dex,
            xlim=(40.7, 47.5),
            ylim=(-8.4, -2.3),
        )
    end(
        "The simulation samples 63 descendants. A lack of massive hosts limits the bright tail. The survey and simulation volumes differ substantially."
    )
    page(
        "06   Number density and active black hole masses",
        "Activity, colour and broad-line cuts select different populations. Only the high-redshift mass panel includes a separate rare-branch calculation.",
    )
    a, b = ax
    for k, c, ls, label in [
        ("all", grey, "-", "All active nuclei"),
        ("L44", blue, "--", r"$L_{\rm BH}\geq10^{44}$ erg/s"),
        ("L45", purple, ":", r"$L_{\rm BH}\geq10^{45}$ erg/s"),
    ]:
        t = mod[mod.type == k]
        a.stairs(
            np.log10(t.phi.where(t.phi > 0)),
            np.r_[t.zl, t.zh.iloc[-1]],
            baseline=None,
            color=c,
            ls=ls,
            lw=1.7,
            label=label,
        )
    for i, r in enumerate(mod.query('type=="selected" and model=="Full"').itertuples()):
        a.errorbar(
            r.x,
            np.log10(r.phi),
            xerr=1,
            fmt="D",
            ms=5,
            c=teal,
            label="LRD colour selection" if not i else None,
        )
    for s, z, c, m, l in [
        ("NEXUS", 2.3, red, "o", "NEXUS broad Hα"),
        ("Ma26 photometric", 2.1, gold, "s", "Ma 2026 phot."),
        ("Ma26 calibrated", 2.1, "#763752", "^", "Ma 2026 calibrated"),
    ]:
        for i, lo in enumerate(obs[obs.survey == s].zl):
            dat(a, s, "n", lo, c, m, l if i == 0 else "_nolegend_")
    a.set(
        title="Redshift evolution",
        xlabel="Redshift",
        ylabel=r"$\log_{10}\,n$  [cMpc$^{-3}$]",
        xlim=(1.65, 10.6),
        ylim=(-9.65, -3),
    )
    model(b, "Taylor", 7, 9.5, "MPB", teal, "-", "Active nuclei, 7–9.5")
    b.plot(6.25, np.log10(rare.phi.sum()), "*", ms=11, c=blue, label="Rare MPBs, 7–9.5")
    dat(b, "Taylor26", "BH", 7, red, "s", "Taylor et al. 2026, 7–9.5")
    dat(b, "Kokorev24", "BH", 4.5, purple, "o", "Kokorev 2024, 4.5–6.5")
    b.set(
        title="Active BH mass function",
        xlabel=r"$\log_{10}(M_{\rm BH}/M_\odot)$",
        ylabel=dex,
        xlim=(3, 8.9),
        ylim=(-9.45, -3.15),
    )
    end(
        "Kokorev masses assume Eddington-limited emission. Taylor masses use broad Hβ. The blue star replaces the empty sampled bin. Arrows mark limits."
    )
    page(
        "07   Which criterion removes luminous galaxies?",
        "Weighted abundances after cumulative cuts. The UV panel uses the three detected bright bins in both Kokorev redshift intervals.",
    )
    q = pd.read_csv(D / "funnel.csv")
    for a, key, title in zip(
        ax,
        ["UV", "bol"],
        [r"$-21.5 \leq M_{1450} < -18.5$", r"$L_{\rm galaxy} \geq 10^{44.5}$ erg/s"],
    ):
        for z, clr in [(4.5, teal), (6.5, blue)]:
            u = q.query("zl==@z and sample==@key").iloc[0]
            v = u[["F444", "red", "colour", "compact"]].to_numpy(float)
            a.plot(range(4), np.log10(v), "-o", c=clr, label=f"{z} < z < {z + 2}")
            for i, y in enumerate(v):
                a.annotate(
                    f"{y:.3g}",
                    (i, np.log10(y)),
                    xytext=(0, 9 if z == 4.5 else -15),
                    textcoords="offset points",
                    ha="center",
                    color=clr,
                )
        a.set(
            title=title,
            xticks=range(4),
            xticklabels=["F444W", "Red colours", "All colours", "Compact"],
            ylim=(-1.86, 3.65),
            xlim=(-0.28, 3.28),
            ylabel=r"$\log_{10}(n / 10^{-6}\,\mathrm{cMpc}^{-3})$",
        )
    end(
        "Numbers beside points are linear densities per million comoving Mpc³. Compactness uses the F444W aperture ratio. No photometric noise is applied."
    )
    pdf.close()
    assert len(seen) == len(obs)

    q = pd.read_csv(D / "fractions.csv").query('sample=="selected"')
    fig, axes = plt.subplots(
        1, 2, figsize=(10.6, 4.25), layout="constrained", sharey=True
    )
    for ax, z in zip(axes, [4.5, 6.5]):
        a = q[q.zlo == z].set_index("band").loc[["bol", "uv", "opt", "444"]]
        left = np.zeros(4)
        for col, label, color in [
            ("luminosity_share", "Field", "#0a797c"),
            ("gc_share", "All cluster-born stars", "#88c7b8"),
            ("ems_share", "EMS", "#eeac4d"),
            ("bh_share", "Nuclear BH", "#404875"),
        ]:
            v = a[col].values * 100
            ax.barh(range(4), v, left=left, color=color, label=label, height=0.62)
            for i, val in enumerate(v):
                if val > 9:
                    ax.text(
                        left[i] + val / 2,
                        i,
                        f"{val:.1f}%",
                        va="center",
                        ha="center",
                        fontsize=9,
                        color="white"
                        if col in ["luminosity_share", "bh_share"]
                        else "#192633",
                    )
            left += v
        np.testing.assert_allclose(left, 100)
        ax.set(
            xlim=(0, 100),
            yticks=range(4),
            yticklabels=["Bolometric", "1450 Å", "5500 Å", "F444W"],
            title=f"{z} < z < {z + 2}",
            xlabel="Share of weighted signal (%)",
        )
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.suptitle("LRD candidates selected with all components", weight="bold")
    fig.savefig(out / "Field-stars.pdf")
    plt.close(fig)


def kinematics(D, out):
    with np.load(D / "allprofiles.npz") as archive:
        f = dict(archive)
    r = f["r"]
    v = f["v"]
    q = pd.read_csv(D / "scores.csv").set_index("halo_id_z0").loc[f["h"]].copy()
    np.testing.assert_allclose(q.rotation_score, np.mean((v - f["ref"]) ** 2, 1) ** 0.5)
    q["RMS10"] = np.mean((v - f["ref"])[:, r >= 10] ** 2, 1) ** 0.5
    pts = pd.read_csv(
        PROJECT_ROOT / "data/Juodzbalis+2026Fig2/juodzbalis2026_fig2_points.csv"
    )
    for label, a in pts.groupby("component"):
        q[label] = [
            np.mean((np.interp(abs(a.r_pc), r, line) * np.sign(a.r_pc) - a.v_km_s) ** 2)
            ** 0.5
            for line in v
        ]
    q.to_csv(out / "ranks.csv")
    print(
        q.query("M_UV>-16.98")
        .nsmallest(5, "RMS10")[
            [
                "rotation_score",
                "RMS10",
                "resolved_kinematics",
                "spectroastrometry",
                "spectroastrometry_fine",
            ]
        ]
        .to_string()
    )
    q = q.reset_index().query("M_UV>-16.98")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.75), layout="constrained")
    a.scatter(q.spectroastrometry, q.resolved_kinematics, color="0.68", s=18)
    for h, col in zip([17, 46, 20, 188], ["#aa3024", "#077469", "#6054a0", "#ac7100"]):
        if h not in q.halo_id_z0.values:
            continue
        p = q[q.halo_id_z0 == h].iloc[0]
        a.scatter(p.spectroastrometry, p.resolved_kinematics, color=col)
        a.annotate(
            str(h),
            (p.spectroastrometry, p.resolved_kinematics),
            xytext=(-15, 6) if h == 188 else (4, 5),
            textcoords="offset points",
            color=col,
        )
        b.plot(
            f["r"], f["v"][f["h"] == h][0], color=col, label="Halo " + str(h), lw=1.8
        )
    a.set(
        xlim=(0, 50),
        ylim=(0, 57),
        xlabel="Spectroastrometry RMS [km/s]",
        ylabel="Resolved kinematics RMS [km/s]",
        title="a   Residuals at observed radii",
    )
    for key, label, marker in [
        ("spectroastrometry", "Centroids", "o"),
        ("resolved_kinematics", "Resolved", "s"),
        ("spectroastrometry_fine", "Fine split", "x"),
    ]:
        u = pts[pts.component == key]
        b.errorbar(
            u.r_pc.abs(),
            u.v_km_s.abs(),
            xerr=np.where(
                u.r_pc > 0,
                [u.r_err_low_pc, u.r_err_high_pc],
                [u.r_err_high_pc, u.r_err_low_pc],
            ),
            yerr=np.where(
                u.v_km_s > 0,
                [u.v_err_low_km_s, u.v_err_high_km_s],
                [u.v_err_high_km_s, u.v_err_low_km_s],
            ),
            fmt=marker,
            color="black",
            lw=0.7,
            ms=4,
            capsize=2,
            label=label,
        )
    b.set(
        xlim=(6, 200),
        ylim=(-7, 115),
        xscale="log",
        xlabel="Absolute projected radius [pc]",
        ylabel="Absolute line-of-sight velocity [km/s]",
        title="b   Projected circular speeds",
    )
    b.set_xticks([10, 20, 50, 100, 160], ["10", "20", "50", "100", "160"])
    b.legend(frameon=False, ncol=2, fontsize=8)
    fig.supxlabel(
        "Unconvolved model curves   /   Fine split excluded from panel a   /   No likelihood fit",
        fontsize=9,
    )
    fig.savefig(out / "Fig.07_kinematics.pdf")
    plt.close(fig)


def read_gzip_json(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def shell_history(root, out):
    from astropy.cosmology import FlatLambdaCDM
    import config as c

    D = out
    cos = FlatLambdaCDM(c.H0, c.Omega_m0)

    def vol(t):
        z = c.CosmicAge2Redshift(t)
        return cos.comoving_distance(z).value ** 3

    V = (35 / 0.6774) ** 3
    shell = (
        cos.comoving_distance(8.5).value ** 3 - cos.comoving_distance(6.5).value ** 3
    )
    x = pd.read_csv(root / "stage2/rare-resolved.csv", float_precision="round_trip")
    r = []
    for row in x.itertuples():
        d = read_gzip_json(root / f"stage2/rare/sms_halo{row.h}.gz")
        if d["MPBBranchId"] != row.b:
            continue
        br = next(j for j in d["Branches"] if j["BranchId"] == row.b)
        ev = [
            e for e in br["CentralHistory"] if row.start <= e["t_cosmic_gyr"] < row.end
        ]
        assert ev[0]["t_cosmic_gyr"] == row.start
        for cut in [44.0, 44.5, 45.0]:
            count = 0
            for i, e in enumerate(ev):
                t = e["t_cosmic_gyr"]
                end = ev[i + 1]["t_cosmic_gyr"] if i < len(ev) - 1 else row.end
                L = 2 * 1.26e38 * e["M_SMBH_current"]
                if L <= 0:
                    continue
                start = t + max(0, c.Eddington_time_Gyr / 2 * np.log(10**cut / L))
                if end > start:
                    count += (vol(start) - vol(end)) / shell / V
            r.append([row.h, row.b, row.z, cut, count])
    o = pd.DataFrame(r, columns="h branch z cut density".split())
    o.to_csv(D / "rare_mpb.csv", index=False)
    print(o.groupby("cut").density.agg(["sum", "size", np.count_nonzero]))
    print(o.query("density>0").to_string(index=False))
    p = pd.read_csv(root / "stage2/maximal.csv.gz").query("6.5<z<8.5 and win>0")
    sel = 2 * 1.26e38 * p.m2 * np.exp(2 * p.win / c.Eddington_time_Gyr) >= 1e44
    assert set(zip(p.h[sel], p.b[sel], p.z[sel].round(6))) <= set(
        zip(x.h, x.b, x.z.round(6))
    )
    x = pd.read_csv(LRD / "events/contributions.csv")
    w = pd.read_csv(LRD / "events/weights.csv").set_index("halo_id_z0")
    stats = []
    for (series, z, lo), b in x.groupby(["series", "zlo", "lower"]):
        y = w.join(b.set_index("h").density).fillna(0)
        se = 0.0
        for _, g in y.groupby("bin"):
            n = len(g)
            N = g.w.sum()
            se += N * N * (1 - n / N) * g.density.var() / n
        stats.append(
            [series, z, lo, (y.w * y.density).sum(), np.sqrt(se), (y.density > 0).sum()]
        )
    s = pd.DataFrame(stats, columns="series zlo lower density se hosts".split())
    s.to_csv(D / "stats.csv", index=False)
    print(
        s.query(
            'series=="LF" and density>0 or series=="allWide" or series=="brightWide"'
        ).to_string(index=False)
    )
    for lo in [4.5, 6.5]:
        h = s[s.zlo == lo]
        assert np.isclose(
            h[h.series == "LF"].density.sum(),
            h[h.series == "allWide"].density.iloc[0],
            atol=1e-14,
        )
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(10.7, 4.6), sharey=True, layout="constrained"
    )
    for lo, ax in zip([4.5, 6.5], axes):
        h = s.query('series=="LF" and zlo==@lo and density>0')
        ax.errorbar(
            h.lower + 0.5,
            h.density,
            yerr=h.se,
            fmt="o-",
            capsize=3,
            color="#007476",
            label="Active MPBs, shell average",
        )
        o = pd.read_csv(LRD / "kokorev.csv").query('type=="bol" and zmin==@lo')
        for k, t in enumerate(o.itertuples()):
            z = 10**t.logPhi
            err = (
                [[z * (1 - 10**-t.sig)], [z * (10**t.sig - 1)]]
                if np.isfinite(t.sig)
                else 0.52 * z
            )
            ax.errorbar(
                t.x,
                z,
                xerr=0.5,
                yerr=err,
                lolims=t.limit == "lower",
                uplims=t.limit == "upper",
                color="#b34b1c",
                capsize=3,
                fmt="s",
                label="Kokorev+24 LRDs" if not k else None,
            )
        if lo == 6.5:
            rare = pd.read_csv(D / "rare_mpb.csv")
            y = (
                rare.query("cut==44.5").density.sum()
                - rare.query("cut==45").density.sum()
            )
            ax.scatter(
                [45], [y], color="#6553a7", marker="*", s=96, label="Resolved rare MPBs"
            )
        ax.set(
            yscale="log",
            xlim=(40.35, 47.8),
            ylim=(1e-8, 8e-4),
            xlabel=r"$\log_{10}(L_{\rm bol}/{\rm erg\,s^{-1}})$",
            title=f"{lo} < z < {lo + 2}",
        )
        ax.grid(axis="y", alpha=0.2)
        ax.legend(loc="lower left", frameon=False, fontsize=9)
    axes[0].set_ylabel(r"$\Phi$ [cMpc$^{-3}$ dex$^{-1}$]")
    fig.supxlabel(
        "Teal: 63 weighted trees   /   1 dex bins   /   No LRD cuts on model BHs   /   Empty model bins omitted",
        fontsize=9,
    )
    fig.savefig(D / "Fig.06_shell_LF.pdf")

    plt.close(fig)


def history_figures(root, out):
    """Read the archived field-star timing, survey and line-response experiments."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.7), layout="constrained")
    d = pd.read_csv(root / "obs/kokorev.csv")
    for row, z in enumerate([4.5, 6.5]):
        ax = axs[row, 0]
        a = d.query('type=="UV" and zmin==@z')
        ax.errorbar(
            a.x,
            a.logPhi,
            yerr=a.sig.fillna(0.25),
            uplims=a.limit == "upper",
            fmt="o",
            color="#222436",
            ms=4,
            capsize=3,
            label="Kokorev et al. 2024",
        )
        g = pd.read_csv(root / "compare/obs.csv").query(
            'survey=="Greene24" and type=="UV" and zl==@z'
        )
        ax.errorbar(
            g.x,
            np.log10(g.phi),
            yerr=[np.log10(g.phi / g.low), np.log10(g.high / g.phi)],
            fmt="s",
            color="#835387",
            ms=4,
            capsize=2,
            label="Greene et al. 2024",
        )
        for folder, clr, lbl in [
            ("fine", "#036c85", "Node burst"),
            ("middle", "#c45126", "Midpoint"),
        ]:
            q = pd.read_csv(root / "results" / folder / "lf.csv").query(
                'kind=="UV" and sample=="selected" and model=="C" and zl==@z and x<=-17 and x>=-22'
            )
            ax.plot(q.x, np.log10(q.phi.where(q.phi > 0)), ".-", c=clr, label=lbl, ms=9)
        ax.set(
            xlim=(-16.7, -22.5),
            ylim=(-7.7, -3.2),
            ylabel=r"$\log_{10}\,\Phi$  [cMpc$^{-3}$ mag$^{-1}$]",
            title=f"{z} < z < {z + 2}    /    Mixed model",
            xlabel=r"$M_{1450}$  [AB]",
        )
        if row == 0:
            ax.legend(frameon=False, fontsize=8, loc="lower left")
        ax = axs[row, 1]
        for dx, folder, n, clr, lbl in [
            (-0.18, "fine", 512, "#036c85", "Node burst"),
            (0.18, "middle", 128, "#c45126", "Midpoint"),
        ]:
            q = (
                pd.read_csv(root / f"results/{folder}/survey{n}.csv")
                .query("zl==@z")[["stars", "A", "B", "C"]]
                .sum()
            )
            b = ax.bar(np.arange(4) + dx, q, 0.35, color=clr, label=lbl)
            ax.bar_label(b, fmt="%.1f", fontsize=8, padding=3)
        ax.set(
            xticks=range(4),
            xticklabels=["Stars", "A", "B", "C"],
            ylabel="Expected candidates",
            title=f"{z} < z < {z + 2}    /    Four survey fields",
            ylim=(0, 300 if not row else 11),
        )
        if row == 0:
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle(
        "GC–BH model   /   UV luminosity function and depth-limited counts", size=14
    )
    fig.savefig(out / "LRD.pdf")

    plt.close(fig)
    shell_history(root, out)
    d = root / "stage2"
    rare = pd.read_csv(d / "rare-resolved.csv")
    combined = (
        pd.read_csv(d / "combined.csv")
        .query("quantity=='selected'")
        .set_index("model")
        .loc[["stars", "A", "B", "C"]]
    )
    noon = pd.read_csv(d / "noon.csv").query("model=='C' and EW!='allPhotons'")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.6, 4.3), layout="constrained")
    a.loglog(
        rare.limit,
        rare.peak,
        "o",
        ms=4,
        color="#007970",
        label=f"{len(rare)} resolved windows",
    )
    a.axhline(1e44, ls="--", color="0.5")
    a.plot(
        [rare.limit.min(), rare.limit.max()],
        [rare.limit.min(), rare.limit.max()],
        ":",
        color="0.5",
    )
    a.set(
        xlabel="Instant delivery bound [erg/s]",
        ylabel="Resolved peak [erg/s]",
        title="a   EMS + nuclear BH   6.5 < z < 8.5",
    )
    a.legend(frameon=False)
    b.bar(range(4), combined.exact, label="Resolved windows", color="#007970")
    b.bar(
        range(4),
        combined.sampled,
        bottom=combined.exact,
        yerr=combined.SE,
        label="Weighted remainder",
        color="#88c7b8",
    )
    b.set(
        xticks=range(4),
        xticklabels=["Stars", "+ EMS", "+ BH", "+ both"],
        ylabel=r"$n$ [$10^{-6}$ cMpc$^{-3}$]",
        title="b   Candidates   6.5 < z < 8.5",
    )
    b.legend(frameon=False)
    c.errorbar(
        noon.EW.astype(int), noon.selected, yerr=noon.SE, fmt="o-", color="#007970"
    )
    for row, clr in zip(
        pd.read_csv(LRD / "ma2026.csv").itertuples(), ["#3455a1", "#b74720"]
    ):
        c.axhline(row.n_per_million, color=clr, label="Ma et al. " + row.sample)
        c.axhspan(
            row.n_per_million - row.minus,
            row.n_per_million + row.plus,
            color=clr,
            alpha=0.1,
        )
    c.set(
        xticks=[0, 300, 800],
        yscale="symlog",
        ylim=(0, 35),
        xlabel="Imposed rest Hα EW [Å]",
        ylabel=r"$n$ [$10^{-6}$ cMpc$^{-3}$], $M_{5500}<-20.5$",
        title="c   Line response   2.10 < z < 2.55",
    )
    c.legend(frameon=False, fontsize=8)
    fig.savefig(out / "LRD-stage2.pdf")
    plt.close(fig)


def paired_comparison(root, out):
    """Replay archived paired luminosities only. No changes to BH evolution."""
    from config import (
        EddingtonLuminosityErgS,
        Eddington_time_Gyr as tau,
        Redshift2CosmicAge as age,
        CosmicAge2Redshift as red,
    )

    L = EddingtonLuminosityErgS(MassMsun=1.0)
    step = 0.0005
    T = np.arange(age(10) + step / 2, age(4), step)
    Z = np.array([red(t) for t in T])
    cache_dir = out / "reduced"
    cache_dir.mkdir(exist_ok=True)

    def exposure(t, windows):
        return sum(
            (np.clip(t - a, 0, b - a) for a, b in windows),
            np.zeros_like(t, dtype=float),
        )

    def process(path, off):
        d = read_gzip_json(path)
        halo = int(path.stem[8:])
        branches = sorted(d["Branches"], key=lambda b: (b["EndGyr"], b["Terminal"]))
        carry = {}
        early = 0
        error = 0
        n = 0
        totals = []
        arrival = {
            e["GlobalIndex"]: e for e in d["Events"] if e["Event"] == "nuclear_arrival"
        }
        collapse = {
            e["GlobalIndex"]: e for e in d["Events"] if e["Event"] == "collapse"
        }
        assert len(collapse) == sum(e["Event"] == "collapse" for e in d["Events"])
        for i, e in arrival.items():
            c = collapse[i]
            assert (
                e["TimeGyr"] == c["TimeGyr"]
                and c["ActualBHMassMsun"] == e["CollisionProductBirthMsun"]
            )
            early += 1
        rows = []
        for b in branches:
            w = b["Episodes"]
            ix = np.arange(*np.searchsorted(T, [b["StartGyr"], b["EndGyr"]]))
            if not len(ix) and not b["Products"]:
                continue
            t = T[ix]
            active = np.zeros(len(t), bool)
            for a, end in w:
                active |= (t >= a) & (t < end)
            x = exposure(t, w)
            h = b["CentralHistory"]
            times = np.array([r["t_cosmic_gyr"] for r in h])
            mass = np.array([r["M_SMBH_current"] for r in h])
            j = times.searchsorted(t, "right") - 1
            nuclear = np.zeros_like(t)
            if len(h):
                use = (j >= 0) & active
                nuclear[use] = mass[j[use]] * np.exp(
                    (x[use] - exposure(times[j[use]], w)) / tau
                )
            sms = np.zeros(len(t) + 1)
            outside = sms.copy()
            p = [r for r in b["Products"] if r["SeedPredictedMsun"] > 0]
            if p:
                start = np.array([r["HostStartGyr"] for r in p])
                birth = np.array([r["BHFormationTimeGyr"] for r in p])
                stop = np.array(
                    [
                        r["ArrivalTimeGyr"]
                        if r["ArrivalTimeGyr"] is not None
                        else r["HostEndGyr"]
                        for r in p
                    ]
                )
                seed = np.array([r["SeedPredictedMsun"] for r in p])
                sb = np.maximum(start, birth)
                left, right = (
                    t.searchsorted(start),
                    t.searchsorted(np.maximum(start, np.minimum(stop, birth))),
                )
                np.add.at(sms, left, seed)
                np.add.at(sms, right, -seed)
                m0 = np.array([carry.get(r["GlobalIndex"], s) for r, s in zip(p, seed)])
                val = m0 * np.exp(-exposure(sb, w) / tau) if off else m0
                endmass = (
                    val * np.exp(exposure(np.maximum(stop, sb), w) / tau)
                    if off
                    else val
                )
                if off:
                    np.add.at(outside, t.searchsorted(sb), val)
                    np.add.at(outside, t.searchsorted(np.maximum(sb, stop)), -val)
                for r, m in zip(p, endmass):
                    carry[r["GlobalIndex"]] = m
            sms = np.maximum(sms[:-1].cumsum(), 0)
            outside = np.maximum(outside[:-1].cumsum(), 0) * np.exp(x / tau) * active
            use = sms + nuclear + outside > 1.0
            if use.any():
                rows.append(np.array([ix[use], nuclear[use], outside[use], sms[use]]))
        for e in d["Events"]:
            if e["Event"] == "nuclear_incorporation":
                n += 1
                error = max(
                    error, abs(carry[e["GlobalIndex"]] / e["ActualBHMassMsun"] - 1)
                )
        a = np.concatenate(rows, axis=1) if rows else np.zeros((4, 0))
        print(path, early, n, error, flush=True)
        np.savez_compressed(
            cache_dir / f"{halo}_{off}",
            a=a,
            early=early,
            n=n,
            error=error,
            collapsed=len(collapse),
        )

    V = json.loads((root / "data/targets_z0_dark.json").read_text())[
        "full_box_selection"
    ]["volume_physical_cmpc3"]
    m = pd.read_csv(root / "data/fixed_trees/id_lookup_large_dark.csv").set_index(
        "halo_id_z0"
    )
    obs = pd.read_csv(LRD / "obs.csv").query("type=='bol'")
    grid = np.linspace(0, 11, 4001)
    D = cumulative_trapezoid(
        (Omega_m0 * (1 + grid) ** 3 + Omega_Lambda0) ** -0.5, grid, initial=0
    )
    vol = (1 + Z) * np.interp(Z, grid, D) ** 2
    modes = [
        "Nuclear only",
        "Nuclear light after off-centre growth",
        "All accreting BHs",
    ]
    colors = ["#2456a4", "#8b5da8", "#cf4b26"]
    bins = [(4, 6), (6, 9), (4.5, 6.5), (6.5, 8.5), (5, 7), (7, 9)]
    groups = [(0, 50), (50, 500), (500, 1500), (1500, 5568), (5568, 5807), (5807, 6180)]
    summary = []
    samples = []
    cat = []
    epochs = []
    for k, (lo, hi) in enumerate(groups):
        pairs = []
        for j in range(4):
            base = root / f"r{k}{j}0"
            ext = root / f"r{k}{j}1"
            if k < 4 and j:
                continue
            if (k == 4 and j >= 2) or (k == 5 and j >= 1):
                base, ext = ((root / f"z{k}{j}{v}") for v in [0, 1])
            if not all((f / "run_metadata.json").is_file() for f in (base, ext)):
                raise FileNotFoundError(base)
            assert (base / "sms_birth.csv").read_bytes() == (
                ext / "sms_birth.csv"
            ).read_bytes()
            for f in [base, ext]:
                for p in f.glob("sms_halo*.gz"):
                    cache = cache_dir / f"{p.stem[8:]}_{f.name[-1]}.npz"
                    if not cache.exists() or cache.stat().st_mtime < p.stat().st_mtime:
                        process(p, int(f.name[-1]))
            pairs.append((base, ext))
        n = sum(len(pd.read_csv(b / "haloSummary.csv")) for b, e in pairs)
        nlong = sum(
            len(pd.read_csv(b / "haloSummary.csv"))
            for b, e in pairs
            if not b.name.startswith("z")
        )
        for pair in pairs:
            for off, f in enumerate(pair):
                meta = json.loads((f / "run_metadata.json").read_text())
                for key, value in dict(
                    Eddington=1.0,
                    N_S=2.2,
                    p2=7.0,
                    p3=0.5,
                    accretion_duration_myr=20.0,
                    disrupt="Jacobi",
                    accretion_mode="episodic",
                    ex_situ_mode="tide",
                    f_h="time",
                    fit="Rantala+2026",
                    Mmin=1e5,
                    IMBH=1.0,
                    lg_cut_off_mass=7.0,
                    r_h="evo",
                    ts_m=0.2,
                    ts_r=0.2,
                    OffNuclearAccretion=bool(off),
                ).items():
                    assert meta[key] == value, (f, key)
                x = pd.read_csv(f / "haloSummary.csv")
                x["off"] = off
                x["final_z"] = meta["final_redshift"]
                x["batch"] = f.name
                assert (x.M_SMS_cen == 0).all()
                y = pd.read_csv(f / "haloSummaryByZ.csv")
                y["off"] = off
                epochs.append(y)
                for r in x.itertuples():
                    hid = r.hid_z0
                    key = m.loc[hid, "simulation_key"]
                    assert lo <= m.loc[hid, "file_index"] < hi
                    w = (hi - lo) / n / V[key]
                    wlong = (
                        (hi - lo) / nlong / V[key] if not f.name.startswith("z") else 0
                    )
                    with np.load(cache_dir / f"{hid}_{off}.npz") as archive:
                        data = dict(archive)
                    assert data["error"] < 1e-7, (hid, float(data["error"]))
                    summary.append(
                        [
                            hid,
                            key,
                            k,
                            off,
                            (hi - lo) / n,
                            w,
                            wlong,
                            *[
                                float(data[a])
                                for a in ("early", "collapsed", "n", "error")
                            ],
                        ]
                    )
                    ix, nuc, outside, sms = data["a"]
                    ix = ix.astype(int)
                    for mode in [1, 2] if off else [0]:
                        logL = np.log10(
                            np.maximum(1.0, nuc + sms + (outside if mode == 2 else 0))
                            * L
                        )
                        for zl, zh in bins:
                            if zl < 7 and not wlong:
                                continue
                            weight = w if zl >= 7 else wlong
                            use = (Z >= zl) & (Z < zh)
                            wt = vol[ix] * use[ix] / vol[use].sum()
                            for center in range(42, 50):
                                density = (
                                    weight
                                    * wt[
                                        (logL >= center - 0.5) & (logL < center + 0.5)
                                    ].sum()
                                )
                                samples.append(
                                    [
                                        hid,
                                        key,
                                        k,
                                        mode,
                                        zl,
                                        zh,
                                        center,
                                        density,
                                        weight * wt[logL >= center].sum(),
                                    ]
                                )
                cat.append(x)
    s = pd.DataFrame(
        summary,
        columns="hid_z0 simulation stratum off N_over_n_z7 weight_z7 weight_long early collapsed sms_origin_sinks max_rel_error".split(),
    )
    s.merge(pd.concat(cat), on=["hid_z0", "off"]).to_csv(
        out / "paired.csv", index=False
    )
    pd.concat(epochs).to_csv(out / "epochs.csv", index=False)
    df = pd.DataFrame(
        samples, columns="halo simulation stratum mode zl zh logL phi n_ge".split()
    )
    df.to_csv(out / "contributions.csv", index=False)
    keys = ["mode", "zl", "zh", "logL"]
    res = df.groupby(keys)[["phi", "n_ge"]].sum().reset_index()
    res.to_csv(out / "luminosity.csv", index=False)
    obs.to_csv(out / "obs.csv", index=False)
    print(
        s.groupby(["simulation", "off"]).agg(
            {
                "hid_z0": "size",
                "early": "sum",
                "collapsed": "sum",
                "max_rel_error": "max",
            }
        )
    )
    print(res.query("logL==45 and zl in [4,6]"))
    fig, axes = plt.subplots(3, 2, figsize=(10, 10.2), sharex=True, sharey=True)
    for ax, (zl, zh) in zip(axes.flat, bins):
        for mode in [0, 1, 2]:
            a = res.query("mode==@mode and zl==@zl and zh==@zh")
            ax.plot(
                a.logL,
                a.phi.where(a.phi > 0),
                color=colors[mode],
                lw=2,
                ls=["-", "--", "-"][mode],
                marker=["o", "s", "^"][mode],
                ms=4,
                label=modes[mode],
            )
        for r in obs.query("zl==@zl and zh==@zh").itertuples():
            up = r.limit == "upper"
            c = "#1e2734" if r.survey != "Greene24" else "#7c828d"
            ax.errorbar(
                r.x,
                r.phi,
                [
                    [r.phi - r.low if np.isfinite(r.low) else 0],
                    [r.high - r.phi if np.isfinite(r.high) else 0],
                ],
                fmt="v" if up else ("D" if r.survey == "Greene24" else "o"),
                mfc="white",
                color=c,
                capsize=2,
                ms=5,
            )
        ax.set(
            yscale="log", ylim=(1e-10, 1e-1), xlim=(41.75, 48.3), xticks=range(42, 49)
        )
        ax.set_yticks([1e-2, 1e-4, 1e-6, 1e-8, 1e-10])
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["right", "top"]].set_visible(False)
        ax.text(
            0.03,
            1.04,
            f"{zl:g} ≤ z < {zh:g}",
            transform=ax.transAxes,
            weight="bold",
            fontsize=12,
        )
        ax.text(
            0.97,
            1.04,
            "Akins+24"
            if zl in [5, 7]
            else "Greene+25"
            if zl in [4, 6]
            else "Kokorev+24  /  Greene+24",
            ha="right",
            transform=ax.transAxes,
            fontsize=9,
        )
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\Phi$  [cMpc$^{-3}$ dex$^{-1}$]")
    for ax in axes[2]:
        ax.set_xlabel(r"$\log_{10}(L_{\rm bol}\,/\,{\rm erg\ s^{-1}})$")
    fig.suptitle(
        "Accreting black holes and live collision products",
        x=0.08,
        ha="left",
        y=0.985,
        fontsize=16,
        weight="bold",
    )
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.07, 0.95),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.08,
        0.022,
        "Each model curve includes EMS/SMS light. Open symbols show LRD data. Downward triangles denote upper limits.\nOne source per branch, without colour or size cuts. Fixed 20 Myr windows at one Eddington rate.",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.91])
    fig.savefig(out / "comparison.png", dpi=180)

    plt.close(fig)
    s = pd.read_csv(out / "paired.csv")
    grid = np.linspace(0, 11, 4001)
    D = cumulative_trapezoid(
        (Omega_m0 * (1 + grid) ** 3 + Omega_Lambda0) ** -0.5, grid, initial=0
    )
    vol = (1 + Z) * np.interp(Z, grid, D) ** 2
    rows = []
    arrivals = []
    for r in s.itertuples():
        h = r.hid_z0
        with np.load(cache_dir / f"{h}_{r.off}.npz") as archive:
            ix, nu, wand, sms = archive["a"]
        ix = ix.astype(int)
        for mode in [1, 2] if r.off else [0]:
            lum = (sms + nu + (wand if mode == 2 else 0)) * L
            for lo in np.arange(4.0, 9.0, 0.5):
                if lo < 7 and r.final_z > 4:
                    continue
                use = (Z >= lo) & (Z < lo + 0.5)
                w = r.weight_long if lo < 7 else r.weight_z7
                wt = vol[ix] * use[ix] / vol[use].sum() * w
                for threshold in [44, 45, 46]:
                    rows.append(
                        [h, mode, lo, threshold, wt[lum >= 10.0**threshold].sum()]
                    )
        d = read_gzip_json(root / f"{r.batch}/sms_halo{h}.gz")
        births = {}
        collapses = {}
        entries = {}
        early = {}
        for e in d["Events"]:
            i = e["GlobalIndex"]
            target = {
                "bh_birth": births,
                "collapse": collapses,
                "nuclear_incorporation": entries,
                "nuclear_arrival": early,
            }.get(e["Event"])
            if target is not None:
                assert i not in target
                target[i] = e
        for i, e in early.items():
            for events in [births, collapses, entries]:
                assert events[i]["TimeGyr"] == e["TimeGyr"]
                assert np.isclose(
                    events[i]["ActualBHMassMsun"],
                    e["CollisionProductBirthMsun"],
                    rtol=1e-12,
                )
        sinks = [
            e
            for b in d["Branches"]
            for e in b["CentralHistory"]
            if e["event_type"] == "local_sink" and e["delta_M_SMBH_entry"] > 0
        ]
        assert len(sinks) == r.n_sunk, (h, len(sinks), r.n_sunk)
        assert np.isclose(
            sum(e["delta_M_SMBH_entry"] for e in sinks),
            pd.read_csv(root / f"{r.batch}/python_evo_summary.csv")
            .query("hid_z0==@h and status<0")
            .M_IMBH_final.sum(),
        )
        arrivals.append(
            [
                h,
                r.off,
                r.final_z,
                len(sinks),
                sum(e["delta_M_SMBH_init"] for e in sinks),
                sum(e["delta_M_SMBH_entry"] for e in sinks),
                len(early),
                sum(e["ProductClass"] == "SMS" for e in early.values()),
                len(collapses),
                sum(e["ProductClass"] == "SMS" for e in collapses.values()),
            ]
        )
    a = pd.DataFrame(
        arrivals,
        columns="hid_z0 off final_z sinks seed_mass entry_mass early early_SMS collapses SMS".split(),
    )
    a.to_csv(out / "delivery.csv", index=False)
    print(a.groupby(["final_z", "off"]).sum())
    q = pd.DataFrame(rows, columns="halo mode zl threshold density".split())
    q.to_csv(out / "threshold_by_tree.csv", index=False)
    q = q.groupby(["mode", "zl", "threshold"]).density.sum().reset_index()
    q.to_csv(out / "threshold.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, threshold in zip(axs, [44, 45, 46]):
        for mode, c, marker, label in zip(
            range(3),
            ["#2456a4", "#8b5da8", "#cf4b26"],
            "os^",
            [
                "Nuclear only",
                "Nuclear light after off-centre growth",
                "All accreting BHs",
            ],
        ):
            sub = q.query("mode==@mode and threshold==@threshold")
            ax.plot(
                sub.zl + 0.25,
                sub.density.where(sub.density > 0),
                color=c,
                marker=marker,
                ms=4,
                ls="--" if mode == 1 else "-",
                label=label,
            )
        ax.set(
            yscale="log",
            ylim=(1e-10, 2e-2),
            xlabel="Redshift",
            xticks=range(4, 10),
            xlim=(4, 9),
        )
        ax.set_title(r"$L_{\rm bol}\geq 10^{%d}\ {\rm erg\ s^{-1}}$" % threshold)
        ax.grid(axis="y", alpha=0.2)
        ax.axvline(7, color="#939aa2", lw=1, ls=":")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel(r"Number density [cMpc$^{-3}$]")
    fig.legend(
        *axs[0].get_legend_handles_labels(), loc="upper center", frameon=False, ncol=3
    )
    fig.text(
        0.065,
        0.03,
        "All curves include live EMS/SMS light. Blank bins have zero detections. The sample expands from 32 to 37 trees at z = 7.",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 0.92])
    fig.savefig(out / "threshold.png", dpi=180)

    plt.close(fig)


def paired_hosts(root, out):
    """Accept the full paired archive or the small EMS host summary."""
    if (root / "r000/run_metadata.json").exists():
        paired_comparison(root,out)
        s = paired_counts(root, out)
        paired_uv(root, out)
    else:
        s = pd.read_csv(root / "abundance.csv")
    g = s.query("off==0 and survey=='model'")
    edges = [*g.zl, g.zh.iloc[-1]]
    fig, (ax, bx) = plt.subplots(
        2,
        1,
        figsize=(7.6, 6.3),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1]},
        layout="constrained",
    )
    blue, orange = "#16669a", "#b74926"
    ax.stairs(
        g.n0, edges, baseline=None, color=orange, lw=2.2, label=r"Live EMSs  $n_0$"
    )
    ax.stairs(
        g.n1, edges, baseline=None, color=blue, lw=2.2, label=r"Host galaxies  $n_1$"
    )
    ax.set_yscale("log")
    ax.set_ylim(6e-6, 1.2e-2)
    ax.set_ylabel(r"Comoving density [cMpc$^{-3}$]")
    ax.set_title(
        "Live EMSs and their hosts before LRD selection", loc="left", weight="bold"
    )
    for name, color, marker, label in [
        ("NEXUS", "#56368a", "o", "NEXUS broad Hα"),
        ("Kokorev24", "#117967", "s", "Kokorev+24 UV bins"),
    ]:
        sub = s[(s.survey == name) & (s.off == 0)]
        err = (
            [sub.n_obs - sub.obs_low, sub.obs_high - sub.n_obs]
            if name == "NEXUS"
            else None
        )
        ax.errorbar(
            (sub.zl + sub.zh) / 2,
            sub.n_obs,
            xerr=(sub.zh - sub.zl) / 2,
            yerr=err,
            fmt=marker,
            color=color,
            capsize=3,
            label=label,
        )
    ax.legend(
        ncol=2, loc="center right", bbox_to_anchor=(1, 0.39), fontsize=9, frameon=False
    )
    bx.stairs(g.mean_count, edges, baseline=None, color=blue, lw=2.2)
    bx.set_ylabel(r"EMSs per host  $n_0/n_1$")
    bx.set_xlabel("Redshift")
    bx.set_xlim(4, 10)
    bx.set_ylim(1, 4)
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
    fig.supxlabel(
        "Horizontal bars span survey bins. Kokorev+24 sums three 1-mag bins centred at −21, −20 and −19.\nModel curves include no black hole light, flux, colour or size cuts.",
        fontsize=9,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"EMS_hosts.{ext}", dpi=180)

    plt.close(fig)


def paired_counts(root, out):
    # Match the simulation clock in src/config.py. Volume constants cancel.
    z = np.linspace(0, 12, 120001)
    D = cumulative_trapezoid((0.307 * (1 + z) ** 3 + 0.693) ** (-0.5), z, initial=0)
    tau = (
        2 * 3.0856775814913673e19 / (3 * 67.97 * np.sqrt(0.693) * 365.25 * 86400 * 1e9)
    )
    time = tau * np.arcsinh(np.sqrt(0.693 / 0.307) / (1 + z) ** 1.5)
    volume = D**3

    def V(*, t):
        return np.interp(t, time[::-1], volume[::-1])

    def Segments(*, branches):
        # Use each product only during its residence in the current galaxy.
        # A transfer can leave a zero-duration record in the donor.
        spans = defaultdict(list)
        result = []
        for b in branches:
            changes = defaultdict(int)
            for p in b["Products"]:
                if p["ProductClass"] not in ("EMS", "SMS"):
                    continue
                assert p["HostBranchId"] == b["BranchId"]
                a = max(b["StartGyr"], p["HostStartGyr"], p["BirthTimeGyr"])
                e = min(
                    b["EndGyr"],
                    p["HostEndGyr"],
                    p["BHFormationTimeGyr"],
                    p["CollapseTimeGyr"],
                )
                if p["ArrivalTimeGyr"] is not None:
                    e = min(e, p["ArrivalTimeGyr"])
                if e > a:
                    spans[p["GlobalIndex"]].append((a, e))
                    changes[a] += 1
                    changes[e] -= 1
            count = 0
            for t, delta in sorted(changes.items()):
                if count:
                    result.append((last, t, count))
                count += delta
                assert count >= 0
                last = t
            assert count == 0
        for seq in spans.values():
            seq.sort()
            assert all(a[1] <= b[0] + 1e-10 for a, b in zip(seq, seq[1:]))
        return np.asarray(result).reshape(-1, 3).T

    obs = pd.read_csv(LRD / "obs.csv")
    bins = [(i, i + 1, "model", np.nan, np.nan, np.nan) for i in range(4, 10)]
    for row in obs.query("survey=='NEXUS' and type=='n' and zl>=4").itertuples():
        bins.append((row.zl, row.zh, "NEXUS", row.phi, row.low, row.high))
    for (l, h), group in obs.query(
        "survey=='Kokorev24' and type=='UV' and -21<=x<=-19"
    ).groupby(["zl", "zh"]):
        assert set(group.x) == {-21, -20, -19}
        bins.append((l, h, "Kokorev24", group.phi.sum(), np.nan, np.nan))

    trees = pd.read_csv(out / "paired.csv")
    assert not trees.duplicated(["hid_z0", "off"]).any()
    rows = []
    for r in trees.itertuples():
        with gzip.open(root / r.batch / f"sms_halo{r.hid_z0}.gz") as f:
            branches = json.load(f)["Branches"]
        a, e, k = Segments(branches=branches)
        for l, h, survey, *_ in bins:
            if l < r.final_z:
                continue
            w = r.weight_z7 if l >= 7 else r.weight_long
            assert w > 0
            lower, upper = np.interp([l, h], z, volume)
            dv = np.maximum(0, np.minimum(V(t=a), upper) - np.maximum(V(t=e), lower))
            f = w * dv / (upper - lower)
            rows.append(
                dict(
                    off=r.off,
                    halo=r.hid_z0,
                    simulation=r.simulation,
                    stratum=r.stratum,
                    zl=l,
                    zh=h,
                    survey=survey,
                    weight=w,
                    n0=f @ k,
                    n1=f.sum(),
                    multi=f[k >= 2].sum(),
                )
            )
    bytree = pd.DataFrame(rows)
    bytree.to_csv(out / "trees.csv", index=False)
    summary = []
    for off in (0, 1):
        for l, h, survey, ref, lo, hi in bins:
            g = bytree[(bytree.off == off) & (bytree.zl == l) & (bytree.zh == h)]
            n0, n1 = g.n0.sum(), g.n1.sum()
            assert n0 >= n1 > 0 and len(g) == (37 if l >= 7 else 32)
            summary.append(
                dict(
                    off=off,
                    zl=l,
                    zh=h,
                    survey=survey,
                    trees=len(g),
                    contributors=(g.n1 > 0).sum(),
                    n0=n0,
                    n1=n1,
                    mean_count=n0 / n1,
                    multi_fraction=g.multi.sum() / n1,
                    max_tree_fraction=g.n1.max() / n1,
                    n_obs=ref,
                    obs_low=lo,
                    obs_high=hi,
                    required_fraction=ref / n1,
                )
            )
    s = pd.DataFrame(summary)
    print(s[s.off == 0].to_string(index=False))
    print(
        "Largest relative paired change",
        abs(s[s.off == 1].n1.values / s[s.off == 0].n1.values - 1).max(),
    )

    # Reweight the same 32 descendants in every bin to isolate sample changes.
    fixed = bytree.merge(
        trees[["hid_z0", "off", "weight_long"]],
        left_on=["halo", "off"],
        right_on=["hid_z0", "off"],
        validate="many_to_one",
    )
    fixed["n1_fixed"] = fixed.n1 * fixed.weight_long / fixed.weight
    s = s.merge(
        fixed.groupby(["off", "zl", "zh"]).n1_fixed.sum().reset_index(),
        on=["off", "zl", "zh"],
        validate="one_to_one",
    )
    s.to_csv(out / "abundance.csv", index=False)
    return s


def paired_uv(root, out):
    # Match the simulation clock in src/config.py. Volume constants cancel.
    z = np.linspace(0, 12, 120001)
    D = cumulative_trapezoid((0.307 * (1 + z) ** 3 + 0.693) ** (-0.5), z, initial=0)
    tau = (
        2 * 3.0856775814913673e19 / (3 * 67.97 * np.sqrt(0.693) * 365.25 * 86400 * 1e9)
    )
    time = tau * np.arcsinh(np.sqrt(0.693 / 0.307) / (1 + z) ** 1.5)
    volume = D**3

    def V(*, t):
        return np.interp(t, time[::-1], volume[::-1])

    from scipy.interpolate import RegularGridInterpolator

    here = LRD
    ssp = pd.read_csv(here / "bc03.csv").pivot(
        index="log10_age_gyr", columns="feh", values="M1450_AB_per_Msun"
    )
    assert not ssp.isna().any().any()
    mag = RegularGridInterpolator((ssp.index, ssp.columns), ssp.values)

    def bb(w):
        nu = 2.99792458e18 / w
        x = 4.79924307e-11 * nu / 6000.0
        le = (
            4
            * np.pi
            * 6.6743015e-11
            * 1.988416e30
            * 1.6726219259552e-27
            * 2.99792458e8
            / 6.652458705162e-29
            * 1e7
        )
        return le * 15 / np.pi**4 * x**4 / np.expm1(x) / nu

    zero = 4 * np.pi * (3.08567758149e19) ** 2 * 10 ** (-0.4 * 48.60)
    ref = pd.read_csv(out / "abundance.csv").query("off==0 and survey=='Kokorev24'")
    trees = pd.read_csv(out / "paired.csv").query("off==0 and final_z<4")
    assert len(trees) == 32

    def segments():
        for r in trees.itertuples():
            assert (
                json.loads((root / r.batch / "run_metadata.json").read_text())["SMS"][
                    "SMSTemperatureK"
                ]
                == 6000
            )
            for b in read_gzip_json(root / r.batch / f"sms_halo{r.hid_z0}.gz")[
                "Branches"
            ]:
                stars = []
                em = []
                edges = set()
                for p in b["Products"]:
                    a = max(b["StartGyr"], p["HostStartGyr"], p["BirthTimeGyr"])
                    e = min(b["EndGyr"], p["HostEndGyr"])
                    if e <= a:
                        continue
                    stars.append(
                        (
                            a,
                            e,
                            p["BirthTimeGyr"],
                            p["BirthFeH"],
                            p["OrdinaryBirthMassMsun"],
                        )
                    )
                    edges.update([a, e, p["BirthTimeGyr"] + 0.003])
                    if p["ProductClass"] in ("EMS", "SMS"):
                        d = min(
                            e,
                            p["CollapseTimeGyr"],
                            p["BHFormationTimeGyr"],
                            p["ArrivalTimeGyr"]
                            if p["ArrivalTimeGyr"] is not None
                            else e,
                        )
                        if d > a:
                            em.append((a, d, p["CollisionProductBirthMsun"]))
                            edges.add(d)
                if not em:
                    continue
                s = np.array(stars)
                edges = sorted(edges)
                for a, e in zip(edges, edges[1:]):
                    t = (a + e) / 2
                    m = [v for l, h, v in em if l <= t < h]
                    if m and e - a > 1e-13:
                        yield (
                            r,
                            b["BranchId"],
                            a,
                            e,
                            len(m),
                            sum(m),
                            s[(s[:, 0] <= t) & (s[:, 1] > t)],
                        )

    segs = list(segments())

    def calculate(N):
        rows = []
        for r, b, a, e, k, m, s in segs:
            tt = np.linspace(a, e, N + 1)
            age = (tt[:-1, None] + tt[1:, None]) / 2 - s[:, 2]
            fe = np.broadcast_to(
                s[:, 3].clip(ssp.columns.min(), ssp.columns.max()), age.shape
            )
            lum = zero * 10 ** (-0.4 * mag((np.log10(age.clip(1e-4)), fe))) * s[:, 4]
            for mode, L in [
                ("all", lum.sum(1)),
                ("young", (lum * (age < 0.003)).sum(1)),
            ]:
                uv = L + m * bb(1450)
                M = -2.5 * np.log10(uv / zero)
                R = m * bb(5100) / uv
                rows.extend(
                    zip(
                        [r.hid_z0] * N,
                        [b] * N,
                        [r.weight_long] * N,
                        [mode] * N,
                        tt[:-1],
                        tt[1:],
                        [k] * N,
                        [m] * N,
                        M,
                        R,
                    )
                )
        return pd.DataFrame(
            rows, columns="halo branch weight mode a e count mass M1450 ratio".split()
        )

    summary = []
    for N in (32, 128, 256):
        df = calculate(N)
        for row in ref.itertuples():
            l, h = np.interp([row.zl, row.zh], z, volume)
            df["n"] = (
                df.weight
                * np.maximum(0, np.minimum(V(t=df.a), h) - np.maximum(V(t=df.e), l))
                / (h - l)
            )
            for mode, g in df[df.n > 0].groupby("mode"):
                assert np.isclose(g.n.sum(), row.n1, rtol=1e-8, atol=1e-14)
                u = g.query("-21.5<=M1450< -18.5").sort_values("ratio")
                n = u.n.sum()
                by = u.groupby("halo").n.sum()
                print(N, row.zl, mode, n, len(by), u.ratio.max(), g.M1450.min())
                q = (
                    np.interp([0.5, 0.9], (u.n.cumsum() - 0.5 * u.n) / n, u.ratio)
                    if n
                    else [np.nan] * 2
                )
                summary.append(
                    dict(
                        steps=N,
                        zl=row.zl,
                        zh=row.zh,
                        mode=mode,
                        hosts=row.n1,
                        uv=n,
                        obs=row.n_obs,
                        trees=len(by),
                        largest=by.max() / n,
                        multi=u.n[u["count"] >= 2].sum() / n,
                        R50=q[0],
                        R90=q[1],
                        Rmax=u.ratio.max(),
                        Rmax_all=g.ratio.max(),
                        brightest=g.M1450.min(),
                    )
                )
                if N == 256:
                    by.to_csv(out / f"trees_{mode}_{row.zl}.csv")
                    u.groupby(
                        pd.cut(u.M1450, [-21.5, -20.5, -19.5, -18.5], right=False),
                        observed=False,
                    ).n.sum().to_csv(out / f"lf_{mode}_{row.zl}.csv")
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)


def progress_bands(fits_path, destination, extended=False):
    """Legacy 6000 K archive. populations replaces bb with a fresh 5000 K integral."""
    from astropy.io import fits
    from astropy.io.votable import parse_single_table

    root = LRD
    hd = fits.open(fits_path)
    stop = np.searchsorted(hd[-2].data, 2.e9)+1 if extended else 47
    age = hd[-2].data[1:stop] / 1.0e9
    w = hd[-1].data.astype(float)
    tab = pd.read_csv(root / "bc03.csv").pivot(
        index="feh", columns="age_gyr", values="M1450_AB_per_Msun"
    )
    assert np.allclose(age, tab.columns[: len(age)])
    X = np.stack([x.data[1:stop] for x in hd[1:8]]).astype(float)
    X = X.reshape(-1, len(w)) * w**2
    target = 10 ** (-0.4 * tab.values[:, : len(age)].ravel())

    def mono(x, u):
        i = w.searchsorted(u)
        return x[:, i - 1] + (x[:, i] - x[:, i - 1]) * (u - w[i - 1]) / (
            w[i] - w[i - 1]
        )

    X *= (target / mono(X, 1450))[:, None]
    zero = 4 * np.pi * (3.0856775814913673e19) ** 2 * 10 ** (-0.4 * 48.6)
    nu = 2.99792458e18 / w
    x = 6.62607015e-27 * nu / 1.380649e-16 / 6000
    bb = (
        1.2570693440780086e38
        / zero
        * 15
        / np.pi**4
        * x**4
        / np.expm1(np.minimum(700, x))
        / nu
    )
    X = np.vstack((X, bb))
    zs = np.linspace(3.98, 12.04, 404)
    Y = np.empty((len(zs), len(X), 8))
    Y[:, :, 0] = mono(X, 1450)
    Y[:, :, 1] = mono(X, 5100)
    for j, b in enumerate([115, 150, 200, 277, 356, 444]):
        a = parse_single_table(str(root / f"filters/{b}.xml")).array
        lam, T = [np.array(a[k]) for k in a.dtype.names[:2]]
        for k, red in enumerate(zs):
            i, l = np.searchsorted(w, [lam.min() / (1 + red), lam.max() / (1 + red)])
            wave = w[i:l]
            wt = np.interp(wave * (1 + red), lam, T) * np.gradient(wave) / wave
            wt /= wt.sum()
            wt[wave < 1216] = 0
            Y[k, :, 2 + j] = X[:, i:l] @ wt
    np.savez_compressed(
        destination,
        age=age,
        feh=tab.index.values,
        zs=zs,
        ssp=Y[:, :-1].reshape(len(zs), 7, len(age), 8),
        bb=Y[:, -1],
        **({"living":hd[-3].data[1:stop,1:].astype(float)} if extended else {}),
    )
    print(age[-1], Y[0, -1])

    hd.close()


def recompute_progress(intervals, bands, cache, inv, edges, z, vol, D, V, zz, vv):
    """Integrate 256 midpoints per live interval, weighted by shell overlap.

    Interval columns are birth, start, end (Gyr), live EMS mass, EMS count,
    coeval cluster count and ordinary birth mass. The stars array is ragged,
    with one entry per coeval cluster in that order.
    """
    ns = 256
    ids = intervals["ids"]
    s = intervals["interval"]
    stars = intervals["stars"]
    host = intervals["tree"]
    with np.load(bands) as archive:
        data = dict(archive)
    age, feh, zs, ssp, bb = [data[x] for x in ["age", "feh", "zs", "ssp", "bb"]]
    ssp = ssp.transpose(0, 2, 1, 3)

    def interp(x, g):
        y = np.interp(x, g, np.arange(len(g)))
        i = np.minimum(y.astype(int), len(g) - 2)
        return i, y - i

    j, y = interp(stars[:, 0], feh)
    idx = np.repeat(np.arange(len(s)), s[:, 5].astype(int))
    mass = np.zeros((len(s), 7))
    np.add.at(mass, (idx, j), stars[:, 1] * (1 - y))
    np.add.at(mass, (idx, j + 1), stars[:, 1] * y)
    assert np.allclose(mass.sum(axis=1), s[:, 6])
    times, ix = np.unique(s[:, :3], axis=0, return_inverse=True)
    ix = ix.ravel()
    order = np.argsort(ix)
    ind = np.searchsorted(ix[order], np.arange(len(times) + 1))
    print(len(s), len(times), len(ids), flush=True)
    names = "hosts multi uv faint colour uv_colour phot uv_phot F444 uv_F444 red1 red2 ysc_colour".split()
    tot = np.zeros((len(inv), len(edges) - 1, len(names)))
    bins = np.linspace(-2, 2, 121)
    hist = np.zeros((2, len(bins) - 1, len(bins) - 1))
    vb = np.interp(edges, z, vol)
    mbins = np.arange(-25.5, -9.49, 1.0)
    lf = np.zeros((2, 3, len(mbins) - 1))
    bright = np.full((2, 3), np.inf)
    f444 = np.full((2, 3), np.inf)
    uvedge = np.arange(-26, -9.99, 0.25)
    iredge = np.arange(22, 38.01, 0.25)
    joint = np.zeros((2, 2, len(uvedge) - 1, len(iredge) - 1))
    stats = np.zeros((2, 3, 5))
    dc = np.zeros((len(inv), 2))

    for key, (birth, start, end) in enumerate(times):
        if zz(end) > 12 or zz(start) < 4:
            continue
        te = np.linspace(start, end, ns + 1)
        tm = (te[:-1] + te[1:]) / 2
        redshift = zz(tm)
        v = vv(te)
        ia, fa = interp(np.log10(tm - birth), np.log10(age))
        iz, fz = interp(redshift, zs)
        spectrum = 0
        ems = 0
        for u, q in enumerate([1 - fz, fz]):
            ems = ems + bb[iz + u] * q[:, None]
            for l, p in enumerate([1 - fa, fa]):
                spectrum = spectrum + ssp[iz + u, ia + l] * (q * p)[:, None, None]
        dm = (
            25
            + 5 * np.log10(np.interp(redshift, z, D) * (1 + redshift))
            - 2.5 * np.log10(1 + redshift)
        )
        weights = np.maximum(
            0, np.minimum(v[:-1, None], vb[1:]) - np.maximum(v[1:, None], vb[:-1])
        ) / np.diff(vb)
        valid = np.flatnonzero(weights.sum(axis=0))

        def colours(M):
            a, b, c, d, e, f = [M[:, :, i] for i in range(2, 8)]
            ok = a - c > -0.5
            return ok & (a - b < 0.8) & (c - d > 0.7) & (c - e > 1), ok & (
                b - c < 0.8
            ) & (d - e > 0.6) & (d - f > 0.7)

        for k in range(ind[key], ind[key + 1], 512):
            rows = order[k : min(k + 512, ind[key + 1])]
            tree = host[rows]
            L = (mass[rows] @ spectrum.transpose(1, 0, 2).reshape(7, -1)).reshape(
                len(rows), ns, 8
            )
            y1, y2 = colours(-2.5 * np.log10(np.maximum(L, 1.0e-60)))
            em = s[rows, 3, None, None] * ems
            L += em
            frac = em[:, :, 1] / L[:, :, 1]
            massfrac = s[rows, 3, None] / (s[rows, 6, None] + s[rows, 3, None])
            M = -2.5 * np.log10(np.maximum(L, 1.0e-60))
            uv = (M[:, :, 0] >= -21.5) & (M[:, :, 0] < -18.5)
            faint = (M[:, :, 0] >= -21.5) & (M[:, :, 0] < -16.5)
            r1, r2 = colours(M)
            col = r1 | r2
            det = M[:, :, 7] + dm < 27.7
            cuts = [
                np.ones_like(uv),
                np.broadcast_to(s[rows, 4, None] > 1, uv.shape),
                uv,
                faint,
                col,
                uv & col,
                det & col,
                det & col & uv,
                det,
                det & uv,
                r1,
                r2,
                y1 | y2,
            ]
            vals = np.stack(cuts, 1).reshape(-1, ns)
            for b in valid:
                contrib = (vals @ weights[:, b]).reshape(len(rows), -1) / V[
                    (tree >= 5568).astype(int), None
                ]
                np.add.at(tot[:, b], tree, contrib)
            for r, ii in enumerate([1, 5]):
                if not np.any((valid >= ii) & (valid < ii + 4)):
                    continue
                dv = np.maximum(
                    0, np.minimum(v[:-1], vb[ii + 4]) - np.maximum(v[1:], vb[ii])
                ) / (vb[ii + 4] - vb[ii])
                wght = dv[None, :] / V[(tree >= 5568).astype(int), None]
                im = np.floor((M[:, :, 0] - uvedge[0]) * 4).astype(int)
                jm = np.floor((M[:, :, 7] + dm - iredge[0]) * 4).astype(int)
                active = (
                    (im >= 0)
                    & (im < len(uvedge) - 1)
                    & (jm >= 0)
                    & (jm < len(iredge) - 1)
                )
                flat = im * (len(iredge) - 1) + jm
                for jj, sel in enumerate([active, active & col]):
                    joint[r, jj] += np.bincount(
                        flat[sel], weights=wght[sel], minlength=joint[r, jj].size
                    ).reshape(joint[r, jj].shape)
                for jj, keep in enumerate([True, col, uv]):
                    ww = wght * keep
                    stats[r, jj] += [
                        ww.sum(),
                        (ww * frac).sum(),
                        (ww * massfrac).sum(),
                        (ww * s[rows, 3, None]).sum(),
                        (ww * s[rows, 6, None]).sum(),
                    ]
                for l, mask in enumerate([np.ones_like(col), col, col & det]):
                    c = mask & (dv > 0)
                    if c.any():
                        mu = M[:, :, 0][c]
                        bright[r, l] = min(bright[r, l], mu.min())
                        f444[r, l] = min(f444[r, l], (M[:, :, 7] + dm)[c].min())
                        lf[r, l] += np.bincount(
                            np.clip(
                                np.floor(mu - mbins[0]).astype(int) + 1, 0, len(mbins)
                            ),
                            weights=wght[c],
                            minlength=len(mbins) + 1,
                        )[1:-1]
                np.add.at(dc[:, r], tree, (uv * col * wght).sum(axis=1))
            if uv.any():
                wt = (v[:-1] - v[1:])[None, :] / V[(tree >= 5568).astype(int), None]
                ok = uv & (redshift >= 4.5) & (redshift < 8.5)
                for l, (a, b, c) in enumerate([(4, 5, 6), (5, 6, 7)]):
                    hist[l] += np.histogram2d(
                        (M[:, :, a] - M[:, :, b])[ok],
                        (M[:, :, a] - M[:, :, c])[ok],
                        bins=[bins, bins],
                        weights=wt[ok],
                    )[0]
    np.savez_compressed(
        cache,
        ids=ids,
        tot=tot,
        names=names,
        hist=hist,
        bins=bins,
        lf=lf,
        bright=bright,
        f444=f444,
        mbins=mbins,
        dc=dc,
        joint=joint,
        uvedge=uvedge,
        iredge=iredge,
        stats=stats,
    )


def progress(root, out, recompute, fits_path):
    """Reproduce the six-page YSC + EMS test with its own sample and time cuts."""
    intervals = np.load(root / "intervals.npz")
    ink = "#172e46"
    blue = "#2360a0"
    green = "#007e77"
    red = "#c75232"
    gray = "#56687b"
    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": ink,
            "text.color": ink,
            "axes.edgecolor": "#a3b2be",
            "xtick.color": gray,
            "ytick.color": gray,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "axes.axisbelow": True,
        }
    )
    with np.load(root / "birth.npz") as f:
        h, t, m = [f[k] for k in "htm"]
    inv = pd.read_csv(root / "inventory.csv").set_index("index")
    ids = list(intervals["ids"])
    n = len(ids)
    count = inv.loc[ids].clusters.sum()
    V = np.array([(35 / 0.6774) ** 3, (75 / 0.6774) ** 3])
    z = np.linspace(0, 16, 160001)
    D = cumulative_trapezoid(
        299792.458 / 67.97 / np.sqrt(0.307 * (1 + z) ** 3 + 0.693), z, initial=0
    )
    vol = D**3
    tau = (
        2 * 3.0856775814913673e19 / (3 * 67.97 * np.sqrt(0.693) * 365.25 * 86400 * 1e9)
    )
    time = tau * np.arcsinh(np.sqrt(0.693 / 0.307) / (1 + z) ** 1.5)

    def vv(x):
        return np.interp(x, time[::-1], vol[::-1])

    def zz(x):
        return np.interp(x, time[::-1], z[::-1])

    edges = np.arange(4, 12.01, 0.5)

    def average(a, b, w):
        x, y = vv(b), vv(a)
        return np.array(
            [
                np.dot(np.maximum(0, np.minimum(y, r) - np.maximum(x, l)), w) / (r - l)
                for l, r in zip(
                    np.interp(edges, z, vol)[:-1], np.interp(edges, z, vol)[1:]
                )
            ]
        )

    if (
        len(inv) != 5807
        or len(ids) != 5807
        or not (inv.loc[range(5568)].simulation == "TNG50-1-Dark").all()
        or not (inv.loc[range(5568, 5807)].simulation == "TNG100-1-Dark").all()
    ):
        raise ValueError("Progress is specific to the 5807-tree TNG50+100 archive.")
    cache = root / "phot256.npz"
    if recompute or fits_path or not cache.exists():
        bands = root / "bands.npz"
        if fits_path:
            bands = out / "bands.npz"
            progress_bands(fits_path, bands)
        cache = out / "phot256.npz"
        recompute_progress(intervals, bands, cache, inv, edges, z, vol, D, V, zz, vv)
    ph = np.load(cache)
    ids = list(ph["ids"])
    n = len(ids)
    count = inv.loc[ids].clusters.sum()
    pdf = PdfPages(out / "LRD_progress.pdf")

    def page(name, sub, k):
        fig = plt.figure(figsize=(11.7, 7.5))
        fig.text(
            0.075,
            0.933,
            "GC–BH MODEL    /    TNG50 + TNG100    /    b6121ca",
            color=green,
            weight="bold",
            size=10,
        )
        fig.text(
            0.93,
            0.933,
            ("IN PROGRESS" if n < 5807 else "COMPLETE") + f"     /     {k:02}",
            ha="right",
            color=gray,
            weight="bold",
        )
        fig.text(0.075, 0.854, name, weight="bold", size=21)
        fig.text(0.075, 0.802, sub, color=gray, size=11)
        fig.text(
            0.075,
            0.035,
            "Seed 1212     •     z end = 3.99     •     3 Myr luminous lifetime     •     6,000 K     •     no TNG300",
            color=gray,
            size=9,
        )
        return fig

    def finish(fig, lines):
        for j, l in enumerate(lines):
            fig.text(0.075, 0.146 - 0.042 * j, l, size=10, color=ink if not j else gray)
        pdf.savefig(fig)
        plt.close(fig)

    fig = page(
        "How many galaxies host a live EMS?",
        f"Formation complete for 5,807 trees. Evolution included here for {n:,} trees covering {count:,} of {len(m):,} clusters ({count / len(m):.1%}).",
        1,
    )
    ax = fig.add_axes([0.103, 0.265, 0.83, 0.48])
    ax.grid(axis="y", alpha=0.25)
    s = intervals["interval"]
    tot = ph["tot"]
    names = list(ph["names"])
    res = pd.DataFrame(tot.sum(axis=0), columns=names)
    assert np.allclose(
        res.hosts,
        average(s[:, 1], s[:, 2], 1 / V[(intervals["tree"] >= 5568).astype(int)]),
        atol=1e-12,
    )

    def stairs(ax, v, **kw):
        ax.stairs(
            np.where(np.array(v) > 0, v, np.nan), edges, baseline=None, lw=2.3, **kw
        )

    for i, (label, c) in enumerate(
        [("Live EMS hosts", blue), ("Hosts with multiple EMSs", green)]
    ):
        stairs(ax, res.iloc[:, i], color=c, label=label)
    ax.set(
        xlabel="Redshift",
        ylabel=r"Comoving density [cMpc$^{-3}$]",
        yscale="log",
        xlim=(4, 12),
        ylim=(1e-7, 0.1),
    )
    ax.legend(loc="upper right")
    finish(
        fig,
        [
            f"TNG50    {sum(i < 5568 for i in ids):,} / 5,568 trees      •      TNG100    {sum(i >= 5568 for i in ids):,} / 239 trees      •      Only the selected descendant masses are included.",
            "Each host branch counts once at a time. Curves are volume-weighted within each redshift bin. Empty bins are omitted.",
            "These are host counts before UV, colour and size selection. They include no light from accreting black holes.",
        ],
    )
    fig = page(
        "No individual product reaches the SMS threshold",
        f"All {n:,} trees   /   {len(m):,} clusters   /   {(m > 0).sum():,} luminous products   /   {(m >= 10000).sum():,} at or above 10,000 solar masses",
        2,
    )
    a, b = [fig.add_axes([x, 0.292, 0.365, 0.418]) for x in [0.105, 0.57]]
    for ix, (box, c) in enumerate([("TNG50", blue), ("TNG100", red)]):
        sel = (h // 1000000 == ix) & (m > 0)
        a.hist(
            m[sel],
            bins=np.geomspace(100, 1e4, 43),
            histtype="step",
            color=c,
            lw=2,
            label=box,
        )
        rate = (
            np.histogram(zz(t[sel]), bins=edges)[0]
            / -np.diff(np.interp(edges, z, time))
            / V[ix]
        )
        stairs(b, rate, color=c, label=box)
    for ax in [a, b]:
        ax.grid(axis="y", alpha=0.22)
        ax.set_yscale("log")
        ax.legend(loc="upper right")
    a.set(
        xscale="log",
        xlabel=r"Birth mass [$M_\odot$]",
        ylabel="Number per bin",
        xlim=(100, 11000),
        ylim=(0.6, 2e6),
    )
    b.set(
        xlabel="Redshift",
        ylabel=r"Birth rate [cMpc$^{-3}$ Gyr$^{-1}$]",
        xlim=(4, 12),
        ylim=(1e-4, 100),
    )
    finish(
        fig,
        [
            f"Maximum single mass = {m.max():,.0f} solar masses. Of all luminous products, {np.mean(m[m > 0] < 1000):.1%} fall below the previous 1,000 solar mass threshold.",
            "Birth rates count individual products. Several products can be luminous in one galaxy during the same 3 Myr interval.",
            "TNG50 and TNG100 cover different descendant-mass ranges. Each contribution uses its own simulation volume.",
        ],
    )
    obs = pd.read_csv(LRD / "obs.csv")
    obs = obs[
        (obs.survey == "Kokorev24") & (obs.type == "UV") & obs.x.between(-21, -19)
    ]
    vb = np.interp(edges, z, vol)
    tab = []
    for lo in [4.5, 6.5]:
        j = (edges[:-1] >= lo) & (edges[:-1] < lo + 2)
        o = obs[obs.zl == lo]
        item = dict(
            zlo=lo,
            zhi=lo + 2,
            observed=o.phi.sum(),
            err_low=np.linalg.norm(o.phi - o.low),
            err_high=np.linalg.norm(o.high - o.phi),
        )
        item.update(
            zip(names, np.average(res.values[j], axis=0, weights=np.diff(vb)[j]))
        )
        tab.append(item)
    df = pd.DataFrame(tab)
    df.to_csv(out / "comparison.csv", index=False)
    res.assign(zlo=edges[:-1], zhi=edges[1:]).to_csv(out / "abundance.csv", index=False)
    fig = page(
        "Are the red hosts bright enough?",
        f"{n:,} trees    /    {count / len(m):.1%} of clusters    /    UV comparison over −21.5 ≤ M₁₄₅₀ < −18.5 AB".replace(
            "M₁₄₅₀", "M(1450 Å)"
        ),
        3,
    )
    ax = fig.add_axes([0.1, 0.28, 0.49, 0.46])
    for key, c, label in [
        ("colour", green, "Colour only, all UV"),
        ("uv", blue, "UV only"),
        ("uv_colour", red, "UV + colour"),
    ]:
        stairs(ax, res[key], label=label, color=c)
    ax.errorbar(
        df.zlo + 1,
        df.observed,
        xerr=1,
        yerr=[df.err_low, df.err_high],
        fmt="o",
        capsize=3,
        color=ink,
        label="Kokorev et al. 2024",
    )
    ax.set(
        xlabel="Redshift",
        ylabel=r"Comoving density [cMpc$^{-3}$]",
        xlim=(4, 9),
        yscale="log",
        ylim=(1.0e-10, 0.1),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", ncol=2, fontsize=8.5)

    def fmt(v):
        return "0" if v == 0 else f"{v:.2e}"

    for j, (label, key) in enumerate(
        [
            ("Redshift", None),
            ("Observed UV LF", "observed"),
            ("All hosts", "hosts"),
            ("Colour only", "colour"),
            ("UV only", "uv"),
            ("UV + colour", "uv_colour"),
            ("UV + colour + flux", "uv_phot"),
            ("Colour + flux, all UV", "phot"),
        ]
    ):
        for x, txt in zip(
            [0.62, 0.835, 0.94],
            [label]
            + (["4.5–6.5", "6.5–8.5"] if not key else [fmt(v) for v in df[key]]),
        ):
            fig.text(
                x,
                0.707 - j * 0.055,
                txt,
                ha="left" if x == 0.62 else "right",
                weight="bold" if j in [0, 1, 5] else "normal",
                color=red if j == 5 else ink,
                size=9.6,
            )
    finish(
        fig,
        [
            "Flux cut uses F444W < 27.7 AB. The observed LF uses 1/Vmax and may still be incomplete. The flux cut is an extra diagnostic.",
            "Observed points sum three 1 mag bins from Kokorev et al. (2024), Table 2. Errors add in quadrature assuming independent bins.",
            "The table uses comoving density in inverse cubic cMpc. Zero means no sampled match. The logarithmic plot omits zeros.",
        ],
    )
    fig = page(
        "What changes when EMS light is included?",
        f"{n:,} trees    /    Same young clusters with and without the 6,000 K component    /    All UV luminosities",
        4,
    )
    ax = fig.add_axes([0.1, 0.28, 0.47, 0.46])
    for key, c, label in [
        ("hosts", ink, "All live hosts"),
        ("colour", green, "With EMS"),
        ("ysc_colour", red, "Clusters alone"),
        ("phot", blue, "With EMS + flux cut"),
    ]:
        stairs(ax, res[key], label=label, color=c)
    ax.set(
        xlabel="Redshift",
        ylabel=r"Comoving density [cMpc$^{-3}$]",
        xlim=(4, 12),
        yscale="log",
        ylim=(1e-9, 0.1),
    )
    ax.grid(axis="y", alpha=0.24)
    ax.legend(loc="lower left", fontsize=9)
    for i, l in enumerate(
        [
            "Colour selection • Kokorev et al. (2024)",
            "Either set A or B, plus F115W − F200W > −0.5",
            "A     F115W − F150W < 0.8",
            "       F200W − F277W > 0.7",
            "       F200W − F356W > 1.0",
            "B     F150W − F200W < 0.8",
            "       F277W − F356W > 0.6",
            "       F277W − F444W > 0.7",
            f"Bins passing without EMS light    {(res.ysc_colour > 0).sum()} / 16",
        ]
    ):
        fig.text(
            0.61,
            0.716 - 0.052 * i,
            l,
            weight="bold" if i in [0, 8] else "normal",
            color=green if i in [0, 8] else ink,
        )
    finish(
        fig,
        [
            "BC03 stellar spectra for clusters younger than 3 Myr plus Eddington blackbodies. Each live interval uses 256 midpoint samples.",
            "Model NIRCam photometry assumes zero flux below rest 1216 Å. Dust, nebular emission, field stars and AGN light are excluded.",
            "No size, noise or detection completeness model is applied. Gaps can reflect snapshot timing and empty bins.",
        ],
    )
    lf = ph["lf"]
    mb = ph["mbins"]
    bright = ph["bright"]
    f444 = ph["f444"]
    assert np.allclose(lf[:, 0, 4:7].sum(axis=1), df.uv, atol=1e-14)
    assert np.allclose(lf[:, 1, 4:7].sum(axis=1), df.uv_colour, atol=1e-14)
    points = pd.read_csv(LRD / "obs.csv")
    points = points[
        (points.survey == "Kokorev24")
        & (points.type == "UV")
        & points.x.between(-21, -17)
    ]
    fig = page(
        "Where do the colour-selected hosts fall in UV?",
        f"{n:,} trees    /    Shaded region marks the UV range used on page 3    /    One magnitude per bin",
        5,
    )
    lf_rows = []
    for j, lo in enumerate([4.5, 6.5]):
        ax = fig.add_axes([0.104 + 0.444 * j, 0.29, 0.375, 0.416])
        ax.set_title(f"{lo} < z < {lo + 2}", color=ink, fontsize=12, weight="bold")
        ax.axvspan(-21.5, -18.5, color=blue, alpha=0.075)
        for k, c, label in [
            (0, "#7793B6", "All hosts"),
            (1, "#006754", "Colour selected"),
        ]:
            ax.stairs(
                np.where(lf[j, k] > 0, lf[j, k], np.nan),
                mb,
                color=c,
                label=label,
                lw=2,
                baseline=None,
            )
        o = points[points.zl == lo]
        ax.errorbar(
            o.x,
            o.phi,
            xerr=0.5,
            yerr=[o.phi - o.low, o.high - o.phi],
            fmt="o",
            color=red,
            label="Kokorev et al.",
            ms=4,
            capsize=2,
        )
        ax.set(
            xlabel="M(1450 Å)  [AB]", yscale="log", xlim=(-22, -10), ylim=(1e-10, 0.1)
        )
        if not j:
            ax.set_ylabel(r"$\Phi$ [cMpc$^{-3}$ mag$^{-1}$]")
        ax.grid(axis="y", alpha=0.22)
        ax.legend(fontsize=8, loc="lower right")
        lf_rows.extend(
            [
                dict(zlo=lo, zhi=lo + 2, M1450=x + 0.5, hosts=u, colour=v, phot=w)
                for x, u, v, w in zip(mb, *lf[j])
            ]
        )
    pd.DataFrame(lf_rows).to_csv(out / "luminosity.csv", index=False)
    finish(
        fig,
        [
            f"Brightest colour-selected M(1450 Å) in the two bins, respectively    {bright[0, 1]:.2f} and {bright[1, 1]:.2f} AB. The comparison starts at −18.5 AB.",
            f"Brightest colour-selected F444W    {f444[0, 1]:.2f} and {f444[1, 1]:.2f} AB. The survey cut is 27.7 AB. Extrema can come from different objects.",
            "Model UV light includes only young clusters and their live EMSs. A full galaxy could be brighter and could have different colours.",
        ],
    )
    joint = ph["joint"]
    uvedge = ph["uvedge"]
    iredge = ph["iredge"]
    stats = ph["stats"]
    means = stats[:, :, 1:] / stats[:, :, :1]
    pd.DataFrame(
        [
            dict(
                zlo=4.5 + 2 * j,
                zhi=6.5 + 2 * j,
                sample=k,
                density=stats[j, l, 0],
                ems_fraction_5100=a,
                mass_fraction=b,
                mean_ems_mass=c,
                mean_cluster_mass=d,
            )
            for j in range(2)
            for l, (k, (a, b, c, d)) in enumerate(
                zip(["all", "colour", "uv"], means[j])
            )
        ]
    ).to_csv(out / "fractions.csv", index=False)
    fig = page(
        "Do bright and red hosts overlap?",
        f"{n:,} trees    /    Each square spans 0.25 mag on both axes    /    Shading marks the joint UV and F444W window",
        6,
    )
    for j, lo in enumerate([4.5, 6.5]):
        ax = fig.add_axes([0.104 + 0.444 * j, 0.292, 0.375, 0.417])
        ax.set_title(f"{lo} < z < {lo + 2}", color=ink, fontsize=12, weight="bold")
        ax.add_patch(
            mpl.patches.Rectangle((-21.5, 22), 3, 5.7, facecolor=red, alpha=0.13)
        )
        for k, c, label in [
            (0, "#7793B6", "All hosts"),
            (1, "#006754", "Colour selected"),
        ]:
            x, y = np.where(joint[j, k] > 0)
            ax.scatter(
                uvedge[x] + 0.125,
                iredge[y] + 0.125,
                s=11,
                marker="s",
                linewidths=0,
                color=c,
                label=label,
            )
        ax.axhline(27.7, ls="--", lw=1.1, color=red)
        ax.set(xlabel="M(1450 Å)  [AB]", xlim=(-24, -10), ylim=(36, 22))
        if not j:
            ax.set_ylabel("Apparent F444W  [AB]")
        ax.grid(alpha=0.18)
        ax.legend(fontsize=8, loc="upper right")
    finish(
        fig,
        [
            "Squares show occupied bins, irrespective of density. Green overlays blue. Selection is performed on individual samples before binning.",
            f"Mean EMS share of rest 5100 Å light among colour-selected hosts, low to high z    {means[0, 1, 0]:.1%} and {means[1, 1, 0]:.1%}.",
            f"For hosts in the UV comparison window the corresponding shares are {means[0, 2, 0]:.1%} and {means[1, 2, 0]:.1%}. Means are weighted by host abundance.",
        ],
    )

    pdf.close()
    intervals.close()
    ph.close()


def population_nodes(root, archive, tree_zip, destination):
    """Reduce the archived formation outputs to distinct host epochs and causal links."""
    from zipfile import ZipFile
    from functools import lru_cache

    inv = pd.read_csv(root / "inventory.csv").set_index("halo")
    frames = []
    with np.load(root / "bands.npz") as bands:
        feh = bands["feh"]
    for group in sorted(inv.group.unique()):
        folder = (
            archive / ("formed" if group < 4600 else "master/formed") / f"{group:04}"
        )
        b = pd.read_csv(folder / "sms_birth.csv", float_precision="round_trip")
        a = np.loadtxt(
            folder / "all_2.2.txt", usecols=[0, 2, 4], dtype="i8,i8,f8", ndmin=1
        )
        assert np.array_equal(a["f0"], b.HaloIdZ0) and np.array_equal(
            a["f1"], b.BirthSubhaloId
        )
        b["target"] = 10 ** a["f2"]
        b["tree"] = b.HaloIdZ0.map(inv["index"])
        b["gc"] = b.OrdinaryBirthMassMsun
        b["ems"] = b.CollisionProductBirthMsun
        b["metal"] = b.gc * b.BirthFeH
        y = np.interp(b.BirthFeH, feh, np.arange(7))
        for i in range(7):
            b[f"m{i}"] = b.gc * np.maximum(0, 1 - abs(y - i))
        cols = ["gc", "ems", "metal"] + [f"m{i}" for i in range(7)]
        frames.append(
            b.groupby(["tree", "BirthTimeGyr", "BranchId"], as_index=False).agg(
                dict.fromkeys(cols, "sum")
                | {"target": "first", "BirthSubhaloId": "first"}
            )
        )
    d = pd.concat(frames, ignore_index=True)
    assert np.isclose(d.gc.sum(), np.load(root / "birth.npz")["g"].sum())
    times = np.unique(d.BirthTimeGyr)
    d["epoch"] = np.searchsorted(times, d.BirthTimeGyr)

    @lru_cache(None)
    def clock(z):
        return Redshift2CosmicAge(z)

    links = []
    starts = []
    routed = []
    offset = 0
    with ZipFile(tree_zip) as f:
        paths = {
            int(p.split("_")[-1][:-4]): p
            for p in f.namelist()
            if p.endswith(".dat") and "fixed_trees/tng" in p and "tng300" not in p
        }
        for tree, g in d.groupby("tree", sort=False):
            with f.open(paths[tree]) as inp:
                rows = np.loadtxt(
                    inp,
                    skiprows=1,
                    usecols=(0, 2, 3, 4, 5),
                    dtype="f8,i8,i8,i8,f8",
                    ndmin=1,
                )
            mp = int(rows["f2"][rows["f0"].argmax()])
            owner = {}
            start = {}
            terminal = {}
            for _, s, b, desc, z in rows.tolist():
                owner[int(s)] = int(b)
                start.setdefault(int(b), clock(z))
                terminal[int(b)] = (int(desc), clock(z))
            byid = {int(s): (int(b), clock(z)) for _, s, b, _, z in rows.tolist()}
            transfers = {
                b: byid.get(desc, (mp, t))
                for b, (desc, t) in terminal.items()
                if b != mp
            }

            def route(b, t):
                for _ in range(100):
                    if b not in transfers or transfers[b][1] > t + 1.0e-9:
                        return b
                    b = transfers[b][0]
                raise ValueError("Branch transfer cycle")

            nodes = {}
            for b, k, s in zip(g.BranchId, g.epoch, g.BirthSubhaloId):
                assert owner[s] == b and abs(byid[s][1] - times[k]) < 1e-8, (
                    tree,
                    s,
                    b,
                    k,
                )
                h = route(b, times[k])
                routed.append(h)
                nodes.setdefault((k, h), offset + len(nodes))
            previous = {}
            for k, h in nodes:
                starts.append(previous.get(h, start[h]))
                previous[h] = times[k]
                links.append(
                    next(
                        (
                            nodes[j, r]
                            for j in range(k + 1, len(times))
                            if (j, (r := route(h, times[j]))) in nodes
                        ),
                        -1,
                    )
                )
            offset += len(nodes)
    d["host"] = routed
    d.loc[d.host != d.BranchId, "target"] = 0
    n = d.groupby(["tree", "epoch", "host"], as_index=False, sort=False).agg(
        dict.fromkeys(cols, "sum") | {"target": "max"}
    )
    assert len(n) == offset
    with np.load(root / "intervals.npz") as a:
        keys = pd.MultiIndex.from_arrays(
            [
                a["tree"],
                np.searchsorted(times, a["interval"][:, 0] - 1e-10),
                a["branch"],
            ]
        )
        match = n.set_index(["tree", "epoch", "host"]).index.get_indexer(keys)
        assert min(match) >= 0, (sum(match < 0), keys[match < 0][:4])
        print(
            "Matched",
            len(match),
            "mass mismatches",
            sum(~np.isclose(n.gc.values[match], a["interval"][:, 6])),
            flush=True,
        )
        mismatch = ~np.isclose(n.gc.values[match], a["interval"][:, 6])
        print(
            n.iloc[match[mismatch]][["tree", "epoch", "host", "gc"]],
            a["interval"][mismatch],
        )
        # One satellite reaches the nucleus at birth. Its two archived live
        # intervals omit this coeval cohort. Keep their measured baseline,
        # and carry its ordinary stars forward for subsequent epochs.
        if mismatch.any() and not (
            np.all(n.tree.values[match[mismatch]] == 13)
            and np.all(n.host.values[match[mismatch]] == 187918028)
            and np.allclose(
                n.gc.values[match[mismatch]] - a["interval"][mismatch, 6],
                100927.67371587,
            )
        ):
            raise ValueError("Check coeval membership")
    np.savez_compressed(
        destination,
        times=times,
        link=links,
        start=starts,
        match=match,
        mass=n[[f"m{i}" for i in range(7)]].values,
        **{
            c: n[c].values
            for c in ("tree", "epoch", "host", "target", "gc", "ems", "metal")
        },
    )


def population_light(n, grid, anchors):
    """Propagate each birth cohort once to each later active descendant.

    Integrate a constant field formation rate per interval, with BC03 living
    mass at its end fixing the normalisation. Never reduce inherited light.
    """
    from scipy.interpolate import interp1d

    epoch, link, times, mg = [n[k] for k in ("epoch", "link", "times", "mass")]
    birth = times[epoch]
    assert np.all(birth[link[link >= 0]] > birth[link >= 0])
    assert np.all((birth >= n["start"] - 1.0e-9) | (n["target"] == 0))
    metal = n["metal"] / n["gc"]
    y = np.interp(metal, grid["feh"], np.arange(7))
    mix = np.maximum(0, 1 - abs(y[:, None] - np.arange(7)))
    mf = np.zeros_like(mg)
    age = grid["age"]
    # Log-age SSP interpolation and trapezoidal quadrature on a fine grid.
    mesh = np.unique(np.r_[0, age, np.geomspace(age[0], age[-1], 3000)])
    origins, otype = np.unique(
        np.column_stack([birth, np.minimum(n["start"], birth)]),
        axis=0,
        return_inverse=True,
    )
    otype = otype.ravel()

    def library(k, delay):
        zs = grid["zs"]
        z = CosmicAge2Redshift(times[k] + delay)
        q = np.interp(z, zs, np.arange(len(zs)))
        i = min(int(q), len(zs) - 2)
        ssp = ((1 - q + i) * grid["ssp"][i] + (q - i) * grid["ssp"][i + 1]).transpose(
            1, 0, 2
        )
        spectra = np.concatenate([grid["living"][:, :, None], ssp], axis=2)
        sample = interp1d(np.log(age), spectra, axis=0)

        def at(t):
            return sample(np.log(np.clip(t, age[0], age[-1])))

        integral = interp1d(
            mesh, cumulative_trapezoid(at(mesh), mesh, axis=0, initial=0), axis=0
        )
        lo, hi = np.maximum(times[k] + delay - origins, 0).T
        single = at(lo)
        avg = np.divide(
            integral(hi) - integral(lo),
            (hi - lo)[:, None, None],
            out=single.copy(),
            where=(hi - lo > 1e-9)[:, None, None],
        )
        return single, avg

    count = len(epoch)
    light = np.zeros((count, 2, len(anchors), 8))
    budget = np.zeros((count, 5))
    # dest[i] is the next host epoch of cohort i, including transfers.
    dest = np.arange(count)
    for k, t in enumerate(times):
        now = np.flatnonzero(epoch == k)
        ids = np.flatnonzero((dest >= 0) & (epoch[dest] == k))
        past = ids[epoch[ids] < k]
        gc, field = library(k, 0.0)

        def sum_at(rows, mass, tab):
            out = np.zeros((count, tab.shape[-1]))
            for typ in np.unique(otype[rows]):
                src = rows[otype[rows] == typ]
                np.add.at(out, dest[src], mass[src] @ tab[typ])
            return out[now]

        old = sum_at(past, mg, gc[:, :, :1])[:, 0]
        prev = sum_at(past, mf, field[:, :, :1])[:, 0]
        locked = old + n["gc"][now] + n["ems"][now]
        residual = np.maximum(n["target"][now] - locked - prev, 0)
        survival = np.einsum("ij,ij->i", mix[now], field[otype[now], :, 0])
        mf[now] = mix[now] * (residual / survival)[:, None]
        budget[now] = np.column_stack(
            [locked, prev, residual, mf[now].sum(axis=1), old]
        )
        for j, dt in enumerate(anchors):
            if dt:
                gc, field = library(k, dt)
            light[now, 0, j] = sum_at(past, mg, gc[:, :, 1:])
            light[now, 1, j] = sum_at(ids, mf, field[:, :, 1:])
        dest[ids] = link[dest[ids]]
    assert np.all(dest < 0)
    assert np.all(budget[budget[:, 0] >= n["target"], 2] == 0)
    return light[n["match"]], budget


def population_photometry(intervals, data, variant, light, anchors, flags, ns=256):
    V = np.array([(35 / 0.6774) ** 3, (75 / 0.6774) ** 3])
    z = np.linspace(0, 16, 160001)
    D = cumulative_trapezoid(
        299792.458 / 67.97 / np.sqrt(0.307 * (1 + z) ** 3 + 0.693), z, initial=0
    )
    vol = D**3
    tau = (
        2 * 3.0856775814913673e19 / (3 * 67.97 * np.sqrt(0.693) * 365.25 * 86400 * 1e9)
    )
    time = tau * np.arcsinh(np.sqrt(0.693 / 0.307) / (1 + z) ** 1.5)

    def vv(x):
        return np.interp(x, time[::-1], vol[::-1])

    def zz(x):
        return np.interp(x, time[::-1], z[::-1])

    edges = np.arange(4, 12.01, 0.5)

    s, host, stars = [intervals[k] for k in ("interval", "tree", "stars")]
    age, feh, zs, ssp, bb = [data[x] for x in ["age", "feh", "zs", "ssp", "bb"]]
    ssp = ssp.transpose(0, 2, 1, 3)

    def interp(x, g):
        y = np.interp(x, g, np.arange(len(g)))
        i = np.minimum(y.astype(int), len(g) - 2)
        return i, y - i

    j, y = interp(stars[:, 0], feh)
    idx = np.repeat(np.arange(len(s)), s[:, 5].astype(int))
    mass = np.zeros((len(s), 7))
    np.add.at(mass, (idx, j), stars[:, 1] * (1 - y))
    np.add.at(mass, (idx, j + 1), stars[:, 1] * y)
    assert np.allclose(mass.sum(axis=1), s[:, 6])
    times, ix = np.unique(s[:, :3], axis=0, return_inverse=True)
    ix = ix.ravel()
    order = np.argsort(ix)
    ind = np.searchsorted(ix[order], np.arange(len(times) + 1))

    names = "hosts uv faint colour uv_colour F444 phot uv_phot faint_colour faint_phot ems5100 mean_dUV mean_d5100 mean_d444 no_new over_gc no_target field_light old_light over_total joint_off joint_both joint_f5100 joint_e5100 joint_nonew joint_over joint_lowz joint_fieldUV joint_field444".split()
    tot = np.zeros((len(edges) - 1, len(names)))
    vb = np.interp(edges, z, vol)
    mbins = np.arange(-26.5, -9.49, 1.0)
    lf = np.zeros((2, 3, 3, len(mbins) - 1))
    contributions = np.zeros((2, 5807))
    optical = np.zeros((3, len(mbins) - 1))
    magrange = np.interp([4.5, 4.9], z, vol)
    bright = np.full((2, 3, 3), np.inf)
    for key, (birth, start, end) in enumerate(times):
        if zz(end) > 12 or zz(start) < 4:
            continue
        te = np.linspace(start, end, ns + 1)
        tm = (te[:-1] + te[1:]) / 2
        redshift = zz(tm)
        v = vv(te)
        ia, fa = interp(np.log10(tm - birth), np.log10(age))
        iz, fz = interp(redshift, zs)
        spectrum = 0
        ems = 0
        for u, q in enumerate([1 - fz, fz]):
            ems = ems + bb[iz + u] * q[:, None]
            for l, p in enumerate([1 - fa, fa]):
                spectrum = spectrum + ssp[iz + u, ia + l] * (q * p)[:, None, None]
        dm = (
            25
            + 5 * np.log10(np.interp(redshift, z, D) * (1 + redshift))
            - 2.5 * np.log10(1 + redshift)
        )
        weights = np.maximum(
            0, np.minimum(v[:-1, None], vb[1:]) - np.maximum(v[1:, None], vb[:-1])
        ) / np.diff(vb)
        valid = np.flatnonzero(weights.sum(axis=0))

        def colours(M):
            a, b, c, d, e, f = [M[:, :, i] for i in range(2, 8)]
            ok = a - c > -0.5
            return ok & (a - b < 0.8) & (c - d > 0.7) & (c - e > 1), ok & (
                b - c < 0.8
            ) & (d - e > 0.6) & (d - f > 0.7)

        for k in range(ind[key], ind[key + 1], 512):
            rows = order[k : min(k + 512, ind[key + 1])]
            tree = host[rows]
            L = (mass[rows] @ spectrum.transpose(1, 0, 2).reshape(7, -1)).reshape(
                len(rows), ns, 8
            )

            em = s[rows, 3, None, None] * ems
            L += em

            before = L.copy()
            if variant:
                ia2, fa2 = interp(tm - birth, anchors)
                extra = light[rows, :variant].sum(axis=1)
                L += (
                    extra[:, ia2] * (1 - fa2)[None, :, None]
                    + extra[:, ia2 + 1] * fa2[None, :, None]
                )
            delta = 2.5 * np.log10(L[:, :, [0, 1, 7]] / before[:, :, [0, 1, 7]])
            M = -2.5 * np.log10(np.maximum(L, 1.0e-60))
            uv = (M[:, :, 0] >= -21.5) & (M[:, :, 0] < -18.5)
            faint = (M[:, :, 0] >= -21.5) & (M[:, :, 0] < -16.5)
            r1, r2 = colours(M)
            col = r1 | r2
            det = M[:, :, 7] + dm < 27.7

            one = np.ones_like(uv)
            cuts = [
                one,
                uv,
                faint,
                col,
                uv & col,
                det,
                det & col,
                uv & det & col,
                faint & col,
                faint & det & col,
                em[:, :, 1] / L[:, :, 1],
                *delta.transpose(2, 0, 1),
            ]
            cuts.extend(one * v[rows, None] for v in flags)
            joint = uv & det & col
            off = -2.5 * np.log10(np.maximum(L - em, 1.0e-60))
            off_joint = (
                (off[:, :, 0] >= -21.5)
                & (off[:, :, 0] < -18.5)
                & (off[:, :, 7] + dm < 27.7)
                & np.logical_or(*colours(off))
            )
            fs = np.zeros_like(uv, dtype=float)

            def field_fraction(j):
                if variant < 2:
                    return fs
                arr = light[rows, 1, :, j]
                return (arr[:, ia2] * (1 - fa2) + arr[:, ia2 + 1] * fa2) / L[:, :, j]

            cuts.extend(
                [
                    off_joint,
                    joint & off_joint,
                    joint * field_fraction(1),
                    joint * em[:, :, 1] / L[:, :, 1],
                    joint & flags[0, rows, None],
                    joint & flags[5, rows, None],
                    joint & r1,
                    joint * field_fraction(0),
                    joint * field_fraction(7),
                ]
            )
            box = 1 / V[(tree >= 5568).astype(int)]
            for b in valid:
                tot[b] += np.array([box @ (c @ weights[:, b]) for c in cuts])
            values = [M[:, :, 0], M[:, :, 1], M[:, :, 7] + dm]
            if 1 in valid:
                dv = (
                    np.maximum(
                        0,
                        np.minimum(v[:-1], magrange[1])
                        - np.maximum(v[1:], magrange[0]),
                    )
                    / np.diff(magrange)[0]
                )
                for h, mask in enumerate([one, col, col & det]):
                    optical[h] += np.bincount(
                        np.clip(
                            np.floor(M[:, :, 1] - mbins[0]).astype(int) + 1,
                            0,
                            len(mbins),
                        ).ravel(),
                        weights=(mask * dv * box[:, None]).ravel(),
                        minlength=len(mbins) + 1,
                    )[1:-1]
            for r, ii in enumerate([1, 5]):
                if not np.any((valid >= ii) & (valid < ii + 4)):
                    continue
                dv = np.maximum(
                    0, np.minimum(v[:-1], vb[ii + 4]) - np.maximum(v[1:], vb[ii])
                ) / (vb[ii + 4] - vb[ii])
                wt = dv[None, :] * box[:, None]
                np.add.at(contributions[r], tree, box * (joint @ dv))
                for h, mask in enumerate([one, col, col & det]):
                    use = mask & (dv > 0)
                    if not use.any():
                        continue
                    for l, x in enumerate(values):
                        xx = x[use]
                        bright[r, h, l] = min(bright[r, h, l], xx.min())
                        bins = mbins if l < 2 else mbins + 48
                        lf[r, h, l] += np.bincount(
                            np.clip(
                                np.floor(xx - bins[0]).astype(int) + 1, 0, len(bins)
                            ),
                            weights=wt[use],
                            minlength=len(bins) + 1,
                        )[1:-1]
    return dict(
        contributions=contributions,
        optical=optical,
        names=names,
        tot=tot,
        lf=lf,
        bright=bright,
        mbins=mbins,
        edges=edges,
        vb=vb,
    )


def population_flags(n, b, light):
    idx = n["match"]
    target = n["target"][idx]
    return np.array(
        [
            b[idx, 2] == 0,
            (target > 0) & (b[idx, 0] > target),
            target == 0,
            light[:, 1, 0, 1] > 0,
            light[:, 0, 0, 1] > 0,
            (target > 0) & (b[idx, 0] + b[idx, 1] > target),
        ]
    )


def mask_field(n, b, l, cap=False):
    """Exclude all field light at over-budget cluster epochs or without a host target."""
    idx = n["match"]
    remaining = n["target"][idx] - b[idx, 0]
    if cap:
        total = b[idx, 1] + b[idx, 2]
        scale = np.clip(remaining / np.maximum(total, 1.0e-30), 0, 1)
        l[:, 1] *= scale[:, None, None]
    else:
        l[remaining <= 0, 1] = 0


def populations(args):
    """Replay tables or recompute all variants from the identical interval sample."""
    root = args.input_dir or Path(".")
    out = args.plot_dir or Path("_plots_Kong+2027b/populations")
    out.mkdir(exist_ok=True, parents=True)
    if args.recompute or args.ssp_fits or args.tree_dir or not all((root/f"pop5000_{v}.npz").exists() for v in [1,2,3]):
        nodes = root / "nodes.npz"
        if args.tree_dir:
            if not args.events:
                raise ValueError(
                    "Pass --events ARCHIVE_ROOT with --tree-dir FIXED_TREE_ZIP"
                )
            nodes = out / "nodes.npz"
            population_nodes(root, args.events, args.tree_dir, nodes)
        grid = root / "extended.npz"
        if args.ssp_fits:
            grid = out / "extended.npz"
            progress_bands(args.ssp_fits, grid, extended=True)
        n = dict(np.load(nodes))
        data = dict(np.load(grid))
        temps, spectra, _ = temperature_grid(root, data, out)
        data["bb"] = spectra[:,list(temps).index(5000)]
        intervals = dict(np.load(root / "intervals.npz"))
        anchors = np.linspace(0, 0.003, 7)
        light, budget = population_light(n, data, anchors)
        np.savez_compressed(out / "budget.npz", budget=budget)
        mask_field(n, budget, light)
        flags = population_flags(n, budget, light)
        for v in [1,2,3]:
            if v == 3:
                mask_field(n, budget, light, True)
            result = population_photometry(intervals, data, v, light, anchors, flags)
            np.savez_compressed(out / f"pop5000_{v}.npz", **result)
            print("Integrated variant", v, flush=True)
        root = out
    population_pages([dict(np.load(root / f"pop5000_{i}.npz")) for i in (1,3,2)], out)
    print("Population plots and tables:", out.resolve())


def population_pages(results, out):

    obs = pd.read_csv(LRD / "obs.csv")
    tags = ["clusters", "field_capped", "field_uncapped"]
    names = [
        "clusters + EMS",
        "clusters + EMS + field (capped)",
        "Inherited field uncapped",
    ]
    colors = ["#007c80", "#cc5224", "#8556a3"]
    markers = ["s", "^", "D"]
    bins = results[0]["mbins"][:-1] + 0.5
    edges = results[0]["edges"]
    zmid = edges[:-1] + 0.25
    dz = np.diff(results[0]["vb"])
    summary = []
    lfs = []
    contrib = []
    for v, r in enumerate(results):
        for k, m in [(i, 1) for i in range(len(zmid))] + [(1, 4), (5, 4)]:
            w = np.average(r["tot"][k : k + m], axis=0, weights=dz[k : k + m])
            w[10:20] /= w[0] if w[0] else np.nan
            w[21:] /= w[7] if w[7] else np.nan
            row = dict(
                model=tags[v],
                zlo=edges[k],
                zhi=edges[k + m],
                **dict(zip(r["names"], w)),
            )
            if m == 4:
                ix = (k - 1) // 4
                j = r["contributions"][ix]
                np.testing.assert_allclose(j.sum(), w[7], atol=1e-16)
                row.update(
                    trees=(j > 0).sum(),
                    effective_trees=j.sum() ** 2 / (j @ j) if j.sum() else 0,
                    brightest_colour_UV=r["bright"][ix, 1, 0],
                    brightest_colour_F444=r["bright"][ix, 1, 2],
                )
                for tree in np.flatnonzero(j):
                    contrib.append([tags[v], edges[k], tree, j[tree]])
            summary.append(row)
        for sel, kind in enumerate(["all", "colour", "colour_F444"]):
            for x, arr, lo, hi in [
                ("M1450", r["lf"][0, sel, 0], 4.5, 6.5),
                ("M1450", r["lf"][1, sel, 0], 6.5, 8.5),
                ("M5100", r["optical"][sel], 4.5, 4.9),
            ]:
                lfs.extend([tags[v], lo, hi, kind, x, a, b] for a, b in zip(bins, arr))
    table = pd.DataFrame(summary)
    table.to_csv(out / "populations.csv", index=False)
    pd.DataFrame(lfs, columns="model zlo zhi selection band M_AB phi".split()).to_csv(
        out / "lf.csv", index=False
    )
    pd.DataFrame(contrib, columns="model zlo tree n".split()).to_csv(
        out / "joint_trees.csv", index=False
    )
    wide = table[table.zhi - table.zlo == 2].reset_index(drop=True)
    skinny = table[table.zhi - table.zlo == 0.5]
    groups = ["4.5 < z < 6.5", "6.5 < z < 8.5"]
    ink = "#162e46"
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#aebfc9",
            "axes.labelcolor": ink,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "legend.frameon": False,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
        }
    )

    def page(title, subtitle, rows=2, cols=2, h=7.3):
        fig, ax = plt.subplots(rows, cols, figsize=(11.6, h), squeeze=False)
        fig.subplots_adjust(
            left=0.085,
            right=0.974,
            top=1 - 1.52 / h,
            bottom=0.75 / h,
            hspace=0.42,
            wspace=0.25,
        )
        fig.text(0.045, 1 - 0.38 / h, title, fontsize=19, weight="bold")
        fig.text(0.045, 1 - 0.69 / h, subtitle, fontsize=10.5, color="#455f75")
        for a in ax.flat:
            a.grid(axis="y", color="#e1e8ec", lw=0.8)
        return fig, ax

    def legend(fig, count=3, extra=()):
        handles = [
            Line2D(
                [], [], color=colors[i], marker=markers[i], ms=5, lw=2, label=names[i]
            )
            for i in range(count)
        ] + list(extra)
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.04, 1 - 0.8 / fig.get_figheight()),
            ncol=len(handles),
            fontsize=9.5,
        )

    def finish(fig, key, note):
        fig.text(0.045, 0.025, note, fontsize=9, color="#425970")
        pdf.savefig(fig)
        fig.savefig(out / f"{key}.png", dpi=160)
        plt.close(fig)

    with PdfPages(out / "LRD_populations.pdf") as pdf:
        fig, ax = page(
            "Which hosts pass the LRD cuts?",
            "EMS temperature 5000 K. The first three cuts are independent. The last requires all three.",
            1,
            2,
            5.65,
        )
        legend(
            fig,
            2,
            [
                Line2D(
                    [], [], marker="D", color=ink, ls="", label="Kokorev et al. (2024)"
                )
            ],
        )
        x = np.arange(4)
        for k, a in enumerate(ax[0]):
            a.set_title(groups[k], loc="left", weight="bold")
            a.set_yscale("symlog", linthresh=0.3, linscale=0.52)
            a.set_ylim(-0.035, 2800)
            a.set_yticks(
                [0, 0.3, 1, 3, 10, 30, 100, 300, 1000],
                ["0", "0.3", "1", "3", "10", "30", "100", "300", "1000"],
            )
            for i in range(2):
                row = wide.iloc[2 * i + k]
                y = row[["uv", "colour", "F444", "uv_phot"]].to_numpy(float) * 1e6
                pos = x + (i - .5) * 0.19
                a.vlines(pos, 0, y, color=colors[i], lw=3, alpha=0.64)
                a.scatter(pos, y, color=colors[i], marker=markers[i], s=43, zorder=3)
                a.annotate(
                    f"{y[-1]:.2f}" if y[-1] else "0",
                    (pos[-1], y[-1]),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    color=colors[i],
                    weight="bold",
                )
            sample = obs[
                (obs.survey == "Kokorev24")
                & (obs.type == "UV")
                & (obs.zl == 4.5 + k * 2)
                & obs.x.between(-21, -19)
            ]
            val = sample.phi.sum() * 1e6
            err = (
                np.array(
                    [
                        np.linalg.norm(sample.phi - sample.low),
                        np.linalg.norm(sample.high - sample.phi),
                    ]
                )[:, None]
                * 1e6
            )
            a.errorbar(3, val, yerr=err, fmt="D", ms=6, color=ink, capsize=4)
            a.annotate(
                f"{val:.1f}",
                (3, val),
                xytext=(10, 3),
                textcoords="offset points",
                weight="bold",
            )
            a.set_xlim(-0.45, 3.58)
            a.set_xticks(x, ["UV range", "Colours", "F444W", "Joint"])
        ax[0, 0].set_ylabel(r"$n$  ($10^{-6}$ cMpc$^{-3}$)")
        finish(
            fig,
            "selection",
            "UV range  −21.5 ≤ M₁₄₅₀ < −18.5     /     F444W < 27.7 AB     /     Observed UV LF summed over three bins. Linear scale below 0.3.",
        )
        fig, ax = page(
            "Luminosity functions before and after selection",
            "Top row includes every live EMS host. Bottom row applies the NIRCam colour cuts and F444W < 27.7, with no UV cut.",
            2,
            3,
            7.6,
        )
        legend(
            fig,
            2,
            [Line2D([], [], color=ink, marker="o", ls="", label="Observed LRDs")],
        )
        for k in range(3):
            ob = obs[
                (obs.survey == ("Ma25" if k == 2 else "Kokorev24"))
                & (obs.type == ("opt" if k == 2 else "UV"))
                & (obs.zl == (6.5 if k == 1 else 4.5))
            ]
            for j, a in enumerate(ax[:, k]):
                a.set_title(
                    (groups + ["4.5 < z < 4.9"])[k]
                    + ("   /   selected" if j else "   /   all"),
                    fontsize=10,
                    loc="left",
                    weight="bold",
                )
                for i, r in enumerate(results[:2]):
                    y = (r["lf"][k, j * 2, 0] if k < 2 else r["optical"][j * 2]) * 1e6
                    a.plot(
                        bins,
                        np.where(y > 0, y, np.nan),
                        marker=markers[i],
                        color=colors[i],
                        ls=["--", "-", "-"][i],
                        lw=1.7,
                        ms=4,
                    )
                if j:
                    for u in ob.itertuples():
                        if u.limit == "upper":
                            a.scatter(u.x, u.phi * 1e6, marker="v", color=ink, s=24)
                        else:
                            a.errorbar(
                                u.x,
                                u.phi * 1e6,
                                yerr=np.array([[u.phi - u.low], [u.high - u.phi]])
                                * 1e6,
                                fmt="o",
                                color=ink,
                                ms=4,
                                capsize=2,
                            )
                    a.set_xlabel(r"$M_{1450}$ (AB)" if k < 2 else r"$M_{5100}$ (AB)")
                a.set_yscale("log")
                a.set_ylim(0.001, 300 if j else 4000)
                a.set_xlim((-25.4, -16.4) if k == 2 else (-26.5, -13.5))
                if not k:
                    a.set_ylabel(r"$\Phi$  ($10^{-6}$ cMpc$^{-3}$ mag$^{-1}$)")
        finish(
            fig,
            "lf",
            "UV data from Kokorev et al. (2024), optical from Ma et al. (2025). Triangles pointing down mark upper limits. Zero bins are omitted.",
        )
        fig, ax = page(
            "Abundance across redshift",
            "Each point averages a redshift interval of width 0.5. Lower panels include an extra test without a cap on inherited field light.",
        )
        legend(fig, 3)
        for j, (a, col, title) in enumerate(
            zip(
                ax.flat,
                ["uv", "F444", "phot", "uv_phot"],
                [
                    "UV range only",
                    "F444W < 27.7 only",
                    "Colours + F444W",
                    "Colours + F444W + UV range",
                ],
            )
        ):
            for i, tag in enumerate(tags[: 2 if j < 2 else 3]):
                values = skinny[skinny.model == tag][col].values * 1e6
                values[results[0]["tot"][:, 0] == 0] = np.nan
                a.plot(
                    zmid,
                    values,
                    color=colors[i],
                    marker=markers[i],
                    ms=4,
                    lw=1.8,
                    ls=["--", "-", ":"][i],
                )
            a.set_title(title, loc="left", weight="bold", fontsize=11)
            a.set_xlabel("Redshift")
            a.set_xlim(4, 12)
            if not j % 2:
                a.set_ylabel(r"$n$  ($10^{-6}$ cMpc$^{-3}$)")
            if j < 2:
                a.set_yscale("symlog", linthresh=0.1)
                a.set_ylim(-0.006, 500)
                a.set_yticks([0, 0.1, 1, 10, 100], ["0", "0.1", "1", "10", "100"])
            else:
                a.set_ylim(bottom=-0.17)
        finish(
            fig,
            "redshift",
            "EMS temperature 5000 K. Gaps indicate bins without EMS sampling.",
        )
        fig, ax = page(
            "What supplies the selected light?",
            "The field contribution is limited by the mass left after counting all cluster-born stars. Percentages are weighted by time and volume.",
        )
        a = ax[0, 0]
        x = np.arange(2)
        for i in range(2):
            a.bar(
                x + (i - .5) * 0.23,
                wide.iloc[2 * i : 2 * i + 2].ems5100 * 100,
                width=0.21,
                color=colors[i],
                label=names[i],
            )
        a.set_title(
            "EMS share at 5100 Å   /   all hosts",
            loc="left",
            weight="bold",
            fontsize=11,
        )
        a.legend(fontsize=8, loc="lower left", frameon=True, framealpha=0.93)
        w = wide.iloc[2:4]
        a = ax[0, 1]
        for i, (col, label) in enumerate(
            zip(
                ["joint_fieldUV", "joint_f5100", "joint_field444"],
                ["1450 Å", "5100 Å", "F444W"],
            )
        ):
            a.bar(
                x + (i - .5) * 0.23,
                w[col] * 100,
                width=0.21,
                color=["#006a79", "#d45a2c", "#d39531"][i],
                label=label,
            )
        a.legend(fontsize=8, ncol=3, loc="upper center")
        a.set_title(
            "Field share   /   joint selection", loc="left", weight="bold", fontsize=11
        )
        a = ax[1, 0]
        for i, (col, label) in enumerate(
            zip(
                ["over_gc", "no_target", "no_new"],
                ["Clusters exceed target", "Missing target", "No new field stars"],
            )
        ):
            a.bar(
                x + (i - .5) * 0.23,
                w[col] * 100,
                width=0.21,
                color=["#006a79", "#d39531", "#637995"][i],
                label=label,
            )
        a.legend(fontsize=8, loc="upper left")
        a.set_title(
            "Mass budget   /   all hosts", loc="left", weight="bold", fontsize=11
        )
        a = ax[1, 1]
        for i, (col, label) in enumerate(
            zip(
                ["joint_both", "joint_over"],
                ["Still selected without EMS light", "Inherited field light capped"],
            )
        ):
            a.bar(
                x + (i - 0.5) * 0.32,
                w[col] * 100,
                width=0.30,
                color=["#007c80", "#8556a3"][i],
                label=label,
            )
        a.legend(loc="upper center", fontsize=8)
        a.set_title(
            "Sensitivity tests   /   joint selection",
            loc="left",
            weight="bold",
            fontsize=11,
        )
        for a in ax.flat:
            a.set_xticks(x, groups)
            a.set_ylim(0, 105)
            a.set_ylabel("Mean share (%)")
            for bar in a.containers:
                a.bar_label(bar, fmt="%.1f", padding=2, fontsize=8)
        finish(
            fig,
            "drivers",
            "The EMS-off test keeps the same host and time window. Budget categories overlap. Capping changes only the field spectrum at the observation epoch.",
        )


# EMS temperature experiment. All luminosities below are AB flux ratios at 10 pc.
def temperature_grid(root, data, out):
    import xml.etree.ElementTree as ET
    w = np.load(root / 'wave.npy')
    nu = 2.99792458e18 / w
    zero = 4*np.pi*(3.0856775814913673e19)**2 * 10**(-0.4*48.6)
    temps = np.array([3500,4000,5000,6000])
    x = 6.62607015e-27*nu[None,:]/1.380649e-16/temps[:,None]
    # Integral L_nu dnu = L_Edd. No band-dependent or T-dependent rescaling.
    X = 1.2570693440780086e38/zero*15/np.pi**4*x**4/np.expm1(np.minimum(700,x))/nu
    zs = data['zs']
    Y = np.empty((len(zs),4,8))
    for j,u in enumerate((1450,5100)):
        i = w.searchsorted(u)
        Y[:,:,j] = X[:,i-1]+(X[:,i]-X[:,i-1])*(u-w[i-1])/(w[i]-w[i-1])
    for j,b in enumerate((115,150,200,277,356,444)):
        rows=ET.parse(LRD/'filters'/f'{b}.xml').findall('.//{*}TR')
        lam,T=np.array([[float(c.text) for c in r[:2]] for r in rows]).T
        for k,z in enumerate(zs):
            i,l = np.searchsorted(w,[lam.min()/(1+z),lam.max()/(1+z)])
            wave=w[i:l]
            wt=np.interp(wave*(1+z),lam,T)*np.gradient(wave)/wave
            wt/=wt.sum()
            wt[wave<1216]=0
            Y[k,:,2+j]=X[:,i:l] @ wt
    diff=np.max(abs(Y[:,-1]-data['bb'])/np.maximum(data['bb'],1.e-60))
    assert diff<1.e-10,diff
    np.savez_compressed(out/'EMS_grid.npz',T=temps,z=zs,bb=Y)
    print('6000 K maximum relative grid error',diff,flush=True)
    return temps,Y,diff


def temperature_run(args):
    root=args.input_dir or Path('input')
    out=args.plot_dir or Path('temperature')
    out.mkdir(parents=True,exist_ok=True)
    data=dict(np.load(root/'extended.npz'))
    temps,grid,err=temperature_grid(root,data,out)
    intervals=dict(np.load(root/'intervals.npz'))
    n=dict(np.load(root/'nodes.npz'))
    anchors=np.linspace(0,.003,7)
    light,budget=population_light(n,data,anchors)
    saved=np.load(root/'budget.npz')['budget']
    np.testing.assert_allclose(budget,saved,rtol=1.e-10,atol=1.e-8)
    mask_field(n,budget,light)
    mask_field(n,budget,light,True)
    print('Budget verified',flush=True)
    ns=256
    V = np.array([(35 / 0.6774) ** 3, (75 / 0.6774) ** 3])
    z = np.linspace(0, 16, 160001)
    D = cumulative_trapezoid(
        299792.458 / 67.97 / np.sqrt(0.307 * (1 + z) ** 3 + 0.693), z, initial=0
    )
    vol = D**3
    tau = (
        2 * 3.0856775814913673e19 / (3 * 67.97 * np.sqrt(0.693) * 365.25 * 86400 * 1e9)
    )
    time = tau * np.arcsinh(np.sqrt(0.693 / 0.307) / (1 + z) ** 1.5)

    def vv(x):
        return np.interp(x, time[::-1], vol[::-1])

    def zz(x):
        return np.interp(x, time[::-1], z[::-1])

    edges = np.arange(4, 12.01, 0.5)

    s, host, stars = [intervals[k] for k in ("interval", "tree", "stars")]
    age, feh, zs, ssp, bb = [data[x] for x in ["age", "feh", "zs", "ssp", "bb"]]
    ssp = ssp.transpose(0, 2, 1, 3)

    def interp(x, g):
        y = np.interp(x, g, np.arange(len(g)))
        i = np.minimum(y.astype(int), len(g) - 2)
        return i, y - i

    j, y = interp(stars[:, 0], feh)
    idx = np.repeat(np.arange(len(s)), s[:, 5].astype(int))
    mass = np.zeros((len(s), 7))
    np.add.at(mass, (idx, j), stars[:, 1] * (1 - y))
    np.add.at(mass, (idx, j + 1), stars[:, 1] * y)
    assert np.allclose(mass.sum(axis=1), s[:, 6])
    times, ix = np.unique(s[:, :3], axis=0, return_inverse=True)
    ix = ix.ravel()
    order = np.argsort(ix)
    ind = np.searchsorted(ix[order], np.arange(len(times) + 1))

    bins=list(zip(edges[:-1],edges[1:]))+[(6.5,8.5),(7.2,7.6),(4.,12.)]
    vl,vh=np.interp(np.array(bins).T,z,vol)
    keys='hosts uv_ok x_ok y_ok pass3 pass3_det M1450 F444W C150_200 C277_356 C277_444'.split()
    vals=np.zeros((len(bins),2,4,len(keys)))
    peaks=np.full((len(bins),2,4,2),-np.inf)
    check=np.zeros((2,16,4))
    young={}
    clouds=set()
    hits=[]
    stats=np.zeros((len(bins),2,4,6))
    limits=np.full((len(bins),2,4,3),-np.inf)
    counts=np.zeros((len(bins),2,4),int)
    treesets=defaultdict(set)
    Edd=1.2570693440780086e38
    # Unresolved single object ceiling from the complete birth catalogue
    single=np.load(root/'birth.npz')['m'].max()*Edd
    for key, (birth, start, end) in enumerate(times):
        if zz(end) > 12 or zz(start) < 4:
            continue
        te = np.linspace(start, end, ns + 1)
        tm = (te[:-1] + te[1:]) / 2
        redshift = zz(tm)
        v = vv(te)
        ia, fa = interp(np.log10(tm - birth), np.log10(age))
        iz, fz = interp(redshift, zs)
        spectrum = 0
        ems = 0
        for u, q in enumerate([1 - fz, fz]):
            ems = ems + bb[iz + u] * q[:, None]
            for l, p in enumerate([1 - fa, fa]):
                spectrum = spectrum + ssp[iz + u, ia + l] * (q * p)[:, None, None]
        dm = (
            25
            + 5 * np.log10(np.interp(redshift, z, D) * (1 + redshift))
            - 2.5 * np.log10(1 + redshift)
        )
        weights=np.maximum(0,np.minimum(v[:-1,None],vh)-np.maximum(v[1:,None],vl))/(vh-vl)
        valid=np.flatnonzero(weights.sum(axis=0))
        bbT=grid[iz]*(1-fz[:,None,None])+grid[iz+1]*fz[:,None,None]
        ia2,fa2=interp(tm-birth,anchors)
        if key%30==0: print(key,len(times),flush=True)
        for k in range(ind[key],ind[key+1],384):
            rows=order[k:min(k+384,ind[key+1])]
            box=1/V[(host[rows]>=5568).astype(int)]
            L=(mass[rows] @ spectrum.transpose(1,0,2).reshape(7,-1)).reshape(len(rows),ns,8)
            me=s[rows,3,None,None]
            if 16 in valid:
                m=-2.5*np.log10(np.maximum(L+me*ems,1.e-60))
                p=((m[:,:,3]-m[:,:,4]<.8)&(m[:,:,5]-m[:,:,6]>.7)&(m[:,:,5]-m[:,:,7]>1)&(weights[:,16]>0)).sum(axis=1)
                young.update(zip(rows[p>0],p[p>0]))
            for h in range(2):
                extra=light[rows,h]
                L+=extra[:,ia2]*(1-fa2)[None,:,None]+extra[:,ia2+1]*fa2[None,:,None]
                for it,T in enumerate(temps):
                    M=-2.5*np.log10(np.maximum(L+me*bbT[:,it],1.e-60))
                    U,a,b,c,d,e,f=[M[:,:,i] for i in (0,2,3,4,5,6,7)]
                    F=f+dm
                    u,x,y=b-c,d-e,d-f
                    P=(u<.8)&(x>.7)&(y>1)
                    det=F<27.7
                    if T==6000:
                        common=(a-c>-.5)&(((a-b<.8)&(c-d>.7)&(c-e>1))|((u<.8)&(x>.6)&(y>.7)))
                        baseline=[common,det,common&det,common&det&(U>=-21.5)&(U< -18.5)]
                    vec=np.array([np.full(ns,box.sum())]+[box @ q for q in (u<.8,x>.7,y>1,P,P&det,U,F,u,x,y)])
                    vals[valid,h,it]+=weights[:,valid].T @ vec.T
                    for j in valid:
                        ok=weights[:,j]>0
                        peaks[j,h,it]=np.maximum(peaks[j,h,it],[x[:,ok].max(),y[:,ok].max()])
                        if T==6000 and j<16:
                            check[h,j]+=[box @ (q @ weights[:,j]) for q in baseline]
                        # Aggregate on each shell without retaining millions of samples.
                        if not P.any(): continue
                        take=P & ok
                        ids=np.where(take.any(axis=1))[0]
                        if not len(ids): continue
                        counts[j,h,it]+=len(ids)
                        treesets[j,h,it].update(host[rows[ids]])
                        r,t=np.where(take)
                        lum=s[rows[r],3]*Edd
                        wgt=weights[t,j]*box[r]
                        vals_pass=[U[r,t],F[r,t],u[r,t],x[r,t],y[r,t],lum]
                        stats[j,h,it]+=[wgt @ col for col in vals_pass]
                        limits[j,h,it]=np.maximum(limits[j,h,it],[-U[r,t].min(),-F[r,t].min(),lum.max()])
                        if j in (16,17):
                            pick=np.where(take,F,np.inf).argmin(axis=1)[ids]
                            ii=rows[ids]
                            hits.append(pd.DataFrame(dict(zlo=bins[j][0],field=h,T_K=T,row=ii,tree=host[ii],sample=pick,z=redshift[pick],
                                C150_200=u[ids,pick],C277_356=x[ids,pick],C277_444=y[ids,pick],M1450=U[ids,pick],F444W=F[ids,pick],
                                L_EMS=s[ii,3]*Edd,N_EMS=s[ii,4],density=(take[ids] @ weights[:,j])*box[ids])))
                    if 17 in valid:
                        sel=(weights[:,17]>0)&(u<.8)
                        # Sparse occupied 0.01 mag cells, no frequency interpretation.
                        ids=np.unique(np.floor(x[sel]*100).astype(int)*10000+np.floor(y[sel]*100).astype(int)+2000)
                        clouds.update((h,T,int(i)) for i in ids)
    old=pd.read_csv(root/'young_pass.csv')
    assert young==dict(zip(old.row,old.n_pass)),young
    audit=dict(max_grid_relative_error=err,young_pass_intervals=len(young),single_ceiling_erg_s=single,
               max_abs_mass_error=float(abs(saved-budget).max()))
    for h,variant in enumerate((1,3)):
        ref=np.load(root/f'result{variant}.npz')
        cols=[list(ref['names']).index(q) for q in ('colour','F444','phot','uv_phot')]
        truth=ref['tot'][:,cols]
        audit[f'variant{variant}_max_abs_density_error']=float(abs(check[h]-truth).max())
        np.testing.assert_allclose(check[h],truth,atol=1e-16,rtol=1e-9)
    (out/'validation.json').write_text(json.dumps(audit,indent=2))
    pts=pd.concat(hits,ignore_index=True) if hits else pd.DataFrame(columns=["field","T_K","zlo","density"])
    pts.to_csv(out/'passing.csv.gz',index=False)
    pd.DataFrame([(h,T,(i//10000+.5)/100,(i%10000-1999.5)/100) for h,T,i in sorted(clouds)],
                 columns=['field','T_K','x','y']).to_csv(out/'cloud.csv',index=False)
    records=[]
    for j,(lo,hi) in enumerate(bins):
        for h in range(2):
            for it,T in enumerate(temps):
                rec=dict(zlo=lo,zhi=hi,field=h,T_K=T)
                arr=vals[j,h,it].copy()
                if arr[0]:
                    arr[6:]/=arr[0]
                    rec.update(dict(zip(keys,arr)))
                    rec.update(max_x=peaks[j,h,it,0],max_y=peaks[j,h,it,1])
                else:
                    rec['hosts']=0
                rec.update(intervals=counts[j,h,it],trees=len(treesets[j,h,it]))
                if arr[4]>0:
                    for col,val in zip(keys[6:]+['L_EMS'],stats[j,h,it]):
                        rec['mean_pass_'+col]=val/arr[4]
                    A,B,C=limits[j,h,it]
                    rec.update(brightest_M1450=-A,brightest_F444W=-B,max_L_EMS=C)
                if j in (16,17):
                    pp=pts[(pts.field==h)&(pts.T_K==T)&(pts.zlo==lo)]
                    np.testing.assert_allclose(pp.density.sum(),arr[4],rtol=1e-9,atol=1e-18)
                records.append(rec)
    pd.DataFrame(records).to_csv(out/'temperature.csv',index=False)
    print(audit,flush=True)
    temperature_bright(root,out,intervals,data,grid,temps,n,light,anchors,mass)
    temperature_pages(root,out)
def temperature_pages(root,out):
    import xml.etree.ElementTree as ET
    from scipy.integrate import quad
    from matplotlib.ticker import FuncFormatter
    fits=pd.read_csv(root/'Red_Eyes.csv')
    z0=7.4
    dl=(1+z0)*quad(lambda z:299792.458/67.97/np.sqrt(.307*(1+z)**3+.693),0,z0)[0]*3.0856775814913673e24
    rr=ET.parse(LRD/'filters'/'444.xml').findall('.//{*}TR')
    lam,response=np.array([[float(c.text) for c in r[:2]] for r in rr]).T
    nu=2.99792458e18*(1+z0)/lam
    def proxy(T,L):
        x=6.62607015e-27*nu/(1.380649e-16*T)
        lnu=L*15/np.pi**4*x**4/np.expm1(x)/nu
        return -2.5*np.log10(np.average(lnu,weights=response*np.gradient(lam)/lam)*(1+z0)/(4*np.pi*dl**2))-48.6
    fits['F444W_BB_proxy_z7.4']=[proxy(t,l) for t,l in zip(fits.T_K,fits.L_erg_s)]
    fits.to_csv(out/'fits_proxy.csv',index=False)
    d=pd.read_csv(out/'temperature.csv')
    cloud=pd.read_csv(out/'cloud.csv')
    pts=pd.read_csv(out/'passing.csv.gz')
    broad=d[(d.zlo==6.5)&(d.zhi==8.5)]
    narrow=d[d.zlo==7.2]
    obs=np.array([[.77,1.62],[.78,2.05],[1.,2.07]])
    np.savetxt(out/'fig2_approx.csv',obs,delimiter=',',header='C277_356,C277_444',comments='')
    audit=json.loads((out/'validation.json').read_text())
    gap=broad[['field','T_K','brightest_M1450','brightest_F444W','max_L_EMS']].copy()
    gap['delta_UV_host']=gap.brightest_M1450+19
    for i,row in fits.iterrows():
        gap[f'Lratio_{i+1}']=row.L_erg_s/gap.max_L_EMS
        gap[f'delta_F444_proxy_{i+1}']=gap.brightest_F444W-row.iloc[-1]
    gap.to_csv(out/'gaps.csv',index=False)
    ink='#172f46'
    colors=['#b14b27','#ce8c16','#088279','#3955a1']
    temps=[3500,4000,5000,6000]
    def page(title,sub):
        fig=plt.figure(figsize=(12,8))
        fig.text(.07,.928,title,fontsize=21,weight='bold')
        fig.text(.07,.885,sub,fontsize=11,color='#4e6377')
        return fig
    def end(fig,lines):
        for i,s in enumerate(lines):
            fig.text(.07,.095-i*.027,s,fontsize=9,color='#425870')
        pdf.savefig(fig)
        plt.close(fig)
    labels=['clusters + EMS','clusters + EMS + capped field']
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
        'axes.labelcolor':ink,'axes.titleweight':'bold','axes.spines.right':False,
        'axes.spines.top':False,'axes.edgecolor':'#a1b1bf','xtick.color':ink,'ytick.color':ink,
        'legend.frameon':False,'pdf.fonttype':42}), PdfPages(out/'EMS_temperature.pdf') as pdf:
        fig=page('Red Eyes   /   Optical colour plane','7.2 < z < 7.6     •     F150W − F200W < 0.8     •     Whole branches with at least one live EMS')
        axs=fig.subplots(2,4,sharex=True,sharey=True)
        fig.subplots_adjust(left=.085,bottom=.205,top=.79,right=.97,wspace=.12,hspace=.30)
        for h in range(2):
            for it,T in enumerate(temps):
                ax=axs[h,it]
                r=cloud[(cloud.field==h)&(cloud.T_K==T)]
                ax.fill_between([.7,1.55],1,3.6,color='#f4eddf')
                ax.plot([.7,.7,1.55],[3.6,1,1],ls='--',lw=1,color='#aa916b')
                ax.scatter(r.x,r.y,s=3,color=colors[it],lw=0,rasterized=True)
                ax.scatter(*obs.T,s=29,c=ink,marker='D',edgecolor='white',lw=.6)
                ax.set(xlim=(-.3,1.35),ylim=(-.55,2.7),xticks=[0,.4,.8,1.2])
                ax.set_title(str(T)+' K',loc='left',color=colors[it],fontsize=12)
                if not it: ax.set_ylabel(('With field' if h else 'No field')+'\nF277W − F444W')
                if h: ax.set_xlabel('F277W − F356W')
        end(fig,['Diamonds   Approximate image-plane readings from Yanagisawa et al. (2601.06015v2), Fig. 2, via Faint_LRD. Three images trace two sources.',
            'Coloured cells   Occupied 0.01 mag bins, without frequency weighting. The shaded area requires both optical cuts at the same time.',
            'Both rows include young and older cluster-born stars. The lower row adds the capped field population. No aperture or lens model is applied.'])
        fig=page('How many hosts pass all three cuts?','Comoving density in Δz = 0.5 shells     •     No luminosity, size or detection cut')
        axs=fig.subplots(2,1,sharex=True,sharey=True)
        fig.subplots_adjust(left=.11,bottom=.20,top=.79,right=.96,hspace=.37)
        pos=d.pass3[d.pass3>0]
        base=10**(np.floor(np.log10(pos.min()))-1)
        for h,ax in enumerate(axs):
            ax.set_title(labels[h],loc='left',fontsize=12)
            ax.axvspan(7.2,7.6,color='#e3efef')
            ax.set_yscale('log')
            for it,T in enumerate(temps):
                q=d[(d.zhi-d.zlo==.5)&(d.field==h)&(d.T_K==T)]
                zq=(q.zlo+q.zhi)/2
                if it==0:
                    for a,b in zip(q.zlo[q.hosts==0],q.zhi[q.hosts==0]):
                        ax.axvspan(a,b,color='#ededed')
                y=q.pass3.where(q.pass3>0)
                off=(it-1.5)*.064
                ax.plot(zq+off,y,marker='o',ms=5,lw=1.35,color=colors[it],label=f'{T} K')
                ax.scatter(zq[q.pass3==0]+off,np.full(sum(q.pass3==0),base),marker='x',s=24,c=colors[it])
            ax.set(xlim=(4,12),xticks=np.arange(4,12.1,.5),ylabel=r'$n_{3}$  [cMpc$^{-3}$]')
            ax.grid(axis='y',lw=.6,alpha=.26)
            ax.set_ylim(base*.6,pos.max()*4)
        axs[0].legend(loc='lower right',bbox_to_anchor=(1,1),ncol=4)
        axs[1].set_xlabel('Redshift')
        end(fig,['Cuts   F150W − F200W < 0.8,   F277W − F356W > 0.7,   F277W − F444W > 1.0. All must hold at the same midpoint.',
            'Crosses mark zero hits. Grey indicates no active interval sampled. Teal marks the Red Eyes comparison window. Symbols are offset for clarity.',
            'Each box is volume-normalised separately. Discrete formation epochs affect individual shells. The two observed sources supply no density estimate.'])
        fig=page('What changes when EMSs cool?','6.5 < z < 8.5     •     Volume-weighted mean AB magnitudes and colours of the same active hosts')
        axs=fig.subplots(2,3)
        fig.subplots_adjust(left=.085,bottom=.21,top=.79,right=.97,wspace=.32,hspace=.48)
        for i,(ax,col,title) in enumerate(zip(axs.flat,['C150_200','C277_356','C277_444','M1450','F444W','pass3'],
            ['F150W − F200W','F277W − F356W','F277W − F444W','Absolute M1450','Apparent F444W','Three-cut fraction'])):
            for h,c in enumerate(('#24658b','#b95227')):
                sub=broad[broad.field==h]
                y=sub[col] if i!=5 else 100*sub.pass3/sub.hosts
                ax.plot(temps,y,marker=['o','s'][h],color=c,label=['No field','Capped field'][h])
            ax.set_title(title,loc='left',fontsize=11)
            ax.set_xticks(temps)
            ax.ticklabel_format(useOffset=False,axis='y')
            if i>=3: ax.set_xlabel('EMS temperature  [K]')
            if i in (3,4): ax.invert_yaxis()
            ax.grid(axis='y',alpha=.22)
            ax.set_ylabel('Per cent' if i==5 else 'mag')
        axs[0,2].legend(ncol=2,bbox_to_anchor=(1,1.35),loc='upper right')
        end(fig,['All panels except the fraction include every sampled active host. Means are computed in magnitudes. The passing population can change with T.',
            'Fixed bolometric light per EMS. The 1450 Å continuum is dominated by ordinary stars. The cooler blackbody puts more light beyond F444W.',
            'Inputs   TNG50 + TNG100, BC03, 256 time midpoints, 3 Myr maximum EMS lifetime. No dust, nebular emission, AGN or noise.'])
        fig=page('The luminosity of colour-selected hosts','6.5 < z < 8.5     •     Brightest qualifying host in each band and largest simultaneous EMS sum')
        axs=fig.subplots(1,3)
        fig.subplots_adjust(left=.085,bottom=.245,top=.75,right=.97,wspace=.35)
        for i,(ax,col,title) in enumerate(zip(axs,['brightest_M1450','brightest_F444W','max_L_EMS'],
              ['Whole host  /  M1450','Whole host  /  F444W','Live EMSs  /  bolometric'])):
            for h,c in enumerate(('#24658b','#b95227')):
                sub=broad[broad.field==h]
                ax.plot(sub.T_K+(h-.5)*65,sub[col],marker=['o','s'][h],color=c,label=['No field','Capped field'][h])
            ax.set_title(title,loc='left',fontsize=11)
            ax.set_xticks(temps)
            ax.set_xlabel('EMS temperature  [K]')
            ax.grid(axis='y',alpha=.2)
            ax.set_xlim(1950 if i==2 else 3250,6400)
            if i==2:
                ax.axhline(audit['single_ceiling_erg_s'],color='#628672',ls='--',label='One EMS ceiling')
                ax.set_yscale('log')
                ax.set_ylim(7e40,1.5e44)
                ax.set_ylabel(r'Luminosity  [erg s$^{-1}$]')
                ax.set_xticks([2500,3500,4500,5500])
            else:
                ax.invert_yaxis()
                ax.set_ylabel('AB mag')
        axs[0].axhline(-19,ls='--',color=ink,label='Host ≈ −19')
        axs[0].axhline(-17,ls=':',color='#7e7198',label='Red Eyes ≳ −17')
        for i,row in fits.iterrows():
            col=['#672c56','#986c16'][i]
            axs[1].axhline(row.iloc[-1],ls=['--',':'][i],color=col,label=f'LRD{i+1} proxy')
            axs[2].errorbar(row.T_K,row.L_erg_s,xerr=[[row.minus_K],[row.plus_K]],yerr=[[row.minus_L],[row.plus_L]],
                            fmt='D',capsize=3,color=col,label=f'LRD{i+1} fit')
        for ax in axs: ax.legend(loc='lower left',bbox_to_anchor=(-.06,1.09),fontsize=8,ncol=2,columnspacing=.85)
        end(fig,['Missing symbols mean zero passes. Extrema may occur in different hosts. The dashed green line uses the largest single birth mass at any redshift.',
            'F444W proxy   Smooth blackbodies at the fitted T and L, placed at z = 7.4 without lensing. These lines are not measured fluxes or total host values.',
            'Diamonds   Source-plane fits with marginal errors from §4.2 and Figs. 24–25 via Faint_LRD. Their Balmer cutoff is absent from the EMS model.'])
def temperature_bright(root,out,intervals,data,grid,temps,n,light,anchors,mass):
    # Re-sample the sole bright passing interval in the Red Eyes shell.
    from scipy.integrate import quad
    records=[]
    for step in (0.5,0.25):
        if step==0.25:
            anchors=np.linspace(0,.003,13)
            light,budget=population_light(n,data,anchors)
            mask_field(n,budget,light)
            mask_field(n,budget,light,True)
        i=151685
        birth,start,end,me=intervals['interval'][i,:4]
        for ns in (256,2048):
            tt=start+(np.arange(ns)+.5)*(end-start)/ns
            z=np.array([CosmicAge2Redshift(t) for t in tt])
            def interp(x,g):
                p=np.interp(x,g,np.arange(len(g)))
                k=np.minimum(p.astype(int),len(g)-2)
                return k,p-k
            iz,dz=interp(z,data['zs'])
            ia,da=interp(np.log10(tt-birth),np.log10(data['age']))
            ii,di=interp(tt-birth,anchors)
            L=sum(np.einsum('ijk,j->ik',data['ssp'][iz+j,:,ia+k],mass[i])*(a*b)[:,None]
                  for j,a in enumerate([1-dz,dz]) for k,b in enumerate([1-da,da]))
            ext=light[i][:,ii]*(1-di)[None,:,None]+light[i][:,ii+1]*di[None,:,None]
            for it,T in enumerate(temps):
                em=me*(grid[iz,it]*(1-dz[:,None])+grid[iz+1,it]*dz[:,None])
                for h in (0,1):
                    f=L+ext[0]+em+h*ext[1]
                    U,b,c,d,e,g=(-2.5*np.log10(f[:,[0,3,4,5,6,7]])).T
                    ok=(b-c<.8)&(d-e>.7)&(d-g>1)
                    records.append(dict(row=i,step_Myr=step,samples=ns,T_K=T,field=h,dt_Myr=1000*(end-start),
                        pass_fraction=ok.mean(),max_C277_444=(d-g).max(),min_C277_444=(d-g).min(),
                        peak_field_fraction444=(h*ext[1,:,7]/f[:,7]).max(),peak_EMS_fraction444=(em[:,7]/f[:,7]).max(),
                        peak_field_fractionUV=(h*ext[1,:,0]/f[:,0]).max()))
    pd.DataFrame(records).to_csv(out/'bright_check.csv',index=False)




def main():
    parser = argparse.ArgumentParser(
        description="Kong et al. 2027b: QSO1 dynamics, LRD selections, luminosity functions and archived EMS experiments."
    )
    parser.add_argument("--out_dir", type=Path, help="Model output directory.")
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=None,
        help="Output plot directory. Default: <out_dir>/_plots_Kong+2027b.",
    )
    parser.add_argument(
        "--weights", type=Path, help="Descendant weights CSV for a probability sample"
    )
    parser.add_argument("--tree-dir", type=Path)
    parser.add_argument("--uv-library", choices=["bc03", "fsps"], default="bc03")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--population-only", action="store_true")
    mode.add_argument(
        "--rotation-only",
        action="store_true",
        help="Export QSO1 profiles, background and scores without population plots.",
    )
    parser.add_argument(
        "--suite",
        choices=[
            "run",
            "reference",
            "paper",
            "lrd",
            "populations",
            "temperature",
            "progress",
            "history",
            "paired",
            "profiles",
            "catalog",
        ],
        help="Default: run with --out_dir, otherwise reference (paper + LRD).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Extracted archive, profile directory or reduced LRD tables for the chosen suite.",
    )
    parser.add_argument(
        "--events",
        type=Path,
        help="LRD event tables to reduce. Defaults to data/lrd/events.",
    )
    parser.add_argument("--obs", type=Path, help="Optional observational CSV for lrd.")
    parser.add_argument("--halo", type=int, help="Halo for the DM check.")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute progress photometry from birth, intervals and bands.",
    )
    parser.add_argument(
        "--ssp-fits",
        type=Path,
        help="Rebuild progress bands from the original BC03/MILES FITS grid.",
    )
    parser.add_argument(
        "--catalogue-root",
        type=Path,
        default=DATA_ROOT,
        help="Directory containing target_manifest_dark.csv and targets_z0_dark.json.",
    )
    args = parser.parse_args()
    suite = args.suite or ("run" if args.out_dir else "reference")
    if args.obs and suite not in ("lrd", "reference"):
        parser.error("--obs is for the LRD comparison only")
    if args.halo is not None and suite != "profiles":
        parser.error("--halo requires --suite profiles")
    if suite == "temperature":
        temperature_run(args)
        return None
    if suite == "populations":
        populations(args)
        return None
    if suite == "run":
        if args.input_dir or args.events or args.recompute or args.ssp_fits:
            parser.error("Archive options cannot be used with --out_dir")
        if not args.out_dir:
            parser.error("run requires --out_dir")
        return args
    if args.out_dir or args.population_only or args.rotation_only:
        parser.error("Use --out_dir and run modes only with --suite run")
    if suite in ("paired", "history", "progress", "profiles") and not args.input_dir:
        parser.error(f"{suite} needs --input-dir")
    if (args.recompute or args.ssp_fits) and suite != "progress":
        parser.error("Photometry options require --suite progress")
    if args.events and (suite not in ("lrd", "reference") or args.input_dir):
        parser.error("Choose LRD events or reduced tables, not both")
    if args.input_dir and suite in ("paper", "catalog", "reference"):
        parser.error("Select one archive suite or lrd for --input-dir")
    out = args.plot_dir or Path("_plots_Kong+2027b") / suite
    out.mkdir(parents=True, exist_ok=True)
    if suite in ("reference", "paper"):
        with mpl.rc_context():
            paper_figures(out)
    if suite in ("reference", "lrd", "catalog"):
        obs = args.obs or out / "obs.csv"
        if not args.obs:
            build_catalog(obs)
        if suite != "catalog":
            tables = args.input_dir or out / "tables"
            if not args.input_dir:
                reduce_events(args.events or LRD / "events", tables)
            lrd_figures(tables, out, obs)
    if suite == "profiles":
        check_dm(args.input_dir, args.halo, out)
        Scan(source=args.input_dir, output=out / "rankings")
        kinematics(args.input_dir, out)
    if suite == "paired":
        paired_hosts(args.input_dir, out)
    if suite == "history":
        history_figures(args.input_dir, out)
    if suite == "progress":
        progress(args.input_dir, out, args.recompute, args.ssp_fits)
    print("Figures and tables:", out.resolve())
    return None


if __name__ == "__main__":
    args = main()
    if args is None:
        raise SystemExit(0)

    if args.uv_library == "fsps":
        UV_MODEL_SPECS = (
            ("MIST+C3K_LR", FSPS_ROOT / "FSPS_MIST_C3KLR_Kroupa_m1450.csv"),
            ("PARSEC+C3K_LR", FSPS_ROOT / "FSPS_PARSEC_C3KLR_Kroupa_m1450.csv"),
            ("BPASS", FSPS_ROOT / "FSPS_BPASS_Kroupa_m1450.csv"),
        )

    out_dir = args.out_dir.resolve()
    plot_dir = args.plot_dir.resolve() if args.plot_dir is not None else out_dir / "_plots_Kong+2027b"
    plot_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "run_metadata.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    saved = Path(metadata.get("tree_dir") or TNG_FIXED_TREE_ROOT)
    TNG_FIXED_TREE_ROOT = (args.tree_dir or (saved if saved.is_dir() else TNG_FIXED_TREE_ROOT)).resolve()
    metadata["tree_dir"] = str(TNG_FIXED_TREE_ROOT)
    n_s = float(metadata["N_S"])
    final_redshift = check_finite_non_negative(metadata.get("final_redshift", 0.0), name="Run final redshift")
    summary = pd.read_csv(out_dir / "haloSummaryByZ.csv", dtype=str).rename(columns={
        "hid_z0": "halo_id_z0", "z_out": "redshift", "logMh_z_msun": "log10_halo_mass_at_redshift",
        "M_NSC": "nsc_mass_msun", "M_SMBH_init": "central_bh_mass_init_msun", "M_SMBH_final": "central_bh_mass_final_msun",
        "z_depos_sampled": "deposit_sample_redshift", "lookback_depos_sampled_gyr": "deposit_sample_lookback_gyr",
    })
    summary["halo_id_z0"] = _integer_values(summary["halo_id_z0"], "haloSummaryByZ halo IDs", non_negative=True)
    for column in summary.columns:
        if column != "halo_id_z0":
            summary[column] = pd.to_numeric(summary[column], errors="coerce")
    available = summary["halo_mass_available"].to_numpy(dtype=float) == 1.0
    log_mass = summary["log10_halo_mass_at_redshift"].to_numpy(dtype=float)
    summary["halo_mass_at_redshift_msun"] = np.where(available & np.isfinite(log_mass), np.power(10.0, log_mass), np.nan)
    summary["mstar_z_smhm_msun"] = np.asarray([Mstar_SMHM(float(mass), float(redshift), scatter=False) if np.isfinite(mass) and mass > 0.0 and np.isfinite(redshift) and redshift >= 0.0 else np.nan for mass, redshift in zip(summary["halo_mass_at_redshift_msun"], summary["redshift"])])
    final_gc = _read_headered_whitespace_table(out_dir / "finalGCs.dat")
    for column in ("halo_id_z0", "gc_index_halo", "status"):
        if column in final_gc:
            final_gc[column] = _integer_values(final_gc[column], f"finalGCs {column}", non_negative=column != "status")
    for column in final_gc.columns:
        if column not in ("halo_id_z0", "gc_index_halo", "status"):
            final_gc[column] = pd.to_numeric(final_gc[column], errors="coerce")

    with (args.catalogue_root / TNG_TARGET_METADATA_FILENAME).open("r", encoding="utf-8") as handle:
        catalogue_metadata = json.load(handle)
    volumes = catalogue_metadata["full_box_selection"]["volume_physical_cmpc3"]
    manifest = pd.read_csv(args.catalogue_root / TNG_TARGET_MANIFEST_FILENAME, dtype=str)
    manifest_counts = {key: int((manifest["simulation_key"] == key).sum()) for key in ("tng50_1_dark",)}
    lookup = pd.read_csv(out_dir / TNG_TREE_LOOKUP_FILENAME, dtype=str).rename(columns={"hid_z0": "halo_id_z0"})
    lookup["halo_id_z0"] = _integer_values(lookup["halo_id_z0"], "TNG halo-tree lookup IDs", non_negative=True)
    lookup["simulation_key"] = lookup["simulation_key"].astype(str).str.strip()
    lookup["fixed_tree_basename"] = lookup["fixed_tree_basename"].astype(str).str.strip()
    weight_by_halo = PopulationWeights(manifest=manifest, lookup=lookup, path=args.weights)
    if set(summary.halo_id_z0) != set(lookup.halo_id_z0):
        raise ValueError("Incomplete output or mismatched halo lookup")
    for table in (summary, final_gc):
        table["volume_weight_tng50"] = table.halo_id_z0.map(weight_by_halo or {})
    output_counts = {key: int(value) for key, value in lookup["simulation_key"].value_counts().to_dict().items()}
    context = {"lookup":lookup,"manifest_counts":manifest_counts,"output_counts":output_counts,"volume_tng50_cmpc3":float(volumes["tng50_1_dark"])}
    print(f"TNG50 sample {len(lookup)}/{len(manifest)}, volume {context['volume_tng50_cmpc3']:.12g} cMpc^3.")
    if args.rotation_only:
        pass
    elif weight_by_halo is None:
        print("Subset without --weights. Skipping number density and LF.")
    else:
        # These population plots use all available redshifts, before the QSO1-only cuts.
        if metadata.get("accretion_mode") == "episodic":
            Inventory04, ActiveCentralBHRows = BuildFig04AccretingBHDensity(
                OutDir=out_dir, SummaryByZ=summary, Metadata=metadata, VolumeContext=context,
            )
            Inventory04.to_csv(plot_dir/"density.csv",index=False)
            ActiveCentralBHRows.to_csv(plot_dir/"activity.csv",index=False)
            Fig04 = PlotFig04AccretingBHDensity(Inventory=Inventory04)
            for Row04 in Inventory04.itertuples(index=False):
                print(
                    f"Fig. 04 {Row04.Series}, {Row04.RedshiftLow:g}<z<{Row04.RedshiftHigh:g}: "
                    f"logL=[{Row04.LogLMin:g}, {Row04.LogLMax:g}), "
                    f"volume-averaged selected-MPB contribution={Row04.NumberDensityCMpc3:.12g} cMpc^-3."
                )
            SaveFigure(Fig=Fig04, Path=plot_dir / "Fig.04_AccretingBH_density.pdf")
        else:
            print("Fig. 04 skipped: episodic accretion metadata is required.")
            ActiveCentralBHRows = summary[[
                "halo_id_z0", "redshift", "central_bh_mass_final_msun", "volume_weight_tng50",
            ]].copy()
            ActiveCentralBHRows["ActiveCentralBH"] = (
                ActiveCentralBHRows["central_bh_mass_final_msun"].gt(0.0)
                & (check_finite_non_negative(metadata["Eddington"], name="Model Eddington ratio") > 0.0)
            )
        PlotFig05AGNBolometricLF(
            ActiveRows=ActiveCentralBHRows, Metadata=metadata,
            VolumeCMpc3=float(context["volume_tng50_cmpc3"]), PlotDir=plot_dir,
        )

    if args.population_only:
        sys.exit(0)
    if final_redshift > 7.04:
        print("Kong+2027b Figs. 01-04 skipped: the required z=7.04 selection has not been reached.")
        sys.exit(0)

    points = pd.read_csv(DATA_ROOT / "Juodzbalis+2026Fig2" / "juodzbalis2026_fig2_points.csv")
    curves = pd.read_csv(DATA_ROOT / "Juodzbalis+2026Fig2" / "juodzbalis2026_fig2_curves.csv")
    for column in ("r_pc", "r_err_low_pc", "r_err_high_pc", "v_km_s", "v_err_low_km_s", "v_err_high_km_s"):
        points[column] = pd.to_numeric(points[column], errors="coerce")
    for column in ("r_pc", "v_km_s"):
        curves[column] = pd.to_numeric(curves[column], errors="coerce")
    uv_calibrations = []
    for uv_mode, uv_path in UV_MODEL_SPECS:
        uv_table = pd.read_csv(uv_path, comment="#")
        uv_table = uv_table.loc[:, list(UV_CALIBRATION_COLUMNS)].apply(pd.to_numeric, errors="coerce")
        age_by_log = uv_table.sort_values("log10_age_gyr").drop_duplicates("log10_age_gyr")
        age_axis = age_by_log["age_gyr"].to_numpy(dtype=float)
        log_age_axis = age_by_log["log10_age_gyr"].to_numpy(dtype=float)
        feh_axis = np.sort(uv_table["feh"].unique().astype(float))
        sorted_uv = uv_table.sort_values(["log10_age_gyr", "feh"])
        uv_calibrations.append({"path": uv_path.resolve(), "age_gyr": age_axis, "log10_age_gyr": log_age_axis, "feh": feh_axis, "m1450_grid": sorted_uv["M1450_AB_per_Msun"].to_numpy(dtype=float).reshape(len(log_age_axis), len(feh_axis)), "uv_mode": uv_mode, "age_min_gyr": float(age_axis[0]), "age_max_gyr": float(age_axis[-1]), "feh_min": float(feh_axis[0]), "feh_max": float(feh_axis[-1])})
    selection_uv_calibration = uv_calibrations[0]

    z_mask = np.isfinite(summary["redshift"]) & (np.abs(summary["redshift"] - 7.04) < FIG01_REDSHIFT_ATOL)
    # A short run can include both z=7 and its endpoint (e.g. 6.99).
    # Use one common saved epoch, preferring the closer one to the target.
    z_rows = summary.loc[z_mask]
    if not z_rows.empty:
        epoch = min(z_rows.redshift.unique(), key=lambda z: (abs(z - 7.04), -z))
        z_rows = z_rows.loc[z_rows.redshift == epoch].sort_values("halo_id_z0").reset_index(drop=True)
        if z_rows.halo_id_z0.duplicated().any():
            raise ValueError("Duplicate halo at the selected QSO1 epoch")
    if z_rows.empty:
        print("Kong+2027b Figs. 01-04 skipped: no saved rows satisfy the z=7.04 selection.")
        sys.exit(0)
    deposit_path = out_dir / "depos.dat"
    try:
        if args.rotation_only:
            # Keep the recorded snapshot for each halo without loading every epoch.
            targets = z_rows.set_index("halo_id_z0").deposit_sample_lookback_gyr
            with deposit_path.open() as stream:
                names = stream.readline().lstrip("#").split()
            blocks = []
            for chunk in pd.read_csv(deposit_path, sep=r"\s+", comment="#", names=names, chunksize=200000):
                times = chunk.halo_id_z0.map(targets)
                # The global nearest snapshot is among these per-chunk minima.
                delta = (chunk.lookback_time_gyr - times).abs()
                nearest = delta.groupby(chunk.halo_id_z0).transform("min")
                keep = times.isna() | (delta <= nearest + 1e-8)
                blocks.append(chunk.loc[keep].copy())
            deposit_table = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()
        else:
            deposit_table = _read_headered_whitespace_table(deposit_path)
    except pd.errors.EmptyDataError:
        deposit_table = pd.DataFrame()
    if len(deposit_table):
        for column in ("halo_id_z0", "bin_index"):
            deposit_table[column] = _integer_values(deposit_table[column], f"{deposit_path} {column}", non_negative=True)
        for column in ("lookback_time_gyr", "r_inner_kpc", "r_outer_kpc", "m_star_no_evo_msun", "m_star_with_evo_msun"):
            deposit_table[column] = pd.to_numeric(deposit_table[column], errors="coerce")
    # Exported deposit and GC times use lookback from z=0, including early runs.
    final_age = Redshift2CosmicAge(0.0)
    grouped = {} if not len(deposit_table) else {int(halo_id): group for halo_id, group in deposit_table.groupby("halo_id_z0", sort=True)}
    deposit = {"halo_ids": [], "r_outer_kpc": [], "cumulative_mass_msun": [], "cumulative_formed_mass_msun": [], "missing_halo_ids": []}
    for row in z_rows.itertuples(index=False):
        halo_id = int(row.halo_id_z0)
        if halo_id not in grouped:
            deposit["missing_halo_ids"].append(halo_id)
            continue
        group = grouped[halo_id]
        lookbacks = np.unique(np.sort(group["lookback_time_gyr"].to_numpy(dtype=float)))
        target_lookback = float(row.deposit_sample_lookback_gyr) if np.isfinite(row.deposit_sample_lookback_gyr) else np.nan
        if np.isfinite(target_lookback):
            block_lookback = float(lookbacks[np.argmin(np.abs(lookbacks - target_lookback))])
        else:
            target_z = float(row.deposit_sample_redshift) if np.isfinite(row.deposit_sample_redshift) else float(row.redshift)
            block_z = np.asarray([CosmicAge2Redshift(final_age - float(value)) for value in lookbacks])
            block_lookback = float(lookbacks[np.argmin(np.abs(block_z - target_z))])
        block = group.loc[np.isclose(group["lookback_time_gyr"], block_lookback, rtol=0.0, atol=1.0e-8)].sort_values("bin_index")
        deposit["halo_ids"].append(halo_id)
        deposit["r_outer_kpc"].append(block["r_outer_kpc"].to_numpy(dtype=float))
        deposit["cumulative_mass_msun"].append(np.cumsum(block["m_star_with_evo_msun"].to_numpy(dtype=float)))
        deposit["cumulative_formed_mass_msun"].append(np.cumsum(block["m_star_no_evo_msun"].to_numpy(dtype=float)))
    for key in ("halo_ids", "missing_halo_ids"):
        deposit[key] = np.asarray(deposit[key], dtype=np.int64)
    profile_radius = np.asarray([float(value[-1]) * 1.0e3 for value in deposit["r_outer_kpc"]], dtype=float)
    all_halo_ids = _integer_values(deposit["halo_ids"], "Fig. 01 all-profile halo IDs", non_negative=True)
    keep_profile = np.isfinite(profile_radius) & (profile_radius >= FIG01_MATCH_RADIUS_RANGE_PC[1])
    eligible_ids = all_halo_ids[keep_profile]
    insufficient_ids = all_halo_ids[~keep_profile]
    eligible_z_rows = z_rows.loc[z_rows["halo_id_z0"].isin(eligible_ids)].reset_index(drop=True)
    eligible_deposit = {"halo_ids": eligible_ids, "r_outer_kpc": [value for value, keep in zip(deposit["r_outer_kpc"], keep_profile) if keep], "cumulative_mass_msun": [value for value, keep in zip(deposit["cumulative_mass_msun"], keep_profile) if keep], "cumulative_formed_mass_msun": [value for value, keep in zip(deposit["cumulative_formed_mass_msun"], keep_profile) if keep]}

    background_by_halo, background_reasons = {}, {}
    for halo_id in eligible_ids:
        try:
            lookup_row = lookup.loc[lookup["halo_id_z0"] == int(halo_id)].iloc[0]
            tree_path = (TNG_FIXED_TREE_ROOT / str(lookup_row["fixed_tree_basename"]).strip()).resolve()
            mpb_rows = np.asarray(read_haloevo_mpb(tree_path), dtype=float)
            log_mass_bg, available_bg = _interpolate_mpb_logmh_at_redshift(mpb_rows, 7.04)
            if int(available_bg) != 1:
                raise ValueError("MPB cannot be interpolated to the target redshift")
            halo_mass = float(10.0 ** float(log_mass_bg))
            cosmic_time = np.asarray([Redshift2CosmicAge(float(value), time_unit="Gyr") for value in mpb_rows[:, 1]])
            order = np.argsort(cosmic_time, kind="mergesort")
            sorted_time, sorted_rows = cosmic_time[order], mpb_rows[order]
            keep_time = np.r_[sorted_time[1:] != sorted_time[:-1], True]
            unique_time, unique_spin = sorted_time[keep_time], sorted_rows[keep_time, 2:5]
            target_time = float(Redshift2CosmicAge(7.04, time_unit="Gyr"))
            spin = np.asarray([np.interp(target_time, unique_time, unique_spin[:, axis]) for axis in range(3)])
            j_pc_kms = float(np.linalg.norm(spin) * 1.0e3 / ReducedH0)
            effective_radius = float(calcRe(Mhalo_1e9Msun=halo_mass / 1.0e9, t_Gyr=target_time, j=j_pc_kms))
            sersic_p, sersic_b = Sersic_coefs(FIG01_SERSIC_INDEX)
            stellar_mass = float(Mstar_SMHM(halo_mass, 7.04, scatter=False))
            #c_vir = float(10.0 ** 0.971 / ((halo_mass / 1.0e9) * ReducedH0 / 1.0e3) ** 0.094)
            c_vir = halo_concn_IshiyamaP2021(Mhalo=halo_mass, z=7.04)
            virial_radius = float(Rv(Mhalo=halo_mass, z=7.04))
            background_by_halo[int(halo_id)] = {"halo_id_z0": int(halo_id), "tree_path": str(tree_path), "halo_mass_msun": halo_mass, "mstar_msun": stellar_mass, "r_e_kpc": effective_radius, "r_v_kpc": virial_radius, "r_s_kpc": virial_radius / c_vir, "c_vir": c_vir, "sersic_index": FIG01_SERSIC_INDEX, "sersic_p": float(sersic_p), "sersic_b": float(sersic_b), "j_pc_kms": j_pc_kms}
        except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError, OverflowError, IndexError) as error:
            background_reasons[int(halo_id)] = f"Fig. 01 background unavailable: {error}"
    valid_background_ids = np.asarray(sorted(background_by_halo), dtype=np.int64)
    background_keep = np.isin(eligible_ids, valid_background_ids)
    background_excluded_ids = eligible_ids[~background_keep]
    eligible_z_rows = eligible_z_rows.loc[eligible_z_rows["halo_id_z0"].isin(valid_background_ids)].reset_index(drop=True)
    eligible_deposit = {**eligible_deposit, "halo_ids": eligible_ids[background_keep], "r_outer_kpc": [value for value, keep in zip(eligible_deposit["r_outer_kpc"], background_keep) if keep], "cumulative_mass_msun": [value for value, keep in zip(eligible_deposit["cumulative_mass_msun"], background_keep) if keep], "cumulative_formed_mass_msun": [value for value, keep in zip(eligible_deposit["cumulative_formed_mass_msun"], background_keep) if keep]}
    print(f"Fig. 01/Fig. 04 profile filter: missing deposited profiles={len(deposit['missing_halo_ids'])} IDs={deposit['missing_halo_ids'].tolist()}; excluded {len(insufficient_ids)} halo(s) with profile coverage <{FIG01_MATCH_RADIUS_RANGE_PC[1]:.0f} pc; IDs={insufficient_ids.tolist()}; eligible profiles before background filter={len(eligible_ids)}.")
    print(f"Fig. 01 background filter: fixed z = 7.04, N_S={FIG01_SERSIC_INDEX:.3g}, excluded {len(background_excluded_ids)} halo(s); IDs={background_excluded_ids.tolist()}; eligible velocity profiles={len(eligible_z_rows)}.")
    if eligible_z_rows.empty:
        print("No eligible QSO1 profiles.")
        sys.exit(0)
    pd.DataFrame(background_by_halo.values()).drop(columns="tree_path").to_csv(plot_dir/"background.csv",index=False)
    score_table, best = score_fig01_candidate_haloes(eligible_z_rows, eligible_deposit, final_gc, selection_uv_calibration, background_by_halo)
    if best is None:
        print("No UV-faint candidate with finite rotation score.")
        sys.exit(0)
    if args.rotation_only:
        sys.exit(0)
    fig01 = plot_fig01_rotation_curve(points, curves, eligible_z_rows, eligible_deposit, best, background_by_halo)
    print(f"Fig. 01 z selection: N={len(eligible_z_rows)}, z range={float(np.min(eligible_z_rows['redshift'])):.3f}-{float(np.max(eligible_z_rows['redshift'])):.3f}.")
    print(f"Fig. 01/Fig. 04 candidate pool: out_dir={out_dir}, metadata N_S={n_s:.3g}, Fig. 01 N_S={FIG01_SERSIC_INDEX:.3g}, eligible profiles={len(eligible_z_rows)}, finite rotation scores={int(np.isfinite(score_table['rotation_score']).sum())}, UV-faint candidates={int((np.isfinite(score_table['M_UV']) & (score_table['M_UV'] > QSO1_MUV_AB)).sum())}.")
    print(f"Fig. 01 velocity model: deterministic SMHM, deposited stars, NFW halo, and Sérsic background at z = 7.04 with fixed N_S={FIG01_SERSIC_INDEX:.3g}; background exclusions={len(background_excluded_ids)}.")
    print(f"UV selection mode: {selection_uv_calibration['uv_mode']}.")
    for uv_calibration in uv_calibrations:
        print(f"UV mode: {uv_calibration['uv_mode']}.")
        print(f"UV table: {uv_calibration['path']} (age={uv_calibration['age_min_gyr']:.6g}-{uv_calibration['age_max_gyr']:.6g} Gyr, [Fe/H]={uv_calibration['feh_min']:.2f}-{uv_calibration['feh_max']:.2f}).")
    print(f"Selected rotation-score halo: halo_id_z0={int(best['halo_id_z0'])}, z={float(best['redshift']):.3f}, MOKA3D RMS rotation score={float(best['rotation_score']):.4f} km/s over {int(best['rotation_n_points'])} radii, M_UV={float(best['M_UV']):.2f}, required M_UV>{QSO1_MUV_AB:.2f} (fainter), formed mass <{QSO1_NSC_APERTURE_PC:.1f} pc={float(best['formed_mass_6pc_msun']):.6g} Msun, weighted age={float(best['weighted_age_gyr']):.3f} Gyr, weighted [Fe/H]={float(best['weighted_feh']):.3f}, log10(M_NSC/Msun)={float(best['log10_nsc_mass']):.3f}, log10(M_SMBH_final/Msun)={float(best['log10_central_bh_mass']):.3f}.")
    print(f"BH-mass results: selected NSC={float(best['nsc_mass_msun']):.6g} Msun (log10={float(best['log10_nsc_mass']):.4f}), central BH={float(best['central_bh_mass_msun']):.6g} Msun (log10={float(best['log10_central_bh_mass']):.4f}).")

    aperture_table = estimate_uv_magnitude_apertures(deposit, final_gc, int(best["halo_id_z0"]), uv_calibrations)
    aperture_table.to_csv(plot_dir/"uv.csv",index=False)
    summary.to_csv(plot_dir/"summary.csv",index=False)
    fig02 = plot_fig02_uvmag(aperture_table)
    fig03, inventory = plot_fig03_halo_distribution(summary, best)
    FiguresToSave = [(fig01, FIGURE_01_FILENAME), (fig02, FIGURE_02_FILENAME), (fig03, FIGURE_03_FILENAME)]
    selection = None
    if final_redshift <= FIG04_TARGET_REDSHIFT and np.isclose(summary["redshift"], FIG04_TARGET_REDSHIFT, rtol=0.0, atol=FIG04_REDSHIFT_ROW_ATOL).any():
        fig04, selection = plot_fig04_assembly(out_dir, summary, final_gc, context, score_table, best)
        pd.DataFrame([(a['halo_id_z0'],j,z,m) for a in selection['histories'] for j,u in enumerate([a['main']]+list(a['satellites'])) for z,m in zip(u['x_gyr'],u['halo_mass_msun'])],columns=['halo','branch_index','lookback_Gyr','Mhalo']).to_csv(plot_dir/'assembly.csv.gz',index=False)
        FiguresToSave.append((fig04, FIGURE_04_FILENAME))
    else:
        print("Fig. 04 skipped: the required z=7 assembly summary is unavailable.")
    for figure, filename in FiguresToSave:
        path = plot_dir / filename
        figure.savefig(path, dpi=STD_DPI, bbox_inches="tight")
        plt.close(figure)
        print(f"Saved {path}")
    empty_redshifts = ", ".join(f"{float(value):.6g}" for value in inventory["empty_redshifts"])
    missing_best = ", ".join(f"{float(value):.6g}" for value in inventory["best_halo_missing_redshifts"])
    print(f"Fig. 03 halo distribution: plotted redshifts={len(inventory['redshifts'])}, excluded unavailable rows={inventory['excluded_unavailable_rows']}, empty redshifts=[{empty_redshifts}], bin width={FIG03_DISTR_BIN_WIDTH_DEX:.2f} dex, best halo_id_z0={inventory['best_halo_id_z0']}, best-halo track lines={len(inventory['best_halo_track'])}, missing best-halo redshifts=[{missing_best}].")
    if selection is not None:
        print("Fig. 04 assembly panels: " + ", ".join(f"{history['suite_label']} halo_id_z0={int(history['halo_id_z0'])} log10M_h,cat(z=7)={float(history['catalogue_log10_halo_mass']):.4f} raw-MPB-log10M_h(z=7)={float(history['main']['endpoint_log10_halo_mass']):.4f} N_sat={int(history['n_satellites'])}" for history in selection["histories"]))
        if selection["rejected"]:
            print("Fig. 04 discarded comparison candidates: " + ", ".join(str(item["halo_id_z0"]) for item in selection["rejected"]))

