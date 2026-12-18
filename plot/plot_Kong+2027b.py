#!/usr/bin/env python3
"""
Kong et al. 2027b. Eleven 10x EMS figures or seven baseline figures from a common, frozen experiment.
Run without arguments or with --suite lrd. Use --out_dir RUN for simulation diagnostics.
Author: Chuizheng Kong
Date:   2026-12-17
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
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from config import *
    from evo import STAT_SUNK_GC, read_haloevo_mpb  # noqa: E402
    from run import (  # noqa: E402
        VALID_EVOLUTION_STATUS,
        _interpolate_mpb_logmh_at_redshift,
        _mpb_branch_id,
        _read_full_tree_numeric,
    )
    
except ModuleNotFoundError as exc:
    # archived LRD plots only use the supplied photometry
    if exc.name != "colossus" or __name__ != "__main__" or any(
        x.startswith(("--recompute", "--out_dir", "--suite=run", "--suite=paper", "--suite=profiles"))
        or x in ("run", "paper", "profiles") for x in sys.argv
    ):
        raise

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
        ssp = ((1 - q + i) * grid["ssp"][i] + (q - i) * grid["ssp"][i + 1]).transpose(1, 0, 2)
        spectra = np.concatenate([grid["living"][:, :, None], ssp], axis=2)
        sample = interp1d(np.log(age), spectra, axis=0)

        def at(t):
            return sample(np.log(np.clip(t, age[0], age[-1])))

        integral = interp1d(mesh, cumulative_trapezoid(at(mesh), mesh, axis=0, initial=0), axis=0)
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
        budget[now] = np.column_stack([locked, prev, residual, mf[now].sum(axis=1), old])
        for j, dt in enumerate(anchors):
            if dt:
                gc, field = library(k, dt)
            light[now, 0, j] = sum_at(past, mg, gc[:, :, 1:])
            light[now, 1, j] = sum_at(ids, mf, field[:, :, 1:])
        dest[ids] = link[dest[ids]]
    assert np.all(dest < 0)
    assert np.all(budget[budget[:, 0] >= n["target"], 2] == 0)
    return light[n["match"]], budget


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


# EMS temperature experiment. All luminosities below are AB flux ratios at 10 pc.


def diagnostic_rebuild(root, fits_path, dest, physics=None, compact=False):
    """Replay archived faint-host epochs using the original BC03 interpolation."""
    from astropy.io import fits
    from scipy.interpolate import interp1d
    from scipy.sparse import csr_matrix

    def read(name):
        return dict(np.load(root / (name + ".npz")))

    n, g, s, a, rad = map(read, ["nodes", "extended", "intervals", "sample", "radii"])
    b = read("budget")["budget"]
    age = g["age"]
    # Keep two monochromatic anchors and three additional band averages.
    wave = np.unique(np.r_[np.arange(1250, 7050, 50), 1450, 5100, 4050, 3600, 4200, 3500])
    with fits.open(fits_path) as h:
        w = h[-1].data
        np.testing.assert_array_equal(w, np.load(root / "wave.npy"))
        np.testing.assert_allclose(h[-2].data[1 : len(age) + 1] / 1e9, age)
        X = np.stack([x.data[1 : len(age) + 1] for x in h[1:8]]) * w**2
    f = interp1d(w, X)
    X *= (g["ssp"][0, :, :, 0] / f(1450))[..., None]
    f = interp1d(w, X, copy=False)

    def band(lo, hi):
        x = np.arange(lo, hi + 1)
        return np.trapezoid(f(x) / x, x) / np.log(hi / lo)

    Y = np.concatenate([f(wave), band(4000, 4100)[..., None], band(3620, 3720)[..., None]], axis=-1)
    np.testing.assert_allclose(f(5100), g["ssp"][0, :, :, 1], rtol=1e-9)
    del f, X
    nu = 2.99792458e18 / w
    x = 6.62607015e-27 * nu / 1.380649e-16 / 5000
    zero = 4 * np.pi * (3.0856775814913673e19) ** 2 * 10 ** (-0.4 * 48.6)
    f = interp1d(
        w, 1.2570693440780086e38 / zero * 15 / np.pi**4 * x**4 / np.expm1(np.minimum(700, x)) / nu
    )
    bb = np.r_[f(wave), band(4000, 4100), band(3620, 3720)]
    R = a["rec"]
    R = R[(R[:, 6] >= 4.5) & (R[:, 6] < 8.5) & (R[:, 3] < 2)]
    selected = None
    if compact:
        selected = pd.read_csv(physics[1] / "projected.csv.gz")
        R = selected[["row", "field", "h", "cat", "weight", "age", "z"]].values
    row = R[:, 0].astype(int)
    m = n["match"][row]
    dt = R[:, 5]

    def mix(z):
        return np.maximum(0, 1 - abs(np.interp(z, g["feh"], np.arange(7))[:, None] - np.arange(7)))

    def coordinate(x, grid):
        u = np.interp(x, grid, np.arange(len(grid)))
        i = np.minimum(u.astype(int), len(grid) - 2)
        return i, u - i

    cuts = np.repeat(np.arange(len(s["interval"])), s["interval"][:, 5].astype(int))
    mass = np.zeros_like(s["interval"])
    np.add.at(mass, cuts, mix(s["stars"][:, 0]) * s["stars"][:, 1, None])
    i, p = coordinate(np.log(dt), np.log(age))
    young = np.zeros((len(row), len(bb)))
    for j in np.unique(i):
        q = i == j
        young[q] = mass[row[q]] @ Y[:, j] + (mass[row[q]] * p[q, None]) @ (Y[:, j + 1] - Y[:, j])
    # Sum stellar cohorts at each descendant with a sparse transfer matrix.
    epoch = n["epoch"]
    birth = n["times"][epoch]
    origins, typ = np.unique(np.c_[birth, np.minimum(n["start"], birth)], axis=0, return_inverse=True)
    typ = typ.ravel()
    fieldmass = mix(n["metal"] / n["gc"]) * b[:, 3, None]
    cap = np.clip((n["target"] - b[:, 0]) / np.maximum(b[:, 1] + b[:, 2], 1.0e-30), 0, 1)
    old = np.zeros_like(young)
    field = np.zeros_like(young)
    link = np.arange(len(epoch))
    mesh = np.unique(np.r_[0, age, np.geomspace(age[0], age[-1], 3000)])
    at = interp1d(np.log(age), Y.transpose(1, 0, 2), axis=0)

    def single(t):
        return at(np.log(np.clip(t, age[0], age[-1])))

    integral = interp1d(mesh, cumulative_trapezoid(single(mesh), mesh, axis=0, initial=0), axis=0)
    grid = np.linspace(0, 0.003, 7)
    l, r = coordinate(dt, grid)
    for k, t in enumerate(n["times"]):
        active = np.flatnonzero((link >= 0) & (epoch[link] == k))
        ix = np.flatnonzero(epoch[m] == k)
        if len(ix):

            def matrix(ids, M):
                return csr_matrix(
                    (
                        M[ids].ravel(),
                        (np.repeat(link[ids], 7), (7 * typ[ids, None] + np.arange(7)).ravel()),
                    ),
                    shape=(len(epoch), len(origins) * 7),
                )[m[ix]]

            A = matrix(active[epoch[active] < k], n["mass"])
            B = matrix(active, fieldmass)
            for j, delay in enumerate(grid):
                wt = np.maximum(0, 1 - abs(l[ix] + r[ix] - j))
                use = np.flatnonzero(wt > 0)
                if not len(use):
                    continue
                lo, hi = np.maximum(t + delay - origins, 0).T
                one = single(lo)
                avg = np.divide(
                    integral(hi) - integral(lo),
                    (hi - lo)[:, None, None],
                    out=one.copy(),
                    where=(hi > lo)[:, None, None],
                )
                old[ix[use]] += (A[use] @ one.reshape(-1, len(bb))) * wt[use, None]
                field[ix[use]] += (B[use] @ avg.reshape(-1, len(bb))) * wt[use, None]
        link[active] = n["link"][link[active]]
    field *= cap[m, None]
    stars = young + old
    total = stars + s["interval"][row, 3, None] * bb
    full = total + field
    if selected is not None:
        d, out = physics
        grid = dict(np.load(d / "grids.npz"))
        v = selected.model.values.astype(int)
        ng = grid["spec"]
        neb = np.zeros_like(stars)
        for j in np.unique(i):
            q = i == j
            neb[q] = mass[row[q]] @ ng[:, j] + (mass[row[q]] * p[q, None]) @ (ng[:, j + 1] - ng[:, j])
        yc = np.where(v[:, None] >= 4, grid["sms"], bb) * s["interval"][row, 3, None]
        tau = np.load(out / "tau.npy")[row] * (v & 1)
        k = np.interp(np.r_[wave, 4050, 3670], grid["dw"], grid["k"])
        Y = (stars + field * R[:, 1, None] + yc + neb * ((v & 2) > 0)[:, None]) * np.exp(
            -tau[:, None] * k
        )

        def sl(lo, hi):
            ok = (wave >= lo) & (wave <= hi)
            x = np.log(wave[ok])
            x -= x.mean()
            return np.log(Y[:, : len(wave)][:, ok]) @ x / (x @ x) - 2

        selected["uv"] = sl(1500, 2500)
        selected["opt"] = sl(4000, 7000)
        selected["A1600"] = tau * 2.5 / np.log(10)
        selected["Bwin"] = Y[:, -2] / Y[:, -1]
        selected["B4050"] = Y[:, wave.searchsorted(4050)] / Y[:, wave.searchsorted(3600)]
        selected["M1450"] = -2.5 * np.log10(Y[:, wave.searchsorted(1450)])
        selected["weight_volume"] = selected.weight * np.diff(a["vb"])[R[:, 2].astype(int)]
        selected.to_csv(out / "selected.csv.gz", index=False)
        return
    check = np.where(R[:, 1, None] == 0, total, full)[:, np.searchsorted(wave, [1450, 5100])]
    print("Maximum fractional residual", np.max(abs(check / R[:, 7:9] - 1)), flush=True)
    np.testing.assert_allclose(check, R[:, 7:9], rtol=1.0e-7)
    weights = R[:, 4] * np.diff(a["vb"])[R[:, 2].astype(int)]
    if physics is not None:
        return matched_physics(
            root, *physics, R, bb, stars, field, s, row, mass, age, i, p, weights, wave
        )
    sel = (R[:, 1] == 0) & (R[:, 3] == 0)
    # Record separately selected control and the matched field addition.
    w0 = weights[sel]

    def quant(y, w):
        j = np.argsort(y)
        return np.interp([0.16, 0.5, 0.84], np.cumsum(w[j]) / w.sum(), y[j])

    rows = []
    summary = []

    def slope(f, lo, hi):
        ok = (wave >= lo) & (wave <= hi)
        x = np.log(wave[ok])
        x -= x.mean()
        return np.log(f[:, : len(wave)][:, ok]) @ x / (x @ x) - 2

    for name, F, mask in [
        ("young", young, sel),
        ("clusters", stars, sel),
        ("EMS", total, sel),
        ("matched_field", full, sel),
        ("field", full, (R[:, 1] == 1) & (R[:, 3] == 0)),
        ("detected", full, (R[:, 1] == 1) & (R[:, 3] == 1)),
        ("single_candidate", total, (R[:, 1] == 0) & (R[:, 3] == 1)),
    ]:
        y = F[mask]
        wt = weights[mask]
        u, v = slope(y, 1500, 2500), slope(y, 4000, 7000)

        def val(x):
            return y[:, wave.searchsorted(x)]

        cols = dict(
            uv=u,
            opt=v,
            B4050=val(4050) / val(3600),
            B4200=val(4200) / val(3500),
            Bwindow=y[:, -2] / y[:, -1],
            red=val(5100) / val(1450),
        )
        for key, values in cols.items():
            summary.append(
                [
                    name,
                    key,
                    *quant(values, wt),
                    values.min(),
                    values.max(),
                    np.average((u > -2.8) & (u < -0.37) & (v > 0), weights=wt),
                ]
            )
        rows.append(np.column_stack([quant(z, wt) for z in (y[:, : len(wave)] / val(1450)[:, None]).T]))
        if name in ("EMS", "field", "detected", "single_candidate"):
            pd.DataFrame(dict(row=row[mask], z=R[mask, 6], weight=wt / wt.sum(), **cols)).to_csv(
                dest / (name + ".csv.gz"), index=False, float_format="%.9g"
            )
    pd.DataFrame(summary, columns="model key p16 median p84 min max V_fraction".split()).to_csv(
        dest / "stats.csv", index=False
    )
    np.savez_compressed(dest / "sed.npz", wave=wave, sed=rows, bb=bb)
    # Expected projected energy inside 30 pc for isotropically oriented point sources.
    em = rad["em"]
    prob = 1 - np.sqrt(np.maximum(0, 1 - (30 / np.maximum(rad["r"], 1.0e-20)) ** 2))
    one = np.zeros(len(s["interval"]))
    np.maximum.at(one, cuts, em)
    aperture = np.bincount(cuts, weights=prob * em)
    combined = np.bincount(cuts, weights=em)
    np.testing.assert_allclose(combined, s["interval"][:, 3])
    pd.DataFrame(
        [
            [
                name,
                *quant(v[row[sel]] * 1.2570693440780086e38, w0),
                v[row[sel]].max() * 1.2570693440780086e38,
                v.max() * 1.2570693440780086e38,
            ]
            for name, v in [("single", one), ("30pc", aperture), ("host", combined)]
        ],
        columns="component p16 median p84 maximum archive_max".split(),
    ).to_csv(dest / "lum.csv", index=False)
    # Band-space comparison, using the same filters for model and MIDIS.
    data = []
    for control in (0, 1):
        keep = (R[:, 1] == control) & (R[:, 3] == 0) & (R[:, 6] > 6)
        data.append(
            np.c_[R[keep, 6], weights[keep] / weights[keep].sum(), R[keep, 9:] / R[keep, 10, None]]
        )
    np.savez_compressed(dest / "bands.npz", main=data[0], control=data[1])


def physics_grid(root, d, grids):
    """Convert Martins A2 and BAGPIPES Cloudy 25 spectra to common AB units."""
    from astropy.io import fits
    from dust_extinction.averages import G03_SMCBar
    from scipy.interpolate import interp1d
    from astropy import units as unit
    import xml.etree.ElementTree as ET

    g = dict(np.load(root / "extended.npz"))
    w = np.load(root / "wave.npy")
    c = 2.99792458e18
    zero = 4 * np.pi * (3.0856775814913673e19) ** 2 * 10 ** (-0.4 * 48.6)
    bol = 1.2570693440780086e38
    u, f = np.loadtxt(d / "A2.dat").T
    a2 = np.interp(w, u, f, left=0, right=0)
    raw = np.trapezoid(a2, w)
    a2 *= bol / raw
    assert abs(np.trapezoid(a2, w) / bol - 1) < 1e-10
    a2 *= w * w / c / zero
    ages = g["age"][g["age"] < 0.0033]
    with fits.open(grids / "bc03_miles_stellar_grids.fits") as h:
        X = np.stack([a.data[1 : len(ages) + 1] for a in h[1:8]])
    X *= (g["ssp"][0, :, : len(ages), 0] / interp1d(w, X * w**2)(1450))[..., None] * zero * c
    ion = w <= 911.8
    Q = np.trapezoid(X[:, :, ion] * w[ion] / (6.62607015e-27 * c), w[ion], axis=-1)
    E = np.trapezoid(X[:, :, ion], w[ion], axis=-1)

    def read(kind):
        return fits.open(next(grids.glob("bc03_miles_nebular_" + kind + "*fits")))

    U = np.log10(2.8e7 / 2.99792458e10) - 1.3 * np.log10(0.02 * 10 ** g["feh"] / 0.012)
    cont = []
    lines = []
    with read("line") as L, read("cont") as C:
        wl = L[1].data[0, 1:]
        np.testing.assert_allclose(C[1].data[0, 1:], w)
        ag = L[1].data[1:, 0] / 1e9
        for j, q in enumerate(U):

            def lookup(h):
                raw = np.stack([x.data[1:, 1:] for x in h[1 + j :: 7]])
                val = interp1d(np.arange(-4, 0.1, 0.5), raw, axis=0)(np.clip(q, -4, 0))
                return interp1d(np.log(ag), val, axis=0)(np.log(np.maximum(ages, ag[0])))

            l = lookup(L)
            t = lookup(C)
            # Photon budget times age-specific mean ionizing energy. No escaped LyC.
            fac = Q[j] * (E[j] / Q[j]) / (np.trapezoid(t, w, axis=1) + l.sum(1))
            cont.append(t * fac[:, None])
            lines.append(l * fac[:, None])
    cont = np.array(cont)
    lines = np.array(lines)
    np.testing.assert_allclose(np.trapezoid(cont, w, axis=2) + lines.sum(2), E)
    pd.DataFrame(
        dict(
            feh=np.repeat(g["feh"], len(ages)),
            age_Myr=np.tile(ages * 1000, 7),
            logU=np.repeat(U, len(ages)),
            QH=Q.ravel(),
            Lion=E.ravel(),
            Halpha=lines[:, :, np.argmin(abs(wl - 6563))].ravel(),
        )
    ).to_csv(d / "ion.csv", index=False)
    cont *= w * w / c / zero
    F = np.vstack([a2, cont.reshape(-1, len(w))])
    z = g["zs"]
    z = z[z <= 8.6]
    bands = np.empty((len(z), len(F), 8))
    bands[:, :, :2] = interp1d(w, F)([1450, 5100])
    lines = lines.reshape(-1, len(wl))
    for k, b in enumerate([115, 150, 200, 277, 356, 444]):
        tab = ET.parse(LRD / "filters" / f"{b}.xml").findall(".//{*}TR")
        lam, T = np.array([[float(x.text) for x in r[:2]] for r in tab]).T
        for j, v in enumerate(z):
            i, r = np.searchsorted(w, [lam.min() / (1 + v), lam.max() / (1 + v)])
            x = w[i:r]
            wt = np.interp(x * (1 + v), lam, T) * np.gradient(x) / x
            den = wt.sum()
            wt[x < 1216] = 0
            bands[j, :, k + 2] = F[:, i:r] @ (wt / den)
            # Line flux integrated against photon response; keep Ly-alpha at the edge.
            bands[j, 1:, k + 2] += lines @ (
                np.interp(wl * (1 + v), lam, T, left=0, right=0) * wl * (wl >= 1215.66) / c / zero / den
            )
    smc = G03_SMCBar()
    dw = np.arange(1000.0, 14001.0)
    k = smc(dw * unit.AA) / smc(1600 * unit.AA)
    wave = np.load(PROJECT_ROOT / "data/diagnostics/sed.npz")["wave"]

    def sample(lo, hi):
        x = np.arange(lo, hi + 1.0)
        return np.trapezoid(interp1d(w, F)(x) / x, x) / np.log(hi / lo)

    spec = np.c_[interp1d(w, F)(wave), sample(4000, 4100), sample(3620, 3720)]
    np.savez_compressed(
        d / "grids.npz",
        wave=wave,
        neb=bands[:, 1:].reshape(len(z), 7, len(ages), 8),
        a2=bands[:, 0],
        spec=spec[1:].reshape(7, len(ages), -1),
        sms=spec[0],
        dw=dw,
        k=k,
        ages=ages,
        raw=raw,
        wl=wl,
    )
    print(
        "A2 L/Ltarget before normalization",
        raw / 3.828e42,
        "B4050",
        spec[0, wave.searchsorted(4050)] / spec[0, wave.searchsorted(3600)],
        "logU",
        U,
    )


def matched_physics(root, d, out, R, bb, stars, field, s, row, mass, age, i, p, weights, wave):
    """Hold the original faint sample fixed for paired continuum tests."""
    grid = dict(np.load(d / "grids.npz"))
    np.testing.assert_array_equal(grid["wave"], wave)
    tau = np.load(out / "tau.npy")[row]
    law = np.interp(np.r_[wave, 4050, 3670], grid["dw"], grid["k"])
    masks = [(R[:, 1] == fld) & (R[:, 3] == 0) for fld in (0, 1)]
    em = s["interval"][row, 3, None]
    ng = grid["spec"]
    neb = np.zeros_like(stars)
    for j in np.unique(i):
        q = i == j
        neb[q] = mass[row[q]] @ ng[:, j] + (mass[row[q]] * p[q, None]) @ (ng[:, j + 1] - ng[:, j])

    def slope(f, lo, hi):
        ok = (wave >= lo) & (wave <= hi)
        x = np.log(wave[ok])
        x -= x.mean()
        return np.log(f[:, : len(wave)][:, ok]) @ x / (x @ x) - 2

    stats = []
    sed = []
    points = []

    def quant(x, w):
        j = np.argsort(x)
        return np.interp([0.16, 0.5, 0.84], np.cumsum(w[j]) / w.sum(), x[j])

    def coord(x, g):
        z = np.interp(x, g, np.arange(len(g)))
        k = np.minimum(z.astype(int), len(g) - 2)
        return k, z - k

    zs = np.load(root / "extended.npz")["zs"]
    z = R[:, 6]
    iz, v = coord(z, zs)
    B5000 = np.load(d / "EMS_grid.npz")["bb"][:, 2]

    def at(arr):
        return arr[iz] * (1 - v[:, None]) + arr[iz + 1] * v[:, None]

    diff = em * at(grid["a2"] - B5000[: len(grid["a2"])])
    linebands = np.zeros_like(diff)
    for lo in range(0, len(row), 4000):
        sl = slice(lo, lo + 4000)
        g = grid["neb"]
        for h, vv in enumerate([1 - v[sl], v[sl]]):
            for l, pp in enumerate([1 - p[sl], p[sl]]):
                linebands[sl] += (
                    np.einsum("ij,ijk->ik", mass[row[sl]], g[iz[sl] + h, :, i[sl] + l, :])
                    * (vv * pp)[:, None]
                )
    bandlaw = np.interp(
        np.c_[
            np.full(len(z), 1450),
            np.full(len(z), 5100),
            np.array([11540, 15010, 19890, 27620, 35680, 44040]) / (1 + z[:, None]),
        ],
        grid["dw"],
        grid["k"],
    )
    for fld, mask in enumerate(masks):
        wt = weights[mask]
        for model in range(8):
            y = stars[mask] + fld * field[mask] + em[mask] * (grid["sms"] if model >= 4 else bb)
            flux = R[mask, 7:].copy()
            if model >= 4:
                flux += diff[mask]
            if model & 2:
                y += neb[mask]
                flux += linebands[mask]
            if model & 1:
                y *= np.exp(-tau[mask, None] * law)
                flux *= np.exp(-tau[mask, None] * bandlaw[mask])

            def val(x):
                return y[:, wave.searchsorted(x)]

            np.testing.assert_allclose(y[:, np.searchsorted(wave, [1450, 5100])], flux[:, :2], rtol=2e-7)
            u, b = slope(y, 1500, 2500), slope(y, 4000, 7000)
            red = val(5100) / val(1450)
            C = -2.5 * np.log10(flux[:, 5] / flux[:, 7])
            delta = -2.5 * np.log10(flux[:, 7] / R[mask, 14])
            cols = dict(
                uv=u,
                opt=b,
                B4050=val(4050) / val(3600),
                B4200=val(4200) / val(3500),
                Bwin=y[:, -2] / y[:, -1],
                red=red,
                C=C,
                dm444=delta,
                A1600=tau[mask] * 2.5 / np.log(10) * (model & 1),
            )
            for key, x in cols.items():
                stats.append(
                    [
                        fld,
                        model,
                        key,
                        *quant(x, wt),
                        x.min(),
                        x.max(),
                        np.average((u > -2.8) & (u < -0.37) & (b > 0), weights=wt),
                    ]
                )
            sed.append(np.array([quant(t, wt) for t in (y[:, : len(wave)] / val(1450)[:, None]).T]))
            high = z[mask] > 6
            points.append(
                np.array([quant(t[high], wt[high]) for t in (flux[:, 2:] / flux[:, 3, None]).T])
            )
    np.savez_compressed(
        out / "matched.npz",
        wave=wave,
        sed=np.array(sed).reshape(2, 8, len(wave), 3),
        bands=np.array(points).reshape(2, 8, 6, 3),
    )
    pd.DataFrame(stats, columns="field model key p16 median p84 min max V_fraction".split()).to_csv(
        out / "matched.csv", index=False
    )


def physics_selection(root, d, out):
    import subprocess, ctypes

    with TemporaryDirectory() as tmp:
        so = Path(tmp) / "measure.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                "-fopenmp",
                str(d / "selection.cpp"),
                "-o",
                str(so),
            ],
            check=True,
        )
        measure = ctypes.CDLL(str(so)).measure
    measure.argtypes = [ctypes.c_int] * 2 + [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ] * 10
    measure.restype = None
    n = dict(np.load(root / "nodes.npz"))
    intervals = dict(np.load(root / "intervals.npz"))
    data = dict(np.load(root / "extended.npz"))
    grid = dict(np.load(d / "grids.npz"))
    bb = np.load(d / "EMS_grid.npz")["bb"][:, 2]
    light = np.load(out / "old.npy", mmap_mode="r")
    budget = np.load(root / "budget.npz")["budget"]
    M = np.maximum(n["target"], budget[:, 0])[n["match"]]
    tau_d = np.log1p((M / 10**9.15) ** 0.97 / 1.7)
    np.save(out / "tau.npy", tau_d)
    ns = 256
    V = np.array([(35 / 0.6774) ** 3, (75 / 0.6774) ** 3])
    z = np.linspace(0, 16, 160001)
    D = cumulative_trapezoid(299792.458 / 67.97 / np.sqrt(0.307 * (1 + z) ** 3 + 0.693), z, initial=0)
    vol = D**3
    tau = 2 * 3.0856775814913673e19 / (3 * 67.97 * np.sqrt(0.693) * 365.25 * 86400 * 1e9)
    time = tau * np.arcsinh(np.sqrt(0.693 / 0.307) / (1 + z) ** 1.5)

    def vv(x):
        return np.interp(x, time[::-1], vol[::-1])

    def zz(x):
        return np.interp(x, time[::-1], z[::-1])

    edges = np.arange(4, 12.01, 0.5)
    s, host, stars = [intervals[k] for k in ("interval", "tree", "stars")]
    age, feh, zs, ssp, _legacy = [data[x] for x in ["age", "feh", "zs", "ssp", "bb"]]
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

    vb = np.interp(edges, z, vol)
    records = []
    sums = np.zeros((16, 2, 8, 9))
    piv = np.array([11540, 15010, 19890, 27620, 35680, 44040])
    for key, (birth, start, end) in enumerate(times):
        if zz(end) > 8.5 or zz(start) < 4.5:
            continue
        te = np.linspace(start, end, ns + 1)
        dt = (te[:-1] + te[1:]) / 2 - birth
        rz = zz(dt + birth)
        v = vv(te)
        weights = np.maximum(
            0, np.minimum(v[:-1, None], vb[1:]) - np.maximum(v[1:, None], vb[:-1])
        ) / np.diff(vb)
        ia, fa = interp(np.log(dt), np.log(age))
        iz, fz = interp(rz, zs)
        iz = np.minimum(iz, len(grid["a2"]) - 2)

        def agez(arr):
            return sum(
                arr[iz + i, ia + j] * (u * p)[:, None, None]
                for i, u in enumerate([1 - fz, fz])
                for j, p in enumerate([1 - fa, fa])
            )

        star = agez(ssp)
        neb = agez(grid["neb"].transpose(0, 2, 1, 3))
        cool = np.hstack([x[iz] * (1 - fz[:, None]) + x[iz + 1] * fz[:, None] for x in [bb, grid["a2"]]])
        law = np.interp(
            np.c_[np.full(ns, 1450), np.full(ns, 5100), piv[None, :] / (1 + rz[:, None])],
            grid["dw"],
            grid["k"],
        )
        dm = 25 + 5 * np.log10(np.interp(rz, z, D) * (1 + rz)) - 2.5 * np.log10(1 + rz)
        rows = order[ind[key] : ind[key + 1]]
        for h in np.flatnonzero(weights.sum(axis=0)):
            clock = np.c_[weights[:, h], dt / 0.0005, 10 ** (-0.4 * (27.7 - dm)), np.arange(ns)]
            use = clock[:, 0] > 0
            r = np.zeros((len(rows), 2, 8, 9))
            measure(
                len(rows),
                int(use.sum()),
                *[
                    np.ascontiguousarray(t, dtype=float)
                    for t in [
                        mass[rows],
                        light[rows],
                        s[rows, 3],
                        tau_d[rows],
                        star[use],
                        neb[use],
                        cool[use],
                        law[use],
                        clock[use],
                        r,
                    ]
                ],
            )
            r /= V[(host[rows] >= 5568).astype(int), None, None, None]
            sums[h] += r.sum(0)
            for cat, (j, k) in enumerate([(0, 3), (2, 4), (7, 8)]):
                ii, fld, model = np.nonzero(r[:, :, :, j])
                if not len(ii):
                    continue
                ww = r[ii, fld, model, j]
                step = np.rint(r[ii, fld, model, k] / ww).astype(int)
                records.append(
                    np.c_[
                        rows[ii],
                        fld,
                        model,
                        np.full_like(ii, h),
                        np.full_like(ii, cat),
                        ww,
                        dt[step],
                        rz[step],
                    ]
                )
    R = np.vstack(records)
    np.savez_compressed(out / "selection.npz", rec=R, sums=sums, vb=vb)
    print("selection records", R.shape, flush=True)


def physics_project(root, d, out):
    """Reuse the 128 original directions for known sources and extend for new ones."""
    data = dict(np.load(root / "extended.npz"))
    n = dict(np.load(root / "nodes.npz"))
    intervals = dict(np.load(root / "intervals.npz"))
    rads = dict(np.load(root / "radii.npz"))
    scales = np.load(root / "re.npy")
    light = np.load(out / "old.npy", mmap_mode="r")
    cache = dict(np.load(out / "selection.npz"))
    grid = dict(np.load(d / "grids.npz"))
    data["bb"] = np.load(d / "EMS_grid.npz")["bb"][:, 2]
    rec = cache["rec"]
    from scipy.special import gammainc, gammaincinv, chndtr
    from scipy.integrate import cumulative_trapezoid

    s = intervals["interval"]
    cuts = np.r_[0, np.cumsum(s[:, 5].astype(int))]
    match = n["match"]
    zgrid = np.arange(0, 13, 0.0001)
    da = cumulative_trapezoid(
        299792.458 / 67.97 / np.sqrt(0.307 * (1 + zgrid) ** 3 + 0.693), zgrid, initial=0
    ) / (1 + zgrid)
    # Gaussian PSF and offset point-source enclosed energy, aperture diameters 0.2/0.4 arcsec.
    off = np.linspace(0, 1.5, 6001)
    sigma = 0.145 / np.sqrt(8 * np.log(2))
    psf = np.array(
        [chndtr(np.full_like(off, (r / sigma) ** 2), 2.0, (off / sigma) ** 2) for r in [0.1, 0.2]]
    )
    shape = 4.4
    bn = gammaincinv(shape, 0.5)
    profile = (gammaincinv(shape, (np.arange(2048) + 0.5) / 2048) / bn) ** 2.2
    scale = np.geomspace(1.0e-6, 100, 2000)
    smooth = np.array([np.interp(scale[:, None] * profile, off, u).mean(1) for u in psf])

    def interp(x, g):
        y = np.interp(x, g, np.arange(len(g)))
        i = np.minimum(y.astype(int), len(g) - 2)
        return i, y - i

    R = rec[rec[:, 4] > 0]
    row = R[:, 0].astype(int)
    model = R[:, 2].astype(int)

    def expand(rows):
        count = np.diff(cuts)[rows]
        j = np.repeat(np.arange(len(rows)), count)
        ii = np.arange(len(j)) + np.repeat(cuts[rows] - np.r_[0, np.cumsum(count)[:-1]], count)
        return j, ii, intervals["tree"][rows[j]].astype(np.int64) * 10000000 + rads["id"][ii]

    idx, ii, key = expand(row)
    legacy = np.load(root / "project1.npz")
    older = np.unique(expand(legacy["records"][:, 0].astype(int))[2])
    extra = np.setdiff1d(key, older)
    allkeys = np.r_[older, extra]
    order = np.argsort(allkeys)
    inverse = order[np.searchsorted(allkeys[order], key)]
    re = scales[match[row]]
    assert np.all(np.isfinite(re))
    dt, z = R[:, 6:8].T
    i, t = interp(dt, np.linspace(0, 0.003, 7))

    def ext(j):
        return light[row, j, i, 7] * (1 - t) + light[row, j, i + 1, 7] * t

    galaxy = ext(0) + ext(1) * R[:, 1]
    a, b = interp(intervals["stars"][ii, 0], data["feh"])
    i, t = interp(np.log(dt), np.log(data["age"]))
    j, v = interp(z, data["zs"])

    def spec(S):
        return sum(
            S[j + h, :, i + k, 7] * (p * q)[:, None]
            for h, p in enumerate([1 - v, v])
            for k, q in enumerate([1 - t, t])
        )

    star = spec(data["ssp"]) + spec(grid["neb"]) * ((model & 2) > 0)[:, None]

    def cool(x):
        return x[j, 7] * (1 - v) + x[j + 1, 7] * v

    em = np.where(model >= 4, cool(grid["a2"]), cool(data["bb"]))
    flux = (star[idx, a] * (1 - b) + star[idx, a + 1] * b) * intervals["stars"][ii, 1] + em[idx] * rads[
        "em"
    ][ii]
    # The common screen cancels in a same-filter aperture ratio.
    pc = np.interp(z, zgrid, da) * 1.0e6 / 206265
    smoothflux = np.array([np.interp(re / pc, scale, y) * galaxy for y in smooth])
    rng = np.random.default_rng(1212)
    rngnew = np.random.default_rng(1213)
    prob = np.zeros(len(row))
    for _ in range(128):
        mu = np.r_[rng.random(len(older)), rngnew.random(len(extra))][inverse]
        theta = rads["r"][ii] * np.sqrt(1 - mu**2) / pc[idx]
        a1, a2 = smoothflux + np.array(
            [np.bincount(idx, weights=flux * np.interp(theta, off, x), minlength=len(row)) for x in psf]
        )
        prob += ((a1 > 0) & (a2 < 1.7 * a1)) / 128.0
    table = pd.DataFrame(R, columns="row field model h cat weight age z".split())
    table["tree"] = intervals["tree"][row]
    table["compact"] = prob
    table.to_csv(out / "projected.csv.gz", index=False)
    results = []
    bins = [(i, 1) for i in range(1, 9)] + [(1, 4), (5, 4)]
    dv = np.diff(cache["vb"])
    for h, length in bins:
        dur = dv[h : h + length]
        agg = np.average(cache["sums"][h : h + length], axis=0, weights=dur)
        for fld in range(2):
            for m in range(8):
                for cat, j in [(1, 0), (2, 5)]:
                    ok = (
                        (R[:, 1] == fld)
                        & (model == m)
                        & (R[:, 4] == cat)
                        & (R[:, 3] >= h)
                        & (R[:, 3] < h + length)
                    )
                    weights = R[ok, 5] * dv[R[ok, 3].astype(int)] / dur.sum()
                    w = weights * prob[ok]
                    uv, colour, depth = agg[fld, m, j : j + 3]
                    np.testing.assert_allclose(weights.sum(), depth, atol=1e-16)
                    tree = intervals["tree"][row[ok]]
                    results.append(
                        [
                            fld,
                            m,
                            ["", "faint", "bright"][cat],
                            4 + h / 2,
                            4 + (h + length) / 2,
                            uv,
                            colour,
                            depth,
                            w.sum(),
                            len(np.unique(tree)),
                            len(np.unique(tree[w > 0])),
                        ]
                    )
    result = pd.DataFrame(
        results, columns="field model sample zlo zhi uv colour flux compact trees compact_trees".split()
    )
    base = pd.read_csv(PROJECT_ROOT / "data/diagnostics/density.csv")
    for x in result[result.model == 0].itertuples():
        a = base[
            (base.model.str.contains("field") == bool(x.field))
            & (base["sample"] == x.sample)
            & (base.zlo == x.zlo)
            & (base.zhi == x.zhi)
        ].iloc[0]
        np.testing.assert_allclose(
            [x.uv, x.colour, x.flux, x.compact], [a.uv, a.colour, a.flux, a.compact], atol=1e-15
        )
    result.to_csv(out / "density.csv", index=False)


def physics_run(args):
    root = args.input_dir or Path("input")
    Boost = args.ems_boost
    if Boost is None:
        Boost = 10 if (DATA_ROOT / "x10").is_dir() and not args.recompute else 1
    if Boost == 10 and args.recompute:
        raise ValueError("Use the archived 10x photometry. --recompute supports only the 1x experiment.")
    d = DATA_ROOT / ("x10" if Boost == 10 else "physics")
    out = args.plot_dir or Path("LRD_EMS10" if Boost == 10 else "LRD_sequence")
    out.mkdir(parents=True, exist_ok=True)
    if args.recompute:
        if not args.ssp_fits:
            raise ValueError("Supply --ssp-fits with the BAGPIPES stellar grid path")
        physics_grid(root, d, args.ssp_fits.parent)
        n = dict(np.load(root / "nodes.npz"))
        g = dict(np.load(root / "extended.npz"))
        light, b = population_light(n, g, np.linspace(0, 0.003, 7))
        np.testing.assert_allclose(b, np.load(root / "budget.npz")["budget"], rtol=1e-7, atol=0.001)
        mask_field(n, b, light, True)
        np.save(out / "old.npy", light)
        del n, g, light, b
        physics_selection(root, d, out)
        physics_project(root, d, out)
        for compact in (False, True):
            diagnostic_rebuild(root, args.ssp_fits, None, (d, out), compact)
    else:
        for name in ["matched.npz", "matched.csv", "selected.csv.gz", "density.csv"]:
            if (out / name).resolve() != (d / name).resolve():
                shutil.copyfile(d / name, out / name)
    lrd_sequence(out, Boost=Boost)


def LuminosityFunctions(*, out):
    """Compute both LFs from the same compact BB + nebular + dust sample."""
    from scipy.stats import chi2

    folder = DATA_ROOT / "lf"
    sources = pd.read_csv(folder / "LFinput.csv.gz")
    observed = pd.read_csv(folder / "K24_LF.csv")
    published = pd.read_csv(DATA_ROOT / "lrd/obs.csv").query("survey=='Kokorev24' and type=='UV'")
    volumes = np.loadtxt(folder / "volume.txt")
    assert (sources.model.eq(3) & sources.field.eq(0)).all()
    np.testing.assert_allclose(sources.M1450, sources.uvCheck, atol=1e-6)
    scale = np.log10(4*np.pi*(3.08567758149e19)**2*3631e-23*2.99792458e18/5100)
    pivots = np.array([27620, 35680, 44040])
    for data in (sources, observed):
        wave = 5100*(1+data.z.to_numpy())
        i = (wave > pivots[1]).astype(int)
        frac = np.log(wave/pivots[i])/np.log(pivots[i+1]/pivots[i])
        mag = data[["m277", "m356", "m444"]].to_numpy()
        j = np.arange(len(i))
        data["proxy"] = scale - .4*((1-frac)*mag[j,i]+frac*mag[j,i+1])
    sources["continuum"] = scale - .4*sources.M5100
    rows = []
    for h, lo in [(1,4.5),(5,6.5)]:
        dv = volumes[h+4]-volumes[h]
        volume = dv*(np.pi/10800)**2*638.5/3
        group = sources.query("@h <= h < @h + 4").copy()
        group["density"] = group.weight_volume*group.compact/dv
        sample = observed.query("@lo <= z < @lo + 2")
        for x in published[published.zl==lo].itertuples():
            rows.append(["UV",lo,"K24",x.x,1,x.phi,x.low,x.high,x.limit,np.nan])
        for band, edges in [("UV",np.arange(-20.5,-15.5)),("optical",np.arange(42.5,45.5,.5))]:
            width = edges[1]-edges[0]
            if band=="optical":
                counts = np.histogram(sample.proxy,edges)[0]
                assert counts.sum()==len(sample)
                for left,n in zip(edges,counts):
                    err = chi2.ppf([.158655,.841345],[2*n,2*n+2])/(2*volume*width)
                    rows.append([band,lo,"K24",left+width/2,width,n/(volume*width),*err,"",np.nan])
            for boost in [1,3,10]:
                selected = group[group.factor==boost]
                for key in (["M1450"] if band=="UV" else ["proxy","continuum"]):
                    label = f"EMS{boost}" + ("_cont" if key=="continuum" else "")
                    assigned = 0.
                    for left in edges[:-1]:
                        block = selected[(selected[key]>=left)&(selected[key]<left+width)]
                        weights = block.groupby("tree").density.sum()
                        total = weights.sum()
                        assigned += total
                        neff = total**2/(weights@weights) if total else 0.
                        rows.append([band,lo,label,left+width/2,width,total/width,np.nan,np.nan,"",neff])
                    np.testing.assert_allclose(assigned,selected.density.sum(),atol=1e-18)
    table = pd.DataFrame(rows,columns="band zlo series x width phi lower upper limit Neff".split())
    table.to_csv(out/"luminosity_functions.csv",index=False)
    return table


def lrd_sequence(out, *, Boost=1):
    """Render the selected EMS experiment and its matched controls."""
    import fitz
    from matplotlib.font_manager import FontProperties

    d = DATA_ROOT / "diagnostics"
    sed = dict(np.load(out / "matched.npz"))
    base = dict(np.load(d / "sed.npz"))
    np.testing.assert_array_equal(base["wave"], sed["wave"])
    if Boost == 10:
        base["sed"][2, 1] = sed["sed"][0, 0, :, 1]
        np.testing.assert_allclose(sed["sed"][0, 0, np.searchsorted(sed["wave"], 5100), 1], 5.92202, rtol=1.e-5)
    else:
        np.testing.assert_allclose(base["sed"][2, 1], sed["sed"][0, 0, :, 1], rtol=1.0e-7)
    w = sed["wave"]
    stats = pd.read_csv(out / "matched.csv").set_index(["field", "model", "key"])
    densities = pd.read_csv(out / "density.csv").query("sample=='faint'")
    fine = densities.query("zhi-zlo==0.5")
    wide = densities.query("zhi-zlo==2").set_index(["field", "model", "zlo"]).sort_index()
    obs = pd.read_csv(d / "integrated.csv").query("sample=='faint' and survey!='MIDIS'")
    ref = obs.query("survey=='Kokorev24'").set_index("zl")
    pop = pd.read_csv(d / "populations.csv").query("model=='clusters' and zlo>=4.5 and zhi<=8.5")
    lum = pd.read_csv(d / "lum.csv")
    lum[["p16", "median", "p84", "maximum"]] *= Boost
    selected = pd.read_csv(out / "selected.csv.gz").query("cat==1 and compact>0").copy()
    selected["wt"] = selected.weight_volume * selected.compact
    selected["zlo"] = np.where(selected.h < 5, 4.5, 6.5)
    current = selected.query("model==7")
    models = ["BB", "BB + D", "BB + N", "BB + N + D", "A2", "A2 + D", "A2 + N", "A2 + N + D"]
    results = []
    for (field, m, z), r in wide.iterrows():
        t = selected[(selected.field == field) & (selected.model == m) & (selected.zlo == z)]
        weights = t.groupby("tree").wt.sum()
        assert len(weights) == r.compact_trees
        assert r.uv >= r.colour >= r.flux >= r.compact >= 0
        frac = weights / weights.sum()
        row = dict(
            model=models[m],
            field=field,
            zlo=z,
            zhi=z + 2,
            active=pop.query("zlo==@z and zhi-zlo==2").hosts.item(),
            uv=r.uv,
            colour=r.colour,
            depth=r.flux,
            compact=r.compact,
            Kokorev=ref.loc[z, "n"],
            trees=int(r.compact_trees),
            top_share=frac.max(),
            effective_trees=1 / (frac @ frac) if len(t) else np.nan,
            shortfall=ref.loc[z, "n"] / r.compact if r.compact else np.nan,
        )
        if len(t):
            for key in ("uv", "opt", "B4050", "A1600"):
                s = t.sort_values(key)
                row["median_" + key] = np.interp(0.5, s.wt.cumsum() / s.wt.sum(), s[key])
            row["max_opt"] = t.opt.max()
        results.append(row)
    report = pd.DataFrame(results)
    report.to_csv(out / "selection_summary.csv", index=False)
    final = report[report.model == models[7]].sort_values(["field", "zlo"])
    ratio = (final.uv / final.Kokorev).to_numpy()
    gap = final.shortfall.to_numpy()
    def caption(original, updated):
        return updated if Boost == 10 else original
    if len(final) != 4 or final.max_opt.max() >= 0:
        raise ValueError("The frozen analysis has changed. Review the interpretation before publishing.")
    ink = "#152F48"
    blue = "#2466B0"
    teal = "#008573"
    amber = "#C75122"
    violet = "#804B99"
    grey = "#596F81"
    pal = [blue, "#6290B8", "#658581", "#528071", amber, violet, teal, ink]
    # A portable CJK typeface, subset by the PDF backend.
    with TemporaryDirectory() as fonts, mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9CADBB",
            "axes.labelcolor": ink,
            "text.color": ink,
            "axes.titlepad": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 9.3,
            "legend.frameon": False,
            "xtick.color": ink,
            "ytick.color": ink,
        }
    ):
        path = Path(fonts) / "cjk.ttf"
        path.write_bytes(fitz.Font("cjk").buffer)
        zh = FontProperties(fname=str(path))
        titles = []

        def page(topic, title, sub, n=2):
            titles.append(title)
            f, axes = plt.subplots(1, n, figsize=(12, 6.7), squeeze=False)
            f.subplots_adjust(left=0.095, right=0.962, top=0.734, bottom=0.263, wspace=0.32)
            f.text(
                0.053,
                0.93,
                f"GC–BH     /     LITTLE RED DOTS         {Boost}× EMS                       {topic}",
                weight="bold",
                color=teal,
                fontsize=10,
            )
            f.text(0.945, 0.93, f"{len(titles):02d}    /    {11 if Boost == 10 else 7:02d}", ha="right", weight="bold", fontsize=10)
            f.text(0.051, 0.853, title, fontproperties=zh, fontsize=20)
            f.text(0.053, 0.799, sub, fontproperties=zh, fontsize=11.4, color=grey)
            for ax in axes.flat:
                ax.set_axisbelow(True)
                ax.grid(axis="y", lw=0.65, color="#DFE7ED")
            return (f, *axes.flat)

        def finish(msg, notes, source):
            fig.add_artist(
                Line2D(
                    [0.053, 0.946], [0.182, 0.182], color="#C5D4DB", lw=0.8, transform=fig.transFigure
                )
            )
            fig.text(0.053, 0.130, msg, fontproperties=zh, fontsize=12.5, color=teal)
            fig.text(0.053, 0.083, notes, fontproperties=zh, fontsize=10.6)
            fig.text(0.053, 0.033, source, fontsize=8.6, color=grey)
            pdf.savefig(fig)
            plt.close(fig)

        def comparison(ax):
            for x in obs.itertuples():
                k = x.survey == "Kokorev24"
                ax.errorbar(
                    x.zl + 1,
                    x.n,
                    xerr=1,
                    yerr=[[x.n - x.low], [x.high - x.n]],
                    fmt="o" if k else "s",
                    mec=ink,
                    mfc=ink if k else "white",
                    color=ink,
                    ms=6,
                    capsize=3,
                    lw=1.1,
                    label=("Kokorev+24" if k else "Kocevski+25") if x.zl == 4.5 else None,
                )

        def evolution(ax, fld, stage, c, label):
            t = fine[(fine.field == fld) & (fine.model == 7)].sort_values("zlo")
            ax.plot(
                t.zlo + 0.25,
                t[stage].where(t[stage] > 0),
                marker="o" if not fld else "s",
                ms=5,
                lw=2,
                c=c,
                label=label,
            )

        def interval(ax, y, x, c):
            ax.plot([x.p16, x.p84], [y, y], lw=3, c=c, solid_capstyle="round")
            ax.plot(x["median"], y, "o", c=c, ms=7, mec="white", mew=0.8)

        with PdfPages(out / "LRD_sequence.pdf", metadata={"Title": "GC–BH | 从星团到小红点"}) as pdf:
            fig, a = page(
                "HOSTS",
                "有足够多的星系能在同一时刻点亮极大质量恒星吗？",
                caption("用 5,807 棵并合树检验一个假说：年轻星团提供小红点的蓝光，极大质量恒星（EMS）提供红光。每个宿主只计一次。", "5,807 棵并合树中，仅把存活碰撞产物的光度提高到 10 倍。寿命仍为 3 Myr，宿主数量和并合历史不变。"),
                1,
            )
            t = pop.query("zhi-zlo==.5")
            a.plot(t.zlo + 0.25, t.hosts, "o--", color=grey, label="All active EMS hosts")
            evolution(a, 0, "uv", blue, "Faint UV hosts")
            evolution(a, 1, "uv", teal, "Faint UV hosts + field")
            comparison(a)
            a.set(
                yscale="log",
                ylim=(3e-6, 0.012),
                xlim=(4.4, 8.6),
                xlabel="Redshift",
                ylabel="Comoving density  [cMpc$^{-3}$]",
            )
            a.legend(loc="lower left", ncol=5, fontsize=8.9, columnspacing=1.15)
            finish(
                f"宿主数量有余量。只要求紫外亮度时，无场星模型的候选数约为观测小红点的 {ratio[0]:.1f} 和 {ratio[1]:.1f} 倍。",
                "蓝线和绿线只选 -18.5 ≤ M1450 < -16.5 的暗源。黑色观测点已通过小红点筛选，两者的差值代表后续筛选的余量。",
                "TNG50 + TNG100  |  3 Myr EMS lifetime  |  A2 + nebular emission + dust  |  UV luminosity functions integrated over 2 mag",
            )
            fig, a, b = page(
                "LIGHT SOURCES",
                "蓝端和红端的光分别来自哪里？",
                "固定同一批暗源和时刻，先看年轻星团，再加上老星团和 5000 K 的 EMS。右图只统计 EMS 的总辐射功率。",
            )
            for j, c, label in [
                (0, grey, "Young clusters"),
                (1, teal, "All cluster stars"),
                (2, blue, "All clusters + EMS"),
            ]:
                a.plot(w, base["sed"][j, 1], c=c, lw=2, label=label)
            a.axvline(5100, c=grey, ls=":", lw=1)
            a.legend(loc="upper center", ncol=2)
            a.set(
                xlabel="Rest wavelength  [Å]",
                ylabel="Median  Fν / Fν(1450 Å)",
                ylim=(0, 11.5 if Boost == 10 else 1.77),
                title="UV-normalised continuum",
            )
            for i, r in lum.iterrows():
                b.plot([i, i], [r.p16, r.p84], c=blue, lw=5)
                b.plot(
                    i,
                    r["median"],
                    "o",
                    c=blue,
                    mec="white",
                    ms=8,
                    label="Median, 16–84%" if not i else None,
                )
                b.plot(i, r.maximum, "^", c=ink, ms=8, label="Sample maximum" if not i else None)
            for j, L in enumerate(pd.read_csv(d / "Red_Eyes.csv").L_erg_s):
                b.axhline(L, c=amber, ls=["--", ":"][j], label="Red Eyes fits" if j == 0 else None)
            b.set(
                xlim=(-0.45, 2.45),
                xticks=range(3),
                xticklabels=["Brightest EMS", "30 pc", "Whole host"],
                yscale="log",
                ylim=(1e39, 3e44 if Boost == 10 else 6e43),
                ylabel="EMS luminosity  [erg s$^{-1}$]",
                title="How much light is central?",
            )
            b.legend(loc="lower right")
            finish(
                caption("加上 EMS 后，5100 Å 相对紫外的光度比从 0.30 增至 0.88。整座星系最亮时接近较暗的 Red Eyes 拟合值。", "加入增亮的 EMS 后，5100 Å 与 1450 Å 的通量密度比从 0.30 增至 5.92。"),
                caption("投影中心 30 pc 内的样本最大光度为 4.26 × 10^42 erg/s。这里先对视角取平均，不能替代望远镜的紧致度测量。", "投影中心 30 pc 内，EMS 总光度的最大值达 4.26 × 10^43 erg/s，中位数仅 4.37 × 10^41 erg/s。"),
                "5000 K reference hosts  |  4.5 ≤ z < 8.5  |  VENUS Red Eyes central fit values, arXiv 2601.06015",
            )
            fig, a, b = page(
                "STELLAR ATMOSPHERES",
                "更强的巴耳末跃变能否让整个光学波段变红？",
                "换谱时保持 EMS 总光度。BB 为 5000 K 黑体，A2 为 7000 K 恒星大气，N 代表星云发射，D 代表尘埃衰减。",
            )
            fig.subplots_adjust(wspace=0.44)
            for m in [0, 4, 6, 7]:
                a.plot(w, sed["sed"][0, m, :, 1], color=pal[m], lw=2, label=models[m])
            a.axvline(3646, color=grey, ls=":")
            a.set(
                xlabel="Rest wavelength  [Å]",
                ylabel="Median  Fν / Fν(1450 Å)",
                ylim=(0.28, 11 if Boost == 10 else 1.8),
                title="Continuum at fixed EMS power",
            )
            a.legend(ncol=2, loc="upper left")
            for i, m in enumerate([0, 4, 5, 6, 7]):
                r = stats.loc[0, m, "B4050"]
                interval(b, 4 - i, r, pal[m])
                b.text(r.p84 + 0.12, 4 - i, f"{r['median']:.2f}", va="center", size=10)
            b.axvline(5.1, ls=":", color=amber)
            b.text(4.93, 3.8, "A2 alone\n5.1", ha="right", va="top", color=amber)
            b.set(
                xlim=(0.5, 5.4),
                ylim=(-0.6, 4.6),
                yticks=range(5),
                yticklabels=[models[m] for m in [7, 6, 5, 4, 0]],
                xlabel="Fν(4050 Å) / Fν(3600 Å)",
                title="Balmer flux ratio",
            )
            finish(
                caption("A2 使跃变比从 1.30 增至 2.48，但 4000 Å 以后的连续谱向长波下降。星云连续谱又填平了大部分跃变。", "换用 A2 后，巴耳末跃变比从 1.60 增至 4.42。再加入星云发射与尘埃后降至 3.39。"),
                "右图是同一批宿主的中位数和 16–84 分位。5.1 对应一颗 A2 恒星，整座星系还有普通恒星贡献的蓝光。",
                "Martins et al. (2020), Fig. 2, digitised A2  |  Chisholm et al. (2026)  |  No field stars  |  Discrete nebular lines excluded here",
            )
            fig, a, b = page(
                "PHOTOMETRY",
                "星云能让望远镜看到更亮的红端吗？",
                "左图比较同一时刻的 F444W 星等变化，负值表示更亮。右图用 F150W 归一化，比较红端相对于紫外的强度。",
                2,
            )
            fig.subplots_adjust(left=0.128)
            for m in range(8):
                interval(a, 7 - m, stats.loc[0, m, "dm444"], pal[m])
            a.axvline(0, color=grey, ls=":")
            a.set(
                yticks=range(8),
                yticklabels=models[::-1],
                xlabel="ΔF444W relative to 1× BB  [AB mag]",
                title="Brightness change   /   4.5 ≤ z < 8.5",
            )
            mid = pd.read_csv(LRD / "midis.csv")[
                [f"F{x}" for x in [115, 150, 200, 277, 356, 444]]
            ].values
            mid = mid / mid[:, 1, None]
            for j, y in enumerate(mid):
                b.plot(
                    range(6),
                    y,
                    "o-",
                    ms=3,
                    color="#AA9380",
                    alpha=0.53,
                    lw=1,
                    label="MIDIS" if not j else None,
                )
            for m in [0, 4, 7]:
                b.plot(
                    range(6), sed["bands"][0, m, :, 1], "o-", color=pal[m], lw=2, ms=4, label=models[m]
                )
            b.set(
                yscale="log",
                ylim=(0.31, 17 if Boost == 10 else 9),
                xticks=range(6),
                xticklabels=["F115", "F150", "F200", "F277", "F356", "F444"],
                xlabel="NIRCam band",
                ylabel="Flux density / F150W",
                title="Broadband colours   /   6 < z < 8.5",
            )
            b.legend(ncol=2, loc="upper left")
            finish(
                caption("完整模型使 F444W 增亮 0.84 等，通量约翻倍。F444W/F150W 从 1.20 升至 1.91，仍低于六个 MIDIS 源的 4.15。", "相对原始 1 倍黑体，10 倍 A2 加星云和尘埃使 F444W 增亮 2.38 等。其 F444W/F150W 中位数为 7.31。"),
                "加入星云的宽带测光含发射线。右图的模型样本和 MIDIS 选择不同，只用于比较光谱形状。两图均固定原暗源样本。",
                "No field stars  |  BC03 ionising budget + Cloudy 25  |  SMC Bar screen with an extrapolated IRX–mass relation  |  MIDIS, arXiv 2612.17552",
            )
            fig, a, b = page(
                "SELECTION",
                "哪些条件筛掉了最多候选体？",
                "每个模型重新选源。先选紫外暗源，再依次要求小红点颜色、F444W 亮于 27.7 等、大小孔径通量比低于 1.7。",
            )
            for ax, z in [(a, 4.5), (b, 6.5)]:
                target = ref.loc[z, "n"]
                ax.axhline(target, c=grey, ls=":", label="Kokorev+24")
                for fld, m, c, ls, label in [
                    (0, 4, amber, "--", "A2 only"),
                    (0, 7, blue, "-", "A2 + N + D"),
                    (1, 7, teal, "-", "A2 + N + D + field"),
                ]:
                    x = wide.loc[fld, m, z][["uv", "colour", "flux", "compact"]].to_numpy(float)
                    ax.plot(
                        range(4),
                        np.where(x > 0, x, np.nan),
                        marker="s" if fld else "o",
                        color=c,
                        ls=ls,
                        lw=2,
                        ms=6,
                        label=label,
                    )
                if Boost == 1:
                    ax.text(2.48, 4.6e-9, "A2 only: zero after depth cut", color=amber, ha="center", size=9)
                ax.set(
                    xticks=range(4),
                    xticklabels=["UV", "+ colour", "+ depth", "+ size"],
                    xlim=(-0.2, 3.35),
                    ylim=(1.5e-6 if Boost == 10 else 2e-9, 1.2e-3),
                    yscale="log",
                    title=f"{z} ≤ z < {z+2}",
                )
            a.set_ylabel("Number density  [cMpc$^{-3}$]")
            a.legend(loc="lower left", fontsize=8.7)
            finish(
                caption("高红移时，单用 A2 通过颜色筛选的丰度达到观测量级，但无一通过亮度门槛。加上星云和尘埃后，颜色成为主要损失。", "两个红移箱中，A2 单独使用时都有候选通过亮度与尺寸筛选。高红移时，加入场星后亮度筛选损失更大。"),
                caption("低红移无场星的完整模型中，通过亮度筛选后还有约 96% 的加权丰度被尺寸条件筛掉。绿色曲线单独加入场星，再做相同筛选。", "在低红移的 A2 + N + D 无场星样本中，尺寸筛选又去掉了约 71% 的加权丰度。"),
                "Kokorev et al. (2024) colours  |  F444W aperture diameters 0.4″ and 0.2″  |  Gaussian PSF, FWHM 0.145″  |  128 viewing directions",
            )
            fig, a, b = page(
                "SPECTRAL TEST",
                "通过测光筛选，连续谱就真的呈 V 形吗？",
                "用 Fλ ∝ λ^β 描述连续谱。β 小于 0 表示朝长波方向下降。理想的小红点左侧紫外下降，右侧光学上升。",
            )
            for ax, fld, title in [(a, 0, "Clusters + EMS"), (b, 1, "Clusters + EMS + field")]:
                ax.fill_between([-2.8, -0.37], 0, 1.35, color=teal, alpha=0.12)
                ax.text(-1.6, 0.61, "LRD slope cuts", ha="center", color=teal)
                ax.axhline(0, ls=":", color=teal)
                for z, c, mk in [(4.5, blue, "o"), (6.5, amber, "^")]:
                    sub = current[(current.field == fld) & (current.zlo == z)]
                    ax.scatter(
                        sub.uv,
                        sub.opt,
                        s=14 + 80 * np.sqrt(sub.wt / sub.wt.max()),
                        alpha=0.62,
                        c=c,
                        marker=mk,
                        lw=0.3,
                        edgecolor="white",
                        label=f"{z} ≤ z < {z+2}",
                    )
                ax.set(
                    xlim=(-3.25, 0.1),
                    ylim=(-2.85, 1.35),
                    xlabel=r"$\beta_{\rm UV}$   (1500–2500 Å)",
                    title=title,
                )
                ax.legend(loc="center right" if Boost == 10 else "lower right", ncol=2)
            a.set_ylabel(r"$\beta_{\rm opt}$   (4000–7000 Å)")
            finish(
                caption("完整模型中，最终入选对象的紫外斜率大多合理，但两种场星处理下的光学斜率全为负。没有代表时刻落入绿色区域。", "A2 加星云和尘埃的候选体均未通过光学斜率条件。图 8 和图 9 的联合检验使用能产生 V 形连续谱的黑体模型。"),
                "每个点是一个通过筛选的时段，大小随加权贡献增加。同一宿主可能出现多次。绿色区域只表示斜率条件，不代表全部观测选择。",
                "Kocevski et al. (2025) slope cuts as a reference  |  Model continuum fits exclude discrete emission lines  |  A2 + N + D",
            )
            fig, a, b = page(
                "ABUNDANCE",
                caption("最终能解释多少小红点？", "A2 模型有多少候选体通过测光筛选？"),
                "左图比较所有测光条件都通过后的丰度。右图按并合树的贡献从大到小排序，检查结论是否由少数宿主支配。",
            )
            comparison(a)
            for fld, c, label in [(0, blue, "No field"), (1, teal, "With field")]:
                evolution(a, fld, "compact", c, label)
                for z, ls in [(4.5, "-"), (6.5, "--")]:
                    sub = (
                        current[(current.field == fld) & (current.zlo == z)]
                        .groupby("tree")
                        .wt.sum()
                        .sort_values(ascending=False)
                    )
                    b.plot(
                        np.arange(1, len(sub) + 1),
                        100 * sub.cumsum() / sub.sum(),
                        ls=ls,
                        color=c,
                        lw=2,
                        marker=None if Boost == 10 else "o",
                        ms=3,
                        label=f"{label}, z ≈ {z+1}",
                    )
            a.set(
                yscale="log",
                ylim=(1e-6 if Boost == 10 else 3e-11, 5e-4),
                xlim=(4.4, 8.6),
                xlabel="Redshift",
                ylabel="Photometric density  [cMpc$^{-3}$]",
                title="After all photometric cuts",
            )
            a.legend(ncol=2, loc="lower center")
            b.set(
                xscale="log",
                xticks=[1, 3, 10, 30, 100, 300, 700] if Boost==10 else [1, 2, 5, 10, 20, 40],
                xticklabels=["1", "3", "10", "30", "100", "300", "700"] if Boost==10 else ["1", "2", "5", "10", "20", "40"],
                ylim=(0, 104),
                xlabel="Number of leading merger trees",
                ylabel="Cumulative share  [%]",
                title="Contribution by merger tree",
            )
            b.legend(loc="lower right")
            finish(
                caption(f"无场星时，两个红移箱的丰度分别低约 {gap[0]:,.0f} 和 {gap[1]:.0f} 倍。加入场星后，差距变为 {gap[2]:.0f} 和 {gap[3]:.0f} 倍，仍无法解释总体丰度。", "A2 加星云和尘埃后，两个红移箱的测光丰度约为 Kokorev 中心值的 56% 和 52%。图 6 表明它们均未通过斜率筛选。"),
                caption("高红移含场星样本中，一棵树贡献约 78%。折线缺口表示零入选，不能当成上限。当前结果不足以确定丰度演化的方向。", "高红移含场星样本的贡献来自数百棵树。此处只统计测光与紧致度，下一图将同时要求 V 形连续谱和宿主匹配。"),
                "A2 + N + D  |  Comparisons use Kokorev central values in two broad bins  |  Kocevski uses different cuts  |  No slope cut applied to the counts",
            )
            if Boost == 10:
                # the two statistics use identical visibility and host masks
                root = DATA_ROOT / "x10"
                events = pd.read_csv(root / "sample.csv.gz", dtype={"sub": "Int64"})
                volume = pd.read_csv(root / "volume.csv").set_index("shell").volume
                check = selected.query("model==3")
                keys = ["row", "field", "h"]
                events["h"] = 2 * (events.shell - 4)
                saved = events.sort_values(keys)
                fresh = check.sort_values(keys)
                np.testing.assert_array_equal(saved[keys].values, fresh[keys].values)
                np.testing.assert_allclose(saved.w, fresh.wt)
                np.testing.assert_array_equal(saved.V, (fresh.uv > -2.8) & (fresh.uv < -0.37) & (fresh.opt > 0))
                matched = events[events.V & events.b.notna()]
                rows = []
                for kind, bins in [("LF", [(4.5, 6.5), (6.5, 8.5)]),
                                   ("bias", [(4.5, 5), (5, 6), (6, 7), (7, 8), (8, 8.5)])]:
                    for lo, hi in bins:
                        shell = matched[(matched.shell >= lo) & (matched.shell < hi)]
                        norm = volume[(volume.index >= lo) & (volume.index < hi)].sum()
                        for field in (0, 1):
                            group = shell[shell.field == field]
                            for box in ("combined", "TNG50", "TNG100"):
                                t = group if box == "combined" else group[group.box == box]
                                weights = t.groupby("tree").w.sum()
                                rows.append(dict(binning=kind, lo=lo, hi=hi, box=box, sample=f"cross{field}",
                                    n=t.w.sum()/norm, b=np.average(t.b, weights=t.w) if len(t) else np.nan,
                                    z_eff=np.average(t.z, weights=t.w) if len(t) else np.nan,
                                    Neff=weights.sum()**2/(weights @ weights) if len(t) else 0))
                joint = pd.DataFrame(rows)
                joint.to_csv(out / "joint.csv", index=False)
                styles = [("cross0", "#006e85", "o", "no field"), ("cross1", "#c25124", "s", "with field")]
                fig, a, b = page(
                    "COSMIC ABUNDANCE",
                    "要求 V 形连续谱后，暗弱小红点还有多少？",
                    "改用 5000 K 黑体、星云和尘埃。沿用测光筛选，再要求 -2.8 < βUV < -0.37、βopt > 0，且能匹配宿主质量。",
                )
                for k, c, marker, name in styles:
                    t = joint[(joint.binning == "LF") & (joint["sample"] == k)]
                    total = t[t.box == "combined"]
                    a.stairs(total.n.to_numpy(), [4.5, 6.5, 8.5], baseline=None, color=c, lw=2.2)
                    a.plot([5.5, 7.5], total.n, marker, color=c, label=f"{k} / {name}")
                    for box, ls in [("TNG50", "-"), ("TNG100", "--")]:
                        part = t[t.box == box]
                        b.plot(part.lo + 1, part.n, marker=marker, color=c, ls=ls, lw=2, label=f"{k} / {box}")
                for survey, marker, shift, color, label in [
                    ("Kokorev24", "D", -.27, ink, "Kokorev+24"), ("Kocevski25", "^", .27, violet, "Kocevski+25")]:
                    t = obs[obs.survey == survey]
                    a.errorbar(t.zl + 1 + shift, t.n, yerr=[t.n-t.low, t.high-t.n], fmt=marker, color=color,
                               label=label, capsize=3, ms=5)
                for ax, title in [(a, "Combined density"), (b, "Contribution by simulation")]:
                    ax.set(xlim=(4.4,8.6), xticks=[4.5,5.5,6.5,7.5,8.5], yscale="log", ylim=(2e-8,3e-4),
                           xlabel="Redshift", title=title)
                    ax.axvline(6.5, c=grey, ls=":", lw=.8)
                    ax.legend(loc="lower left", ncol=2, fontsize=8, columnspacing=1)
                a.set_ylabel(r"Number density  [cMpc$^{-3}$]")
                finish(
                    "无场星时，两个红移箱的丰度分别达到 Kokorev 观测中心值的 71% 和 25%。加入场星后降至 15% 和 1.5%。",
                    "两个盒子覆盖不同的后代质量区间，按各自体积归一后相加。左图观测点在箱内略作横向偏移，便于比较。",
                    "BB + N + D   |   Faint UV sample   |   Kokorev et al. (2024) and Kocevski et al. (2025)   |   Survey selections differ",
                )
                fig, a, b = page(
                    "LARGE-SCALE BIAS",
                    "同一批候选体的宿主质量预示多强的聚类？",
                    "沿用图 8 的候选体和权重。用 Tinker 关系从质量估计线性偏置，未直接测量物质互相关，也未计入组装偏差。",
                )
                obsBias = pd.read_csv(root / "Zhang2026.csv")
                for k, c, marker, name in styles:
                    t = joint[(joint.binning == "bias") & (joint["sample"] == k)]
                    for box, ls in [("combined", "-"), ("TNG50", "-"), ("TNG100", "--")]:
                        part = t[t.box == box]
                        ax = a if box == "combined" else b
                        ax.plot(part.z_eff, part.b, marker=marker, color=c, ls=ls, lw=2,
                                label=f"{k} / {name if box=='combined' else box}")
                a.errorbar(obsBias.z, obsBias.b, xerr=.5, yerr=[obsBias.minus, obsBias.plus], fmt="D",
                           ms=5, capsize=3, lw=1.2, color=ink, label="Zhang+26")
                for ax, title in [(a, "Density-weighted bias"), (b, "Bias by simulation")]:
                    ax.set(xlim=(2.9,8.65), ylim=(1.3,10), xlabel="Redshift", title=title)
                    ax.legend(loc="upper left", fontsize=8.8)
                a.set_ylabel(r"Linear bias  $b_{\rm LRD}$")
                finish(
                    "加入场星后，偏置更接近 Zhang 的中心值，但图 8 中的丰度缺口更大。现有偏置误差仍容许两种场星处理。",
                    "首箱模型只覆盖 4.5–5。横坐标取加权红移。8–8.5 无含场星候选，无场星样本也仅约 8 棵有效并合树。",
                    "Zhang et al. (2026), Supplementary Table 1   |   Tinker et al. (2010)   |   SubhaloMass as a proxy for M200m   |   No assembly bias",
                )
                table = LuminosityFunctions(out=out)
                for band in ("optical","UV"):
                    uv = band=="UV"
                    fig,a,b = page(
                        "UV LUMINOSITY FUNCTION" if uv else "OPTICAL LUMINOSITY FUNCTION",
                        "紫外光度函数  /  模型在明亮端缺少小红点" if uv else "光学光度函数  /  增亮的 EMS 主要增加暗源",
                        "灰色区域标出观测不完备端，斜线区域超出模型完整分箱。观测点取自 K24 表 2。" if uv else
                        "双方使用相同的宽带插值。浅蓝点划线为模型的出射连续谱。紫外绝对星等范围为 -21 至 -16.5。",
                    )
                    fig.subplots_adjust(top=.695,bottom=.29,wspace=.23)
                    for ax,z,cut in [(a,4.5,-18.5),(b,6.5,-19)]:
                        sub = table[(table.band==band)&(table.zlo==z)]
                        if uv:
                            ax.axvspan(cut,-16.4,color="#ebeff3",zorder=-2)
                            ax.axvline(cut,color=grey,ls=":",lw=1)
                            ax.axvspan(-22.6,-20.5,facecolor="none",edgecolor="#dce3ea",hatch="///",lw=0)
                        for k,col,ls,m,name in [
                            ("EMS1",grey,":","^","EMS 1×"),("EMS3",teal,"--","s","EMS 3×"),
                            ("EMS10",blue,"-","o","EMS 10×"),("EMS10_cont","#75a8dc","-.","x","10× continuum")
                        ]:
                            r = sub[sub.series==k]
                            if len(r):
                                ax.plot(r.x,np.log10(r.phi.where(r.phi>0)),ls,color=col,marker=m,ms=5,lw=1.7,label=name)
                        points = sub[(sub.series=="K24")&(sub.phi>0)]
                        r = points[points.limit!="upper"]
                        ax.errorbar(r.x,np.log10(r.phi),xerr=r.width/2,
                                    yerr=[np.log10(r.phi/r.lower),np.log10(r.upper/r.phi)],
                                    fmt="D",color=amber,mec="white",ms=6.5,elinewidth=1.1,capsize=2.5,
                                    label="K24  1/Vmax" if uv else "K24  N/V",zorder=6)
                        for pt in points[points.limit=="upper"].itertuples():
                            ax.errorbar(pt.x,np.log10(pt.phi),uplims=True,yerr=.45,fmt="_",color=amber)
                        ax.set(title=rf"  $ {z} \leq z < {z+2} $",ylim=(-9.65,-3.42),
                               xlim=(-16.4,-22.6) if uv else (42.35,45.11),
                               xlabel=r"$M_{1450}$  (AB mag)" if uv else r"$\log_{10}(L_{5100}\,/\,{\rm erg\,s^{-1}})$")
                        ax.xaxis.set_major_locator(MultipleLocator(1 if uv else .5))
                        ax.yaxis.set_major_locator(MultipleLocator(1))
                    a.set_ylabel(r"$\log_{10}\Phi$  [cMpc$^{-3}$ "+("mag" if uv else "dex")+r"$^{-1}$]")
                    fig.legend(*a.get_legend_handles_labels(),loc="center",bbox_to_anchor=(.515,.759),ncol=5,fontsize=9)
                    finish(
                        "在 -19 星等箱，10 倍模型的数密度分别约为观测的 19% 和 7%。" if uv else
                        "低红移组的总数密度接近观测计数，但模型在光学亮端下降得更快。",
                        "模型用消光后的总谱，未加场星。仅画非零完整分箱。观测误差含计数和测光红移，模型未模拟测光噪声。" if uv else
                        "观测按几何体积计算，仅含计数误差，未做逐源体积修正。模型保留原始权重，未按观测分布重加权。",
                        "Kokorev et al. (2024), Table 2   |   1 mag bins   |   5000 K BB + nebular + dust   |   K24-like selection" if uv else
                        "Kokorev et al. (2024), public photometry   |   0.5 dex bins   |   5000 K BB + nebular + dust   |   K24-like selection",
                    )

        with fitz.open(out / "LRD_sequence.pdf") as doc:
            doc.set_toc([[1, f"{j:02d}  {title}", j] for j, title in enumerate(titles, 1)])
            doc.saveIncr()
    print(f'{len(titles)} figures in {out / "LRD_sequence.pdf"}')


def main():
    parser = argparse.ArgumentParser(
        description="Kong et al. 2027b: QSO1 dynamics, LRD physics and selection."
    )
    parser.add_argument("--out_dir", type=Path, help="Model output directory.")
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=None,
        help="Output plot directory. Default: <out_dir>/_plots_Kong+2027b.",
    )
    parser.add_argument("--weights", type=Path, help="Descendant weights CSV for a probability sample")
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
        choices=["lrd", "atlas", "physics", "run", "paper", "profiles", "catalog", "reference"],
        help="Default: eleven figures with data/x10, otherwise seven baseline figures. atlas and physics alias lrd. --out_dir selects run.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Original 5000 K archive input folder for recompute, or profile tables",
    )
    parser.add_argument("--halo", type=int, help="Halo for the DM check.")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute the LRD controls using the original archived inputs.",
    )
    parser.add_argument(
        "--ssp-fits",
        type=Path,
        help="BAGPIPES stellar FITS grid alongside the Cloudy grids.",
    )
    parser.add_argument(
        "--catalogue-root",
        type=Path,
        default=DATA_ROOT,
        help="Directory containing target_manifest_dark.csv and targets_z0_dark.json.",
    )
    parser.add_argument("--ems-boost", type=int, choices=[1,10], help="EMS luminosity multiplier for the LRD suite")
    args = parser.parse_args()
    suite = args.suite or ("run" if args.out_dir else "lrd")
    if args.halo is not None and suite != "profiles":
        parser.error("--halo requires --suite profiles")
    if suite in ("lrd", "atlas", "physics", "reference"):
        if args.out_dir or args.population_only or args.rotation_only:
            parser.error("Use run for simulation outputs")
        if (args.input_dir or args.ssp_fits) and not args.recompute:
            parser.error("Use --recompute to override archived inputs")
        return physics_run(args)
    if args.recompute or args.ssp_fits:
        parser.error("Use --suite lrd to recompute photometry")
    if suite == "run":
        if args.input_dir or not args.out_dir:
            parser.error("run requires --out_dir and no --input-dir")
        return args
    if args.out_dir or args.population_only or args.rotation_only:
        parser.error("Use --out_dir and run modes only with --suite run")
    if (args.input_dir is not None)!=(suite=="profiles"):
        parser.error("--input-dir is required for profiles and otherwise only valid with --recompute")
    out=args.plot_dir or Path("_plots_Kong+2027b")/suite
    out.mkdir(exist_ok=True,parents=True)
    if suite=="paper":
        paper_figures(out)
    if suite=="catalog":
        build_catalog(out/"obs.csv")
    if suite=="profiles":
        check_dm(args.input_dir,args.halo,out)
        Scan(source=args.input_dir,output=out/"rankings")
        kinematics(args.input_dir,out)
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
