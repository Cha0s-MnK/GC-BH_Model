#!/usr/bin/env python3
"""
Gao+2024 GC evolution.

This variant keeps the legacy event-driven scheduler and RK4 orbital decay.
The background density is evaluated analytically inside the RK4 substeps.

Usage:  python src/evo.py
Author: Chuizheng Kong
Date:   2026-12-11
"""

from __future__ import annotations

import argparse
import bisect
import os
import heapq
import numpy as np
import math
import time
import warnings
warnings.simplefilter("always")
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
from scipy import optimize, special
from typing import Dict, List, Optional, Sequence, Tuple

from config import *

EPS = 1.0e-30
MIN_RAD_KPC = MIN_RAD_PC * 1.0e-3
NSC_RAD_KPC = NSC_RAD_PC * 1.0e-3

STAT_ALIVE = 1 # GC is still alive at the end of the evolution
STAT_DISRUPT = 0 # GC is disrupted by the end of the evolution; former exhausted and torn outcomes are merged
STAT_SUNK_GC = -1 # ordinary GC sank to the central sink before the end of the evolution
STAT_SUNK_BH = -2 # IMBH wanderer sank to the central sink before the end of the evolution
STAT_WANDER = 2 # non-central IMBH wanderer at the end of the evolution

FINAL_GC_HEADER = "\n".join([
    "gc_index status M_GC_final m_init_msun lookback_time_final_gyr lookback_time_init_gyr r_final_kpc r_init_kpc M_IMBH_final",
    ("rows: one GC per input GCini row; lookback times are measured from the configured final redshift; "
     "status = 1 alive, 0 disrupted, -1 sunk GC, -2 sunk BH, 2 wanderer"),])

DEPOS_HEADER = "\n".join([
    "lookback_time_gyr bin_index r_inner_kpc r_outer_kpc m_depo_total_msun m_star_no_evo_msun m_star_with_evo_msun",
    "rows: one radial bin per saved coarse time block; lookback times are measured from the configured final redshift; the same lookback_time is repeated for all bins in a block",])

TRACE_HEADER = "\n".join([
    "trace_index phase gc_index status t_cosmic_gyr redshift r_kpc m_gc_msun bin_index",
    "rows: one orbit-trace sample from the existing event-driven evolution; redshift follows the solver's own time-redshift convention",])

@dataclass
class Tunables:
    # Maximum per-GC timestep in Gyr after all adaptive limits are applied.
    dt_max: float = 0.1
    # Number of coarse time blocks between the Big Bang and the chosen final epoch.
    t_div: int = 100
    # Number of logarithmic radial bins used for deposited-mass bookkeeping.
    binnub: int = 100
    # Minimum base timescale in Gyr allowed for the ts_m and ts_r timestep floors.
    t_limit: float = 1.0e-2

def _numeric_rows(path: Path) -> np.ndarray:
    """Read one exact 13-, 20-, 21-, or 22-column GCini schema."""

    integer_columns_by_width = {
        13: {0, 2},
        20: {0, 1, 15, 19},
        21: {0, 1, 15, 19},
        22: {0, 1, 15, 19, 21},
    }
    rows: List[List[object]] = []
    expected_width: Optional[int] = None
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            tokens = text.split()
            width = len(tokens)
            if expected_width is None:
                if width not in integer_columns_by_width:
                    raise ValueError(
                        f"Unsupported GCini schema in {path} at line {line_number}: "
                        f"got {width} columns; expected exactly 13, 20, 21, or 22."
                    )
                expected_width = width
            elif width != expected_width:
                raise ValueError(
                    f"Mixed GCini schemas in {path} at line {line_number}: "
                    f"got {width} columns after {expected_width}-column rows; "
                    "a file must use exactly one schema, 13, 20, 21, or 22 columns."
                )

            integer_columns = integer_columns_by_width[expected_width]
            values: List[object] = []
            try:
                for column, token in enumerate(tokens):
                    if column in integer_columns:
                        values.append(parse_exact_int64(token, name=f"{path} line {line_number} column {column}"))
                    else:
                        values.append(check_finite(float(token), name=f"{path} line {line_number} column {column}"))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Malformed GCini row in {path} at line {line_number}: {exc}"
                ) from exc

            if expected_width in (20, 21, 22) and int(values[19]) not in (0, 1):
                raise ValueError(
                    f"Malformed GCini row in {path} at line {line_number}: "
                    f"deposit_only must be 0 or 1, got {values[19]!r}."
                )
            if expected_width == 22 and int(values[21]) not in (0, 1):
                raise ValueError(
                    f"Malformed GCini row in {path} at line {line_number}: "
                    f"current_is_wanderer must be 0 or 1, got {values[21]!r}."
                )
            rows.append(values)

    if not rows:
        raise ValueError(f"GCini file {path} contains no data rows; expected exactly 13, 20, 21, or 22 columns.")

    out = np.empty((len(rows), int(expected_width)), dtype=object)
    for row_number, row in enumerate(rows):
        out[row_number, :] = row
    return out

def read_haloevo_mpb(path: Path, *, KeepTreeIds: bool = False) -> np.ndarray:
    """Read the background block, or exact full tree rows for internal triggers."""

    rows: List[List[object]] = []
    branch = None
    with path.open("r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if parts[0].lower().startswith(("logmh", "log10_mhalo")):
                continue
            try:
                if len(parts) < 9:
                    raise ValueError(f"expected at least 9 columns, got {len(parts)}")
                cur_check = float(parts[0])
                TreeIds = []
                for index, name in enumerate((
                    "first progenitor ID",
                    "subhalo ID",
                    "branch ID",
                    "descendant ID",
                ), start=1):
                    TreeIds.append(parse_fixed_tree_id(
                        parts[index],
                        name=f"{path} {name}",
                        allow_minus_one=name in {"first progenitor ID", "descendant ID"},
                    ))
                physical = [float(value) for value in parts[5:9]]
            except ValueError as exc:
                raise ValueError(f"Malformed halo-evolution row in {path}: {s}; {exc}") from exc
            # Standalone evolution is for one branch. Multi-branch trees need the
            # validated physical links and segmented evolution in run.py.
            if not KeepTreeIds and branch is not None and TreeIds[2] != branch:
                raise ValueError("Use src/run.py with the full history for multi-branch trees.")
            branch = TreeIds[2]
            rows.append([cur_check, *TreeIds, *physical] if KeepTreeIds else [cur_check, *physical])
    if not rows:
        return np.zeros((0, 9 if KeepTreeIds else 5), dtype=object if KeepTreeIds else float)
    return np.asarray(rows, dtype=object if KeepTreeIds else float)

def WindKernel():
    """Use the C implementation by default and allow explicit Python runs."""
    return None if os.getenv("GCBH_FAST_WINDS", "1") == "0" else _LoadWindKernel()

@lru_cache(maxsize=1)
def _LoadWindKernel():
    import ctypes
    import hashlib
    import platform
    import subprocess
    import tempfile

    Source = Path(__file__).with_name("winds.c")
    try:
        Key = hashlib.sha256(Source.read_bytes() + platform.platform().encode()).hexdigest()
        Cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "GC-BH_Model"
        Library = Cache / f"winds-{Key}.so"
        if not Library.exists():
            Cache.mkdir(parents=True, exist_ok=True)
            # publish only a complete library when multiple jobs start together
            with tempfile.TemporaryDirectory(dir=Cache) as Work:
                Built = Path(Work) / "winds.so"
                subprocess.run(["cc", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                                str(Source), "-lm", "-o", str(Built)], check=True)
                Built.replace(Library)
        Kernel = ctypes.CDLL(str(Library)).age
        Kernel.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double,
                           np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")] + [
                           np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")] * 7
        Kernel.restype = None
        return Kernel
    except (OSError, subprocess.CalledProcessError, AttributeError) as Error:
        warnings.warn(f"C wind kernel unavailable, using Python: {Error}", RuntimeWarning)
        return None

@lru_cache(maxsize=128)
def BackgroundTerms(Mv_1e9Msun, t_Gyr):
    p, b = Sersic_coefs(2.2)
    z    = CosmicAge2Redshift(t=t_Gyr, time_unit="Gyr")
    Mvir = Mv_1e9Msun * 1.0e9

    #c_vir = 10 ** 0.971 / ((Mv_1e9Msun * ReducedH0 / 1.0e3) ** 0.094)
    c_vir = halo_concn_IshiyamaP2021(Mhalo=Mvir, z=z)
    check_finite_positive(c_vir, name="Halo virial concentration c_vir")
    Rs = Rv(Mhalo=Mvir, z=z) / c_vir
    check_finite_positive(Rs, name="Halo scale radius in kpc Rs")
    return p, b, Mvir, c_vir, Rs, Mstar_SMHM(Mhalo=Mvir, z=z)

def rho_bkgd(r_kpc: float, SersicReff_kpc: float, Mv_1e9Msun: float, t_Gyr: float, tun: Tunables) -> float:
    check_finite_positive(r_kpc, name="Radius in kpc r_kpc")
    check_finite_positive(SersicReff_kpc, name="Sersic effective radius in kpc SersicReff_kpc")
    check_finite_positive(Mv_1e9Msun, name="Halo virial mass in 1e9 Msun Mv_1e9Msun")
    check_finite_positive(t_Gyr, name="Cosmic age in Gyr t_Gyr")

    if float(r_kpc) < MIN_RAD_KPC:
        warnings.warn(
            f"rho_bkgd called below 1 pc: r_kpc={float(r_kpc):.6e}. "
            "This is inside the numerical caution region for the external GC background model.",
            stacklevel=2,
        )

    p, b, Mvir, c_vir, Rs, Mstar = BackgroundTerms(Mv_1e9Msun, t_Gyr)
    dPhiNFW_dr = G_kpc * Mvir / (math.log(1.0 + c_vir) - c_vir / (1.0 + c_vir)) * (math.log(1.0 + r_kpc / Rs) / (r_kpc * r_kpc) - 1.0 / ((Rs + r_kpc) * r_kpc))

    Mstar_encl = Mstar * special.gammainc(2.2 * (3.0 - p), b * (r_kpc / SersicReff_kpc) ** (1.0 / 2.2))
    return check_finite_positive(3.0 / (4.0 * PI * r_kpc ** 3) * ((r_kpc ** 2) / G_kpc * np.abs(dPhiNFW_dr) + Mstar_encl),
                                 name="Background density in M☉/kpc³ rho_bg")

def NFWEnclosedFactor(*, X: float) -> float:
    """Evaluate ln(1+x)-x/(1+x) without small-radius cancellation."""
    X = check_finite_positive(X, name="NFW dimensionless radius")
    if X < 1.0e-3:
        return X**2 * (0.5 + X * (-2.0 / 3.0 + X * (0.75 + X * (-0.8 + X * (5.0 / 6.0)))))
    return math.log1p(X) - X / (1.0 + X)

@dataclass(frozen=True)
class FrozenGalaxyProfile:
    VirialRadiusKpc: float
    ScaleRadiusKpc: float
    NFWNormalizationMsun: float
    StellarMassMsun: float
    EffectiveRadiusKpc: float
    StellarGammaShape: float
    StellarB: float

    def MassAndLogDerivative(self, *, RadiusKpc: float) -> Tuple[float, float]:
        """Return smooth enclosed mass and dM/dln(r), both in solar masses."""
        RadiusKpc = check_finite_positive(RadiusKpc, name="Profile radius in kpc")
        X = RadiusKpc / self.ScaleRadiusKpc
        Y = self.StellarB * (RadiusKpc / self.EffectiveRadiusKpc)**(1.0 / 2.2)
        StellarDerivative = 0.0
        if self.StellarMassMsun > 0.0:
            StellarDerivative = math.exp(
                math.log(self.StellarMassMsun) - math.log(2.2)
                - special.gammaln(self.StellarGammaShape)
                + self.StellarGammaShape * math.log(Y) - Y
            )
        return (
            check_finite_positive(
                self.NFWNormalizationMsun * NFWEnclosedFactor(X=X)
                + self.StellarMassMsun * special.gammainc(self.StellarGammaShape, Y),
                name="Smooth enclosed mass in Msun",
            ),
            check_finite_non_negative(
                self.NFWNormalizationMsun * (X / (1.0 + X))**2 + StellarDerivative,
                name="Smooth enclosed-mass logarithmic derivative in Msun",
            ),
        )

def BuildFrozenGalaxyProfile(*, HaloMassMsun: float, Redshift: float,
                            SpinPcKms: float, VirialRadiusKpc: Optional[float] = None) -> FrozenGalaxyProfile:
    """Freeze the same NFW + n=2.2 stellar background used by rho_bkgd."""
    HaloMassMsun = check_finite_positive(HaloMassMsun, name="Profile halo mass in Msun")
    Redshift = check_finite_non_negative(Redshift, name="Profile redshift")
    SpinPcKms = check_finite_positive(SpinPcKms, name="Profile spin in pc km/s")
    RadiusKpc = check_finite_positive(Rv(Mhalo=HaloMassMsun, z=Redshift), name="Profile virial radius in kpc")
    if VirialRadiusKpc is not None:
        VirialRadiusKpc = check_finite_positive(VirialRadiusKpc, name="Event virial radius in kpc")
        if not math.isclose(VirialRadiusKpc, RadiusKpc, rel_tol=1.0e-12, abs_tol=0.0):
            raise ValueError("Event and profile virial-radius conventions disagree.")
        RadiusKpc = VirialRadiusKpc
    Concentration = check_finite_positive(
        halo_concn_IshiyamaP2021(Mhalo=HaloMassMsun, z=Redshift), name="Profile concentration",
    )
    P, B = Sersic_coefs(2.2)
    return FrozenGalaxyProfile(
        VirialRadiusKpc=RadiusKpc,
        ScaleRadiusKpc=RadiusKpc / Concentration,
        NFWNormalizationMsun=HaloMassMsun / NFWEnclosedFactor(X=Concentration),
        StellarMassMsun=check_finite_non_negative(
            Mstar_SMHM(Mhalo=HaloMassMsun, z=Redshift, scatter=False), name="Profile stellar mass in Msun",
        ),
        EffectiveRadiusKpc=check_finite_positive(
            calcRe(Mhalo_1e9Msun=HaloMassMsun / 1.0e9,
                   t_Gyr=Redshift2CosmicAge(z=Redshift, time_unit="Gyr"), j=SpinPcKms),
            name="Profile effective radius in kpc",
        ),
        StellarGammaShape=2.2 * (3.0 - P), StellarB=B,
    )

def TidalReleaseRadiusKpc(*, SatelliteRadiusKpc: float,
                         Source: FrozenGalaxyProfile, Recipient: FrozenGalaxyProfile) -> float:
    """Map a satellite-centric orbit to a bounded host-centric Jacobi release radius.

    This is a circular-orbit tidal-equilibrium mapping at an existing merger,
    not an integration of the satellite's orbit or an internal GC disruption test.
    """
    SatelliteRadiusKpc = check_finite_positive(SatelliteRadiusKpc, name="Satellite orbital radius in kpc")
    if SatelliteRadiusKpc <= MIN_RAD_KPC:
        raise ValueError("A live survivor cannot start at or inside the source sink.")
    HostRadiusKpc = check_finite_positive(Recipient.VirialRadiusKpc, name="Recipient virial radius in kpc")
    if HostRadiusKpc <= MIN_RAD_KPC:
        raise ValueError("Recipient virial radius must exceed the central sink radius.")
    SourceMass, _ = Source.MassAndLogDerivative(RadiusKpc=SatelliteRadiusKpc)
    LogTarget = math.log(check_finite_positive(SourceMass, name="Source enclosed mass")) - 3.0 * math.log(SatelliteRadiusKpc)

    def LogTidalDensity(*, LogRadius: float) -> float:
        Mass, Derivative = Recipient.MassAndLogDerivative(RadiusKpc=math.exp(LogRadius))
        return math.log(check_finite_positive(3.0 * Mass - Derivative, name="Recipient Jacobi tidal numerator")) - 3.0 * LogRadius

    LogInner = math.log(MIN_RAD_KPC)
    LogOuter = math.log(HostRadiusKpc)
    InnerDensity = check_finite(LogTidalDensity(LogRadius=LogInner), name="Inner log tidal density")
    OuterDensity = check_finite(LogTidalDensity(LogRadius=LogOuter), name="Outer log tidal density")
    if InnerDensity <= OuterDensity:
        raise ValueError("Recipient tidal field must decrease from the sink to the virial radius.")
    if LogTarget <= OuterDensity:
        return HostRadiusKpc
    if LogTarget >= InnerDensity:
        return MIN_RAD_KPC
    LogRadius = optimize.brentq(
        lambda Value: LogTidalDensity(LogRadius=Value) - LogTarget,
        LogInner, LogOuter, xtol=1.0e-10,
    )
    # Only roundoff at the existing bounds is absorbed; no physical radius factor is introduced.
    return min(max(math.exp(LogRadius), MIN_RAD_KPC), HostRadiusKpc)

def f_SE(t_Gyr: float) -> float:
    check_finite_non_negative(t_Gyr, name="Cosmic age in Gyr t_Gyr")

    if t_Gyr <= 2.75e-3: # 2.75 Myr
        return 0.0

    x = math.log10(t_Gyr) + 9.0
    return max(0.0, - 0.01 * (x * x) + 0.288 * x - 1.42)

def rateStrippingFragioneP2019(M_GC_1e5Msun: float, r_kpc: float, v_kms: float) -> float:
    check_finite_positive(M_GC_1e5Msun, name="GC mass in 1e5 M☉ M_GC_1e5Msun")
    check_finite_positive(r_kpc, name="GC distance from the galactic centre in kpc r_kpc")
    check_finite_positive(v_kms, name="GC circular velocity in km/s v_kms")

    dMdt_1e5MsunOverGyr = (2.0 ** (2.0 / 3.0)) * (M_GC_1e5Msun ** (1.0 / 3.0)) * v_kms / (r_kpc * 1.0e3)
    return check_finite_positive(dMdt_1e5MsunOverGyr, name="GC mass-loss rate due to tidal stripping in 1e5 M☉/Gyr dMdt_1e5MsunOverGyr")

def assign_bin_fast(
    r_kpc: float,
    log_r_min: float,
    inv_log_span: float,
    binnub: int,
) -> int:
    if r_kpc < MIN_RAD_KPC or inv_log_span <= 0.0:
        return 1
    frac = (math.log10(max(r_kpc, MIN_RAD_KPC)) - log_r_min) * inv_log_span
    b = 1 + int(math.floor(frac * (binnub - 1)))
    return max(1, min(binnub, b))

def cluster_halfmass_density(M_GC_1e5Msun: float) -> float:
    check_finite_positive(M_GC_1e5Msun, name="GC mass in 1e5 M☉ M_GC_1e5Msun")
    if M_GC_1e5Msun < 1.0:
        return 1.0e3 * 1.0e9 # [M☉/pc³] --> [M☉/kpc³]
    if M_GC_1e5Msun > 10.0:
        return 1.0e5 * 1.0e9 # [M☉/pc³] --> [M☉/kpc³]
    return 1.0e3 * (M_GC_1e5Msun**2) * 1.0e9 # [M☉/pc³] --> [M☉/kpc³]

def vc_kms(Mgc_encl_1e5Msun: float, r_kpc: float, rho_bg: float) -> float:
    check_finite_non_negative(Mgc_encl_1e5Msun, name="Enclosed GC mass in 1e5 M☉ Mgc_encl_1e5Msun")
    check_finite_positive(r_kpc, name="GC distance from the galactic centre in kpc r_kpc")
    check_finite_positive(rho_bg, name="Background density in M☉/kpc³ rho_bg")

    return check_finite_positive(np.sqrt(G_kpc * ((4.0 * PI / 3.0) * rho_bg * (r_kpc**2) + (Mgc_encl_1e5Msun * 1.0e5) / r_kpc)), name="Circular velocity in km/s vc_kms")

def _prefix_from_sumgc_total(m_sumgc_total: np.ndarray) -> np.ndarray:
    """Prefix sums of deposited mass by radial bin for fast enclosed-mass queries."""

    prefix = np.empty(len(m_sumgc_total) + 1, dtype=float)
    prefix[0] = 0.0
    prefix[1:] = np.cumsum(m_sumgc_total[:, 0], dtype=float)
    return prefix

def _enclosed_mass_before_bin_from_prefix(bin_index: int, prefix: np.ndarray) -> float:
    if bin_index <= 1:
        return 0.0
    return float(prefix[bin_index - 1])

def _deposit_delta_partial(dM_gc: float, dM_gc_sw: float) -> np.ndarray:
    """Deposit the mass removed during one finite timestep."""

    return np.array([dM_gc + dM_gc_sw, dM_gc, dM_gc], dtype=float)

def _deposit_amount(
    i: int,
    bin_index: int,
    dm: float,
    depo: np.ndarray,
    m_sumbin_total: np.ndarray,
    m_sumgc_total: np.ndarray,
) -> None:
    """Deposit a stellar-mass amount into one radial bin in-place."""

    if dm <= 0.0:
        return
    bi = bin_index - 1
    delta = np.array([dm, dm, dm], dtype=float)
    depo[i, bi, :] += delta
    m_sumbin_total[i, :] += delta
    m_sumgc_total[bi, :] += delta

def _deposit_full_mass(
    i: int,
    bin_index: int,
    m_gc: np.ndarray,
    depo: np.ndarray,
    m_sumbin_total: np.ndarray,
    m_sumgc_total: np.ndarray,
) -> None:
    """Move the remaining bound cluster mass into one radial bin in-place.

    A fully disrupted GC adds the same remaining mass to all three deposited
    channels because there is no surviving bound component left to distinguish.
    """

    dm = float(m_gc[i])
    _deposit_amount(i, bin_index, dm, depo, m_sumbin_total, m_sumgc_total)
    m_gc[i] = 0.0

def drdt_DF_RK4(
    M_GC_1e5Msun: float,
    r_kpc: float,
    dt_Gyr: float,
    rho_bg_current: float,
    m_enclosed_current_1e5: float,
    prefix_snapshot: np.ndarray,
    log_r_min: float,
    inv_log_span: float,
    binnub: int,
    *,
    sersic_re_now: float,
    masshalo: float,
    t_l_gyr: float,
    tun: Tunables,
) -> Optional[float]: # >= 0.0
    """RK4 estimate of the radial inspiral rate; None means an RK4 substep reaches r <= MIN_RAD_KPC."""
    check_finite_positive(M_GC_1e5Msun, name="GC mass in 1e5 M☉ M_GC_1e5Msun")
    check_finite_positive(r_kpc, name="GC distance from the galactic centre in kpc r_kpc")
    check_finite_positive(dt_Gyr, name="Timestep in Gyr dt_Gyr")
    if r_kpc <= MIN_RAD_KPC:
        return None

    k1 = dt_Gyr * M_GC_1e5Msun / (0.45 * r_kpc * vc_kms(m_enclosed_current_1e5, r_kpc, rho_bg_current))

    def drdt_DF(rr: float) -> float: # > 0.0
        check_finite_positive(rr, name="Substep DF radius in kpc rr")
        rk_bin = assign_bin_fast(rr, log_r_min, inv_log_span, binnub)
        m_enclose = _enclosed_mass_before_bin_from_prefix(rk_bin, prefix_snapshot)
        rho_bg = rho_bkgd(rr, sersic_re_now, masshalo, t_l_gyr, tun)
        return M_GC_1e5Msun / (0.45 * rr * vc_kms(m_enclose, rr, rho_bg))

    r2 = r_kpc - 0.5 * k1
    if r2 <= MIN_RAD_KPC:
        return None
    else:
        k2 = drdt_DF(r2) * dt_Gyr
        r3 = r_kpc - 0.5 * k2
        if r3 <= MIN_RAD_KPC:
            return None
        else:
            k3 = drdt_DF(r3) * dt_Gyr
            r4 = r_kpc - k3
            if r4 <= MIN_RAD_KPC:
                return None
            else:
                k4 = drdt_DF(r4) * dt_Gyr
    return (k1 + 2.0 * k2 + 2.0 * k3 + k4) / (6.0 * dt_Gyr)


# Fixed, approximate single-component balanced-evolution constants.
RadiusEnergyFlux = 0.1
MeanStellarMassMsun = 0.5
CoulombGamma = 0.02

def HalfMassDensity(*, MassMsun: float, RadiusPc: float) -> float:
    """Return the effective mean half-mass density in Msun/kpc^3."""
    MassMsun = check_finite_positive(MassMsun, name="Bound mass [Msun]")
    RadiusPc = check_finite_positive(RadiusPc, name="Half-mass radius [pc]")
    return check_finite_positive(
        3.0 * MassMsun / (8.0 * PI * RadiusPc**3) * 1.0e9,
        name="Half-mass density [Msun/kpc^3]",
    )

def HalfMassRelaxationGyr(*, MassMsun: float, RadiusPc: float) -> float:
    """Single-component approximation; effective N includes the small BH mass."""
    MassMsun = check_finite_positive(MassMsun, name="Relaxation mass [Msun]")
    RadiusPc = check_finite_positive(RadiusPc, name="Relaxation radius [pc]")
    CoulombLog = max(1.0, math.log(CoulombGamma * MassMsun / MeanStellarMassMsun))
    return check_finite_positive(
        0.138 * math.sqrt(MassMsun) * RadiusPc**1.5
        / (math.sqrt(G_astro) * MeanStellarMassMsun * CoulombLog) / 1.0e3,
        name="Half-mass relaxation time [Gyr]",
    )

def AdvanceHalfMassRadius(*, RadiusPc: float, Mass0Msun: float,
                          Mass1Msun: float, Mass2Msun: float, DtGyr: float) -> float:
    """Apply actual bound SE loss, escape loss, then frozen-mass relaxation."""
    RadiusPc = check_finite_positive(RadiusPc, name="Initial half-mass radius [pc]")
    Mass0Msun = check_finite_positive(Mass0Msun, name="Pre-step mass [Msun]")
    Mass1Msun = check_finite_positive(Mass1Msun, name="Post-SE mass [Msun]")
    Mass2Msun = check_finite_positive(Mass2Msun, name="Post-stripping mass [Msun]")
    DtGyr = check_finite_non_negative(DtGyr, name="Radius step [Gyr]")
    if not Mass0Msun >= Mass1Msun >= Mass2Msun:
        raise ValueError("Radius update requires M0 >= M1 >= M2 > 0.")
    if DtGyr == 0.0:
        if Mass0Msun != Mass2Msun:
            raise ValueError("A zero-duration step cannot remove bound mass.")
        return RadiusPc
    RadiusPc *= (Mass0Msun / Mass1Msun) * (Mass2Msun / Mass1Msun)**2
    RelaxationGyr = HalfMassRelaxationGyr(MassMsun=Mass2Msun, RadiusPc=RadiusPc)
    return check_finite_positive(
        RadiusPc * math.exp((2.0 / 3.0) * math.log1p(
            1.5 * RadiusEnergyFlux * DtGyr / RelaxationGyr)),
        name="Updated half-mass radius [pc]",
    )

def DepositedMassAndDerivative(*, RadiusKpc: float, BinEdges: np.ndarray,
                               Prefix: np.ndarray) -> Tuple[float, float]:
    """Return shell-interpolated M(<R) and dM/dln R, both in Msun."""
    RadiusKpc = check_finite_positive(RadiusKpc, name="Deposit-field radius [kpc]")
    if (len(BinEdges) != len(Prefix) or len(BinEdges) < 2 or BinEdges[0] != 0.0
            or np.any(~np.isfinite(BinEdges)) or np.any(np.diff(BinEdges) <= 0.0)
            or np.any(~np.isfinite(Prefix)) or Prefix[0] != 0.0
            or np.any(np.diff(Prefix) < 0.0)):
        raise ValueError("Deposited field requires increasing edges and a finite nondecreasing mass prefix.")
    if RadiusKpc >= BinEdges[-1]:
        return float(Prefix[-1]) * 1.0e5, 0.0
    # Search physical edges directly: the legacy deposition index is offset
    # from these edges and must not be reused for the continuous interpolant.
    Shell = int(np.searchsorted(BinEdges, RadiusKpc, side="right") - 1)
    InnerKpc, OuterKpc = BinEdges[Shell:Shell + 2]
    ShellMsun = check_finite_non_negative(
        float(Prefix[Shell + 1] - Prefix[Shell]) * 1.0e5,
        name="Deposited shell mass [Msun]",
    )
    VolumeFactor = OuterKpc**3 - InnerKpc**3
    return (
        float(Prefix[Shell]) * 1.0e5
        + ShellMsun * (RadiusKpc**3 - InnerKpc**3) / VolumeFactor,
        3.0 * ShellMsun * RadiusKpc**3 / VolumeFactor,
    )

def JacobiRadiusPc(*, MassMsun: float, RadiusKpc: float,
                   EnclosedMsun: float, DerivativeMsun: float) -> float:
    """Circular-orbit, point-cluster Jacobi scale; not an exact escape boundary."""
    MassMsun = check_finite_positive(MassMsun, name="Jacobi cluster mass [Msun]")
    RadiusKpc = check_finite_positive(RadiusKpc, name="Jacobi orbit radius [kpc]")
    EnclosedMsun = check_finite_non_negative(EnclosedMsun, name="Jacobi enclosed host mass [Msun]")
    DerivativeMsun = check_finite_non_negative(DerivativeMsun, name="Jacobi dM/dln R [Msun]")
    Denominator = math.fsum((3.0 * EnclosedMsun, -DerivativeMsun))
    # Resolve only floating-point cancellation, not a physical tidal cutoff.
    Roundoff = 16.0 * np.finfo(float).eps * max(3.0 * EnclosedMsun, DerivativeMsun)
    if abs(Denominator) <= Roundoff:
        warnings.warn("Jacobi tidal numerator is unresolved at floating-point precision.", RuntimeWarning)
        return math.inf
    if Denominator < 0.0:
        return math.inf
    return check_finite_positive(
        1.0e3 * RadiusKpc * (MassMsun / Denominator)**(1.0 / 3.0),
        name="Jacobi radius [pc]",
    )

class CentralBHField:
    """Read-only linear growth of imported BHs and recorded local arrivals."""

    def __init__(self, *, Imports, EddingtonRatio, EddingtonMode, AccretionEpisodes):
        self.EddingtonRatio = EddingtonRatio
        self.EddingtonMode = EddingtonMode
        self.AccretionEpisodes = AccretionEpisodes
        self.Times = []
        self.Deltas = []
        self.Masses = []
        self.LocalEventsSeen = 0
        for Event in sorted(Imports, key=lambda Item: (
                float(Item["t_cosmic_gyr"]), int(Item.get("event_order", 0)))):
            self.AddArrival(TimeGyr=float(Event["t_cosmic_gyr"]),
                            DeltaMsun=float(Event["delta_M_SMBH_current"]))

    def Grow(self, *, MassMsun, StartGyr, EndGyr):
        ActiveGyr = EndGyr - StartGyr
        if self.EddingtonMode == "episodic":
            ActiveGyr = ActiveAccretionTime(
                StartGyr=StartGyr, EndGyr=EndGyr, AccretionEpisodes=self.AccretionEpisodes,
            )
        return grow_eddington_mass_msun(
            M_BH=MassMsun, dt_Gyr=ActiveGyr, f_Eddington=self.EddingtonRatio,
        )

    def AddArrival(self, *, TimeGyr, DeltaMsun):
        TimeGyr = check_finite_non_negative(TimeGyr, name="BH arrival time [Gyr]")
        DeltaMsun = check_finite_non_negative(DeltaMsun, name="BH arrival mass [Msun]")
        if DeltaMsun == 0.0:
            return
        Position = bisect.bisect_right(self.Times, TimeGyr)
        self.Times.insert(Position, TimeGyr)
        self.Deltas.insert(Position, DeltaMsun)
        self.Masses.insert(Position, 0.0)
        for Index in range(Position, len(self.Times)):
            PreviousMass = self.Masses[Index - 1] if Index else 0.0
            PreviousTime = self.Times[Index - 1] if Index else 0.0
            self.Masses[Index] = check_finite_non_negative(
                self.Grow(MassMsun=PreviousMass, StartGyr=PreviousTime,
                          EndGyr=self.Times[Index]) + self.Deltas[Index],
                name="Causal central BH mass [Msun]",
            )

    def MassAt(self, *, TimeGyr, LocalHistory):
        TimeGyr = check_finite_non_negative(TimeGyr, name="BH-field query time [Gyr]")
        for Event in LocalHistory[self.LocalEventsSeen:]:
            self.AddArrival(TimeGyr=float(Event["t_cosmic_gyr"]),
                            DeltaMsun=float(Event["delta_M_SMBH_entry"]))
        self.LocalEventsSeen = len(LocalHistory)
        Position = bisect.bisect_right(self.Times, TimeGyr) - 1
        if Position < 0:
            return 0.0
        return self.Grow(MassMsun=self.Masses[Position],
                         StartGyr=self.Times[Position], EndGyr=TimeGyr)

def evolve_single_halo(
    ts_m: float,
    ts_r: float,
    gcini_path: Path,
    depos_path: Path,
    gcfin_path: Path,
    haloevo_path: Optional[Path] = None,
    tun: Optional[Tunables] = None,
    verbose: bool = True,
    *,
    sersic_n: float = 2.2,
    final_redshift: float = 0.0,
    trace_path: Optional[Path] = None,
    eddington_ratio: float = 0.0,
    EddingtonMode: str = "continuous",
    AccretionTime: float = AccretionTimeDefault,
    P3: float = 0.5,
    inventory_redshifts: Optional[Sequence[float]] = None,
    RHMode: str = "none",
    DisruptMode: str = "rho_h",
    CentralBHImports: Sequence[dict] = (),
    SMSState: Optional[dict] = None,
    BackgroundRows=None,
) -> Tuple[np.ndarray, np.ndarray, List[dict], Dict[float, float]]:
    """Evolve one halo's GC system from formation to final_redshift.

    The state is stored in legacy units for direct compatibility with the
    historical tables:

    - GC masses are kept internally in units of 1e5 Msun
    - times are cosmic time in Gyr
    - radii are kpc
    """

    ValidateGCStructureModes(RHMode=RHMode, DisruptMode=DisruptMode)
    if RHMode == "evo":
        check_finite_positive(ts_m, name="Mass timestep factor")
        check_finite_positive(ts_r, name="Structure/orbit timestep factor")
    tun = tun or Tunables()
    if haloevo_path is None:
        raise ValueError("haloevo_path is required")
    if sersic_n <= 0.0:
        raise ValueError("sersic_n must be positive")
    final_redshift = check_finite_non_negative(final_redshift, name="Final redshift")
    eddington_ratio = check_finite_non_negative(eddington_ratio, name="Eddington ratio f_Eddington")
    AccretionTime = check_finite_positive(AccretionTime, name="Accretion time (<=1: dynamical fraction; >1: Myr)")
    if EddingtonMode not in ("continuous", "episodic"):
        raise ValueError("EddingtonMode must be continuous or episodic.")
    AccretionEpisodes = () # derived per halo; never loaded from an episode file


    gc_init = _numeric_rows(gcini_path)
    n_gc = gc_init.shape[0]
    n_columns = gc_init.shape[1]
    AllowedSchemas = (13, 21, 22) if RHMode == "evo" else (13, 20)
    if n_columns not in AllowedSchemas:
        raise ValueError(f"GCini {gcini_path}: {n_columns} columns for --r_h {RHMode}; "
                         f"expected {AllowedSchemas}. Continuations require current_r_h_pc.")

    import_depo_channels = np.zeros((n_gc, 3), dtype=float)
    is_deposit_only = np.zeros(n_gc, dtype=bool)
    if n_columns in (20, 21, 22):
        m_gc_init = np.asarray(gc_init[:, 7], dtype=float) / 1.0e5
        z_gc_init = np.asarray(gc_init[:, 8], dtype=float)
        t_gc_init = np.array([Redshift2CosmicAge(z=z, time_unit="Gyr") for z in z_gc_init], dtype=float)
        m_gc_current = np.power(10.0, np.asarray(gc_init[:, 5], dtype=float)) / 1.0e5
        z_gc_current = np.asarray(gc_init[:, 6], dtype=float)
        t_gc_current = np.array([Redshift2CosmicAge(z=z, time_unit="Gyr") for z in z_gc_current], dtype=float)
        r_gc_init = gc_init[:, 10].astype(float)
        m_imbh_init = np.asarray(gc_init[:, 13], dtype=float) / 1.0e5
        m_imbh = np.asarray(gc_init[:, 14], dtype=float) / 1.0e5
        import_depo_channels = np.maximum(np.asarray(gc_init[:, 16:19], dtype=float), 0.0) / 1.0e5
        deposit_only_values = np.asarray(gc_init[:, 19], dtype=np.int64)
        if np.any((deposit_only_values != 0) & (deposit_only_values != 1)):
            raise ValueError("GCini deposit_only values must be exactly 0 or 1.")
        is_deposit_only = deposit_only_values == 1
        m_gc_current[is_deposit_only] = 0.0
        m_imbh_init[is_deposit_only] = 0.0
        m_imbh[is_deposit_only] = 0.0
        r_gc_init[is_deposit_only] = MIN_RAD_KPC
    else:
        m_gc_init = 10.0 ** (gc_init[:, 6] - 5.0)
        r_gc_init = gc_init[:, 9].astype(float)
        t_gc_init = np.array([Redshift2CosmicAge(z=z, time_unit="Gyr") for z in gc_init[:, 7]], dtype=float)
        m_gc_current = m_gc_init.copy()
        t_gc_current = t_gc_init.copy()
        m_imbh_init = np.asarray(gc_init[:, 12], dtype=float) / 1.0e5
        m_imbh = m_imbh_init.copy()

    t_end = Redshift2CosmicAge(z=final_redshift, time_unit="Gyr")
    if np.any(t_gc_current > t_end + 1.0e-10):
        raise ValueError(
            "GCini contains clusters whose current segment start is after the requested final_redshift. "
            "Regenerate the formation catalogue or branch-continuation rows with a consistent final redshift."
        )

    if np.any(~np.isfinite(m_imbh)):
        raise ValueError("IMBH masses must be finite.")
    if np.any(~np.isfinite(m_imbh_init)):
        raise ValueError("Initial IMBH seed masses must be finite.")
    if np.any(m_imbh < 0.0):
        raise ValueError("IMBH masses must be non-negative.")
    if np.any(m_imbh_init < 0.0):
        raise ValueError("Initial IMBH seed masses must be non-negative.")
    SMSMass = None
    SMSRowByIndex = {}
    if SMSState is not None:
        SMSState["Records"] = {int(Key): Value for Key, Value in SMSState["Records"].items()}
        SMSState.setdefault("Events", [])
        SMSState.setdefault("Samples", [])
        SMSState.setdefault("OrdinaryNSCSamples", [])
        from sms import NuclearSMSMassAt, WithNuclearSMS
        SMSMass = np.zeros(n_gc, dtype=float)
        InputIndices = (np.asarray(gc_init[:, 15], dtype=np.int64) if n_columns != 13
                        else np.arange(1, n_gc + 1, dtype=np.int64))
        for RowIndex, GlobalIndex in enumerate(InputIndices):
            if is_deposit_only[RowIndex]:
                continue
            SMSRowByIndex[int(GlobalIndex)] = RowIndex
            Record = SMSState["Records"].get(int(GlobalIndex))
            if Record is None:
                if m_imbh_init[RowIndex] * 1.0e5 >= MIN_SEED_MSUN:
                    raise ValueError("SMS-enabled input lacks its immutable product state.")
                continue
            if not Record["Collapsed"]:
                SMSMass[RowIndex] = float(Record["LiveMassMsun"]) / 1.0e5
                m_imbh[RowIndex] = 0.0
            t_gc_init[RowIndex] = float(Record["BirthTimeGyr"])
            t_gc_current[RowIndex] = float(Record["HostStartGyr"])
        ProtectedVector = m_imbh + SMSMass
    else:
        ProtectedVector = m_imbh
    m_gc = np.maximum(m_gc_current, 0.0)
    r_gc = r_gc_init.copy()
    t_gc = t_gc_current.copy()
    t_depo_age = t_gc_current.copy()
    t_gc_segment_start = t_gc_current.copy()
    status = np.full(n_gc, STAT_ALIVE, dtype=int)
    is_wanderer = ProtectedVector >= (m_gc - 1.0e-12)
    if n_columns == 22:
        ContinuationWanderers = np.asarray(gc_init[:, 21], dtype=np.int64) == 1
        if np.any(ContinuationWanderers & (is_deposit_only | (ProtectedVector <= 0.0))):
            raise ValueError("Naked-BH continuation flags require a live, positive-mass BH.")
        # This bounds serialization roundoff for an explicitly identified BH.
        # It does not widen the physical threshold for ordinary stellar rows.
        if np.any(ContinuationWanderers & (
            np.abs(m_gc - ProtectedVector)
            > 64.0 * np.finfo(float).eps * np.maximum(m_gc, ProtectedVector)
        )):
            raise ValueError("Naked-BH continuation mass disagrees with its BH mass.")
        is_wanderer = ContinuationWanderers
    is_wanderer[is_deposit_only] = False
    m_gc[is_wanderer] = ProtectedVector[is_wanderer]
    if SMSState is not None:
        for Row in np.flatnonzero(is_wanderer & (SMSMass > 0.0)):
            SMSState["Records"][int(InputIndices[Row])]["State"] = "bare"
    status[is_deposit_only] = STAT_DISRUPT
    HalfMassRadiiPc = None
    if RHMode == "evo":
        HalfMassRadiiPc = np.zeros(n_gc, dtype=float)
        StructuralMask = (~is_deposit_only) & (~is_wanderer) & (r_gc > MIN_RAD_KPC)
        BirthOrCurrentRadii = np.asarray(gc_init[:, 10 if n_columns == 13 else 20], dtype=float)
        if np.any(~np.isfinite(BirthOrCurrentRadii)) or np.any(BirthOrCurrentRadii < 0.0):
            raise ValueError("GCini structural radii must be finite and non-negative.")
        if np.any(BirthOrCurrentRadii[StructuralMask] <= 0.0):
            raise ValueError("Active stellar GCs require positive current half-mass radii.")
        HalfMassRadiiPc[StructuralMask] = BirthOrCurrentRadii[StructuralMask]
        if n_columns in (21, 22) and np.any(BirthOrCurrentRadii[~StructuralMask] != 0.0):
            raise ValueError("Inactive, sink, and naked-BH continuation radii must be 0.")
    m_imbh_final = 1.0e5 * m_imbh.copy()
    global_gc_index = np.arange(1, n_gc + 1, dtype=np.int64)
    if n_columns in (20, 21, 22):
        global_gc_index = np.asarray(
            [parse_exact_int64(value, name="GCini global index") for value in gc_init[:, 15]],
            dtype=np.int64,
        )

    if int(tun.binnub) < 2:
        raise ValueError("binnub must be at least 2 so bin 1 can remain the fixed 0-1 pc aperture.")
    r_min = MIN_RAD_KPC
    r_max = max(float(np.max(r_gc_init)), r_min * 1.0001)
    log_r_min = math.log10(r_min)
    log_r_max = math.log10(r_max)
    inv_log_span = 0.0 if log_r_max <= log_r_min else 1.0 / (log_r_max - log_r_min)
    frac = np.arange(tun.binnub, dtype=float) / float(tun.binnub - 1)
    edges = 10.0 ** (log_r_min + (log_r_max - log_r_min) * frac)
    bin_edges = np.concatenate(([0.0], edges))
    bin_gc = np.array(
        [assign_bin_fast(rr, log_r_min, inv_log_span, tun.binnub) for rr in r_gc],
        dtype=int,
    )

    depo = np.zeros((n_gc, tun.binnub, 3), dtype=float)
    m_sumbin_total = np.zeros((n_gc, 3), dtype=float)
    m_sumgc_total = np.zeros((tun.binnub, 3), dtype=float)
    PendingDeposits = is_deposit_only.copy()
    def ImportDeposits(*, TimeGyr):
        Ids = np.flatnonzero(PendingDeposits & (t_gc_current <= TimeGyr))
        if Ids.size:
            depo[Ids, 0, :] = import_depo_channels[Ids]
            m_sumbin_total[Ids] = import_depo_channels[Ids]
            m_sumgc_total[0] += import_depo_channels[Ids].sum(axis=0)
            PendingDeposits[Ids] = False
    final_stellar_mass = np.zeros(n_gc, dtype=float)
    has_entered_nsc = np.zeros(n_gc, dtype=bool)
    central_history: List[dict] = []
    M_star_arrived_1pc_msun = 0.0
    M_SMBH_init_msun = 0.0
    M_SMBH_entry_msun = 0.0
    M_BH_msun = 0.0
    t_smbh_current_gyr = 0.0

    inventory_targets: List[Tuple[float, float]] = []
    if inventory_redshifts is not None:
        seen_inventory_z: set[float] = set()
        for z_value in inventory_redshifts:
            z_float = float(z_value)
            if (not np.isfinite(z_float)) or z_float < 0.0:
                raise ValueError(f"Invalid inventory output redshift: {z_value}")
            if z_float in seen_inventory_z:
                continue
            seen_inventory_z.add(z_float)
            t_target = float(Redshift2CosmicAge(z_float, time_unit="Gyr"))
            if t_target <= t_end + 1.0e-10:
                inventory_targets.append((z_float, min(t_target, t_end)))
    # Label the endpoint with its actual redshift, including satellite segment endpoints.
    if not any(abs(z - final_redshift) < 1.0e-12 for z, _ in inventory_targets):
        inventory_targets.append((float(final_redshift), t_end))
    inventory_by_z: Dict[float, float] = {}
    pending_inventory_targets = sorted(inventory_targets, key=lambda item: item[1])
    min_segment_start_gyr = float(np.min(t_gc))
    while pending_inventory_targets and pending_inventory_targets[0][1] < min_segment_start_gyr - 1.0e-10:
        z_value, _ = pending_inventory_targets.pop(0)
        inventory_by_z[float(z_value)] = 0.0

    # The optional background can decrease in mass. It is a single branch,
    # and must never be used for episodic BH or GC trigger decisions.
    halo = read_haloevo_mpb(haloevo_path) if BackgroundRows is None else BackgroundRows
    if BackgroundRows is not None and (not np.isfinite(halo).all() or np.any(np.diff(halo[:,1])>=0)):
        raise ValueError("Invalid physical branch history")
    if halo.shape[0] == 0:
        raise ValueError(f"No usable halo rows found in {haloevo_path}")
    if EddingtonMode == "episodic":
        AccretionTree = read_haloevo_mpb(haloevo_path, KeepTreeIds=True)
        AccretionEpisodes = BuildAccretionEpisodes(
            TreeRows=AccretionTree,
            BranchId=fixed_tree_mpb_branch_id(AccretionTree[:, 0], AccretionTree[:, 3]),
            P3=P3, FinalTimeGyr=t_end, AccretionTime=AccretionTime,
        )
    mhalo = 10.0 ** (halo[:, 0] - 9.0)
    redshift_halo = halo[:, 1].astype(float)
    bg_time = np.array([Redshift2CosmicAge(z=z, time_unit="Gyr") for z in redshift_halo], dtype=float)
    spin_norm = np.sqrt(np.sum(halo[:, 2:5] ** 2, axis=1)) * 1.0e3 / ReducedH0 # kpc(km/s)/h --> pc(km/s)

    base_block_edges = np.linspace(0.0, t_end, int(tun.t_div) + 1, dtype=float)
    inventory_edge_times = np.asarray([t for _, t in pending_inventory_targets], dtype=float)
    BHImportTimes = np.asarray(
        [float(Event["t_cosmic_gyr"]) for Event in CentralBHImports], dtype=float,
    ) if DisruptMode == "Jacobi" else np.empty(0, dtype=float)
    if np.any(~np.isfinite(BHImportTimes)) or np.any(BHImportTimes < 0.0):
        raise ValueError("Central BH import times must be finite and non-negative.")
    SMSBoundaries = np.empty(0)
    if SMSState is not None:
        SMSBoundaries = np.asarray([
            Value for Record in SMSState["Records"].values()
            for Value in (Record["BirthTimeGyr"], Record["CollapseTimeGyr"], Record["HostStartGyr"])
        ], dtype=float)
    block_edges = np.unique(np.concatenate((base_block_edges, inventory_edge_times, BHImportTimes, SMSBoundaries, t_gc_current[is_deposit_only | (r_gc_init <= MIN_RAD_KPC)])))
    block_edges = block_edges[(block_edges >= 0.0) & (block_edges <= t_end + 1.0e-12)]
    block_edges[-1] = t_end
    FirstTimeGyr = float(np.min(t_gc))
    if SMSState is not None:
        NuclearStarts = [Record["HostStartGyr"] for Record in SMSState["Records"].values()
                         if Record["State"] == "nuclear" and not Record["Collapsed"]]
        if NuclearStarts:
            FirstTimeGyr = min(FirstTimeGyr, min(NuclearStarts))
    tpos = int(np.searchsorted(block_edges, FirstTimeGyr, side="left"))
    tpos = max(1, min(len(block_edges) - 1, tpos))
    tposini = tpos - 1
    n_blocks_to_run = max(len(block_edges) - 1 - tposini, 1)
    snap_pos = 0
    start = time.time()
    dt_gc = np.full(n_gc, t_end, dtype=float)
    mdot_td = np.zeros(n_gc, dtype=float)
    rdot_df = np.zeros(n_gc, dtype=float)
    sink_after_step = np.zeros(n_gc, dtype=bool)

    if depos_path.exists():
        depos_path.unlink()
    with depos_path.open("w") as fdep:
        fdep.write("# " + DEPOS_HEADER.replace("\n", "\n# ") + "\n")
    trace_fh = None
    if trace_path is not None:
        trace_path = Path(trace_path)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        if trace_path.exists():
            trace_path.unlink()
        trace_fh = trace_path.open("w")
        TraceHeader = GCStructureHeader(Header=TRACE_HEADER, RHMode=RHMode,
                                        Columns="r_h_pc rho_h_msun_kpc3 r_J_pc r_h_over_r_J")
        trace_fh.write("# " + TraceHeader.replace("\n", "\n# ") + "\n")
    trace_index = 0
    JacobiProfile = None
    BHField = CentralBHField(
        Imports=CentralBHImports, EddingtonRatio=eddington_ratio,
        EddingtonMode=EddingtonMode, AccretionEpisodes=AccretionEpisodes,
    ) if DisruptMode == "Jacobi" else None
    LowNWarned = set() if RHMode == "evo" else None
    BHComponentWarned = set() if RHMode == "evo" else None
    RadiusDiagnostics = {
        "min_effective_N": math.inf, "max_bound_BH_fraction": 0.0,
        "max_r_J_over_R": 0.0, "max_cluster_over_host_mass": 0.0,
    } if RHMode == "evo" else None

    spin_now = float(spin_norm[0]) if len(spin_norm) > 0 else 0.0
    masshalo = float(mhalo[0]) if len(mhalo) > 0 else 0.0
    #redshift_now = float(redshift_halo[0]) if len(redshift_halo) > 0 else 0.0
    sersic_re_now = 1.0
    t_l_block = 0.0
    eff_rad_source_count = 0

    def resolve_current_background_re() -> float:
        nonlocal eff_rad_source_count
        re_kpc = calcRe(Mhalo_1e9Msun=masshalo, t_Gyr=t_l_block, j=spin_now)
        eff_rad_source_count += 1
        check_finite_positive(re_kpc, name="Resolved effective radius in kpc re_kpc")
        return float(re_kpc)

    def ProtectedMass(*, Index):
        return float(m_imbh[Index]) if SMSMass is None else float(m_imbh[Index] + SMSMass[Index])

    def HasSMSOrigin(*, Index):
        return (SMSState is not None
                and SMSState["Records"].get(int(global_gc_index[Index]), {}).get("CollisionProductBirthMsun", 0.0) > 0.0)

    def remaining_stellar_mass(i: int) -> float:
        return max(float(m_gc[i] - ProtectedMass(Index=i)), 0.0)

    def current_status_for_trace(i: int) -> int:
        if status[i] == STAT_ALIVE and is_wanderer[i]:
            return STAT_WANDER
        return int(status[i])

    def write_trace_row(i: int, phase: str) -> None:
        nonlocal trace_index
        if trace_fh is None:
            return
        trace_index += 1
        t_now = float(t_gc[i])
        StructureTrace = ""
        if HalfMassRadiiPc is not None:
            RadiusPc = float(HalfMassRadiiPc[i])
            Density, JacobiPc, Filling = math.nan, math.nan, math.nan
            if RadiusPc > 0.0 and m_gc[i] > m_imbh[i]:
                Density = HalfMassDensity(MassMsun=1.0e5 * float(m_gc[i]), RadiusPc=RadiusPc)
                if DisruptMode == "Jacobi" and JacobiProfile is not None and r_gc[i] > MIN_RAD_KPC:
                    JacobiPc = CurrentJacobiPc(Index=i, Prefix=_prefix_from_sumgc_total(m_sumgc_total))
                    Filling = RadiusPc / JacobiPc
            StructureTrace = f" {RadiusPc:.10e} {Density:.10e} {JacobiPc:.10e} {Filling:.10e}"
        trace_fh.write(
            f"{trace_index:d} {phase} {i + 1:d} {current_status_for_trace(i):d} "
            f"{t_now:.10e} {CosmicAge2Redshift(t_now, time_unit='Gyr'):.10e} "
            f"{r_gc[i]:.10e} {1.0e5 * m_gc[i]:.10e} {int(bin_gc[i]):d}{StructureTrace}\n"
        )

    def gc_warning_context(i: int, phase: str) -> str:
        return (
            f"phase={phase} "
            f"gc_index={i + 1} "
            f"global_gc_index={int(global_gc_index[i])} "
            f"status={int(status[i])} "
            f"t_cosmic_gyr={float(t_gc[i]):.10e} "
            f"redshift={float(CosmicAge2Redshift(float(t_gc[i]), time_unit='Gyr')):.10e} "
            f"r_kpc={float(r_gc[i]):.10e} "
            f"min_rad_kpc={float(MIN_RAD_KPC):.10e} "
            f"bin_index={int(bin_gc[i])} "
            f"m_gc_msun={1.0e5 * float(m_gc[i]):.10e} "
            f"m_imbh_msun={1.0e5 * float(m_imbh[i]):.10e} "
            f"m_imbh_init_msun={1.0e5 * float(m_imbh_init[i]):.10e} "
            f"is_wanderer={bool(is_wanderer[i])} "
            f"has_entered_nsc={bool(has_entered_nsc[i])} "
            f"gcini_path={gcini_path}"
        )

    def advance_central_bh_to(t_target_gyr: float) -> None:
        nonlocal M_BH_msun, t_smbh_current_gyr
        t_target = min(max(float(t_target_gyr), 0.0), t_end)
        dt_gyr = max(t_target - float(t_smbh_current_gyr), 0.0)
        if EddingtonMode == "episodic":
            dt_gyr = ActiveAccretionTime(
                StartGyr=float(t_smbh_current_gyr), EndGyr=max(t_target, float(t_smbh_current_gyr)),
                AccretionEpisodes=AccretionEpisodes,
            )
        M_BH_msun = float(grow_eddington_mass_msun(M_BH=M_BH_msun, dt_Gyr=dt_gyr, f_Eddington=eddington_ratio))
        t_smbh_current_gyr = float(t_target)

    def sample_pending_imbh_inventory(t_sample_gyr: float) -> None:
        nonlocal pending_inventory_targets
        t_sample = float(t_sample_gyr)
        ready: List[Tuple[float, float]] = []
        while pending_inventory_targets and pending_inventory_targets[0][1] <= t_sample + 1.0e-10:
            ready.append(pending_inventory_targets.pop(0))
        if not ready:
            return
        non_sunk_seeded = (m_imbh_init > 0.0) & (~has_entered_nsc) & (t_gc_segment_start <= t_sample + 1.0e-10)
        inventory_msun = float(np.sum(1.0e5 * np.maximum(m_imbh[non_sunk_seeded], 0.0)))
        for z_value, _ in ready:
            inventory_by_z[float(z_value)] = inventory_msun

    def cap_bound_mass_loss(i: int, dm: float) -> float:
        loss = min(max(float(dm), 0.0), float(m_gc[i]))
        if ProtectedMass(Index=i) > 0.0:
            loss = min(loss, max(float(m_gc[i] - ProtectedMass(Index=i)), 0.0))
        return loss

    def age_deposited_stars(
        i: int, # cluster index
        t_tgt_Gyr: float, # t + \Delta t
        Mi_1e5Msun: float, # current cluster mass in 1e5 Msun
        sumbin_col2_override: Optional[float] = None,
    ) -> float:
        """Age deposited stars up to ``t_target_gyr`` and return bound stellar wind loss."""
        check_finite_non_negative(Mi_1e5Msun, "Current cluster mass in 1e5 Msun Mi_1e5Msun")

        #if m_gc_init[i] <= 1.0e-2:
        #    t_depo_age[i] = min(max(float(t_target_gyr), float(t_depo_age[i])), t_end)
        #    return 0.0
        t_prev = t_depo_age[i]
        t_tgt = min(max(t_tgt_Gyr, t_prev), t_end)
        #if t_target <= t_prev + 1.0e-14:
        #    return 0.0
        delta_swf = f_SE(t_tgt - t_gc_init[i]) - f_SE(t_prev - t_gc_init[i])
        depos_col2 = float(m_sumbin_total[i, 2] if sumbin_col2_override is None else sumbin_col2_override)
        # Neither pre-existing BHs nor live protected products lose ordinary stellar winds.
        OrdinaryBound = max(Mi_1e5Msun - ProtectedMass(Index=i), 0.0)
        OrdinaryBirth = max(m_gc_init[i] - m_imbh_init[i], 0.0)
        denom = OrdinaryBound + depos_col2
        bound_loss = 0.0
        if denom > 0.0 and delta_swf != 0.0:
            # Empty bins remove exactly zero mass; keep nonempty bins ordered.
            for l in np.flatnonzero(depo[i, :, 2]):
                dM_star = (m_gc_init[i] - m_imbh_init[i]) * depo[i, l, 2] / denom * delta_swf
                new_val = max(0.0, depo[i, l, 2] - dM_star)
                removed = depo[i, l, 2] - new_val
                depo[i, l, 2] = new_val
                m_sumbin_total[i, 2] -= removed
                m_sumgc_total[l, 2] -= removed
            bound_loss = OrdinaryBirth * OrdinaryBound / denom * delta_swf
        t_depo_age[i] = t_tgt
        return bound_loss

    FastWind = WindKernel()
    if FastWind is not None:
        # 13-column formation tables can carry object-typed masses.
        WindBirthMass = np.ascontiguousarray(m_gc_init, dtype=np.float64)

    def age_inactive_deposits(t_target_gyr: float) -> None:
        if FastWind is not None:
            idx = np.flatnonzero((status != STAT_ALIVE) & (m_sumbin_total[:, 2] > 0.0))
            if idx.size:
                FastWind(len(idx), tun.binnub, min(t_target_gyr, t_end), idx, t_depo_age,
                         t_gc_init, WindBirthMass, m_imbh_init, depo, m_sumbin_total, m_sumgc_total)
            return
        # Select in NumPy, then age the same eligible rows in ascending order.
        for j in np.flatnonzero((status != STAT_ALIVE) & (m_sumbin_total[:, 2] > 0.0)):
            age_deposited_stars(j, float(t_target_gyr), 0.0)

    def deposit_remaining_stars(i: int, bin_index: int) -> None:
        _deposit_amount(i, bin_index, remaining_stellar_mass(i), depo, m_sumbin_total, m_sumgc_total)

    def enter_wanderer(i: int, bin_index: int, *, deposit_stars: bool) -> None:
        if status[i] != STAT_ALIVE:
            return
        if ProtectedMass(Index=i) <= 0.0:
            return
        if deposit_stars:
            deposit_remaining_stars(i, bin_index)
        m_gc[i] = ProtectedMass(Index=i)
        is_wanderer[i] = True
        if SMSState is not None and SMSMass[i] > 0.0:
            SMSState["Records"][int(global_gc_index[i])]["State"] = "bare"
        if HalfMassRadiiPc is not None:
            HalfMassRadiiPc[i] = 0.0

    def record_nsc_entry(i: int, bin_index: int, t_event_gyr: float) -> None:
        """Terminate one object that has entered the fixed 1 pc central sink."""

        nonlocal M_star_arrived_1pc_msun, M_SMBH_init_msun, M_SMBH_entry_msun, M_BH_msun
        if status[i] != STAT_ALIVE or has_entered_nsc[i]:
            return
        t_event = min(max(float(t_event_gyr), 1.0e-12), t_end)
        # Collapse is committed first at a tied sink/collapse boundary.
        ApplySMSCollapses(TimeGyr=t_event)
        if SMSMass is not None and SMSMass[i] > 0:
            index = int(global_gc_index[i])
            record = SMSState["Records"][index]
            record.update(ArrivalTimeGyr=t_event, CurrentRadiusKpc=0.0,
                          CollapseTimeGyr=t_event, BHFormationTimeGyr=t_event)
            SMSState["Events"].append({**record, "Event": "nuclear_arrival", "TimeGyr": t_event})
            # Collapse on the carrier, then use the ordinary sink bookkeeping once.
            Queue.append((t_event, index))
            ApplySMSCollapses(TimeGyr=t_event)
        advance_central_bh_to(t_event)
        if HalfMassRadiiPc is not None and HalfMassRadiiPc[i] > 0.0:
            write_trace_row(i, "sink_pre_clear")
        stellar_1e5 = remaining_stellar_mass(i)
        bh_1e5 = max(float(m_imbh[i]), 0.0)
        delta_stellar_arrival = 0.0
        delta_smbh_init = 1.0e5 * max(float(m_imbh_init[i]), 0.0) if bh_1e5 > 0.0 else 0.0
        delta_smbh_entry = 1.0e5 * bh_1e5

        if stellar_1e5 > 0.0 and (not is_wanderer[i]):
            delta_stellar_arrival = 1.0e5 * stellar_1e5
            final_stellar_mass[i] = delta_stellar_arrival
            _deposit_amount(i, 1, stellar_1e5, depo, m_sumbin_total, m_sumgc_total)
            status[i] = STAT_SUNK_GC
        else:
            final_stellar_mass[i] = 0.0
            status[i] = STAT_SUNK_BH

        if HasSMSOrigin(Index=i):
            Record = SMSState["Records"][int(global_gc_index[i])]
            Record["State"] = "nuclear"
            Record["ArrivalTimeGyr"] = t_event
            Record["CurrentRadiusKpc"] = 0.0
            SampleSMSRecord(Index=i, TimeGyr=t_event)
        if HasSMSOrigin(Index=i) and bh_1e5 > 0.0:
            SMSState["Events"].append({
                **SMSState["Records"][int(global_gc_index[i])],
                "Event": "nuclear_incorporation", "TimeGyr": t_event,
                "ActualBHMassMsun": delta_smbh_entry})
        M_star_arrived_1pc_msun += delta_stellar_arrival
        M_SMBH_init_msun += delta_smbh_init
        M_SMBH_entry_msun += delta_smbh_entry
        M_BH_msun += delta_smbh_entry
        has_entered_nsc[i] = True
        m_imbh_final[i] = delta_smbh_entry
        m_gc[i] = 0.0
        if HalfMassRadiiPc is not None:
            HalfMassRadiiPc[i] = 0.0
        t_gc[i] = t_event
        t_depo_age[i] = t_event
        r_gc[i] = min(float(r_gc[i]), MIN_RAD_KPC)
        bin_gc[i] = 1
        dt_gc[i] = t_end
        central_history.append(
            {
                "gc_index": int(i + 1),
                **({"GlobalIndex": int(global_gc_index[i])} if SMSState is not None else {}),
                "status": int(status[i]),
                "t_cosmic_gyr": float(t_event),
                "redshift": float(CosmicAge2Redshift(t_event, time_unit="Gyr")),
                "delta_M_star_arrived_1pc": float(delta_stellar_arrival),
                "delta_M_SMBH_init": float(delta_smbh_init),
                "delta_M_SMBH_entry": float(delta_smbh_entry),
                "M_star_arrived_1pc": float(M_star_arrived_1pc_msun),
                "M_SMBH_init": float(M_SMBH_init_msun),
                "M_SMBH_entry": float(M_SMBH_entry_msun),
                "M_SMBH_current": float(M_BH_msun),
            }
        )

    def sink_bound_gc(i: int, bin_index: int) -> None:
        record_nsc_entry(i, bin_index, float(t_gc[i]))

    def stop_if_already_inside_nsc(i: int, phase: str) -> bool:
        if status[i] != STAT_ALIVE or has_entered_nsc[i]:
            return True
        if r_gc[i] <= MIN_RAD_KPC:
            if r_gc[i] <= 0.0:
                warnings.warn(
                    "GC reached r_final_kpc <= 0.0 before NSC entry bookkeeping; preserving 0.0. "
                    + gc_warning_context(i, phase),
                    RuntimeWarning,
                    stacklevel=2,
                )
            record_nsc_entry(i, int(bin_gc[i]), float(t_gc[i]))
            return True
        return False

    def rho_bg_current_block(r_now: float) -> float:
        rr = float(r_now)
        if rr <= MIN_RAD_KPC:
            raise ValueError(
                "Background density requested inside the fixed 1 pc sink. "
                f"r_kpc={rr:.10e}; {gcini_path}"
            )
        return rho_bkgd(rr, sersic_re_now, masshalo, t_l_block, tun)

    def rho_components(
        r_now: float,
        bin_index: int,
        prefix_snapshot: np.ndarray,
    ) -> Tuple[float, float, float]:
        m_enclose = _enclosed_mass_before_bin_from_prefix(bin_index, prefix_snapshot)
        rho_bg = rho_bg_current_block(r_now)
        rho_tot = rho_bg + (m_enclose * 1.0e5) / ((4.0 / 3.0) * PI * (float(r_now) ** 3))
        return m_enclose, rho_bg, rho_tot

    def current_rdot(
        mass_df: float,
        i: int,
        prefix_snapshot: np.ndarray,
    ) -> Tuple[float, bool]:
        if r_gc[i] <= MIN_RAD_KPC:
            return 0.0, True
        b_now = assign_bin_fast(r_gc[i], log_r_min, inv_log_span, tun.binnub)
        m_enclose, rho_bg, _ = rho_components(r_gc[i], b_now, prefix_snapshot)
        drdt_DF = drdt_DF_RK4(
            M_GC_1e5Msun=mass_df,
            r_kpc=r_gc[i],
            dt_Gyr=dt_gc[i],
            rho_bg_current=rho_bg,
            m_enclosed_current_1e5=m_enclose,
            prefix_snapshot=prefix_snapshot,
            log_r_min=log_r_min,
            inv_log_span=inv_log_span,
            binnub=tun.binnub,
            sersic_re_now=sersic_re_now,
            masshalo=masshalo,
            t_l_gyr=t_l_block,
            tun=tun,
        )
        if drdt_DF is None:
            return 0.0, True
        return drdt_DF, False


    Queue = sorted(((r["CollapseTimeGyr"], i) for i,r in SMSState["Records"].items()
                    if not r["Collapsed"]), reverse=True) if SMSState else []
    def ApplySMSCollapses(*, TimeGyr):
        nonlocal M_BH_msun, M_SMBH_init_msun, M_SMBH_entry_msun
        while Queue and Queue[-1][0] <= TimeGyr:
            _, Index = Queue.pop()
            Record = SMSState["Records"][Index]
            if Record["Collapsed"]:  # superseded natural collapse
                continue
            MassMsun = float(Record["LiveMassMsun"])
            CollapseGyr = float(Record["CollapseTimeGyr"])
            if CollapseGyr < Record["HostStartGyr"]:
                raise ValueError("Imported SMS collapsed before import but is still marked stellar.")
            Record["Collapsed"] = True
            Record["BHBirthRecorded"] = True
            Record["LiveMassMsun"] = 0.0
            if Index in SMSRowByIndex:
                Row = SMSRowByIndex[Index]
                SMSMass[Row] = 0.0
                m_imbh[Row] = MassMsun / 1.0e5
                if has_entered_nsc[Row]:
                    m_imbh_final[Row] = MassMsun
            if Record["State"] == "nuclear":
                advance_central_bh_to(CollapseGyr)
                M_BH_msun += MassMsun
                M_SMBH_init_msun += MassMsun
                M_SMBH_entry_msun += MassMsun
                central_history.append({
                    "gc_index": int(SMSRowByIndex[Index] + 1) if Index in SMSRowByIndex else -1,
                    "GlobalIndex": int(Index), "status": STAT_SUNK_BH,
                    "t_cosmic_gyr": CollapseGyr,
                    "redshift": float(CosmicAge2Redshift(t=CollapseGyr, time_unit="Gyr")),
                    "delta_M_star_arrived_1pc": 0.0, "delta_M_SMBH_init": MassMsun,
                    "delta_M_SMBH_entry": MassMsun, "delta_M_SMBH_current": MassMsun,
                    "M_star_arrived_1pc": M_star_arrived_1pc_msun, "M_SMBH_init": M_SMBH_init_msun,
                    "M_SMBH_entry": M_SMBH_entry_msun, "M_SMBH_current": M_BH_msun,
                    "event_type": "sms_collapse"})
            for Kind in (("collapse", "bh_birth", "nuclear_incorporation")
                         if Record["State"] == "nuclear" else ("collapse", "bh_birth")):
                SMSState["Events"].append({
                    **Record, "Event": Kind, "TimeGyr": CollapseGyr,
                    "ActualBHMassMsun": MassMsun})

    def SampleSMSRecord(*, Index, TimeGyr):
        if SMSState is None:
            return
        Record = SMSState["Records"].get(int(global_gc_index[Index]))
        if Record is None or TimeGyr < max(Record["BirthTimeGyr"], Record["HostStartGyr"]):
            return
        if Record["State"] != "nuclear":
            Record["CurrentRadiusKpc"] = float(r_gc[Index])
        SMSState["Samples"].append({
            "BranchId": SMSState["BranchId"], "GlobalIndex": int(global_gc_index[Index]),
            "TimeGyr": float(TimeGyr), "RadiusKpc": float(Record["CurrentRadiusKpc"]),
            "OrdinaryMassMsun": 1.0e5 * remaining_stellar_mass(Index),
            "LiveMassMsun": (Record["CollisionProductBirthMsun"]
                            if TimeGyr < Record["CollapseTimeGyr"] else 0.0),
            "ActualBHMassMsun": (float(m_imbh[Index])*1e5 if
                                 Record["BHFormationTimeGyr"] is not None
                                 and Record["BHFormationTimeGyr"] <= TimeGyr else 0.0),
            "State": Record["State"], "Collapsed": TimeGyr >= Record["CollapseTimeGyr"]})

    def SampleSMSState(*, TimeGyr):
        if SMSState is None:
            return
        for Index, Record in sorted(SMSState["Records"].items()):
            if Index in SMSRowByIndex:
                SampleSMSRecord(Index=SMSRowByIndex[Index], TimeGyr=TimeGyr)
            elif Record["State"] == "nuclear" and Record["HostStartGyr"] <= TimeGyr:
                SMSState["Samples"].append({
                    "BranchId": SMSState["BranchId"], "GlobalIndex": int(Index),
                    "TimeGyr": float(TimeGyr), "RadiusKpc": 0.0, "OrdinaryMassMsun": 0.0,
                    "LiveMassMsun": (Record["CollisionProductBirthMsun"]
                                    if TimeGyr < Record["CollapseTimeGyr"] else 0.0),
                    "ActualBHMassMsun": (Record["CollisionProductBirthMsun"]
                                        if TimeGyr >= Record["CollapseTimeGyr"] else 0.0),
                    "State": "nuclear", "Collapsed": TimeGyr >= Record["CollapseTimeGyr"]})

    def CurrentJacobiPc(*, Index, Prefix):
        if JacobiProfile is None or r_gc[Index] <= MIN_RAD_KPC:
            raise ValueError("Jacobi query before profile setup or inside the sink.")
        SmoothMass, SmoothDerivative = JacobiProfile.MassAndLogDerivative(RadiusKpc=float(r_gc[Index]))
        DepositMass, DepositDerivative = DepositedMassAndDerivative(
            RadiusKpc=float(r_gc[Index]), BinEdges=bin_edges, Prefix=Prefix,
        )
        CentralMass = BHField.MassAt(TimeGyr=float(t_gc[Index]), LocalHistory=central_history)
        if SMSState is not None:
            CentralMass += NuclearSMSMassAt(
                Records=SMSState["Records"].values(), TimeGyr=float(t_gc[Index]),
                BranchId=SMSState["BranchId"])
        RadiusPc = JacobiRadiusPc(
            MassMsun=1.0e5 * float(m_gc[Index]), RadiusKpc=float(r_gc[Index]),
            EnclosedMsun=SmoothMass + DepositMass + CentralMass,
            DerivativeMsun=SmoothDerivative + DepositDerivative,
        )
        RadiusDiagnostics["max_r_J_over_R"] = max(
            RadiusDiagnostics["max_r_J_over_R"], RadiusPc / (1.0e3 * float(r_gc[Index])),
        )
        RadiusDiagnostics["max_cluster_over_host_mass"] = max(
            RadiusDiagnostics["max_cluster_over_host_mass"],
            1.0e5 * float(m_gc[Index]) / (SmoothMass + DepositMass + CentralMass),
        )
        return RadiusPc

    def ShouldDisruptGC(*, Index, Prefix, RhoTot):
        if DisruptMode == "rho_h":
            Density = (cluster_halfmass_density(m_gc[Index]) if RHMode == "none"
                       else HalfMassDensity(MassMsun=1.0e5 * float(m_gc[Index]),
                                            RadiusPc=float(HalfMassRadiiPc[Index])))
            Disrupted = Density < RhoTot
        else:
            Disrupted = HalfMassRadiiPc[Index] >= CurrentJacobiPc(Index=Index, Prefix=Prefix)
        if Disrupted and RHMode == "evo":
            write_trace_row(Index, "disruption")
        return Disrupted

    def UpdateStructure(*, Index, Mass0, WindLoss, DtGyr):
        if HalfMassRadiiPc is None:
            return
        if is_wanderer[Index] or m_gc[Index] <= ProtectedMass(Index=Index) or status[Index] != STAT_ALIVE:
            HalfMassRadiiPc[Index] = 0.0
            return
        try:
            HalfMassRadiiPc[Index] = AdvanceHalfMassRadius(
                RadiusPc=float(HalfMassRadiiPc[Index]), Mass0Msun=1.0e5 * Mass0,
                Mass1Msun=1.0e5 * (Mass0 - WindLoss),
                Mass2Msun=1.0e5 * float(m_gc[Index]), DtGyr=DtGyr,
            )
        except (ValueError, OverflowError, ZeroDivisionError) as Error:
            raise ValueError("GC structure update failed: " + gc_warning_context(Index, "radius")) from Error

    def StructureStepLimit(*, Index, CandidateGyr):
        Mass = float(m_gc[Index])
        RadiusDiagnostics["min_effective_N"] = min(
            RadiusDiagnostics["min_effective_N"], Mass * 1.0e5 / MeanStellarMassMsun,
        )
        RadiusDiagnostics["max_bound_BH_fraction"] = max(
            RadiusDiagnostics["max_bound_BH_fraction"], float(m_imbh[Index]) / Mass,
        )
        if m_imbh[Index] >= Mass - m_imbh[Index] and Index not in BHComponentWarned:
            warnings.warn("BH holds at least half the bound mass: effective cluster radius "
                          "and single-component relaxation are outside their physical regime; "
                          + gc_warning_context(Index, "radius"), RuntimeWarning)
            BHComponentWarned.add(Index)
        RelaxationGyr = HalfMassRelaxationGyr(
            MassMsun=1.0e5 * Mass, RadiusPc=float(HalfMassRadiiPc[Index]),
        )
        if CoulombGamma * Mass * 1.0e5 / MeanStellarMassMsun < math.e and Index not in LowNWarned:
            warnings.warn("Low-N relaxation approximation uses lnLambda=1; "
                          + gc_warning_context(Index, "radius"), RuntimeWarning)
            LowNWarned.add(Index)
        DtGyr = min(CandidateGyr, ts_r * RelaxationGyr / RadiusEnergyFlux)
        for Attempt in range(64):
            if not DtGyr > 0.0 or not t_gc[Index] + DtGyr > t_gc[Index]:
                raise ValueError("GC structure timestep cannot advance floating-point time: "
                                 + gc_warning_context(Index, "radius_step"))
            OrdinaryMass = (Mass if SMSState is None
                            else max(Mass - ProtectedMass(Index=Index), 0.0))
            OrdinaryBirth = (float(m_gc_init[Index]) if SMSState is None
                             else max(float(m_gc_init[Index] - m_imbh_init[Index]), 0.0))
            Denominator = OrdinaryMass + float(m_sumbin_total[Index, 2])
            Wind = cap_bound_mass_loss(Index, (
                OrdinaryBirth * OrdinaryMass / Denominator
                * (f_SE(float(t_gc[Index] + DtGyr - t_gc_init[Index]))
                   - f_SE(float(t_depo_age[Index] - t_gc_init[Index])))
            )) if Denominator > 0.0 else 0.0
            Rate = RadiusEnergyFlux / RelaxationGyr + (
                Wind / DtGyr + 2.0 * float(mdot_td[Index])) / Mass
            if DtGyr * Rate <= ts_r * (1.0 + 16.0 * np.finfo(float).eps):
                return DtGyr
            DtGyr *= 0.5
        raise ValueError("GC structure timestep failed to converge: "
                         + gc_warning_context(Index, "radius_step"))

    def prepare_gc_step(
        i: int,
        prefix_snapshot: np.ndarray,
        t_r: float,
    ) -> None:
        """Prepare one active GC or IMBH wanderer against the current deposit field."""

        dt_gc[i] = t_end
        sink_after_step[i] = False
        if status[i] != STAT_ALIVE or t_gc[i] >= t_r:
            return
        if stop_if_already_inside_nsc(i, "prepare"):
            return
        if m_gc_init[i] <= 1.0e-2 and not HasSMSOrigin(Index=i):
            return
        if t_gc[i] >= t_r:
            return
        if (not is_wanderer[i]) and (ProtectedMass(Index=i) > 0.0) and (m_gc[i] <= ProtectedMass(Index=i) + 1.0e-12):
            enter_wanderer(i, int(bin_gc[i]), deposit_stars=False)

        if RHMode == "evo":
            prefix_snapshot = _prefix_from_sumgc_total(m_sumgc_total)
        b = int(bin_gc[i])
        m_enclose, rho_bkgd, rho_tot = rho_components(r_gc[i], b, prefix_snapshot)

        if not is_wanderer[i]:
            if ShouldDisruptGC(Index=i, Prefix=prefix_snapshot, RhoTot=rho_tot):
                if ProtectedMass(Index=i) > 0.0:
                    enter_wanderer(i, b, deposit_stars=True)
                else:
                    status[i] = STAT_DISRUPT
                    _deposit_full_mass(i, b, m_gc, depo, m_sumbin_total, m_sumgc_total)
                    if HalfMassRadiiPc is not None:
                        HalfMassRadiiPc[i] = 0.0
                    write_trace_row(i, "prep")
                    return

        v = vc_kms(m_enclose, r_gc[i], rho_bkgd)

        if is_wanderer[i]:
            mdot_td[i] = 0.0
            dot_r = ProtectedMass(Index=i) / (0.45 * max(r_gc[i], EPS) * max(v, EPS))
            dt_orb = ts_r * r_gc[i] / max(dot_r, EPS)
            if t_gc[i] + dt_orb > t_r:
                dt_orb = t_r - t_gc[i]
            elif dt_orb < ts_r * tun.t_limit:
                dt_orb = ts_r * tun.t_limit
            dt_gc[i] = min(dt_orb, tun.dt_max)
            if SMSState is not None:
                dt_gc[i] = min(dt_gc[i], max(t_r - t_gc[i], 0.0))
            rdot_df[i], sink_after_step[i] = current_rdot(ProtectedMass(Index=i), i, prefix_snapshot)
            return

        mdot_td[i] = rateStrippingFragioneP2019(m_gc[i], r_gc[i], v)

        dtm = ts_m * m_gc[i] / max(mdot_td[i], EPS)
        if t_gc[i] + dtm > t_r:
            dtm = t_r - t_gc[i]
        elif dtm < ts_m * tun.t_limit:
            dtm = ts_m * tun.t_limit

        dot_r = m_gc[i] / (0.45 * max(r_gc[i], EPS) * max(v, EPS))
        dt_orb = ts_r * r_gc[i] / max(dot_r, EPS)
        if t_gc[i] + dt_orb > t_r:
            dt_orb = t_r - t_gc[i]
        elif dt_orb < ts_r * tun.t_limit:
            dt_orb = ts_r * tun.t_limit

        dt_gc[i] = min(dtm, dt_orb, tun.dt_max)
        if RHMode == "evo":
            dt_gc[i] = StructureStepLimit(Index=i, CandidateGyr=min(dt_gc[i], t_r - t_gc[i]))
        if SMSState is not None:
            dt_gc[i] = min(dt_gc[i], max(t_r - t_gc[i], 0.0))
        rdot_df[i], sink_after_step[i] = current_rdot(m_gc[i], i, prefix_snapshot)

    # Initial sink entries are committed at the birth/import boundary below.

    for i in range(n_gc):
        write_trace_row(i, "init")

    while tpos < len(block_edges):
        t_l = float(block_edges[tpos - 1])
        t_r = float(block_edges[tpos])
        t_l_block = t_l

        while snap_pos < len(bg_time) and bg_time[snap_pos] <= t_l:
            snap_pos += 1
        if snap_pos == 0:
            masshalo = float(mhalo[0])
            spin_now = float(spin_norm[0])
            #state_idx = 0
            #redshift_now = float(redshift_halo[0])
        elif snap_pos >= len(mhalo):
            masshalo = float(mhalo[-1])
            spin_now = float(spin_norm[-1])
            #state_idx = len(mhalo) - 1
            #redshift_now = float(redshift_halo[-1])
        else:
            t0 = bg_time[snap_pos - 1]
            t1 = bg_time[snap_pos]
            if t1 == t0:
                masshalo = float(mhalo[snap_pos - 1])
                spin_now = float(spin_norm[snap_pos - 1])
            else:
                interpolation_fraction = (t_l - t0) / (t1 - t0)
                masshalo = float(
                    mhalo[snap_pos - 1]
                    + (mhalo[snap_pos] - mhalo[snap_pos - 1]) * interpolation_fraction
                )
                spin_now = float(
                    spin_norm[snap_pos - 1]
                    + (spin_norm[snap_pos] - spin_norm[snap_pos - 1]) * interpolation_fraction
                )
            #state_idx = snap_pos - 1
            #redshift_now = CosmicAge2Redshift(t_l, time_unit="Gyr")
        ImportDeposits(TimeGyr=t_l)
        ApplySMSCollapses(TimeGyr=float(t_l))
        SampleSMSState(TimeGyr=float(t_l))
        sersic_re_now = resolve_current_background_re()
        if DisruptMode == "Jacobi":
            JacobiProfile = BuildFrozenGalaxyProfile(
                HaloMassMsun=masshalo * 1.0e9,
                Redshift=CosmicAge2Redshift(t=t_l_block, time_unit="Gyr"),
                SpinPcKms=spin_now,
            )
            if not math.isclose(JacobiProfile.EffectiveRadiusKpc, sersic_re_now, rel_tol=1.0e-12):
                raise ValueError("Jacobi and legacy effective radii disagree.")
        prefix_snapshot = _prefix_from_sumgc_total(m_sumgc_total)
        for i in range(n_gc):
            prepare_gc_step(i, prefix_snapshot, t_r)

        EventTimes = t_gc + dt_gc
        # Retain argmin behavior for nonfinite inputs; tuple order matches ties.
        EventHeap = [(float(EventTime), Index) for Index, EventTime in enumerate(EventTimes)] if np.all(np.isfinite(EventTimes)) else None
        if EventHeap is not None:
            heapq.heapify(EventHeap)
        next_i = EventHeap[0][1] if EventHeap is not None else int(np.argmin(EventTimes))

        while (t_gc[next_i] + dt_gc[next_i]) < t_r:
            prefix_snapshot = _prefix_from_sumgc_total(m_sumgc_total)
            i = next_i
            t_step = float(t_gc[i] + dt_gc[i])
            StepMass0 = float(m_gc[i]) if RHMode == "evo" else None
            age_inactive_deposits(t_step)
            dM_gc_sw = 0.0
            dM_gc = 0.0

            if is_wanderer[i]:
                age_deposited_stars(i, t_step, 0.0)
            else:
                dM_gc_sw = age_deposited_stars(i, t_step, float(m_gc[i]))
                dM_gc_sw = cap_bound_mass_loss(i, dM_gc_sw)
                m_gc[i] -= dM_gc_sw
                if (ProtectedMass(Index=i) > 0.0) and (m_gc[i] <= ProtectedMass(Index=i) + 1.0e-12):
                    enter_wanderer(i, int(bin_gc[i]), deposit_stars=False)

                if not is_wanderer[i]:
                    dM_gc = cap_bound_mass_loss(i, dt_gc[i] * mdot_td[i])
                    m_gc[i] -= dM_gc
                    if (ProtectedMass(Index=i) > 0.0) and (m_gc[i] <= ProtectedMass(Index=i) + 1.0e-12):
                        enter_wanderer(i, int(bin_gc[i]), deposit_stars=False)

            if dM_gc > 0.0 or dM_gc_sw > 0.0:
                bi = int(bin_gc[i]) - 1
                delta = _deposit_delta_partial(dM_gc, dM_gc_sw)
                depo[i, bi, :] += delta
                m_sumbin_total[i, :] += delta
                m_sumgc_total[bi, :] += delta

            if RHMode == "evo":
                UpdateStructure(Index=i, Mass0=StepMass0, WindLoss=dM_gc_sw, DtGyr=float(dt_gc[i]))
            if is_wanderer[i]:
                rdot_now, reaches_sink = current_rdot(ProtectedMass(Index=i), i, prefix_snapshot)
            else:
                rdot_now = rdot_df[i]
                reaches_sink = bool(sink_after_step[i])
            if not reaches_sink:
                r_gc[i] = max(0.0, r_gc[i] - dt_gc[i] * rdot_now)
                bin_gc[i] = assign_bin_fast(r_gc[i], log_r_min, inv_log_span, tun.binnub)
            t_gc[i] += dt_gc[i]

            b = int(bin_gc[i])
            if reaches_sink:
                if is_wanderer[i]:
                    record_nsc_entry(i, b, float(t_gc[i]))
                elif m_gc[i] <= 0.0:
                    dt_gc[i] = t_end
                    status[i] = STAT_DISRUPT
                    m_gc[i] = 0.0
                else:
                    record_nsc_entry(i, b, float(t_gc[i]))
            elif is_wanderer[i]:
                if r_gc[i] <= MIN_RAD_KPC:
                    record_nsc_entry(i, b, float(t_gc[i]))
                else:
                    prepare_gc_step(i, prefix_snapshot, t_r)
            else:
                if m_gc[i] <= 0.0:
                    dt_gc[i] = t_end
                    status[i] = STAT_DISRUPT
                    m_gc[i] = 0.0
                elif r_gc[i] <= 0.0:
                    dt_gc[i] = t_end
                    sink_bound_gc(i, b)
                elif r_gc[i] <= MIN_RAD_KPC:
                    dt_gc[i] = t_end
                    sink_bound_gc(i, b)
                else:
                    DisruptionPrefix = (_prefix_from_sumgc_total(m_sumgc_total)
                                        if RHMode == "evo" else prefix_snapshot)
                    _, _, rho_tot = rho_components(r_gc[i], b, DisruptionPrefix)
                    if ShouldDisruptGC(Index=i, Prefix=DisruptionPrefix, RhoTot=rho_tot):
                        dt_gc[i] = t_end
                        if ProtectedMass(Index=i) > 0.0:
                            enter_wanderer(i, b, deposit_stars=True)
                            prepare_gc_step(i, prefix_snapshot, t_r)
                        else:
                            status[i] = STAT_DISRUPT
                            _deposit_full_mass(i, b, m_gc, depo, m_sumbin_total, m_sumgc_total)
                            if HalfMassRadiiPc is not None:
                                HalfMassRadiiPc[i] = 0.0
                    else:
                        prepare_gc_step(i, prefix_snapshot, t_r)

            write_trace_row(i, "event")
            SampleSMSRecord(Index=i, TimeGyr=float(t_gc[i]))
            if EventHeap is not None and math.isfinite(float(t_gc[i] + dt_gc[i])):
                heapq.heapreplace(EventHeap, (float(t_gc[i] + dt_gc[i]), i))
                next_i = EventHeap[0][1]
            else:
                EventHeap = None
                next_i = int(np.argmin(t_gc + dt_gc))

        prefix_snapshot = _prefix_from_sumgc_total(m_sumgc_total)
        sumbin_stage_col2 = m_sumbin_total[:, 2].copy()
        age_inactive_deposits(t_r)
        for i in range(n_gc):
            if (t_gc[i] >= t_r) or (status[i] != STAT_ALIVE) or (m_gc_init[i] <= 1.0e-2 and not HasSMSOrigin(Index=i)):
                continue

            if RHMode == "evo" or SMSState is not None:
                dt_gc[i] = t_r - t_gc[i]
                StepMass0 = float(m_gc[i])
                rdot_df[i], sink_after_step[i] = current_rdot(
                    ProtectedMass(Index=i) if is_wanderer[i] else m_gc[i], i, prefix_snapshot,
                )
            dM_gc_sw = 0.0
            dM_gc = 0.0
            if is_wanderer[i]:
                age_deposited_stars(i, t_r, 0.0, sumbin_stage_col2[i])
            else:
                dM_gc_sw = age_deposited_stars(i, t_r, float(m_gc[i]), sumbin_stage_col2[i])
                dM_gc_sw = cap_bound_mass_loss(i, dM_gc_sw)
                m_gc[i] -= dM_gc_sw
                if (ProtectedMass(Index=i) > 0.0) and (m_gc[i] <= ProtectedMass(Index=i) + 1.0e-12):
                    enter_wanderer(i, int(bin_gc[i]), deposit_stars=False)

                if not is_wanderer[i]:
                    dM_gc = cap_bound_mass_loss(i, dt_gc[i] * mdot_td[i])
                    m_gc[i] -= dM_gc
                    if (ProtectedMass(Index=i) > 0.0) and (m_gc[i] <= ProtectedMass(Index=i) + 1.0e-12):
                        enter_wanderer(i, int(bin_gc[i]), deposit_stars=False)

            if dM_gc > 0.0 or dM_gc_sw > 0.0:
                bi = int(bin_gc[i]) - 1
                delta = _deposit_delta_partial(dM_gc, dM_gc_sw)
                depo[i, bi, :] += delta
                m_sumbin_total[i, :] += delta
                m_sumgc_total[bi, :] += delta

            if RHMode == "evo":
                UpdateStructure(Index=i, Mass0=StepMass0, WindLoss=dM_gc_sw, DtGyr=float(dt_gc[i]))
            if is_wanderer[i]:
                rdot_now, reaches_sink = current_rdot(ProtectedMass(Index=i), i, prefix_snapshot)
            else:
                rdot_now = rdot_df[i]
                reaches_sink = bool(sink_after_step[i])
            if not reaches_sink:
                r_gc[i] = max(0.0, r_gc[i] - dt_gc[i] * rdot_now)
                bin_gc[i] = assign_bin_fast(r_gc[i], log_r_min, inv_log_span, tun.binnub)
            t_gc[i] = t_r

            b = int(bin_gc[i])
            if reaches_sink:
                if is_wanderer[i]:
                    record_nsc_entry(i, b, float(t_gc[i]))
                elif m_gc[i] <= 0.0:
                    dt_gc[i] = t_end
                    status[i] = STAT_DISRUPT
                    m_gc[i] = 0.0
                else:
                    record_nsc_entry(i, b, float(t_gc[i]))
            elif is_wanderer[i]:
                if r_gc[i] <= MIN_RAD_KPC:
                    record_nsc_entry(i, b, float(t_gc[i]))
            else:
                if m_gc[i] <= 0.0:
                    dt_gc[i] = t_end
                    status[i] = STAT_DISRUPT
                    m_gc[i] = 0.0
                elif r_gc[i] <= 0.0:
                    dt_gc[i] = t_end
                    sink_bound_gc(i, b)
                elif r_gc[i] <= MIN_RAD_KPC:
                    dt_gc[i] = t_end
                    sink_bound_gc(i, b)
                else:
                    DisruptionPrefix = (_prefix_from_sumgc_total(m_sumgc_total)
                                        if RHMode == "evo" else prefix_snapshot)
                    _, _, rho_tot = rho_components(r_gc[i], b, DisruptionPrefix)
                    if ShouldDisruptGC(Index=i, Prefix=DisruptionPrefix, RhoTot=rho_tot):
                        dt_gc[i] = t_end
                        if ProtectedMass(Index=i) > 0.0:
                            enter_wanderer(i, b, deposit_stars=True)
                        else:
                            status[i] = STAT_DISRUPT
                            _deposit_full_mass(i, b, m_gc, depo, m_sumbin_total, m_sumgc_total)
                            if HalfMassRadiiPc is not None:
                                HalfMassRadiiPc[i] = 0.0

            write_trace_row(i, "coarse")
            SampleSMSRecord(Index=i, TimeGyr=float(t_gc[i]))

        ImportDeposits(TimeGyr=t_r)
        ApplySMSCollapses(TimeGyr=float(t_r))
        for Index in np.flatnonzero((status == STAT_ALIVE) & (t_gc <= t_r) & (r_gc <= MIN_RAD_KPC)):
            stop_if_already_inside_nsc(Index, "birth_or_import")
        SampleSMSState(TimeGyr=float(t_r))
        sample_pending_imbh_inventory(t_r)
        if SMSState is not None:
            SMSState["OrdinaryNSCSamples"].append({
                "TimeGyr": float(t_r),
                "MassMsun": float(np.interp(
                    NSC_RAD_KPC, np.r_[0.0, bin_edges[1:]],
                    np.r_[0.0, np.cumsum(1.0e5 * m_sumgc_total[:, 2])]))})

        with depos_path.open("a") as fdep:
            for l in range(tun.binnub):
                fdep.write(
                    f"{t_end - t_r:.10e} {l + 1:d} {bin_edges[l]:.10e} {bin_edges[l + 1]:.10e} "
                    f"{1.0e5 * m_sumgc_total[l, 0]:.10e} {1.0e5 * m_sumgc_total[l, 1]:.10e} "
                    f"{1.0e5 * m_sumgc_total[l, 2]:.10e}\n"
                )

        if tpos == len(block_edges) - 1:
            print(f"{tpos - tposini:5d} / {n_blocks_to_run:5d}  runtime={time.time() - start:8.3f} s")
        tpos += 1

    ApplySMSCollapses(TimeGyr=float(t_end))
    SampleSMSState(TimeGyr=float(t_end))
    advance_central_bh_to(t_end)
    central_history.append(
        {
            "gc_index": 0,
            "status": 0,
            "t_cosmic_gyr": float(t_end),
            "redshift": float(final_redshift),
            "delta_M_star_arrived_1pc": 0.0,
            "delta_M_SMBH_init": 0.0,
            "delta_M_SMBH_entry": 0.0,
            "M_star_arrived_1pc": float(M_star_arrived_1pc_msun),
            "M_SMBH_init": float(M_SMBH_init_msun),
            "M_SMBH_entry": float(M_SMBH_entry_msun),
            "M_SMBH_current": float(M_BH_msun),
            "event_type": "final_snapshot",
        }
    )
    sample_pending_imbh_inventory(t_end)
    if SMSState is not None:
        central_history = WithNuclearSMS(
            History=central_history, Records=list(SMSState["Records"].values()),
            BranchId=SMSState["BranchId"], OrdinarySamples=SMSState["OrdinaryNSCSamples"])

    status_out = status.copy()
    status_out[(status == STAT_ALIVE) & is_wanderer] = STAT_WANDER
    alive_stellar = (status == STAT_ALIVE) & (~is_wanderer)
    final_stellar_mass[alive_stellar] = 1.0e5 * np.maximum(
        m_gc[alive_stellar] - (m_imbh if SMSMass is None else m_imbh + SMSMass)[alive_stellar], 0.0)
    final_stellar_mass = np.maximum(final_stellar_mass, 0.0)
    m_imbh_final[~has_entered_nsc] = 1.0e5 * np.maximum(m_imbh[~has_entered_nsc], 0.0)

    with gcfin_path.open("w") as fgc:
        FinalHeader = GCStructureHeader(Header=FINAL_GC_HEADER, RHMode=RHMode, Columns="r_h_final_pc")
        if SMSState is not None:
            FinalHeader += "\nSMS mode: status 2/-2 denotes a bare/nuclear protected carrier; consult actual M_IMBH_final and SMS state."
        fgc.write("# " + FinalHeader.replace("\n", "\n# ") + "\n")
        for i in range(n_gc):
            RadiusSuffix = "" if HalfMassRadiiPc is None else f" {HalfMassRadiiPc[i]:.10e}"
            fgc.write(
                f"{i + 1:d} {int(status_out[i]):d} {final_stellar_mass[i]:.10e} {1.0e5 * m_gc_init[i]:.10e} "
                f"{t_end - t_gc[i]:.10e} {t_end - t_gc_init[i]:.10e} {r_gc[i]:.10e} {r_gc_init[i]:.10e} "
                f"{m_imbh_final[i]:.10e}{RadiusSuffix}\n"
            )

    finalGCs_array = np.empty((n_gc, 10 if RHMode == "evo" else 9), dtype=object)
    finalGCs_array[:, 0] = np.arange(1, n_gc + 1, dtype=np.int64)
    finalGCs_array[:, 1] = status_out.astype(np.int64)
    finalGCs_array[:, 2] = final_stellar_mass
    finalGCs_array[:, 3] = 1.0e5 * m_gc_init
    finalGCs_array[:, 4] = t_end - t_gc
    finalGCs_array[:, 5] = t_end - t_gc_init
    finalGCs_array[:, 6] = r_gc
    finalGCs_array[:, 7] = r_gc_init
    finalGCs_array[:, 8] = m_imbh_final
    if HalfMassRadiiPc is not None:
        finalGCs_array[:, 9] = HalfMassRadiiPc
    if trace_fh is not None:
        trace_fh.close()

    print(f"effective-radius summary Gao+2024={eff_rad_source_count} fallbacks=none")
    if RadiusDiagnostics is not None:
        print(f"STRUCTURE_DIAGNOSTICS {RadiusDiagnostics}")

    return finalGCs_array, depo, central_history, inventory_by_z


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Analytical Python rewrite of the active Gao+2024 GC evolution path")
    p.add_argument("ts_m", type=float, help="mass-loss timestep factor")
    p.add_argument("ts_r", type=float, help="radial-decay timestep factor")
    p.add_argument("gcini", type=Path, help="GC initial table")
    p.add_argument("depos", type=Path, help="deposit-profile output file")
    p.add_argument("gcfin", type=Path, help="final-GC output file")
    p.add_argument("haloevo", type=Path, help="halo evolution table")
    p.add_argument("--ns", type=float, default=2.2, help="Sersic index N_s used in the background stellar profile")
    p.add_argument("--final-redshift", "--final_z", dest="final_redshift", type=float, default=0.0, help="stop the evolution at this redshift instead of z=0")
    p.add_argument("--trace", type=Path, default=None, help="optional orbit-trace output path")
    p.add_argument("--Eddington", type=float, default=0.0, help="dimensionless Eddington ratio for the selected continuous or episodic central BH mode")
    p.add_argument("--Eddington-mode", dest="EddingtonMode", choices=("continuous", "episodic"), default="continuous", help="central BH accretion mode; default: continuous")
    p.add_argument("--accretion-time", dest="AccretionTime", type=check_finite_positive, default=AccretionTimeDefault, help="finite positive episode duration: <=1 is a fraction of the trigger halo dynamical time; >1 is fixed Myr; episodic mode only; default: 0.01")
    p.add_argument("--p3", type=float, default=0.5, help="GC formation growth threshold [Gyr^-1]; also triggers episodic central accretion")
    p.add_argument("--r_h", dest="RHMode", choices=("none", "evo"), default="none",
                   help="GC half-mass radius evolution")
    p.add_argument("--disrupt", dest="DisruptMode", choices=("rho_h", "Jacobi"), default="rho_h",
                   help="Direct GC tidal-disruption criterion")
    AddSMSArguments(Parser=p)
    p.add_argument("--SMS-state", type=Path, default=None, help="Enabled-only JSON product continuation state.")
    return p


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    try:
        ValidateGCStructureModes(RHMode=args.RHMode, DisruptMode=args.DisruptMode)
        SMSOptions = ValidateSMSOptions(
            SMS=args.SMS, SMSLifetimeMyr=args.SMSLifetimeMyr,
        )
    except ValueError as Error:
        parser.error(str(Error))
    SMSState = None
    if SMSOptions is not None:
        if args.SMS_state is None:
            parser.error("--SMS requires --SMS-state for direct evolution.")
        import json
        SMSState = json.loads(args.SMS_state.read_text())
        SMSState["Options"] = SMSOptions
    evolve_single_halo(
        ts_m=args.ts_m,
        ts_r=args.ts_r,
        gcini_path=args.gcini,
        depos_path=args.depos,
        gcfin_path=args.gcfin,
        haloevo_path=args.haloevo,
        sersic_n=args.ns,
        final_redshift=args.final_redshift,
        trace_path=args.trace,
        eddington_ratio=args.Eddington,
        EddingtonMode=args.EddingtonMode,
        AccretionTime=args.AccretionTime,
        P3=args.p3,
        RHMode=args.RHMode,
        DisruptMode=args.DisruptMode,
        SMSState=SMSState,
    )
    if SMSState is not None:
        args.gcfin.with_suffix(".sms.json").write_text(json.dumps(SMSState, allow_nan=False))


if __name__ == "__main__":
    main()
