"""Standalone checks for singleton CDF, unchanged multi-GC placement, and wind loss."""

import ast, sys, ctypes, math, os
from unittest.mock import patch
from pathlib import Path
import numpy as np
from scipy import special, stats

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src"))
from evo import f_SE
from config import Rv

# main.py is an executable script with an import-time argument parser.
tree = ast.parse((root / "src/main.py").read_text())
tree.body = [
    n
    for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name in {"gc_sersic_sampling", "Mr_frac_sersic_inverse"}
]
exec(compile(tree, "main.py", "exec"))
RadiusRNG = np.random.default_rng(1212)


class GC:
    mass = 1e5

    def assign_rGalaxy(self, r):
        self.r = r

    def assign_local_rGalaxy(self, r):
        self.local = r


def sample(n):
    g = [GC() for _ in range(n)]
    gc_sersic_sampling(g, n * 1e5, 1e11, 6.0, 1.0, "test", 2.2)
    return [x.r for x in g]


r = np.array([sample(1)[0] for _ in range(4096)])
ns = 2.2
p = 1 - 0.6097 / ns + 0.05563 / ns**2
b = 2 * ns - 1 / 3 + 0.009876 / ns
u = special.gammainc(ns * (3 - p), b * r ** (1 / ns))
D = stats.kstest(u, "uniform").statistic
assert D < 0.03 and np.unique(r).size > 4050
np.testing.assert_allclose(
    sample(2), [Mr_frac_sersic_inverse(q, ns) for q in (0.25, 0.75)]
)
print("singleton KS D", D, "median R/Re", np.median(r))
if (root / "src/winds.so").exists():
    fast = ctypes.CDLL(str(root / "src/winds.so")).age
    fast.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        np.ctypeslib.ndpointer(dtype=np.int64),
    ] + [np.ctypeslib.ndpointer(dtype=np.float64)] * 7
    fast.restype = None
    rng = np.random.default_rng(15)
    n = 200
    birth = rng.random(n) * 0.4
    init = rng.uniform(1, 10, n)
    seed = init * 0.02
    a = rng.random((n, 100, 3))
    a[a < 0.85] = 0
    last = birth.copy()
    total = a.sum(axis=1)
    field = a.sum(axis=0)
    ref = a.copy()
    s = total.copy()
    v = field.copy()
    prev = last.copy()
    for t in [0.5, 0.65, 0.91, 1.1]:
        idx = np.arange(0, n, 2, dtype=np.int64)
        fast(n // 2, 100, t, idx, last, birth, init, seed, a, total, field)
        for i in idx:
            df = f_SE(t - birth[i]) - f_SE(prev[i] - birth[i])
            prev[i] = t
            denom = s[i, 2]
            for j in np.flatnonzero(ref[i, :, 2]):
                old = ref[i, j, 2]
                ref[i, j, 2] = max(0.0, old - (init[i] - seed[i]) * old / denom * df)
                s[i, 2] -= old - ref[i, j, 2]
                v[j, 2] -= old - ref[i, j, 2]
    for x, y in [(a, ref), (s, total), (v, field), (prev, last)]:
        np.testing.assert_array_equal(x, y)
    print("wind arrays identical")

# Exercise the SMS class even if a particular stochastic catalogue has only EMSs.
from tempfile import TemporaryDirectory
from config import SMSBirthComponents, Redshift2CosmicAge
from evo import evolve_single_halo
from sms import NewSMSRecord

with TemporaryDirectory() as folder:
    d = Path(folder)
    birth = Redshift2CosmicAge(6.0)
    state = {"BranchId": 1, "Records": {}}
    with (d / "input").open("w") as f:
        for i, mass in enumerate([100.0, 12000.0, 21000.0], 1):
            b = SMSBirthComponents(
                BirthMassMsun=1.0e6,
                PredictedSeedMsun=mass,
                BirthTimeGyr=birth,
                LifetimeMyr=3.0,
            )
            b["BirthRadiusKpc"] = 0.001
            state["Records"][i] = NewSMSRecord(Birth=b, GlobalIndex=i, HostBranchId=1)
            print(1, 11, i, 10, 8, 8, 6, 6, -2, 0.001, 1, 1e5, mass, file=f)
    (d / "tree").write_text(
        "log10_mhalo_msun first_progenitor_id subhalo_id main_leaf_progenitor_id descendant_id redshift x y z\n10 -1 1 1 2 7 1 2 3\n10.5 1 2 1 3 6 1 2 3\n11 2 3 1 -1 5 1 2 3\n"
    )
    result, _, hist, _ = evolve_single_halo(
        ts_m=0.2,
        ts_r=0.2,
        gcini_path=d / "input",
        depos_path=d / "dep",
        gcfin_path=d / "fin",
        haloevo_path=d / "tree",
        final_redshift=5.9,
        eddington_ratio=1.0,
        EddingtonMode="episodic",
        AccretionTime=20.0,
        RHMode="evo",
        DisruptMode="Jacobi",
        SMSState=state,
    )
    for kind in ["nuclear_arrival", "collapse", "bh_birth", "nuclear_incorporation"]:
        events = [e for e in state["Events"] if e["Event"] == kind]
        assert len(events) == 3 and all(e["TimeGyr"] == birth for e in events)
    assert all(h["M_SMS_cen"] == 0 for h in hist)
    np.testing.assert_allclose(result[:, 8].astype(float), [100, 12000, 21000])
    assert hist[-1]["M_SMBH_entry"] == 33100
    print("three simultaneous EMS/SMS arrivals pass")

    # compare a nuclear seed, a bound seed and a bare seed in the same halo
    (d / "input").write_text(
        "1 11 1 10 8 8 6 6 -2 0.001 1 1e5 1000\n"
        "1 11 2 10 8 8 5 6 -2 1.0 1 1e5 1000\n"
        "1 11 3 10 8 8 3 6 -2 2.0 1 1000 1000\n"
    )
    for mode in ("continuous", "episodic"):
        inputs = dict(
            ts_m=0.2, ts_r=0.2, gcini_path=d / "input", depos_path=d / "dep",
            gcfin_path=d / "fin", haloevo_path=d / "tree", final_redshift=5.9,
            eddington_ratio=1.0, EddingtonMode=mode, AccretionTime=20.0,
            RHMode="evo", DisruptMode="Jacobi",
        )
        with patch.dict(os.environ, GCBH_FAST_WINDS="0"):
            result, deposits, hist, _ = evolve_single_halo(**inputs)
        if (root / "src/winds.so").exists():
            with patch.dict(os.environ, GCBH_FAST_WINDS="1"):
                accelerated, bins, history, _ = evolve_single_halo(**inputs)
            np.testing.assert_array_equal(accelerated, result)
            np.testing.assert_array_equal(bins, deposits)
            assert history == hist
        np.testing.assert_array_equal(result[:, 1], [-1, 1, 2])
        assert hist[-1]["M_SMBH_entry"] == 1000
        assert hist[-1]["M_SMBH_current"] > 1000
        np.testing.assert_allclose(result[1:, 8].astype(float), [1000, 1000])
        print(mode, "nuclear growth only confirmed")
