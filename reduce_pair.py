"""Reconstruct one luminosity per surviving branch. Invoke from repository root."""

import sys, json, gzip, math, glob
from pathlib import Path

sys.path.insert(0, "src")
from config import (
    EddingtonLuminosityErgS,
    Eddington_time_Gyr as tau,
    Redshift2CosmicAge as age,
    CosmicAge2Redshift as red,
)
import numpy as np, pandas as pd

L = EddingtonLuminosityErgS(MassMsun=1.0)
step = 0.0005
T = np.arange(age(10) + step / 2, age(4), step)
Z = np.array([red(t) for t in T])
Path("../reduced").mkdir(exist_ok=True)


def exposure(t, windows):
    return sum(
        (np.clip(t - a, 0, b - a) for a, b in windows), np.zeros_like(t, dtype=float)
    )


def process(path, off):
    d = json.load(gzip.open(path))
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
    collapse = {e["GlobalIndex"]: e for e in d["Events"] if e["Event"] == "collapse"}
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
                val * np.exp(exposure(np.maximum(stop, sb), w) / tau) if off else val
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
            error = max(error, abs(carry[e["GlobalIndex"]] / e["ActualBHMassMsun"] - 1))
    a = np.concatenate(rows, axis=1) if rows else np.zeros((4, 0))
    print(path, early, n, error, flush=True)
    np.savez_compressed(
        "../reduced/" + str(halo) + "_" + str(off),
        a=a,
        early=early,
        n=n,
        error=error,
        collapsed=len(collapse),
    )


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        for p in sorted(Path(folder).glob("sms_halo*.gz")):
            process(p, int(folder[-1]))
