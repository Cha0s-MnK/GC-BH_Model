"""One SubLink history, two products: raw branch links and despiked growth triggers."""

import hashlib
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np


def spikes(mass):
    """Chen's branch-wise 3-node cut, evaluated simultaneously on eligible nodes."""
    m = np.asarray(mass, dtype=np.float64)
    bad = np.zeros(len(m), dtype=bool)
    if len(m) >= 3:
        hi = np.maximum(np.maximum(m[:-2], m[1:-1]), m[2:])
        lo = np.minimum(np.minimum(m[:-2], m[1:-1]), m[2:])
        bad[1:-1] = (hi > 1e10) & (hi > 10 * lo)
    return bad


def ordered(d, resolved):
    b, m = d["MainLeafProgenitorID"], d["mass"]
    i = np.flatnonzero(resolved & (d["FirstProgenitorID"] != -1))
    i = i[np.lexsort((d["SnapNum"][i], b[i]))]
    bad = spikes(m[i])
    bad[1:-1] &= b[i[2:]] == b[i[:-2]]
    return i[~bad], i[bad]


def history_path(fixed):
    return fixed.parent / "history" / fixed.with_suffix(".npz").name


def digest(fixed):
    with fixed.open("rb") as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fields(raw, fixed, redshift, hubble, resolved):
    with h5py.File(raw, "r") as h:
        d = {
            k: h[k][:]
            for k in (
                "SubhaloID",
                "FirstProgenitorID",
                "MainLeafProgenitorID",
                "DescendantID",
                "SnapNum",
                "SubfindID",
                "SubhaloSpin",
                "SubhaloPos",
                "GroupFirstSub",
                "SubhaloGrNr",
            )
        }
        d["mass"] = h["SubhaloMass"][:].astype("f8") * 1e10 / hubble
        d["resolved"] = np.asarray(resolved(h, d["mass"]), dtype=bool)
    ids = d["SubhaloID"]
    n = len(ids)
    if not n or any(
        v.shape != ((n, 3) if k in ("SubhaloSpin", "SubhaloPos") else (n,))
        for k, v in d.items()
    ):
        raise ValueError(f"Malformed SubLink fields in {raw}")
    snap = d["SnapNum"]
    parent = d["DescendantID"][1:] - ids[0]
    if (
        np.any(np.diff(ids) != 1)
        or np.any(parent < 0)
        or np.any(parent >= np.arange(1, n))
        or np.any(snap[parent] <= snap[1:])
        or np.any(snap < 0)
        or np.any(snap >= len(redshift))
        or any(
            np.any(d[k] < 0)
            for k in ("SubfindID", "GroupFirstSub", "SubhaloGrNr", "mass")
        )
        or any(
            not np.isfinite(d[k]).all() for k in ("mass", "SubhaloPos", "SubhaloSpin")
        )
    ):
        raise ValueError(f"Invalid physical history in {raw}")
    leaf = d["MainLeafProgenitorID"]
    end = np.r_[True, leaf[1:] != leaf[parent]]
    if np.unique(leaf[end]).size != end.sum():
        raise ValueError(f"Duplicate terminal branch in {raw}")
    d["z"] = redshift[snap]
    if not np.isfinite(d["z"]).all() or (d["z"] < 0).any():
        raise ValueError("Invalid snapshot redshifts")
    _, discard = ordered(d, d["resolved"])
    bad = np.zeros(n, bool)
    bad[discard] = True
    d.update(
        despiked=bad,
        fixed_sha256=np.asarray(digest(fixed)),
        root_branch=np.asarray(leaf[0]),
    )
    return d


def save_history(raw, fixed, redshift, hubble, resolved):
    payload = fields(raw, fixed, redshift, hubble, resolved)
    path = history_path(fixed)
    path.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez_compressed(f, **payload)
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return int(payload["despiked"].sum())


def validate_history(raw, fixed, redshift, hubble, resolved):
    expected = fields(raw, fixed, redshift, hubble, resolved)
    with np.load(history_path(fixed), allow_pickle=False) as h:
        for k, arr in expected.items():
            x = h[k]
            if x.dtype != arr.dtype or not np.array_equal(x, arr):
                raise ValueError(f"History mismatch in {k}")
    # Independent running maximum and exact integer link check on the written rows.
    leaf, ids, m = (
        expected["MainLeafProgenitorID"],
        expected["SubhaloID"],
        expected["mass"],
    )
    fp = expected["FirstProgenitorID"]
    last = {}
    good = np.flatnonzero(expected["resolved"] & (fp != -1) & ~expected["despiked"])
    with fixed.open() as handle:
        next(handle)
        for j in good[np.lexsort((expected["SnapNum"][good], leaf[good]))]:
            prev = last.get(leaf[j])
            if prev is not None and m[j] < m[prev]:
                continue
            row = handle.readline().split()
            if (
                len(row) != 9
                or tuple(map(int, row[1:5]))
                != (
                    fp[j] if prev is None else ids[prev],
                    ids[j],
                    leaf[j],
                    expected["DescendantID"][j],
                )
                or abs(float(row[0]) - np.log10(m[j])) > 5.1e-9
            ):
                raise ValueError(f"Incorrect formation row for node {ids[j]}")
            last[leaf[j]] = j
        if handle.read().strip():
            raise ValueError("Extra formation rows")
