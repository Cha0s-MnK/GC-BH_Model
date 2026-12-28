"""Physical SubLink ownership, independent of the despiked tree of growth events."""

import hashlib

import numpy as np


def history_for(fixed):
    path = fixed.parent / "history" / fixed.with_suffix(".npz").name
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is required. Reconvert the original HDF5 trees with the current dl scripts."
        )
    return path


def root(fixed):
    with np.load(history_for(fixed), allow_pickle=False) as h:
        return int(h["root_branch"])


def read(fixed):
    path = history_for(fixed)
    with np.load(path, allow_pickle=False) as h:
        sha = hashlib.sha256()
        with fixed.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                sha.update(chunk)
        if h["fixed_sha256"].item() != sha.hexdigest():
            raise ValueError(
                f"Mismatched growth and physical trees. Reconvert {fixed}."
            )
        d = dict(h)
    ids = d["SubhaloID"]
    parent = d["DescendantID"][1:] - ids[0]
    if (
        np.any(np.diff(ids) != 1)
        or np.any(parent < 0)
        or np.any(parent >= np.arange(1, len(ids)))
        or np.any(d["SnapNum"][parent] <= d["SnapNum"][1:])
    ):
        raise ValueError(f"Broken SubLink chronology: {path}")
    d["satellite"] = d["SubfindID"] != d["GroupFirstSub"]
    return d


def indices(d, ids):
    x = np.asarray(ids, dtype="i8") - d["SubhaloID"][0]
    if np.any(x < 0) or np.any(x >= len(d["mass"])):
        raise ValueError("Tree/history ID mismatch")
    return x


def groups(d, mask):
    # Order by branch, then cosmic time. All identifiers stay integer.
    x = np.flatnonzero(mask)
    if not len(x):
        return
    b = d["MainLeafProgenitorID"]
    x = x[np.lexsort((d["SnapNum"][x], b[x]))]
    yield from np.split(x, np.flatnonzero(np.diff(b[x])) + 1)


def main_branch(fixed):
    """Instantaneous MPB masses and spins for reports, in increasing cosmic time."""
    with np.load(history_for(fixed), allow_pickle=False) as h:
        q = np.flatnonzero(h["MainLeafProgenitorID"] == int(h["root_branch"]))[::-1]
        return np.column_stack((np.log10(h["mass"][q]), h["z"][q], h["SubhaloSpin"][q]))


def peak_mass(d, q):
    # Keep every timestamp. A rejected outlier must not inflate all later potentials.
    return np.maximum.accumulate(np.where(d["despiked"][q], 0.0, d["mass"][q]))


def tracks(d, branches):
    """Trace the actual terminal edge of every requested branch, including small recipients."""
    leaf = d["MainLeafProgenitorID"]
    ids = d["SubhaloID"]
    main = int(leaf[0])
    use = set(map(int, branches)) | {main}
    # SubLink depth-first order. The branch end is its lowest row offset.
    ends = np.r_[
        0, np.flatnonzero(leaf[1:] != leaf[d["DescendantID"][1:] - ids[0]]) + 1
    ]
    order = np.argsort(leaf[ends])
    keys = leaf[ends[order]]
    todo = list(use)
    while todo:
        b = todo.pop()
        if b == main:
            continue
        k = np.searchsorted(keys, b)
        if k == len(keys) or keys[k] != b:
            raise ValueError(f"Unresolved branch {b}")
        i = ends[order[k]]
        receiver = int(leaf[d["DescendantID"][i] - ids[0]])
        if receiver not in use:
            use.add(receiver)
            todo.append(receiver)
    rows = []
    for q in groups(d, np.isin(leaf, list(use))):
        m = d["mass"][q]
        if (m <= 0).any():
            raise ValueError("Nonpositive mass on a required branch")
        peak = peak_mass(d, q)
        for i, lm in zip(q, np.log10(peak)):
            rows.append(
                [
                    lm,
                    -1,
                    int(ids[i]),
                    int(leaf[i]),
                    int(d["DescendantID"][i]),
                    d["z"][i],
                    *d["SubhaloSpin"][i],
                ]
            )
    return np.asarray(rows, dtype=object), main


NODE_EXTRA = "descendant,snap,subfind,satellite,fof,x_ckpc_h,y_ckpc_h,z_ckpc_h,formation_node,mpeak,despiked,recipient_branch,recipient_z"


def write_nodes(writer, d, hid, ids, stellar, gas, metal, re, final_z):
    """Preserve unfiltered links. Carry previous modeled properties without drawing RNG."""
    anchor = dict(zip(map(int, ids), range(len(ids))))
    # Walk every raw node of the branches we export, including unresolved dips.
    leaf = d["MainLeafProgenitorID"]
    eligible = (d["z"] >= final_z) & d["resolved"]
    selected = np.unique(leaf[eligible])
    for q in groups(d, np.isin(leaf, selected)):
        ref = None
        cuts = eligible[q]
        peak_all = peak_mass(d, q)[cuts]
        outgoing = int(d["DescendantID"][q[-1]] - d["SubhaloID"][0])
        visible = q[cuts]
        for i, peak in zip(visible, peak_all):
            recipient, z = -1, np.nan
            if (
                i == visible[-1]
                and q[-1] != 0
                and outgoing >= 0
                and d["z"][outgoing] >= final_z
            ):
                recipient, z = int(leaf[outgoing]), d["z"][outgoing]
            node = int(d["SubhaloID"][i])
            if node in anchor:
                ref = anchor[node]
            sm, fe, size, mg = (
                (np.nan,) * 4
                if ref is None
                else (stellar[ref], metal[ref], re[ref], gas[ref])
            )
            writer.writerow(
                [
                    hid,
                    node,
                    d["MainLeafProgenitorID"][i],
                    d["z"][i],
                    d["mass"][i],
                    sm,
                    fe,
                    size,
                    mg,
                    d["DescendantID"][i],
                    d["SnapNum"][i],
                    d["SubfindID"][i],
                    int(d["satellite"][i]),
                    d["SubhaloGrNr"][i],
                    *d["SubhaloPos"][i],
                    int(node in anchor),
                    peak,
                    int(d["despiked"][i]),
                    recipient,
                    z,
                ]
            )
