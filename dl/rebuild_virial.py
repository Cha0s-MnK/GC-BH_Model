"""Rebuild existing Virial hosts offline, preserving the model lookup and FoF identity."""

import argparse
import csv
import json
import math
import shutil
import tempfile
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import branch_history
import h5py
import numpy as np


def BuildTree(*, RawPath, Row, SnapToZ, MinMass):
    # Keep the raw node namespace. Links may name nodes excluded by the original
    # correction convention; do not replace those links with invented IDs.
    with h5py.File(RawPath, "r") as Handle:
        Arrays = {
            Name: Handle[Name][()]
            for Name in (
                "SubhaloMass",
                "SubhaloID",
                "FirstProgenitorID",
                "DescendantID",
                "MainLeafProgenitorID",
                "SnapNum",
                "SubhaloSpin",
                "SubhaloLenType",
                "SubfindID",
                "SubhaloGrNr",
            )
        }
    NodeCount = Arrays["SubhaloID"].size
    if NodeCount == 0:
        raise RuntimeError(f"Empty raw tree: {RawPath}")
    for Name, Values in Arrays.items():
        ExpectedShape = (
            (NodeCount, 3)
            if Name == "SubhaloSpin"
            else (NodeCount, 6)
            if Name == "SubhaloLenType"
            else (NodeCount,)
        )
        if Values.shape != ExpectedShape:
            raise RuntimeError(f"Invalid shape for {Name}: {RawPath}")
        if Name not in ("SubhaloMass", "SubhaloSpin") and Values.dtype.kind not in "iu":
            raise RuntimeError(f"Noninteger {Name}: {RawPath}")
        if not np.all(np.isfinite(Values)):
            raise RuntimeError(f"Non-finite {Name}: {RawPath}")
    if (
        int(Arrays["SnapNum"][0]),
        int(Arrays["SubfindID"][0]),
        int(Arrays["SubhaloGrNr"][0]),
    ) != (99, Row["subhalo_id_z0"], Row["halo_id_z0"]):
        raise RuntimeError(f"Root identity mismatch: {RawPath}")
    if np.unique(Arrays["SubhaloID"]).size != NodeCount:
        raise RuntimeError(f"Duplicate raw node IDs: {RawPath}")
    if np.any(Arrays["SubhaloLenType"] < 0) or np.any(Arrays["SubhaloMass"] < 0):
        raise RuntimeError(f"Negative particle count or mass: {RawPath}")
    SnapNumbers = Arrays["SnapNum"].astype(np.int64)
    if np.any((SnapNumbers < 0) | (SnapNumbers >= len(SnapToZ))):
        raise RuntimeError(f"Invalid snapshot number: {RawPath}")
    Redshifts = SnapToZ[SnapNumbers]
    if np.any(~np.isfinite(Redshifts)) or np.any(Redshifts < 0):
        raise RuntimeError(f"Invalid redshift: {RawPath}")
    Masses = Arrays["SubhaloMass"].astype(np.float64) * 1e10 / 0.6774
    # Resolution variants use a bound-node mass floor, not an OR condition
    # with the original 500-TNG50-particle condition.
    Mask = (
        Arrays["SubhaloLenType"][:, 1] >= 500 if MinMass is None else Masses >= MinMass
    )
    Mask &= Arrays["FirstProgenitorID"] != -1
    if np.any(~np.isfinite(Masses)) or np.any(Masses[Mask] <= 0):
        raise RuntimeError(f"Invalid converted mass: {RawPath}")
    Branches = defaultdict(list)
    for Index in np.flatnonzero(Mask)[::-1]:
        Node = (
            float(Masses[Index]),
            int(Arrays["FirstProgenitorID"][Index]),
            int(Arrays["SubhaloID"][Index]),
            int(Arrays["MainLeafProgenitorID"][Index]),
            int(Arrays["DescendantID"][Index]),
            float(Redshifts[Index]),
            *(float(Value) for Value in Arrays["SubhaloSpin"][Index]),
        )
        Branches[Node[3]].append(Node)
    Corrected = []
    for LeafId in sorted(Branches):
        Branch = sorted(Branches[LeafId], key=lambda Node: Node[5], reverse=True)
        Bad = branch_history.spikes([Node[0] for Node in Branch])
        Branch = [Node for Node, Skip in zip(Branch, Bad) if not Skip]
        Corrected.append(Branch[0])
        CurrentIndex = 0
        while CurrentIndex < len(Branch):
            NextIndex = CurrentIndex + 1
            while (
                NextIndex < len(Branch)
                and Branch[NextIndex][0] < Branch[CurrentIndex][0]
            ):
                NextIndex += 1
            if NextIndex < len(Branch):
                Candidate = Branch[NextIndex]
                Corrected.append(
                    (Candidate[0], Branch[CurrentIndex][2], *Candidate[2:])
                )
            CurrentIndex = NextIndex
    if not Corrected:
        raise RuntimeError(f"No corrected nodes for selected host: {RawPath}")
    if len({Node[2] for Node in Corrected}) != len(Corrected):
        raise RuntimeError(f"Duplicate corrected node IDs: {RawPath}")
    OutputBranches = defaultdict(list)
    for Node in Corrected:
        OutputBranches[Node[3]].append(Node)
    for LeafId, OutputBranch in OutputBranches.items():
        if any(
            Later[0] < Earlier[0] or Later[1] != Earlier[2]
            for Earlier, Later in pairwise(OutputBranch)
        ):
            raise RuntimeError(f"Invalid corrected branch: {RawPath}, leaf={LeafId}")
    Header = "log10_mhalo_msun first_progenitor_id subhalo_id main_leaf_progenitor_id descendant_id redshift subhalo_spin_x subhalo_spin_y subhalo_spin_z\n"
    Text = Header + "".join(
        f"{math.log10(Node[0]):.8f} {Node[1]:d} {Node[2]:d} {Node[3]:d} {Node[4]:d} {Node[5]:.11f} {Node[6]:.8f} {Node[7]:.8f} {Node[8]:.8f}\n"
        for Node in Corrected
    )
    return Text, {
        "raw_rows": NodeCount,
        "raw_rows_after_prefilter": int(np.count_nonzero(Mask)),
        "corrected_rows_written": len(Corrected),
        "unique_main_leaf_ids": len(Branches),
        "z0_root_retained": any(
            Node[2] == int(Arrays["SubhaloID"][0]) for Node in Corrected
        ),
    }


def build_pair(raw, fixed, row, redshift, min_mass):
    text, info = BuildTree(RawPath=raw, Row=row, SnapToZ=redshift, MinMass=min_mass)
    fixed.write_text(text)

    def resolved(handle, mass):
        return (
            handle["SubhaloLenType"][:, 1] >= 500
            if min_mass is None
            else mass >= min_mass
        )

    args = raw, fixed, redshift, 0.6774, resolved
    info["despiked_rows"] = branch_history.save_history(*args)
    branch_history.validate_history(*args)
    return info


def rows(path):
    with path.open(newline="") as f:
        records = list(csv.DictReader(f))
    result = {r["fixed_tree_basename"]: r for r in records}
    if not result or len(result) != len(records):
        raise ValueError(f"Empty or duplicate fixed filenames in {path}")
    return result


def rebuild(data):
    original = data / "fixed_trees"
    target = data / "fixed_trees_despiked"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    lookup = rows(original / "id_lookup_large_dark.csv")
    manifest = rows(data / "target_manifest_dark.csv")
    if lookup.keys() != manifest.keys() or len(
        {int(r["halo_id_z0"]) for r in lookup.values()}
    ) != len(lookup):
        raise ValueError("Mismatched Virial manifest or duplicate model IDs")
    tables = {}
    with tempfile.TemporaryDirectory(dir=data, prefix=".rebuild_") as tmp:
        stage = Path(tmp) / "trees"
        stage.mkdir()
        totals = defaultdict(int)
        for j, (name, r) in enumerate(manifest.items(), 1):
            key = r["simulation_key"]
            if key not in ("tng50_1_dark", "tng100_1_dark", "tng300_1_dark"):
                raise ValueError(f"Unexpected simulation {key}")
            if any(
                r[k] != lookup[name][k]
                for k in (
                    "file_index",
                    "simulation_key",
                    "raw_tree_basename",
                    "subhalo_id_z0",
                )
            ):
                raise ValueError(f"Inconsistent Virial lookup for {name}")
            raw = r["raw_tree_basename"]
            if (
                Path(raw).name != raw
                or Path(name).name != name
                or not name.endswith(".dat")
            ):
                raise ValueError(f"Invalid file name for {name}")
            if key not in tables:
                path = data / f"snaps2redshifts_{key}.txt"
                tables[key] = np.loadtxt(path)
                if tables[key].shape != (100,) or tables[key][-1] != 0:
                    raise ValueError(f"Invalid snapshot table {path}")
            count = r.get("tree_node_min_particles", "")
            floor = r.get("tree_node_min_mass_msun", "")
            if count not in ("", "500") or floor:
                raise ValueError(
                    f"{name} has a nonstandard resolution cut. Use the original dataset builder."
                )
            # The model lookup may contain an offset. Physical FoF IDs come from the manifest.
            identity = {k: int(r[k]) for k in ("halo_id_z0", "subhalo_id_z0")}
            info = build_pair(
                data / "sublink_full_dark" / raw,
                stage / name,
                identity,
                tables[key],
                None,
            )
            for field in ("raw_rows", "despiked_rows", "corrected_rows_written"):
                totals[field] += info[field]
            if j % 100 == 0:
                print(f"{j}/{len(manifest)}", flush=True)
        for name in (
            "id_lookup_large_dark.csv",
            "id_lookup_original.csv",
            "id_lookup_large_dark.txt",
        ):
            if (original / name).is_file():
                shutil.copyfile(original / name, stage / name)
        (stage / "validation_report.json").write_text(
            json.dumps(
                dict(totals, validated_files=len(lookup), status="passed"), indent=2
            )
        )
        stage.rename(target)
    print(f"Validated {len(lookup)} trees in {target}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_dir", type=Path, required=True)
    rebuild(p.parse_args().data_dir.resolve())
