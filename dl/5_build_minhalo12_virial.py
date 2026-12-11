#!/usr/bin/env python3
"""
Build three TNG50 MinHalo12 datasets from cached virial-selected histories.

Usage:  /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/dl/5_build_minhalo12_virial.py --jobs 4
Author: Chuizheng Kong
Date:   2026-11-06
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np


def FileHash(*, FilePath):
    Digest = hashlib.sha256()
    with FilePath.open("rb") as Handle:
        for Block in iter(lambda: Handle.read(8 * 1024 * 1024), b""):
            Digest.update(Block)
    return Digest.hexdigest()

def CopyData(*, SourcePath, TargetPath):
    if SourcePath.is_symlink() or TargetPath.is_symlink():
        raise RuntimeError(f"Expected independent regular files: {SourcePath}, {TargetPath}")
    SourceDigest = FileHash(FilePath=SourcePath)
    if not TargetPath.exists():
        TargetPath.parent.mkdir(parents=True, exist_ok=True)
        TemporaryPath = TargetPath.with_suffix(TargetPath.suffix + ".part")
        try:
            shutil.copyfile(SourcePath, TemporaryPath)
            if FileHash(FilePath=TemporaryPath) != SourceDigest:
                raise RuntimeError(f"Copy checksum mismatch: {SourcePath}")
            TemporaryPath.replace(TargetPath)
        finally:
            TemporaryPath.unlink(missing_ok=True)
    if SourcePath.stat().st_ino == TargetPath.stat().st_ino and SourcePath.stat().st_dev == TargetPath.stat().st_dev:
        raise RuntimeError(f"Source and destination share an inode: {TargetPath}")
    if FileHash(FilePath=TargetPath) != SourceDigest:
        raise RuntimeError(f"Existing destination differs from source: {TargetPath}")
    return SourceDigest

def WriteCsv(*, FilePath, Fields, Rows):
    with FilePath.open("w", encoding="utf-8", newline="") as Handle:
        Writer = csv.DictWriter(Handle, fieldnames=Fields)
        Writer.writeheader()
        Writer.writerows({Field: Row[Field] for Field in Fields} for Row in Rows)

def BuildTree(*, RawPath, Row, SnapToZ, MinMass):
    # Keep the raw node namespace. Links may name nodes excluded by the original
    # correction convention; do not replace those links with invented IDs.
    with h5py.File(RawPath, "r") as Handle:
        Arrays = {Name: Handle[Name][()] for Name in (
            "SubhaloMass", "SubhaloID", "FirstProgenitorID", "DescendantID",
            "MainLeafProgenitorID", "SnapNum", "SubhaloSpin", "SubhaloLenType",
            "SubfindID", "SubhaloGrNr",
        )}
    NodeCount = Arrays["SubhaloID"].size
    if NodeCount == 0:
        raise RuntimeError(f"Empty raw tree: {RawPath}")
    for Name, Values in Arrays.items():
        ExpectedShape = (NodeCount, 3) if Name == "SubhaloSpin" else (NodeCount, 6) if Name == "SubhaloLenType" else (NodeCount,)
        if Values.shape != ExpectedShape:
            raise RuntimeError(f"Invalid shape for {Name}: {RawPath}")
        if Name not in ("SubhaloMass", "SubhaloSpin") and Values.dtype.kind not in "iu":
            raise RuntimeError(f"Noninteger {Name}: {RawPath}")
        if not np.all(np.isfinite(Values)):
            raise RuntimeError(f"Non-finite {Name}: {RawPath}")
    if (int(Arrays["SnapNum"][0]), int(Arrays["SubfindID"][0]), int(Arrays["SubhaloGrNr"][0])) != (99, Row["subhalo_id_z0"], Row["halo_id_z0"]):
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
    Mask = Arrays["SubhaloLenType"][:, 1] >= 500 if MinMass is None else Masses >= MinMass
    Mask &= Arrays["FirstProgenitorID"] != -1
    if np.any(~np.isfinite(Masses)) or np.any(Masses[Mask] <= 0):
        raise RuntimeError(f"Invalid converted mass: {RawPath}")
    Branches = defaultdict(list)
    for Index in np.flatnonzero(Mask)[::-1]:
        Node = (
            float(Masses[Index]), int(Arrays["FirstProgenitorID"][Index]),
            int(Arrays["SubhaloID"][Index]), int(Arrays["MainLeafProgenitorID"][Index]),
            int(Arrays["DescendantID"][Index]), float(Redshifts[Index]),
            *(float(Value) for Value in Arrays["SubhaloSpin"][Index]),
        )
        Branches[Node[3]].append(Node)
    Corrected = []
    for LeafId in sorted(Branches):
        Branch = sorted(Branches[LeafId], key=lambda Node: Node[5], reverse=True)
        Corrected.append(Branch[0])
        CurrentIndex = 0
        while CurrentIndex < len(Branch):
            NextIndex = CurrentIndex + 1
            while NextIndex < len(Branch) and Branch[NextIndex][0] < Branch[CurrentIndex][0]:
                NextIndex += 1
            if NextIndex < len(Branch):
                Candidate = Branch[NextIndex]
                Corrected.append((Candidate[0], Branch[CurrentIndex][2], *Candidate[2:]))
            CurrentIndex = NextIndex
    if not Corrected:
        raise RuntimeError(f"No corrected nodes for selected host: {RawPath}")
    if len({Node[2] for Node in Corrected}) != len(Corrected):
        raise RuntimeError(f"Duplicate corrected node IDs: {RawPath}")
    OutputBranches = defaultdict(list)
    for Node in Corrected:
        OutputBranches[Node[3]].append(Node)
    for LeafId, OutputBranch in OutputBranches.items():
        if any(Later[0] < Earlier[0] or Later[1] != Earlier[2] for Earlier, Later in zip(OutputBranch, OutputBranch[1:])):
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
        "z0_root_retained": any(Node[2] == int(Arrays["SubhaloID"][0]) for Node in Corrected),
    }

Parser = argparse.ArgumentParser(description=__doc__)
Parser.add_argument("--jobs", type=int, default=4)
Args = Parser.parse_args()
if Args.jobs < 1:
    Parser.error("--jobs must be a positive integer.")
SourceRoot = Path("/lingshan/disk3/czkong/TNG50-1-Dark_Virial")
SourceMetadata = json.loads((SourceRoot / "targets_z0_dark.json").read_text())
if list(SourceMetadata["simulations"]) != ["tng50_1_dark"] or SourceMetadata["simulations"]["tng50_1_dark"]["snap_z0"]["number"] != 99:
    raise RuntimeError("Expected the snapshot-99 TNG50-only source dataset.")
Catalogs = {}
for Field in ("Group_M_TopHat200", "GroupFirstSub", "GroupLen"):
    with h5py.File(SourceRoot / "groupcat_fields_tng50_1_dark" / f"{Field}.hdf5", "r") as Handle:
        Catalogs[Field] = Handle["Group"][Field][()]
if any(Values.shape != Catalogs["Group_M_TopHat200"].shape for Values in Catalogs.values()):
    raise RuntimeError("Catalog shapes do not match.")
CatalogMasses = Catalogs["Group_M_TopHat200"].astype(np.float64) * 1e10 / 0.6774
SelectedIds = np.flatnonzero(np.isfinite(CatalogMasses) & (CatalogMasses > 1e12) & (Catalogs["GroupFirstSub"] >= 0) & (Catalogs["GroupLen"] >= 500))
SourceRows = sorted((Row for Row in SourceMetadata["records"] if Row["mass_msun"] > 1e12), key=lambda Row: Row["halo_id_z0"])
if [Row["halo_id_z0"] for Row in SourceRows] != SelectedIds.tolist():
    raise RuntimeError("Source records disagree with the complete catalog mask.")
for Row in SourceRows:
    if Row["subhalo_id_z0"] != int(Catalogs["GroupFirstSub"][Row["halo_id_z0"]]) or Row["mass_msun"] != float(CatalogMasses[Row["halo_id_z0"]]):
        raise RuntimeError("Source host identity or virial mass disagrees with the catalog.")
SnapToZ = np.loadtxt(SourceRoot / "snaps2redshifts_tng50_1_dark.txt", comments="#", ndmin=1)
if SnapToZ.ndim != 1 or SnapToZ.size != 100 or SnapToZ[99] != 0:
    raise RuntimeError("Expected the complete TNG50 snapshot-redshift table.")
SourceDigests = {}
for FilePath in sorted(PathName for PathName in SourceRoot.iterdir() if PathName.is_file()) + sorted((SourceRoot / "dl").glob("*.py")) + sorted((SourceRoot / "fixed_trees").glob("*.json")):
    SourceDigests[FilePath] = FileHash(FilePath=FilePath)
for DatasetName, ResolutionKey, MinMass in (
    ("TNG50-1-Dark_MinHalo12_Virial", "tng50_1_dark", None),
    ("TNG50-1-Dark_MinHalo12_RezTNG100_Virial", "tng100_1_dark", 500 * 8.8565106e6),
    ("TNG50-1-Dark_MinHalo12_RezTNG300_Virial", "tng300_1_dark", 500 * 6.97839366117641e7),
):
    DataRoot = SourceRoot.parent / DatasetName
    if DataRoot.is_symlink():
        raise RuntimeError(f"Destination is a symlink: {DataRoot}")
    DataRoot.mkdir(exist_ok=True)
    if any(DataRoot.iterdir()) and not (DataRoot / "target_manifest_dark.csv").is_file():
        raise RuntimeError(f"Nonempty unrecognized destination: {DataRoot}")
    if any(FilePath.is_symlink() for FilePath in DataRoot.rglob("*")):
        raise RuntimeError(f"Destination contains symlinks: {DataRoot}")
    Rows = copy.deepcopy(SourceRows)
    for FileIndex, Row in enumerate(Rows):
        Row.update(file_index=FileIndex, fixed_tree_basename=f"tng50_1_dark_{FileIndex:04d}.dat", label="tng50_1_dark_full_box_gt_1e12_msun", selection_rule="full_box_Group_M_TopHat200_gt_1e12_msun", z0_mass_threshold_msun=1e12, tree_node_min_particles=500 if MinMass is None else None, tree_node_min_mass_msun=MinMass, tree_node_resolution_simulation=ResolutionKey)
    NodeFilter = {
        "min_particle": 500 if MinMass is None else None,
        "min_mass_msun": MinMass,
        "logic": "particle_only" if MinMass is None else "mass_only",
        "condition": "(SubhaloLenType[:, 1] >= 500) AND (FirstProgenitorID != -1)" if MinMass is None else "(SubhaloMass * 1e10 / 0.6774 >= min_mass_msun) AND (FirstProgenitorID != -1)",
        "comparison": "inclusive", "history_mass_field": "SubhaloMass",
        "z0_selection_mass_field": "Group_M_TopHat200",
        "mass_filter_applied": MinMass is not None,
        "resolution_simulation": ResolutionKey,
        "resolution_reference_particle_count": 500,
        "resolution_reference_particle_mass_msun": {"tng50_1_dark": 5.3843825e5, "tng100_1_dark": 8.8565106e6, "tng300_1_dark": 6.97839366117641e7}[ResolutionKey],
    }
    Metadata = copy.deepcopy(SourceMetadata)
    Metadata["records"] = Rows
    Metadata["manifest_csv"] = str(DataRoot / "target_manifest_dark.csv")
    Metadata["simulations"]["tng50_1_dark"].update(eligible_target=len(Rows), snap_to_z_path=str(DataRoot / "snaps2redshifts_tng50_1_dark.txt"))
    Metadata["counts"].update(selected_total=len(Rows), selected_by_simulation={"tng50_1_dark": len(Rows)}, tng50_full_box_selected_total=len(Rows), selected_mass_min_msun=min(Row["mass_msun"] for Row in Rows), selected_mass_max_msun=max(Row["mass_msun"] for Row in Rows))
    Metadata["criteria"]["target_mass_rules"]["tng50_1_dark"].update(selection_rule="full_box_Group_M_TopHat200_gt_1e12_msun", lower_msun=1e12)
    Metadata["criteria"].update(tree_node_min_particles=500 if MinMass is None else None, tree_node_particle_field="SubhaloLenType[:, 1]" if MinMass is None else None, tree_node_particle_comparison=">=" if MinMass is None else None, tree_node_mass_filter_applied=MinMass is not None, tree_node_min_mass_msun=MinMass, tree_node_mass_comparison=">=" if MinMass is not None else None, tree_node_resolution_simulation=ResolutionKey)
    Metadata["node_filter"] = NodeFilter
    Metadata["source_dataset"] = str(SourceRoot)
    for SourcePath in [SourceRoot / "snaps2redshifts_tng50_1_dark.txt", *sorted((SourceRoot / "groupcat_fields_tng50_1_dark").glob("*.hdf5"))]:
        Digest = CopyData(SourcePath=SourcePath, TargetPath=DataRoot / SourcePath.relative_to(SourceRoot))
        if SourceDigests.setdefault(SourcePath, Digest) != Digest:
            raise RuntimeError(f"Source changed between copies: {SourcePath}")
    MissingRows = []
    for Row in Rows:
        # Prefer the requested source; successful sibling copies are also valid
        # fallbacks, so one genuinely missing history is never downloaded twice.
        SourcePath = next((ReuseRoot / "sublink_full_dark" / Row["raw_tree_basename"] for ReuseRoot in (SourceRoot, *sorted(SourceRoot.parent.glob("TNG50-1-Dark_MinHalo12*_Virial"))) if ReuseRoot != DataRoot and (ReuseRoot / "sublink_full_dark" / Row["raw_tree_basename"]).is_file()), None)
        if SourcePath is not None:
            Digest = CopyData(SourcePath=SourcePath, TargetPath=DataRoot / "sublink_full_dark" / SourcePath.name)
            if SourceDigests.setdefault(SourcePath, Digest) != Digest:
                raise RuntimeError(f"Source changed between copies: {SourcePath}")
        elif not (DataRoot / "sublink_full_dark" / Row["raw_tree_basename"]).is_file():
            MissingRows.append(Row)
    with tempfile.TemporaryDirectory(prefix=".minhalo12_", dir=DataRoot) as StageName:
        StageRoot = Path(StageName)
        StageFixed = StageRoot / "fixed_trees"
        StageFixed.mkdir()
        for Name in ("target_manifest_dark.csv", "halo_selection_labels_dark.csv"):
            with (SourceRoot / Name).open(newline="") as Handle:
                Fields = next(csv.reader(Handle)) + ["tree_node_min_mass_msun", "tree_node_resolution_simulation"]
            WriteCsv(FilePath=StageRoot / Name, Fields=Fields, Rows=Rows)
        (StageRoot / "targets_z0_dark.json").write_text(json.dumps(Metadata, indent=2) + "\n")
        for Name, Key in (("selected_halos_z0_dark.txt", "halo_id_z0"), ("selected_subhalos_z0_dark.txt", "subhalo_id_z0")):
            (StageRoot / Name).write_text("".join(f"tng50_1_dark,{Row[Key]}\n" for Row in Rows))
        if MissingRows:
            # Supply only missing rows: this fallback must not copy the complete
            # dataset a second time or refresh valid destination payloads.
            DownloadRoot = StageRoot / "missing_downloads"
            DownloadRoot.mkdir()
            with (StageRoot / "target_manifest_dark.csv").open(newline="") as Handle:
                MissingFields = next(csv.reader(Handle))
            WriteCsv(FilePath=DownloadRoot / "target_manifest_dark.csv", Fields=MissingFields, Rows=MissingRows)
            MissingMetadata = copy.deepcopy(Metadata)
            MissingMetadata["records"] = MissingRows
            MissingMetadata["manifest_csv"] = str(DownloadRoot / "target_manifest_dark.csv")
            MissingMetadata["counts"].update(selected_total=len(MissingRows), selected_by_simulation={"tng50_1_dark": len(MissingRows)}, tng50_full_box_selected_total=len(MissingRows), selected_mass_min_msun=min(Row["mass_msun"] for Row in MissingRows), selected_mass_max_msun=max(Row["mass_msun"] for Row in MissingRows))
            MissingMetadata["simulations"]["tng50_1_dark"]["eligible_target"] = len(MissingRows)
            (DownloadRoot / "targets_z0_dark.json").write_text(json.dumps(MissingMetadata, indent=2) + "\n")
            subprocess.run([sys.executable, "-B", str(SourceRoot / "dl/2_download_full_trees_parallel.py"), "--data_dir", str(DownloadRoot), "--jobs", str(Args.jobs)], check=True)
            for Row in MissingRows:
                CopyData(SourcePath=DownloadRoot / "sublink_full_dark" / Row["raw_tree_basename"], TargetPath=DataRoot / "sublink_full_dark" / Row["raw_tree_basename"])
        Reports = []
        for Row, SourceRow in zip(Rows, SourceRows):
            TreeText, TreeInfo = BuildTree(RawPath=DataRoot / "sublink_full_dark" / Row["raw_tree_basename"], Row=Row, SnapToZ=SnapToZ, MinMass=MinMass)
            if MinMass is None:
                ReferencePath = SourceRoot / "fixed_trees" / SourceRow["fixed_tree_basename"]
                SourceDigests[ReferencePath] = FileHash(FilePath=ReferencePath)
                if TreeText.encode() != ReferencePath.read_bytes():
                    raise RuntimeError(f"Baseline differs from corresponding source tree: {ReferencePath}")
            (StageFixed / Row["fixed_tree_basename"]).write_text(TreeText)
            Reports.append({"file_index": Row["file_index"], "fixed_tree_basename": Row["fixed_tree_basename"], "halo_id_z0": Row["halo_id_z0"], "subhalo_id_z0": Row["subhalo_id_z0"], **TreeInfo})
        with (SourceRoot / "fixed_trees/id_lookup_original.csv").open(newline="") as Handle:
            LookupFields = next(csv.reader(Handle))
        for Name in ("id_lookup_original.csv", "id_lookup_large_dark.csv"):
            WriteCsv(FilePath=StageFixed / Name, Fields=LookupFields, Rows=Rows)
        (StageFixed / "id_lookup_large_dark.txt").write_text("".join(f"{Row['file_index']},tng50_1_dark,{Row['raw_tree_basename']}\n" for Row in Rows))
        for Name in ("id_lookup_original.csv", "id_lookup_large_dark.csv"):
            with (StageFixed / Name).open(newline="") as Handle:
                ActualRows = list(csv.DictReader(Handle))
            if ActualRows != [{Field: str(Row[Field]) for Field in LookupFields} for Row in Rows]:
                raise RuntimeError(f"Lookup mismatch: {Name}")
        if {FilePath.name for FilePath in StageFixed.glob("*.dat")} != {Row["fixed_tree_basename"] for Row in Rows}:
            raise RuntimeError("Fixed-tree basenames disagree with the manifest.")
        Summary = {"status": "success", "committed": True, "requested_rows": len(Rows), "converted": len(Rows), "node_filter": NodeFilter, "halo_id_offsets": {"tng50_1_dark": 0}, "manifest_identity": {"path": str(DataRoot / "target_manifest_dark.csv"), "sha256": FileHash(FilePath=StageRoot / "target_manifest_dark.csv"), "rows": len(Rows)}, "source_dataset": str(SourceRoot), "data_dir": str(DataRoot), "missing_raw_before_fallback": len(MissingRows), "downloader_invoked": bool(MissingRows), "per_file": Reports}
        Validation = {"status": "passed", "committed": True, "validated_files": len(Rows), "error_count": 0, "node_filter": NodeFilter, "validation_scope": "raw schema, root identity, finite fields, unique node IDs, corrected branch monotonicity and first-progenitor links, lookup contents, output membership; baseline source-byte comparison", "independent_raw_reconstruction_audit": "required separately", "per_file": Reports}
        (StageFixed / "conversion_summary.json").write_text(json.dumps(Summary, indent=2) + "\n")
        (StageFixed / "validation_report.json").write_text(json.dumps(Validation, indent=2) + "\n")
        (StageFixed / "validation_errors.txt").write_text("")
        (StageRoot / "README.md").write_text(
            f"# {DatasetName}\n\n"
            f"This dataset contains {len(Rows)} snapshot-99 TNG50-1-Dark hosts with `Group_M_TopHat200 * 1e10 / 0.6774 > 1e12` solar masses, `GroupLen >= 500`, and `GroupFirstSub >= 0`, across the original full box. There is no upper host mass limit.\n\n"
            f"The history filter is `{NodeFilter['condition']}`. The node mass floor is `{MinMass}` solar masses; `None` means the original actual-DM-count criterion. The resolution reference is `{ResolutionKey}`; all raw histories, cosmology, and volumes remain TNG50. Bound `SubhaloMass` is used for every history node.\n\n"
            "Resolution filtering precedes the unchanged monotonic correction, grouped by original `MainLeafProgenitorID`. First-progenitor links are corrected within each retained branch. Other links retain the source convention and may name omitted nodes. Root removal by that convention is recorded per tree.\n\n"
            f"Available source data were copied independently from `{SourceRoot}` and verified by SHA-256. The missing-only fallback was requested for {len(MissingRows)} histories. Files are reindexed in ascending original host ID order. Join source and new products by central SubfindID, not file index. The TNG50 lookup offset is zero.\n\n"
            "Rebuild all three datasets with `/home/software/miniconda3/envs/Cha0s/bin/python -B /home/czkong/GC-BH_Model/dl/5_build_minhalo12_virial.py --jobs 4`. The normal path uses cached data without an API key or network requests; missing raw histories use the existing downloader and require `TNG_API_KEY`.\n\n"
            f"Use `--tree-dir {DataRoot / 'fixed_trees'}` in model runs. No physical resolution of TNG50 is changed; the higher cuts only discard low-mass history nodes.\n"
        )
        FixedRoot = DataRoot / "fixed_trees"
        if FixedRoot.is_symlink():
            raise RuntimeError(f"Fixed-tree directory is a symlink: {FixedRoot}")
        FixedRoot.mkdir(exist_ok=True)
        UnexpectedNames = {FilePath.name for FilePath in FixedRoot.glob("*.dat")} - {Row["fixed_tree_basename"] for Row in Rows}
        if UnexpectedNames:
            raise RuntimeError(f"Unexpected existing fixed trees; preserve for review: {sorted(UnexpectedNames)}")
        for FilePath in StageFixed.iterdir():
            FilePath.replace(FixedRoot / FilePath.name)
        StageFixed.rmdir()
        for FilePath in StageRoot.iterdir():
            if FilePath.is_file():
                FilePath.replace(DataRoot / FilePath.name)
    print(f"Built {DatasetName}: {len(Rows)} hosts; node mass floor={MinMass}", flush=True)
for FilePath, Digest in SourceDigests.items():
    if FileHash(FilePath=FilePath) != Digest:
        raise RuntimeError(f"Source changed during the build: {FilePath}")
print("All datasets completed; source checksums remain unchanged.")
