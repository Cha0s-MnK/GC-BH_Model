"""Exercise the eight smallest catalogue entries in an isolated output directory."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import shutil
import subprocess
import pandas as pd

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "plot"))
from importlib import import_module

paper = import_module("plot_Kong+2027b")
PopulationWeights = paper.PopulationWeights

catalog = pd.read_csv(root / "data/target_manifest_dark.csv")
weights = root / "data/lrd/reference/weights.csv"
sample = catalog[catalog.halo_id_z0.isin(pd.read_csv(weights).halo_id_z0)]
assert PopulationWeights(manifest=catalog, lookup=sample) is None
assert len(PopulationWeights(manifest=catalog, lookup=sample, path=weights)) == 63
assert sum(PopulationWeights(manifest=catalog, lookup=catalog).values()) == len(catalog)
try:
    PopulationWeights(manifest=catalog, lookup=sample.iloc[1:], path=weights)
except ValueError:
    pass
else:
    raise AssertionError("Mismatched weights accepted")
with TemporaryDirectory() as tmp:
    trees = Path(tmp) / "trees"
    trees.mkdir()
    out = Path(tmp) / "out"
    base = root / "data/fixed_trees"
    lookup = "id_lookup_large_dark.csv"
    small = pd.read_csv(base / lookup).tail(8)
    small.to_csv(trees / lookup, index=False)
    for name in small.fixed_tree_basename:
        shutil.copyfile(base / name, trees / name)
    env = dict(
        os.environ,
        GCBH_NODES="1",
        GCBH_REPLAY_Z="4",
        GCBH_GAS_VETO="0",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    subprocess.run(
        [
            sys.executable,
            root / "src/run.py",
            *"--N_S 2 --p2 7 --SMS --Eddington-mode episodic --Eddington 2 --accretion-time 0.01 --main_jobs 2 --satellite_jobs 1 --out_z 10,9,8,7,6,5,4,3,0 --final_z 1.99".split(),
            "--tree-dir",
            trees,
            "--output",
            out,
        ],
        env=env,
        cwd=tmp,
        check=True,
    )
    metadata = json.loads((out / "run_metadata.json").read_text())
    assert metadata["FormationSeed"] == 1212
    assert isinstance(metadata["FastWinds"], bool)
    for name in ("sms_states.csv", "sms_events.csv", "sms_samples.csv",
                 "sms_branch_histories.json", "intrinsic_luminosities.csv", "intrinsic_continua.npz"):
        assert (out / name).is_file()
    s = pd.read_csv(out / "haloSummary.csv")
    assert (
        len(s) == 8
        and (s.n_gc_total == s.n_alive + s.n_disrupt + s.n_wander + s.n_sunk).all()
    )
    assert abs(pd.read_csv(out / "haloSummaryByZ.csv").z_out.min() - 1.99) < 1.0e-6
    subprocess.run(
        [
            sys.executable,
            root / "plot/plot_Kong+2027b.py",
            "--out_dir",
            out,
            "--population-only",
        ],
        check=True,
        env=env,
        cwd=tmp,
    )
    assert not (out / "_plots_Kong+2027b/density.csv").exists()
    print("PASS", len(s), "trees,", s.n_gc_total.sum(), "clusters")
