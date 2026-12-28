import numpy as np, pandas as pd
from pathlib import Path
import argparse
import shutil

parser = argparse.ArgumentParser(
    description="Rebuild the stage-2 probability sample in a new directory"
)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--seed", type=int, default=1212, help="Nonnegative tree sampling seed (default: 1212).")
args = parser.parse_args()
if args.seed < 0:
    parser.error("--seed must be nonnegative")
p = args.output
p.mkdir(parents=True, exist_ok=False)
root = Path(__file__).resolve().parents[1] / "data"
d = root / "fixed_trees"

a = pd.read_csv(d / "id_lookup_large_dark.csv")
m = pd.read_csv(root / "target_manifest_dark.csv")
m["bin"] = pd.cut(m.log_mass_msun, [11, 11.5, 12, 12.5, 13, 15], labels=False)
r = np.random.default_rng(args.seed)
out = []
for i, g in m.groupby("bin"):
    t = g.sample(n=[24, 18, 12, 6, 3][i], random_state=r)
    t["w"] = len(g) / len(t)
    out.append(t)
b = pd.concat(out).sort_index()
b[["file_index", "halo_id_z0", "bin", "log_mass_msun", "w"]].to_csv(
    p / "weights.csv", index=False
)
a.set_index("fixed_tree_basename", drop=False).loc[b.fixed_tree_basename].to_csv(
    p / "id_lookup_large_dark.csv", index=False
)
(p / "history").mkdir()
for f in b.fixed_tree_basename:
    history = Path("history") / Path(f).with_suffix(".npz")
    shutil.copyfile(d / history, p / history)
    shutil.copyfile(d / f, p / f)
