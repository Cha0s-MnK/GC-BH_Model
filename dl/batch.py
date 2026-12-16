import csv, pathlib, sys

D = pathlib.Path("../data/fixed_trees").resolve()
P = pathlib.Path(sys.argv[1])
P.mkdir(exist_ok=True)
with (
    open(D / "id_lookup_large_dark.csv") as f,
    open(P / "id_lookup_large_dark.csv", "w") as g,
):
    r = csv.DictReader(f)
    w = csv.DictWriter(g, r.fieldnames)
    w.writeheader()
    for row in r:
        if int(row["file_index"]) in list(map(int, sys.argv[2:])):
            w.writerow(row)
            n = row["fixed_tree_basename"]
            (P / n).exists() or (P / n).symlink_to(D / n)
