import random, subprocess

rng = random.Random(1212)
for i, (lo, hi, n) in enumerate(
    [
        (0, 50, 2),
        (50, 500, 5),
        (500, 1500, 6),
        (1500, 5568, 16),
        (5568, 5807, 4),
        (5807, 6180, 4),
    ]
):
    ids = rng.sample(range(lo, hi), n)
    print(i, ids)
    for j, x in enumerate(ids if i >= 4 else [ids]):
        subprocess.run(
            ["python", "dl/batch.py", f"../b{i}{j}", *map(str, x if i < 4 else [x])],
            check=True,
        )
