"""Synthetic regression tests for physical vs. formation histories."""

import csv
import io
import sys
import unittest
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "plot"))
import branch_history as history
import satellite as sat


def branch(m):
    ids = 2**54 + 31 + np.arange(len(m))
    return {
        "SubhaloID": ids,
        "SnapNum": np.arange(len(m)),
        "MainLeafProgenitorID": ids * 0 + ids[0],
        "satellite": np.ones(len(m), bool),
        "mass": np.array(m) * 1.0e9,
        "FirstProgenitorID": ids - 1,
    }


class SatelliteTests(unittest.TestCase):
    def test_despike(self):
        d = branch([1, 20, 3, 2, 5])
        retained, bad = history.ordered(d, np.ones(5, bool))
        np.testing.assert_array_equal(bad, [1])
        np.testing.assert_array_equal(retained, [0, 2, 3, 4])
        d["despiked"] = history.spikes(d["mass"])
        np.testing.assert_allclose(
            sat.peak_mass(d, np.arange(5)) / 1.0e9, [1, 1, 3, 3, 5]
        )
        self.assertEqual(d["mass"][1], 2e10)
        for m in ([0.5, 10, 1], [2, 20, 3], [1, 50]):
            self.assertFalse(history.spikes(np.array(m) * 1.0e9).any())

    def test_no_cross_branch_filter(self):
        d = branch([1, 20, 2, 3])
        d["MainLeafProgenitorID"][2:] += 2
        _, bad = history.ordered(d, np.ones(4, bool))
        self.assertFalse(bad.size)

    def test_missing_history_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "halo.dat"
            f.write_text("unused")
            with self.assertRaises(FileNotFoundError):
                sat.read(f)
            (f.parent / "history").mkdir()
            np.savez(f.parent / "history/halo.npz", fixed_sha256="wrong")
            with self.assertRaises(ValueError):
                sat.read(f)

    def test_physical_transfer_across_unresolved_tail(self):
        # A leaf reaches a secondary branch via an unresolved node before the root.
        ids = 2**54 + 31 + np.arange(6)
        d = {
            "SubhaloID": ids,
            "DescendantID": np.r_[-1, ids[[0, 1, 0, 3, 4]]],
            "MainLeafProgenitorID": ids[[2, 2, 2, 3, 5, 5]],
            "mass": np.array([9, 8, 7, 3, 0.001, 2]) * 1.0e9,
            "satellite": np.array([False] * 3 + [True] * 3),
            "SnapNum": np.array([8, 7, 6, 7, 6, 5]),
            "z": np.array([1, 2, 3, 2, 3, 4]),
            "SubhaloSpin": np.ones((6, 3)),
            "SubhaloGrNr": np.arange(6),
            "SubfindID": np.arange(6),
            "SubhaloPos": np.ones((6, 3)),
        }
        d["resolved"] = d["mass"] > 1.0e8
        d["despiked"] = np.zeros(6, bool)
        rows, main = sat.tracks(d, [ids[5]])
        self.assertEqual(main, ids[2])
        self.assertEqual(set(rows[:, 3]), set(ids[[2, 3, 5]]))
        self.assertEqual(rows[rows[:, 2] == ids[4], 4][0], ids[3])
        with self.assertRaises(ValueError):
            sat.tracks(d, [ids[-1] + 1])
        for endpoint, expected in [(1, ids[3]), (2.1, -1)]:
            buf = io.StringIO()
            sat.write_nodes(
                csv.writer(buf),
                d,
                0,
                [ids[5]],
                [10],
                [10],
                [-2],
                [1],
                endpoint,
            )
            r = next(
                r
                for r in csv.reader(io.StringIO(buf.getvalue()))
                if int(r[1]) == ids[5]
            )
            self.assertEqual(int(r[-2]), expected)
            if expected != -1:
                self.assertEqual(float(r[-1]), 2.0)


if __name__ == "__main__":
    unittest.main()
