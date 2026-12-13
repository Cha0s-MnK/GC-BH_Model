"""TNG50 descendant weights for population statistics."""

import numpy as np
import pandas as pd


def PopulationWeights(*, manifest, lookup, path=None):
    def index(table):
        ids = pd.to_numeric(table["halo_id_z0"], errors="raise")
        if (
            ids.empty
            or (ids % 1 != 0).any()
            or ids.duplicated().any()
            or (ids < 0).any()
        ):
            raise ValueError("Expected unique nonnegative integer halo IDs")
        return table.set_index(ids.astype(int))

    catalog, sample = index(manifest), index(lookup)
    if not sample.index.isin(catalog.index).all():
        raise ValueError("Unknown halo in sample")
    for key in ("simulation_key", "fixed_tree_basename"):
        if not sample[key].equals(catalog.loc[sample.index, key]):
            raise ValueError(f"Sample {key} disagrees with the target manifest")
    if not catalog.simulation_key.eq("tng50_1_dark").all():
        raise ValueError("Expected a TNG50-1-Dark manifest")
    if path is None:
        return dict.fromkeys(sample.index, 1.0) if len(sample) == len(catalog) else None
    weights = index(pd.read_csv(path)).w.astype(float)
    if set(weights.index) != set(sample.index):
        raise ValueError("Weights must cover exactly the output halo IDs")
    if (
        not np.isfinite(weights).all()
        or (weights <= 0).any()
        or not np.isclose(weights.sum(), len(catalog))
    ):
        raise ValueError(
            "Weights must be finite, positive and sum to the parent sample size"
        )
    if len(sample) == len(catalog) and not np.allclose(weights, 1):
        raise ValueError("A census requires unit weights")
    return weights.to_dict()
