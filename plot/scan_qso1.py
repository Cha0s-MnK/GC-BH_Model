"""Compare QSO1 template and signed-channel rankings on the same UV cut."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import gammainc

from rotation_qso1 import RotationComparison, SignedCurve, Series
import matplotlib.pyplot as plt

Data = Path(__file__).resolve().parents[1] / "data"
Key = "halo_id_z0"
Components = ["deposited_stars", "sersic_stars", "nfw", "central_bh"]


def Winners(*, table):
    good = table.loc[np.isfinite(table.M_UV) & (table.M_UV > -16.98)
                     & np.isfinite(table.rotation_score) & np.isfinite(table.max_rms)]
    return {metric: int(good.sort_values([metric, Key]).iloc[0][Key])
            for metric in ["rotation_score", "max_rms"]}


def Scan(*, source, output):
    output.mkdir(parents=True, exist_ok=True)
    points = pd.read_csv(Data / "Juodzbalis+2026Fig2/juodzbalis2026_fig2_points.csv")
    scores = pd.read_csv(source / "scores.csv")
    background = pd.read_csv(source / "background.csv")
    with np.load(source / "allprofiles.npz") as archive:
        profiles = dict(archive)
    r, h, v = (profiles[k] for k in ["r", "h", "v"])
    np.testing.assert_allclose(sum(profiles[k]**2 for k in Components), v**2, rtol=1e-11)
    if set(scores[Key]) != set(h) or set(background[Key]) != set(h):
        raise ValueError("Profile IDs must agree across input files")
    table = scores.merge(background, on=Key, validate="1:1")
    template = table.loc[np.isfinite(table.M_UV) & (table.M_UV > -16.98)
                         & np.isfinite(table.rotation_score)].sort_values(["rotation_score", Key])
    def evaluate(profile, selected, metric):
        with TemporaryDirectory(dir=output) as directory:
            work = Path(directory)
            RotationComparison(points=points, profile=profile, selected=selected, output=work)
            (work / "signed_points.csv").replace(output / f"{metric}_points.csv")
            (work / "QSO1_signed.pdf").replace(output / f"{metric}.pdf")
            return pd.read_csv(work / "signed_rms.csv")

    stats = evaluate(profiles, int(template.iloc[0][Key]), "rotation_score")
    table = table.merge(stats, on=Key, validate="1:1")
    winners = Winners(table=table)
    table["six_point_rms"] = np.sqrt((2 * table.resolved_kinematics**2 + table.spectroastrometry**2) / 3)
    table["original63"] = table[Key].isin(pd.read_csv(Data / "lrd/reference/weights.csv")[Key])
    table.to_csv(output / "candidates.csv", index=False)
    print("Overlap", Winners(table=table.loc[table.original63]), "Expanded", winners)
    curves, checks = [], []
    direct = int(table.loc[table.M_UV.gt(-16.98) & np.isfinite(table.rotation_score)]
                 .sort_values(["six_point_rms", Key]).iloc[0][Key])
    for metric, selected in [("max_rms", winners["max_rms"]), ("six_point_rms", direct)]:
        idx = np.flatnonzero(h == selected)
        subset = {k: a if k in ("ref", "r") else a[idx] for k, a in profiles.items()}
        evaluate(subset, selected, metric)
    chosen = set(winners.values()) | set(Winners(table=table.loc[table.original63]).values()) | {direct}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained",
                                gridspec_kw={"width_ratios": [1.4, 1]})
    for key, marker, color, label in Series[:2]:
        q = points.loc[points.component == key]
        ax.errorbar(q.r_pc, q.v_km_s, xerr=q.r_err_low_pc, yerr=q.v_err_low_km_s,
                    fmt=marker, color=color, ms=6, lw=1, label=label, zorder=5)
    for halo, color, style in zip(sorted(chosen), ["#75808d","#00766d","#c55615","#652c85","#27627a"],
                                  ["--","-","-","-.",":"]):

        i, = np.flatnonzero(h == halo)
        row = table.set_index(Key).loc[halo]
        ax.plot(*SignedCurve(radius=r, speed=v[i]), style, color=color, lw=1.6)
        bx.plot(r, 100 * (profiles["sersic_stars"][i] / v[i])**2, style, color=color,
                label=f"Halo {halo}", lw=1.8)
        curves.append(pd.DataFrame({Key: halo, "r_pc": r, "total": v[i], "reference": profiles["ref"],
                                    **{k: profiles[k][i] for k in Components}}))
        n = row.sersic_index
        shape = n * (3 - row.sersic_p)
        arg = row.sersic_b * (r / (1000 * row.r_e_kpc))**(1 / n)
        for scale in (1, 2):
            enclosed = gammainc(shape, arg / scale**(1/n))
            star2 = profiles["sersic_stars"][i]**2 * enclosed / gammainc(shape, arg)
            total2 = v[i]**2 - profiles["sersic_stars"][i]**2 + star2
            for radius in (6, 12, 50, 100, 160):
                checks.append([halo, scale, radius, np.interp(radius, r, row.mstar_msun * enclosed),
                               np.interp(radius, r, star2 / total2)])
    ax.set(xlim=(-195,195), ylim=(-120,120), xlabel="Signed radius (pc)",
           ylabel=r"$v_{\rm los}$ (km/s)", title="Signed rotation curves")
    bx.set(xlim=(0,160), ylim=(0,None), xlabel="Radius (pc)", ylabel="Enclosed mass fraction (%)",
           title="Sérsic stellar contribution")
    ax.axhline(0, color="0.7", lw=0.6)
    for panel in [ax, bx]:
        panel.spines[["right","top"]].set_visible(False)
        panel.legend(loc="upper left", frameon=False, fontsize=9)
    fig.savefig(output / "comparison.pdf")
    plt.close(fig)
    pd.concat(curves).to_csv(output / "curves.csv", index=False)
    pd.DataFrame(checks, columns=[Key, "Re_factor", "r_pc", "sersic_msun", "sersic_fraction"]).to_csv(
        output / "sensitivity.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    Scan(**vars(parser.parse_args()))
