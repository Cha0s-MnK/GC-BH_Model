"""Signed QSO1 diagnostics. Keep the fine split out of the fiducial score."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

Series = [
    ("resolved_kinematics", "o", "#175bc1", "Resolved gas"),
    ("spectroastrometry", "X", "#c60098", "Spectroastrometry"),
    ("spectroastrometry_fine", "P", "#c480dc", "Fine split"),
]


def SignedCurve(*, radius, speed):
    """Return two disjoint branches. A gap avoids drawing a line through r=0."""
    if np.any(np.diff(radius) <= 0) or radius[0] <= 0:
        raise ValueError("Use an increasing positive radius grid")
    return np.r_[-radius[::-1], np.nan, radius], np.r_[-speed[::-1], np.nan, speed]


def RotationComparison(*, points, profile, selected, output):
    radius = profile["r"]
    idx, = np.flatnonzero(profile["h"] == selected)
    actual = points["r_pc"].to_numpy()
    if points.groupby('component').size().to_dict() != dict(zip([x[0] for x in Series], [4,2,4])):
        raise ValueError("Expected four bins, two fiducial channels and four fine channels")
    if not np.all(np.isfinite(points.select_dtypes(include="number"))):
        raise ValueError("Nonfinite measurement")
    if np.any((actual > -radius[0]) & (actual < radius[0])) or np.any((actual < -radius[-1]) | (actual > radius[-1])):
        raise ValueError("Observation beyond sampled radial range")
    pred = np.array([np.interp(actual, np.r_[-radius[::-1],radius], np.r_[-v[::-1],v]) for v in profile['v']])
    diff = pred - points.v_km_s.to_numpy()
    table = points.copy()
    table["model_km_s"] = pred[idx]
    table["residual_km_s"] = diff[idx]
    table["fiducial"] = points.component != Series[2][0]
    table.to_csv(output/"signed_points.csv", index=False)
    stats = pd.DataFrame({"halo_id_z0": profile['h']})
    for key, *_ in Series[:2]:
        stats[key] = np.sqrt(np.mean(diff[:,points.component.eq(key)]**2,axis=1))
    stats["max_rms"] = stats.iloc[:,1:].max(axis=1)
    stats.to_csv(output/"signed_rms.csv",index=False)
    fig,(a,b) = plt.subplots(1,2,figsize=(7.35,3.75),gridspec_kw={'width_ratios':[1.45,1]},layout="constrained")
    for ax in (a,b):
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=8)
    a.axhline(0,color='0.7',lw=.65,ls='--')
    a.axvline(0,color='0.7',lw=.65,ls='--')
    for v,c,ls,name in [(profile['v'][idx],'#00756b','-','Total model'),
                        (profile['ref'],'#5d6572','--',r'$10^{7.7}\,M_\odot$, $52^\circ$')]:
        a.plot(*SignedCurve(radius=radius,speed=v),ls,color=c,lw=1.45,label=name)
    for key,marker,color,label in Series[::-1]:
        q=points.loc[points.component==key]
        a.errorbar(q.r_pc,q.v_km_s,xerr=q[['r_err_low_pc','r_err_high_pc']].values.T,
                   yerr=q[['v_err_low_km_s','v_err_high_km_s']].values.T,
                   fmt=marker,ms=5,color=color,lw=.95,label=label,zorder=4)
    a.set(xlim=(-193,193),ylim=(-119,119),xticks=range(-150,151,50),
          xlabel='Signed radius (pc)',ylabel=r'$v_{\rm los}$ (km s$^{-1}$)')
    a.set_title('a   Projected rotation',loc='left',fontsize=10)
    a.legend(loc='upper left',fontsize=7,frameon=False,handlelength=1.5,labelspacing=.24)
    for k,c,l in [('deposited_stars','#00756b','Deposited stars'),('sersic_stars','#ce8a23','Sérsic stars'),
                  ('nfw','#205493','Dark matter'),('central_bh','#b74720','Black hole')]:
        b.plot(radius,100*(profile[k][idx]/profile['v'][idx])**2,color=c,label=l,lw=1.5)
    b.set(xlabel='Enclosed radius (pc)',ylabel=r'$v_i^2/v_{\rm tot}^2$ (%)',xlim=(0,160),ylim=(-3,105))
    b.set_title('b   Mass fractions',loc='left',fontsize=10)
    b.legend(loc='upper right',frameon=False,fontsize=7)
    fig.savefig(output/'QSO1_signed.pdf',bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
