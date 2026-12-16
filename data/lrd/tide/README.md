# Tidal-release QSO1 and LRD results

Run `python plot/plot_Kong+2027b.py --suite paper --plot-dir figures` from the repository root.
These summaries replace the earlier constant-release comparison for the paper.
The script reads the signed points from data/Juodzbalis+2026Fig2. Use the
published Nature PDF (doi 10.1038/s41586-026-10579-4) with the extraction
script there to check marker centers and unclipped bar lengths. Coordinates
are figure readings, not an author-supplied catalogue. The finer split reuses
the line and is excluded from both RMS groups. The two main channels share
a centroid reference. Neither group defines an independent likelihood.

The 63 stratified TNG50-1-Dark trees used GCBH_SEED=1212, GCBH_REPLAY_Z=4,
GCBH_NODES=1, GCBH_COMPACT=1, GCBH_GAS_VETO=0 and these run.py options:

    --ex-situ tide --N_S 2 --p2 7 --SMS --Eddington-mode episodic --Eddington 2 --accretion-time 0.01 --out_z 10,9,8,7,6,5,4,3,0 --final_z 1.99

The 25 additional tree histories stop at z=6.5. Count their 71 designated
intervals once and weight only the disjoint complement. These files support
figure reproduction without the raw merger trees or intermediate spectra.

* rotation.csv stores the positive model grid in pc and km/s. The plotting
  routine constructs both signed branches and writes signed_points.csv
  with model minus observed velocities. uv.csv uses BC03 AB magnitudes.
* scores.csv and signed_rms.csv join on halo_id_z0. Use finite M_UV > -16.98
  and a finite rotation_score. The primary score uses the projected point
  mass, equivalent on the two branches. The signed group diagnostics use
  actual observed offsets. The full 60-profile diagnostics here include
  objects before the UV cut. The figure-only replay evaluates one profile.
* model.csv densities and sampling errors are in comoving Mpc^-3 per bin
  unit (integrated for selected and brightUV). fractions.csv contains
  dimensionless light fractions. Its n and the densities in funnel.csv,
  lower_combined.csv and combined.csv are per million comoving Mpc^3.
  The last two files cover 4.5–6.5 and 6.5–8.5. A adds EMS light to stars,
  B adds BH light to stars and C includes both. UVbins in those files
  includes the -22 bin. Use brightUV in model.csv for -21.5 <= M_UV < -18.5.
