# High-z SMBH Seeds

This repository is the current working branch derived from `/home/subonan/Gao+2024`. It extends the Gao+2024 globular cluster (GC) model toward a "GC to IMBH to high-$z$ SMBHs" workflow and now provides the active Python implementation for GC formation, GC evolution, IMBH seeding, one-`N_S` execution, and figure reproduction.

## New Features

### Python GC-evolution workflow

The original Python-plus-Fortran split has been replaced by an active Python evolution path centred on `src/evo.py`. Relative to `/home/subonan/Gao+2024`, the current workflow always uses the evolving-host background with analytical background-density evaluation and exposes timestep controls, one selected Sérsic index through `--N_S`, the `--DF` dynamical-friction switch, the `--tidal_stripping` continuous-stripping switch, and a redshift-list interface for extra central NSC/BH summary outputs directly through `src/run.py`, while keeping the formation stage tied to the Gao-style tree and GC catalogue logic. All branches use one dynamic branch-import treatment: live child GCs are released at `0.5 Rvir`, and child central BH states plus all deposited stellar channels in every complete radial bin whose inner edge is below $6\,\mathrm{pc}$ are imported at branch merger into the descendant's central $0$--$1\,\mathrm{pc}$ bin, including the bin crossing the $6\,\mathrm{pc}$ aperture. The physical simulation stops at `--final_z` (default `0.0`), and optional summary redshifts are restricted to epochs reached by that run. The current pipeline is also easier to inspect and compare because one command now rebuilds formation catalogues, runs halo-by-halo evolution, and writes one flat set of outputs.

During evolution, halo mass and the scalar halo-spin magnitude are interpolated between MPB snapshots in cosmic time. The spin components are converted to the model's scalar angular-momentum magnitude at each fixed-tree snapshot before this scalar interpolation; the components are not interpolated and renormalised by the evolution solver.

### IMBH extension

The main scientific extension beyond Gao+2024 is the IMBH path. `src/config.py` and `src/main.py` add formation-time IMBH seeding, and the formation catalogues now store GC radius, surface density, metallicity, and IMBH seed mass for downstream use. Halo-level summaries also track SMBH-proxy quantities from sunk GC and IMBH channels. When `--Eddington` is positive, it applies only to the stored central BH state after central entry or branch import; IMBHs inside GCs and non-central wandering IMBHs do not accrete. This is still a first bridge from GC evolution to SMBH-oriented diagnostics rather than a full black-hole growth model with accretion and merger physics.

The formation-time IMBH prescription is selected with `--fit`. The default `Rantala+2026` keeps the existing metallicity- and surface-density-dependent estimator, including its current $100\,M_\odot$ IMBH convention. `Vergara+2026conservative` and `Vergara+2026optimistic` use the birth stellar mass of each cluster, namely the `cluster.mass` value drawn from the CIMF before evolution, expressed in $M_\odot$; they do not use metallicity, radius, or surface density in the BH-mass formula. The two fits are:

$$
\log_{10}\left(\frac{M_{\rm BH}}{M_\odot}\right) = -2 + 0.88\log_{10}\left(\frac{M_{\rm cl,\star,birth}}{M_\odot}\right)
$$

for `Vergara+2026conservative`, and

$$
\log_{10}\left(\frac{M_{\rm BH}}{M_\odot}\right) = -0.76 + 0.76\log_{10}\left(\frac{M_{\rm cl,\star,birth}}{M_\odot}\right)
$$

for `Vergara+2026optimistic`. Every GC that is formed by the existing event and CIMF-budget logic receives the selected Vergara estimate. The relation is directly extrapolated for finite positive birth masses: there is no implicit calibration-range gate, clipping, warning, or range-based rejection. GC radius and surface-density columns remain available for diagnostics in every fit, but post-formation stellar mass loss does not recompute or reduce the stored IMBH mass. The finite, non-negative `--IMBH` coefficient is applied once to the selected fit result at formation; its scaled value is then carried into `M_IMBH_init`, evolution, and aggregation without a second multiplication.
The selected fit is recorded in the formation-catalogue comment and `run_metadata.json`; it does not add a numeric output column or change output filenames.

### Improved outputs and analysis support

The output layout uses one selected `N_S` per run: there are no `N_S` subdirectories and no cross-`N_S` aggregation step. The run writes one `finalGCs.dat`, one `depos.dat`, halo-summary tables, a redshift-resolved central NSC/BH summary, and machine-readable run metadata. `src/run.py` can optionally trigger the maintained Choksi+2018 suite, the flat Gao+2024 suite, and the two independent Kong&Li2026 suites through `--plot_Choksi+2018`, `--plot_Gao+2024`, `--plot_KongLi2026a`, and `--plot_KongLi2026b`. When both Kong&Li2026 flags are present, suite a runs before suite b. Different Sérsic indices are compared by running separate output directories.

#### `plot/plot_Choksi+2018.py`

This script reproduces the Choksi, Gnedin & Li (2018) figure suite from one finished model output directory. It reads the root-level model products from `--out_dir`, uses the cached observational and supplemental comparison data under `data/Choksi+2018`, and writes its figures to `<out_dir>/_plots_Choksi+2018`. In addition to the local model, it overlays the published `Choksi+2018` supplemental survivor catalogue where that comparison is directly available. It does not accept an `N_S` selector because the output directory already represents one selected run.

#### `plot/plot_Gao+2024.py`

This script adapts the maintained ten-figure Gao+2024 subset to one modern flat output directory. It reads exactly one root `allcat_s-*.txt`, `finalGCs.dat`, `depos.dat`, `haloSummary.csv`, `haloSummaryByZ.csv`, `mpb_from_fixed_trees.csv`, and `run_metadata.json`; the metadata supplies the one positive `N_S` value. It writes to `<out_dir>/_plots_Gao+2024` by default and does not accept `--ns-values` or `--seed`. Compare different `N_S` values by running the script on separate output directories.

The automatic form is `--plot_Gao+2024`. A requested plotter failure leaves the simulation data products intact and emits the existing warning. The direct command is:

```bash
python3 'plot/plot_Gao+2024.py' \
  --out_dir <out_dir> \
  [--plot-dir <plot_dir>] \
  [--final-z <redshift>] \
  [--no-observables]
```

The ten PDF products are `Fig.02_mgc_mhalo_ratio.pdf`, `Fig.03_surface_number_density.pdf`, `Fig.06_z_h_hist.pdf`, `Fig.07_number_density_by_z_h.pdf`, `Fig.08_mass_function_MW_insitu_GCs.pdf`, `Fig.10_cum_mass.pdf`, `Fig.11_cum_mass_by_zhm.pdf`, `Fig.16_corr_zhm_panels.pdf`, `Fig.17_m_init_vs_m_final.pdf`, and `Fig.18_corr_nsc_panels.pdf`. `--plot-dir` selects another output directory, `--final-z`/`--final-redshift` overrides the redshift used for the assembly-history calculation, and `--no-observables` removes only the reference overlays. `depos.dat` is required because Figs. 10 and 11 show deposited stellar mass rather than a surviving-GC positional substitute.

#### `plot/plot_Kong&Li2026a.py`

This script writes the seven-file suite-a sequence from one finished model output directory: Fig. 01 `Mbh-Mstar`, Fig. 02 `BHseed_hist`, Fig. 03 `BHMFs`, episodic Fig. 04 `AccretingBH_density`, Fig. 05 `seed_to_delivery`, Fig. 06 `bh_growth_tracks`, and Fig. 07 `mpb_bh_occupation`. It reuses the existing readers, parent-halo volume weights, CLI, and `<out_dir>/_plots_Kong&Li2026a` directory. Continuous runs skip only Fig. 04. The removed BHSMF and figure-density CSV are no longer produced.

The existing output inputs for suite a remain `finalGCs.dat`, `haloSummaryByZ.csv`, `halo_tree_lookup.csv`, and `run_metadata.json`. Episodic Fig. 04 additionally requires `central_events.csv` and the raw fixed trees at the saved `tree_dir`. It reconstructs BH growth from exported post-event masses and fueling windows, checks that reconstruction against the saved summary masses, and integrates active selected-MPB contributions over comoving-volume shells. The single-panel figure includes explicit luminosity cuts, an inside legend, and a logarithmic density axis with a lower display limit of $10^{-8}\,\mathrm{cMpc}^{-3}$. Matched Akins LF integrals remain console diagnostics. It does not model LRD color or morphology selection. Missing event histories are reported explicitly; the figure never substitutes zero counts for missing data.

#### `plot/plot_Kong&Li2026b.py`

This script writes the five QSO1, halo-distribution, and assembly diagnostics from one finished model output directory. It reads `allcat_s-*.txt`, `finalGCs.dat`, `haloSummaryByZ.csv`, `depos.dat`, and `run_metadata.json`, plus the Juodzbalis+2026 and UV calibration tables. Its local figures are Fig. 01 `RotationCurve`, Fig. 02 `BHmasses`, Fig. 03 `UVmag`, Fig. 04 `distr`, and Fig. 05 `assembly`, written to `<out_dir>/_plots_Kong&Li2026b`; it also writes `Fig.01_Fig.05_candidate_scores.csv`. Fig. 01 uses the same-redshift MPB halo mass stored in `haloSummaryByZ.csv`, converts it to stellar mass with the project SMHM helper, and does not reconstruct halo mass from the flattened `mpb_from_fixed_trees.csv` table. Fig. 05 retains the strict raw fixed-tree validation and parent-halo provenance checks.

The two Kong&Li2026 scripts expose independent CLIs. Suite a accepts `--out_dir`, `--plot-dir`, and `--mass-bin-width-dex`; suite b accepts `--out_dir`, `--plot-dir`, and `--uv-table`. Their default directories are `<out_dir>/_plots_Kong&Li2026a` and `<out_dir>/_plots_Kong&Li2026b`. A custom `--plot-dir` is allowed for either script; if both scripts are deliberately pointed at one directory, their local Fig. 01--05 names can overwrite one another.

The plotting helpers are split by responsibility: `plot/load_output.py` handles model-output paths, readers, validation, and derived model tables; `plot/load_obs.py` handles observational cache readers and explicit missing-cache errors; `plot/plot_common.py` contains small plotting-only utilities. Plotting does not download or rebuild observational caches automatically.

### Formation sampling and future-output conventions

`--Mmin` is the lower endpoint of the GC initial-mass function (ICMF), not an event-skipping threshold. For a positive event budget below $M_{\min}$, the model draws one complete ICMF mass $M \geqslant M_{\min}$ and accepts it with $P=M_{\rm GC}/M$; a normal event retains its reserved maximum cluster, and every terminal residual uses the same full-draw acceptance rule. Thus accepted GC masses always remain on the ICMF support, while the realised total GC mass may fluctuate around its nominal budget and has the correct expectation.

Future fixed-tree, formation, lookup, summary, and plot-output identifiers are parsed, matched, stored, and written as exact signed `int64` decimal integers; they are never reconstructed through `float64`. GCini input accepts exactly the 13-column formation schema or the 20-column continuation schema; older or mixed-width GCini files are rejected and must be regenerated. Existing historical output files are not migrated or remapped and must not be interpreted using these future-output assumptions.

## Repository Layout

- `data/`: reference tables used by the model, plus the bundled fixed-tree sample. External corrected tree directories can also be supplied at runtime through `--tree-dir`.
- `data/fixed_trees_large_spin/`: bundled Gao-compatible fixed-tree input set.
- `src/main.py`: GC formation stage based on the Gao/Choksi-style model.
- `src/evo.py`: active Python GC evolution solver.
- `src/config.py`: IMBH fitting functions and shared model configuration used at GC formation.
- `src/schechter_interp.py`: Schechter-sampling support for GC initial masses.
- `src/smhm.py`: stellar-mass-halo-mass helper functions.
- `src/run.py`: end-to-end runner for one formation/evolution pass and optional paper-style plotting.
- `plot/plot_Choksi+2018.py`: Choksi+2018 figure reproduction and comparison script.
- `plot/plot_Gao+2024.py`: modern flat-output reproduction of the maintained Gao+2024 figure subset.
- `plot/plot_Kong&Li2026a.py`: seed-history, MBH--stellar-mass, BHMF, central-BH mass-function, and episodic accreting-central-BH density figures.
- `plot/plot_Kong&Li2026b.py`: QSO1 rotation, BH-mass, UV-aperture, halo-distribution, and assembly figures.
- `plot/load_output.py`: shared model-output path discovery, table readers, validation, and derived plotting tables.
- `plot/load_obs.py`: shared observational cache readers with no automatic downloads or cache rebuilding.
- `plot/plot_common.py`: shared plotting-only style, output-directory, figure-IO, binning, and axis helpers.
- `papers/`: method papers and reference PDFs used for the project.
- `plots/`: project figures and plotting artifacts kept in the repository.
- `tex/`: manuscript and note material.

## Typical Run

Use a separate output directory for each `--fit` choice; the three example runs below therefore write to three different directories.

```bash
/home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py --help

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50-1-Dark/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/GC-BH_Model/TNG50_e3_Eddington5_Halo11-13_Min1e5_p2-7.0_p3-0.5_z1.9_Rantala+2026 \
  --accretion-duration-myr 3.0 --Eddington-mode episodic --Eddington 5.0 --final_z 1.9 --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.0 --p2 7.0 --p3 0.5 --ts-m 0.2 --ts-r 0.2 \
  --run-all 0 --n-halos 16384 --log-mh-min 11.0 --log-mh-max 13.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 32 --satellite_jobs 1 --plot_Choksi+2018 --plot_Gao+2024 --plot_KongLi2026a --plot_KongLi2026b \
  > ~/TNG50_e3_Eddington5_Halo11-13_Min1e5_p2-7.0_p3-0.5_z1.9_Rantala+2026.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/subonan/TNG50+100-1-Dark_Full/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/GC-BH_Model/TNG50_e5_Eddington3_Min1e5_p2-7.0_p3-0.5_Rantala+2026 \
  --accretion-duration-myr 5.0 --Eddington-mode episodic --Eddington 3.0 --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.0 --p2 7.0 --p3 0.5 --ts-m 0.2 --ts-r 0.2 \
  --run-all 0 --n-halos 256 --log-mh-min 10.0 --log-mh-max 13.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 32 --satellite_jobs 1 --plot_Choksi+2018 --plot_Gao+2024 --plot_KongLi2026a --plot_KongLi2026b \
  > ~/TNG50_e5_Eddington3_Min1e5_p2-7.0_p3-0.5_Rantala+2026.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50-1-Dark/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/GC-BH_Model/TNG50_e10_Eddington2_Halo11-14_Min1e5_p2-7.0_p3-0.5_z1.9_Rantala+2026 \
  --accretion-duration-myr 10.0 --Eddington-mode episodic --Eddington 2.0 --final_z 1.9 --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.0 --p2 7.0 --p3 0.5 --ts-m 0.2 --ts-r 0.2 \
  --run-all 0 --n-halos 16384 --log-mh-min 11.0 --log-mh-max 14.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 64 --satellite_jobs 1 --plot_Choksi+2018 --plot_Gao+2024 --plot_KongLi2026a --plot_KongLi2026b \
  > ~/TNG50_e10_Eddington2_Halo11-14_Min1e5_p2-7.0_p3-0.5_z1.9_Rantala+2026.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50-1-Dark/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/GC-BH_Model/TNG50_e5_Eddington3_Halo11-14_Min1e5_p2-7.0_p3-0.5_z1.9_Rantala+2026 \
  --accretion-duration-myr 5.0 --Eddington-mode episodic --Eddington 3.0 --final_z 1.9 --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.0 --p2 7.0 --p3 0.5 --ts-m 0.2 --ts-r 0.2 \
  --run-all 0 --n-halos 16384 --log-mh-min 11.0 --log-mh-max 14.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 64 --satellite_jobs 1 --plot_Choksi+2018 --plot_Gao+2024 --plot_KongLi2026a --plot_KongLi2026b \
  > ~/TNG50_e5_Eddington3_Halo11-14_Min1e5_p2-7.0_p3-0.5_z1.9_Rantala+2026.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50+100+300-1-Dark/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/GC-BH_Model/TNG50+100+300_e10_Eddington2_Halo11-16_Min1e5_p2-7.0_p3-0.5_z1.9_Rantala+2026 \
  --accretion-duration-myr 10.0 --Eddington-mode episodic --Eddington 2.0 --final_z 1.9 --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.0 --p2 7.0 --p3 0.5 --ts-m 0.2 --ts-r 0.2 \
  --run-all 1 --n-halos 4096 --log-mh-min 11.0 --log-mh-max 16.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 64 --satellite_jobs 1 --plot_Choksi+2018 --plot_Gao+2024 --plot_KongLi2026a --plot_KongLi2026b \
  > ~/TNG50+100+300_e10_Eddington2_Halo11-16_Min1e5_p2-7.0_p3-0.5_z1.9_Rantala+2026.log 2>&1 &

nohup python3 /home/subonan/GitHub/src/run.py \
  --tree-dir /lingshan/disk3/subonan/TNG50+100-1-Dark_Full/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/subonan/_outputs/TNG50+100_Eddington0_IMBH1_Min1e5_p2-7.0_p3-0.5_Rantala+2026 \
  --Eddington 0 --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.0 --p2 7.0 --p3 0.5 --ts-m 0.2 --ts-r 0.2 \
  --run-all 1 --n-halos 32768 --log-mh-min 10.0 --log-mh-max 15.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 64 --satellite_jobs 1 --plot_Choksi+2018 --plot_Gao+2024 --plot_KongLi2026a --plot_KongLi2026b \
  > ~/TNG50+100_Eddington0_IMBH1_Min1e5_p2-7.0_p3-0.5_Rantala+2026.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/subonan/TNG50+100-1-Dark_Full/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/subonan/_outputs/TNG50+100_Eddington0.3_Min1e5_p2-7.0_p3-0.5_Rantala+2026 \
  --Eddington 0.3 --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.0 --p2 7.0 --p3 0.5 --ts-m 0.2 --ts-r 0.2 \
  --run-all 1 --n-halos 32768 --log-mh-min 10.0 --log-mh-max 15.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 64 --satellite_jobs 1 --plot_Choksi+2018 --plot_Gao+2024 --plot_KongLi2026a --plot_KongLi2026b \
  > ~/TNG50+100_Eddington0.3_Min1e5_p2-7.0_p3-0.5_Rantala+2026.log 2>&1 &
```

Prefer running from the repository root because the project path contains spaces and the `src/run.py` entry point is the least error-prone form.
`src/run.py` now always uses the bundled repository `src/` and `data/` layout and checks those paths automatically at startup.

- `--run-all 1` processes the full tree set, while `--run-all 0` activates the mass window and `--n-halos` selection.
- `--N_S` selects the one positive, dimensionless Sérsic index used by this run; the default is `2.0`.
- `--main_jobs` controls parallel evolution of different descendant halos within this one `N_S` run. There is no parallel `N_S` job layer.
- `--satellite_jobs` controls independent ready satellite-branch evolution within one descendant halo; child branches must finish before their recipient branch runs. Neither worker setting parallelises formation or individual GCs.
- The two worker limits are independent. The runtime message reports `main_jobs = M`, `satellite_jobs = S`, and `M * S = P` possible inner satellite-worker slots, together with the possible process footprint including the outer halo workers and coordinator. No automatic global cap is applied.
- GC evolution now always uses the evolving host-halo background.
- `--final_z` sets the finite, non-negative stopping redshift (default `0.0`). Formation, GC evolution, central BH growth, and satellite imports stop at this epoch. For example, add `--final_z 7.0` to stop at z=7.
- `--out_z` requests extra halo-level NSC/BH summaries at redshifts greater than `final_z`; lower values are omitted with a message. The endpoint is always included exactly once, and z=0 is included only for a full run.
- Exported GC and deposit lookback times remain measured from z=0. Descendant IDs, descendant masses, and halo-selection mass limits keep their existing z=0 meaning.
- Satellites that have not merged at the stopping epoch retain local GC positions and central BHs. `M_SMBH_final` and `M_NSC` describe the MPB center; `M_IMBH_final_tot` also includes central BHs in unmerged satellites.
- Early runs skip the Choksi and Gao reproduction suites and suite-a Figs. 06 and 07, which require present-day results. Suite-a Fig. 02 displays only the simulated redshift interval. Suite-a Fig. 05 is skipped if its required z=6 or z=8 summary is unavailable. Suite b keeps its high-redshift figures when their required epochs are available; otherwise it prints a skip reason. Run metadata controls these checks for direct and automatic plotting.
- `--plot_Choksi+2018` writes Choksi-style figures under `<output>/_plots_Choksi+2018/`.
- `--plot_Gao+2024` writes the ten modern Gao+2024 figures under `<output>/_plots_Gao+2024/`.
- `--plot_KongLi2026a` writes suite-a Fig. 01-07 under `<output>/_plots_Kong&Li2026a/`, with `Fig.04_AccretingBH_density.pdf` only for episodic runs; the appended diagnostics require the current model's `central_events.csv` export. No figure-density CSV is written.
- `--plot_KongLi2026b` writes the five QSO1, halo-distribution, and assembly figures plus the candidate-score CSV under `<output>/_plots_Kong&Li2026b/`.
- The two Kong&Li2026 flags are independent; supplying both runs suite a and then suite b. If an explicitly requested plotter fails, the simulation keeps its data products and emits a warning.
- Temporary work directories are created under the system temp area and removed automatically at the end of the run.
- The output directory is flat: it contains one `allcat_s-0_p2-..._p3-....txt`, `finalGCs.dat`, `depos.dat`, `haloSummary.csv`, `haloSummaryByZ.csv`, `central_events.csv`, `python_evo_summary.csv`, and `run_metadata.json`. No `ns*/` directories are created.
- `--clear-output 0` refuses to run in a non-empty output directory; modes `1` and `2` retain their confirmation and clearing behaviour.

```bash
python3 /home/subonan/GitHub/plot/plot_Choksi+2018.py --out_dir /lingshan/disk3/subonan/_outputs/TNG50+100_Eddington0.3_ll_Mc7
python3 /home/subonan/GitHub/plot/plot_Gao+2024.py --out_dir /lingshan/disk3/subonan/_outputs/TNG50_Eddington0_IMBH1_Min1e5_p2-7.0_p3-0.5_Rantala+2026
python3 -u 'plot/plot_Kong&Li2026a.py' --out_dir /lingshan/disk3/subonan/_outputs/TNG50+100_Eddington0.3_Mc7 2>&1 | tee /tmp/plot_KongLi2026a.log
/home/software/miniconda3/envs/Cha0s/bin/python -u '/home/czkong/GC-BH_Model/plot/plot_Kong&Li2026a.py' --out_dir /lingshan/disk3/czkong/GC-BH_Model/TNG50+100_Eddington0.3_Min1e5_p2-7.0_p3-0.5_Rantala+2026
/home/software/miniconda3/envs/Cha0s/bin/python -u '/home/czkong/GC-BH_Model/plot/plot_Kong&Li2026a.py' --out_dir /lingshan/disk3/czkong/GC-BH_Model/TNG50_e10_Eddington2_Halo11-14_Min1e5_p2-7.0_p3-0.5_z1.9_Rantala+2026
```

New style:

```bash
find . -type d -name "__pycache__" -prune -exec rm -rf {} +
find . -type f -name ".DS_Store" -delete
rsync -av "/Users/kcz0324/Documents/THU_Mac/High-z SMBH Seeds/GitHub" lingshan-subonan:/home/subonan/
```

## Main Run Parameters

The active workflow no longer uses the legacy Gao `input.txt` interface. The main controls now live in `src/run.py`.

### Path and output control

- `--tree-dir`: optional fixed-tree input directory; if omitted, the runner uses the bundled `data/fixed_trees_large_spin` inside this repository.
- Output-directory flag: destination directory for the whole run.
- `--clear-output`: `0` requires an empty output directory; `1` asks before clearing; `2` clears without asking before writing fresh results.

### Formation-model parameters

- `--p2`: GC formation-efficiency normalization in `M_GC = 3e-5 * p2 * M_gas / f_b`.
- `--p3`: threshold in `((Delta M_h / M_h) / Delta t)` above which a formation event is triggered.
- MPB-only switch: if `1`, form GCs only on the main progenitor branch; if `0`, include all retained branches in the fixed tree.
- `--lg_cut-off_mass`: `log10(M_c / Msun)` for the Schechter cutoff mass in the GC initial-mass function.
- `--fit`: formation-time IMBH mass prescription. The default is `Rantala+2026`; the other allowed values are `Vergara+2026conservative` and `Vergara+2026optimistic`. The Rantala choice retains the existing metallicity/surface-density calculation, while both Vergara choices use only the birth stellar cluster mass in the relations above.
- `--Mmin`: lower endpoint of the ICMF in linear $M_\odot$ (not `log10`), default $10^5\,M_\odot$; it must be finite, positive, and less than $10^6\,M_\odot$. A positive event budget below this endpoint is still sampled as a full-draw stochastic event, and terminal residuals use the same acceptance-probability rule. No accepted GC mass is below `Mmin`.
- `--metal`: stellar mass-metallicity relation used at GC formation; choices are `Choksi+2018` and `Chen&Gnedin2024`.
- `--accreted_baryon`: accreted-baryon fraction limiter used for the cold-gas mass; choices are `Muratov&Gnedin2010` and `Chen&Gnedin2023`.
- `--eff_rad`: effective-radius model used for both GC birth radii and the analytical stellar-background radius. `Gao+2024` keeps the current spin-based `R_e` control. `empirical` uses the star-forming galaxy size-mass-redshift relation from `papers/gc_birth_radius_methods.pdf`, with stellar mass supplied by the existing SMHM relation. `catalogue` uses the matched full-physics SFR-concentration sidecar and falls back to the empirical relation for missing, unresolved, zero-SFR, or out-of-domain rows.
- `--eff_rad_catalogue`: optional sidecar CSV used by `--eff_rad catalogue`. Build the default catalogue before production catalogue-mode runs with:
  ```bash
  python3 /lingshan/disk3/subonan/Illustris-1-Dark+TNG50-1-Dark/scripts/6_build_eff_radius_catalogue.py
  ```
- `--run-all`: if `1`, process all halos in the selected tree directory.
- `--log-mh-min`: lower bound on descendant `z=0` host-halo `log10(M_h)` when `--run-all 0`.
- `--log-mh-max`: upper bound on descendant `z=0` host-halo `log10(M_h)` when `--run-all 0`.
- `--n-halos`: maximum number of halos to keep when `--run-all 0`.

### Evolution and scan parameters

- `--final_z`: finite, non-negative final redshift; default `0.0` preserves full evolution to z=0.
- `--out_z`: extra summary epochs; only values above the endpoint are retained. For `--final_z 7 --out_z "0,6,7,8,10"`, summaries contain z=7, 8, and 10. A run with no GCs formed by its endpoint reports the existing empty-formation error rather than creating invented final states.

The evolution solver now always uses the evolving-host background implementation in `src/evo.py`, with analytical background-density evaluation and no lookup-table mode.

- `--ts-m`: adaptive mass-loss timestep factor.
- `--ts-r`: adaptive orbital-decay timestep factor.
- `--DF`: if `1`, enable dynamical-friction orbital decay; if `0`, disable the radial-inspiral term while leaving stellar evolution, tidal stripping, and tidal tearing active.
- `--tidal_stripping`: continuous tidal-stripping prescription. `Fragione+2019` keeps the current local-orbit rate; `Choksi+2018` uses a fixed `P = 0.5` Choksi-style disruption/stripping rate. Direct tidal tearing and stellar evolution are unchanged.
- `--out_z`: comma-separated extra redshifts for halo-level central NSC/BH summaries at or before the `--final_z` stopping epoch. The endpoint is always included once, lower redshifts are skipped, and halo selection remains tied to the descendant `z=0` host.
- `--IMBH`: finite, non-negative, dimensionless coefficient for the IMBH seed mass, default `1.0`. The coefficient is applied once in `src/main.py` to the formation-time estimator result: `1` preserves the estimate, `0` sets every formation seed to zero while retaining GC formation and its GC radius and surface density, and values above `1` amplify the seed. It does not change the GC radius or surface density and is not applied again during evolution or aggregation.
- `--Eddington`: dimensionless Eddington ratio for uncapped growth of the stored central BH state only; IMBHs inside GCs and non-central wandering IMBHs remain non-accreting.
- `--Eddington-mode`: `continuous` (default) or `episodic`. Episodic windows open when halo growth exceeds `p3`, including qualifying smooth growth without a GC draw.
- `--accretion-duration-myr`: finite, positive accretion episode duration in Myr; default `50`. Available in both `src/run.py` and standalone `src/evo.py`. Used only in episodic mode; continuous growth is unchanged. Each qualifying event resets the window to this duration; overlapping windows merge without adding Eddington ratios, and windows stop at the branch final time. Use `--Eddington 0` to disable accretion. The selected duration is saved as `accretion_duration_myr` in `run_metadata.json`.
- Branch-import GC treatment is unconditional: every formed GC receives its local Sérsic placement, every branch uses dynamic evolution, live child GCs are released at `0.5 Rvir`, and child central BH states plus all three deposited stellar channels in every complete bin whose inner edge is below $6\,\mathrm{pc}$ are imported at branch merger into the descendant's central $0$--$1\,\mathrm{pc}$ bin, including the crossing bin.
- `--N_S`: one positive, dimensionless Sérsic index for the run; default `2.0`. Compare different values with separate output directories.
- `--main_jobs`: positive integer number of concurrent descendant-halo evolution workers; default `1`.
- `--satellite_jobs`: positive integer number of concurrent independent satellite-branch evolution workers within one descendant halo; default `1`. Child branches finish before their recipient branch runs.
- `--plot_Choksi+2018`: run `plot/plot_Choksi+2018.py` automatically after the simulation.
- `--plot_Gao+2024`: run `plot/plot_Gao+2024.py` automatically after the simulation and write ten PDFs to `<output>/_plots_Gao+2024/`.
- `--plot_KongLi2026a`: run `plot/plot_Kong&Li2026a.py` automatically after the simulation.
- `--plot_KongLi2026b`: run `plot/plot_Kong&Li2026b.py` automatically after the simulation.
- The two Kong&Li2026 flags are independent; if both are supplied, suite a runs before suite b.
- Automatic plotting is opt-in. If a requested plotter fails, the simulation retains its data products and emits a warning.
- `--quiet`: reduce progress logging.

### Internal `evo.py` tunables

These are not exposed as `src/run.py` flags, but they still define the evolution grid and deposited-mass bookkeeping:

- `T_UNIVERSE_GYR = 13.799`: Universe-age constant used by the approximate cosmic-time and redshift conversions.
- `dt_max = 0.01` and `t_div = 100`: cap the adaptive step size and define the coarse cosmic-time blocks.
- `binnub = 100`, `MIN_RAD_PC = 1 pc`, and `NSC_RAD_PC = 6 pc`: set the deposited-profile radial binning, the fixed 0-1 pc sink/inner bin edge, and the public stellar NSC aperture sampled from the deposit profile.
- `t_limit = 1.0e-2`: sets the minimum adaptive timescale floor.

## Figure Reproduction

### `plot/plot_Choksi+2018.py`

```bash
python3 plot/plot_Choksi+2018.py \
  --out_dir <out_dir>
```

- `--out_dir`: one finished model output directory containing the root allcat template, `finalGCs.dat`, `haloSummary.csv`, `mpb_from_fixed_trees.csv`, and `run_metadata.json`.
- `--figures`: optional comma-separated subset, for example `1,3,6`.
- `--final-z`: optional override for the final redshift if you want the age-based panels to ignore `run_metadata.json`.

This script writes the Choksi-style figure PDFs under `<out_dir>/_plots_Choksi+2018/`.

### `plot/plot_Gao+2024.py`

```bash
python3 'plot/plot_Gao+2024.py' \
  --out_dir <out_dir> \
  [--plot-dir <plot_dir>] \
  [--final-z <redshift>] \
  [--no-observables]
```

The modern Gao suite writes exactly these files:

- `Fig.02_mgc_mhalo_ratio.pdf`
- `Fig.03_surface_number_density.pdf`
- `Fig.06_z_h_hist.pdf`
- `Fig.07_number_density_by_z_h.pdf`
- `Fig.08_mass_function_MW_insitu_GCs.pdf`
- `Fig.10_cum_mass.pdf`
- `Fig.11_cum_mass_by_zhm.pdf`
- `Fig.16_corr_zhm_panels.pdf`
- `Fig.17_m_init_vs_m_final.pdf`
- `Fig.18_corr_nsc_panels.pdf`

`--out_dir` must contain one modern root `allcat_s-*.txt`, `finalGCs.dat`, `depos.dat`, `haloSummary.csv`, `haloSummaryByZ.csv`, `mpb_from_fixed_trees.csv`, and `run_metadata.json`. The single positive `N_S` is read from `run_metadata.json`; there is no multi-`N_S` selector. `--plot-dir` defaults to `<out_dir>/_plots_Gao+2024`, `--final-z`/`--final-redshift` overrides the final redshift used to calculate $z_h$, and `--no-observables` disables only observational reference overlays.

### `plot/plot_Kong&Li2026a.py`

```bash
python3 'plot/plot_Kong&Li2026a.py' \
  --out_dir <out_dir> \
  [--plot-dir <plot_dir>] \
  [--mass-bin-width-dex 0.5]
```

Suite a retains Fig. 01-03, renames episodic density to Fig. 04, and appends Fig. 05-07 in the same script and plot directory:

| Local figure | Output | Former combined-suite figure | Contents |
| --- | --- | ---: | --- |
| Fig. 01 | `Fig.01_Mbh-Mstar.pdf` | 01 | $M_\bullet$--stellar-mass comparison |
| Fig. 02 | `Fig.02_BHseed_hist.pdf` | 03 | IMBH seed-formation history |
| Fig. 03 | `Fig.03_BHMFs.pdf` | 06 | BH mass functions |
| Fig. 04 | `Fig.04_AccretingBH_density.pdf` | — | accreting MPB central-BH sample density; episodic runs only |
| Fig. 05 | `Fig.05_seed_to_delivery.pdf` | — | seed-formation, first-sink, and satellite-import rates; completed first-sink delays |
| Fig. 06 | `Fig.06_bh_growth_tracks.pdf` | — | up to four central-BH growth tracks selected at z=6; delivered-seed mass accounting |
| Fig. 07 | `Fig.07_mpb_bh_occupation.pdf` | — | volume-weighted conditional occupation of selected main progenitors |

- `--out_dir`: required finished model output directory containing `finalGCs.dat`, `haloSummaryByZ.csv`, `halo_tree_lookup.csv`, `run_metadata.json`, and the new `central_events.csv` export. Older runs must be regenerated; sampled summaries alone cannot recover the event history.
- `--plot-dir`: optional output directory; default `<out_dir>/_plots_Kong&Li2026a`.
- `--mass-bin-width-dex`: optional positive log10 stellar-mass bin width used by local Fig. 01; default `0.5` dex.

The script also reads `data/Mbh-Mstar.csv`, `data/BHMFs/BHMFs.csv`, the Chen+2026 Fig. 6 seed-history reference table, `data/LRDdensity.csv`, and `data/AGN_LF/Akins+2025/COSMOS-Web_LRDs_bol_LF.dat`. Fig. 04 averages the exact union of episodic fueling windows over unit-redshift bins, clipping the lowest bin at the saved `final_redshift`. BH-arrival jumps and Eddington growth between events determine when each luminosity threshold is crossed. The single panel shows all active centers and cuts at $10^{44}$ and $10^{45}$ erg/s, with its two-column legend inside the lower-right axes area. The logarithmic density axis starts at $10^{-8}\,\mathrm{cMpc}^{-3}$; smaller values and true zeros are clipped from view without changing their calculated values. Matched Akins LF integrals at $5<z<7$ and $7<z<9$ remain console diagnostics, while the separate comparison panel is removed. The existing TNG volume weights are retained. The selected-MPB contribution is not a complete cosmological census. Continuous runs skip Fig. 04; no figure-density CSV is saved, and Fig. 05 retains its original instantaneous sample. Fig. 03 retains its logarithmic-density coordinates and fixes the lower axis value at $-8$, corresponding to a density of $10^{-8}$ in its existing units.

Fig. 01 includes model tracks at saved redshifts $z\geq2$, with its own redshift color normalization and ticks spanning 2 to 10. This leaves the shared normalization used by other figures unchanged. Fig. 06 places its legend inside the axes and the horizontal descendant-halo-mass colorbar above the reference halo-mass axis. Its observed-redshift colorbar and track selection are unchanged.

Fig. 05 uses positive initial IMBH seeds and verified `-1/-2` sink statuses to separate formation, first nuclear delivery, and subsequent satellite-nucleus imports. Rates use cosmic-time bin widths in years over z=4-20; completed first-sink delays may extend to the end of the model at z=0. Seeds not delivered by z=0 are censored and excluded from the completed-delay distribution. Fig. 06 samples tracks over z=4-12 and displays `1-M_SMBH_init/M_SMBH_final` as an accounting diagnostic that includes growth before satellite import, not a unique decomposition of local gas accretion. Fig. 07 uses saved redshifts z=4-10 and thresholds `>0`, `>=1e3`, `>=1e5`, and `>=1e7` solar masses; eligible zero-BH rows remain in denominators and empty bins are masked. These are selected-main-progenitor occupations, not universal cosmic fractions. The script does not read `depos.dat`, UV calibration data, or Juodzbalis+2026 data.

### `plot/plot_Kong&Li2026b.py`

```bash
python3 'plot/plot_Kong&Li2026b.py' \
  --out_dir <out_dir> \
  [--plot-dir <plot_dir>] \
  [--uv-table <uv_table>]
```

Suite b reproduces the five QSO1, halo-distribution, and assembly diagnostics in this local order:

| Local figure | Output | Former combined-suite figure | Contents |
| --- | --- | ---: | --- |
| Fig. 01 | `Fig.01_RotationCurve.pdf` | 02 | QSO1 rotation curve and candidate selection |
| Fig. 02 | `Fig.02_BHmasses.pdf` | 04 | BH-mass comparison |
| Fig. 03 | `Fig.03_UVmag.pdf` | 05 | UV aperture estimates |
| Fig. 04 | `Fig.04_distr.pdf` | 07 | halo distribution |
| Fig. 05 | `Fig.05_assembly.pdf` | 09 | assembly histories |

- `--out_dir`: required finished model output directory containing `allcat_s-*.txt`, `finalGCs.dat`, `haloSummaryByZ.csv`, `halo_tree_lookup.csv`, `depos.dat`, and `run_metadata.json`.
- `--plot-dir`: optional output directory; default `<out_dir>/_plots_Kong&Li2026b`.
- `--uv-table`: optional FSPS--MIST/Chabrier UV calibration table; default `data/UV/fsps_mist_chabrier_m1500_grid.csv`.

The script also reads the cached Juodzbalis+2026 rotation-curve and BH-mass tables, the TNG catalogue manifests/lookups, and the raw fixed trees needed by local Fig. 05. It writes the unchanged candidate-score columns to `Fig.01_Fig.05_candidate_scores.csv` beside the five PDFs. The candidate pool uses the same best halo for local Figs. 01--05 and retains the existing radial-coverage, missing-profile, score, and raw fixed-tree validation rules.

The two scripts are independent: run either one to produce only its own suite, or pass both flags to `src/run.py` to run suite a followed by suite b. Their default plot directories are separate. A custom `--plot-dir` is accepted verbatim, including the same directory for both scripts; in that case the local `Fig. 01` names overlap and can be overwritten. When invoking a script directly, quote the path or escape the ampersand, for example `python3 'plot/plot_Kong&Li2026a.py' ...`.

Both suites validate the TNG target manifest, metadata, and lookup tables, then use `halo_tree_lookup.csv` to attach one parent-halo volume weight to every redshift record. The external TNG catalogue path is the configured project catalogue location; it is not a CLI option.

For both maintained plotting scripts, figure products always go to `<out_dir>/_plots_<suite>/`. Required observational cache files must already exist under `data/`; missing cache files now raise an explicit error instead of triggering a download or rebuild during plotting.

## Output Schema

Each simulation output directory represents exactly one positive `N_S` value and is flat. The runner does not create `ns*/` directories and does not merge outputs from multiple `N_S` values. Temporary formation/evolution workspaces are created outside the output directory and removed after a successful run.

### Persistent files

#### `allcat_s-0_p2-..._p3-....txt`

Formation catalogue for this run. Each row is one formed GC, and the row order matches `finalGCs.dat`.

Columns:
- `hid_z0`, `logMh_z0`, `logMstar_z0`
- `logMh_form`, `logMstar_form`, `logM_form`
- `zform`, `feh`, `isMPB`
- `subfind_form`, `snap_form`
- `r_galaxy_kpc`, `gc_radius_pc`, `sigma_h_msun_pc2`, `imbh_mass_msun`

#### `mpb_from_fixed_trees.csv`

Compact halo-history table rebuilt from the selected fixed-tree directory. It supports halo-history diagnostics and redshift-matched halo masses; its halo and snapshot identifier columns are exact decimal integers.

Columns:
- `subhalo_id_z0`
- `SnapNum`
- `Redshift`
- `logMh_msun_h`
- `SubhaloSpin_x`, `SubhaloSpin_y`, `SubhaloSpin_z`

#### `python_evo_summary.csv`

Compact per-GC summary for this one run, useful for quick QA without rereading `finalGCs.dat`.

Columns:
- `hid_z0`
- `status`
- `M_GC_final`
- `M_IMBH_init`
- `M_IMBH_final`
- `r_final_kpc`

Status codes:
- `1` (`STAT_ALIVE`): alive at the final simulated epoch (`z=0` for runs produced by `src/run.py`)
- `0` (`STAT_DISRUPT`): disrupted by the final simulated epoch; the former exhausted and torn outcomes are one class
- `-1` (`STAT_SUNK_GC`): ordinary GC sunk into the galaxy centre
- `-2` (`STAT_SUNK_BH`): an IMBH wanderer sunk into the galaxy centre
- `2` (`STAT_WANDER`): non-central IMBH wanderer at the final simulated epoch

These codes apply to public final-GC and trace status fields. Existing historical `finalGCs.dat`, trace, summary, and metadata files are not migrated and must not be interpreted through a compatibility remapping; internal central-history and branch-import records are separate bookkeeping.

#### `finalGCs.dat`

Final-GC table for this run. Each row corresponds to one GC from one halo.

Columns:
- `halo_id_z0`
- `gc_index_halo`
- `status`
- `M_GC_final`
- `m_init_msun`
- `lookback_time_final_gyr`
- `lookback_time_init_gyr`
- `r_final_kpc`
- `r_init_kpc`
- `gc_radius_pc`
- `sigma_h_msun_pc2`
- `feh`
- `M_IMBH_init`
- `M_IMBH_final`

`M_GC_final` is the final bound stellar mass outside the BH.

#### `depos.dat`

Deposited-mass profile table for this run.
`depos` records mass lost through external GC evolution channels and terminal stellar mass deposited when an object reaches the fixed 1 pc sink. The first radial bin is always `[0, 1.0e-3] kpc`, and public `M_NSC` is sampled from `m_star_with_evo_msun` inside `NSC_RAD_PC = 6 pc`.

Columns:
- `halo_id_z0`
- `lookback_time_gyr`
- `bin_index`
- `r_inner_kpc`
- `r_outer_kpc`
- `m_depo_total_msun`
- `m_star_no_evo_msun`
- `m_star_with_evo_msun`

#### `haloSummary.csv`

Halo-level summary for this run, including status counts, total GC masses, and SMBH-proxy quantities built from sunk GC and IMBH channels. It contains no `N_S` column; the selected value is stored only in `run_metadata.json`.

Columns:
- `hid_z0`
- `logMh_z0`
- `n_gc_total`
- `n_alive`
- `n_disrupt`
- `n_wander`
- `n_sunk_gc`
- `n_sunk_bh`
- `n_sunk`
- `m_gc_init_total_msun`
- `m_gc_final_total_msun`
- `M_IMBH_init_tot`
- `M_IMBH_final_tot`
- `M_NSC`
- `M_SMBH_init`
- `M_SMBH_final`

`M_IMBH_final_tot` is the `z = 0` total BH inventory: stored central BH mass plus non-sunk non-central IMBH masses.
`n_sunk` is the aggregate sunk count, `n_sunk_gc + n_sunk_bh`.
`M_NSC` is the evolved deposited stellar mass sampled inside 6 pc, not a separate 1 pc sunk-stellar column.

#### `haloSummaryByZ.csv`

Long-format halo-level central NSC/BH summary for this run and all requested output redshifts. Each row corresponds to one `(hid_z0, z_out)` combination. It contains no `N_S` column.

Columns:
- `hid_z0`
- `z_out`
- `lookback_to_z0_gyr`
- `halo_mass_available`
- `logMh_z_msun`
- `M_NSC`
- `M_SMBH_init`
- `M_SMBH_final`
- `z_depos_sampled`
- `lookback_depos_sampled_gyr`
- `depos_time_match_delta_gyr`

`logMh_z_msun` is the MPB halo mass at `z_out`, interpolated in linear halo mass versus cosmic time using the same monotonic MPB block convention as `src/evo.py`. During GC evolution, the scalar halo-spin magnitude is interpolated with the same cosmic-time convention. `halo_mass_available` is `0` and `logMh_z_msun` is `NaN` when the requested redshift lies outside the available MPB history for that halo.
`haloSummaryByZ` samples `M_NSC` from the closest deposited-profile time block, preferring the earlier cosmic time on ties; the three deposit diagnostics record that sampled block. Non-central IMBH inventories are not redshift-resolved in this table; use `M_IMBH_final_tot` in `haloSummary` for the `z = 0` total BH inventory.

#### `central_events.csv`

The current runner exports the existing central-BH history for each selected main-descendant nucleus. The exact fourteen columns are:

```csv
halo_id_z0,event_order,event_type,gc_index,branch_id,source_branch_id,recipient_branch_id,t_cosmic_gyr,redshift,delta_M_SMBH_init,delta_M_SMBH_entry,delta_M_SMBH_current,M_SMBH_init,M_SMBH_current
```

`event_type` is `local_sink` or `branch_bh_import`; rows retain their existing event order within each exact parent-halo ID. Times are cosmic ages in Gyr and masses/increments are in solar masses. The two cumulative mass columns are post-event states. Branch-provenance fields use `-1` when absent, and `gc_index` is the supplied local evolution index rather than a globally stable seed identifier. An imported nucleus may contain multiple seeds; this table does not recover their individual histories.

Accretion-start records are not exported. To reconstruct growth between recorded events, use the existing accretion mode and raw-tree fueling windows specified by the run metadata. Exporting the table changes neither the evolution nor existing mass definitions. Older sampled summaries cannot reconstruct it; rerun the model before using appended suite-a figures.

#### `run_metadata.json`

Machine-readable record of the main run configuration used to build the output directory.

Keys surfaced in the README:
- `final_redshift`
- `out_z`
- `output_redshifts`
- `ts_m`
- `ts_r`
- `DF`
- `tidal_stripping`
- `p2`
- `p3`
- `lg_cut_off_mass`
- `Mmin`: linear ICMF lower endpoint in $M_\odot$; the default is $10^5\,M_\odot$ and the accepted range is finite, positive, and below $10^6\,M_\odot$. Positive budgets below it and terminal residuals are sampled with full-draw acceptance probabilities.
- `fit`: exact formation-time IMBH prescription selected by `--fit`; the default is `Rantala+2026`, with `Vergara+2026conservative` and `Vergara+2026optimistic` as the alternatives.
- `IMBH`: finite, non-negative, dimensionless coefficient applied once to the formation-time IMBH estimator result; the default is `1.0`.
- `metal`
- `accreted_baryon`
- `eff_rad`
- `eff_rad_catalogue`
- `eff_rad_catalogue_fallback_policy`
- `mpb_only`
- `run_all`
- `log_mh_min`
- `log_mh_max`
- `n_halos`
- `N_S`: the one positive, dimensionless Sérsic index used by this output directory. This is the only published record of the selected `N_S`; no Summary CSV repeats it.
- `main_jobs`: validated descendant-halo worker count used for this run.
- `satellite_jobs`: validated satellite-branch worker count used for this run.

### Plot outputs

When the maintained plot scripts are run, they write:

- `_plots_Choksi+2018/Fig.XX_*.pdf`: Choksi+2018 suite from `plot/plot_Choksi+2018.py`.
- `_plots_Gao+2024/Fig.02_*.pdf`, `Fig.03_*.pdf`, `Fig.06_*.pdf`, `Fig.07_*.pdf`, `Fig.08_*.pdf`, `Fig.10_*.pdf`, `Fig.11_*.pdf`, `Fig.16_*.pdf`, `Fig.17_*.pdf`, and `Fig.18_*.pdf`: maintained Gao+2024 subset from `plot/plot_Gao+2024.py`.
- `_plots_Kong&Li2026a/Fig.XX_*.pdf`: the seven named suite-a PDFs listed above, including episodic `Fig.04_AccretingBH_density.pdf` and appended delivery, growth-track, and selected-MPB occupation figures. Continuous runs produce the other six PDFs. No companion figure-density CSV is written.
- `_plots_Kong&Li2026b/Fig.XX_*.pdf`: five QSO1, UV, halo-distribution, and assembly diagnostics from `plot/plot_Kong&Li2026b.py`, plus `Fig.01_Fig.05_candidate_scores.csv`.

## Install McLuster

https://github.com/lwang-astro/mcluster

### Copy the repository and Build the basic version

On a Linux/HPC machine with GCC:

```bash
cd McLuster_Wang+2019/
make mcluster
./mcluster -h
```

### Case A: cored NSC

Use an EFF/Nuker-like profile with inner slope 0:

```bash
cd _ic/
mcluster -N 100000 -P 3 -r 1.0 -c 10.0 -g 4.0 -g 0.0 -g 2.0 -Q 0.5 -C 3 -o NSCcore -f 0 -u 1
python add2BHs.py NSCcore.txt NSCcoreM1e3M1e2r1.txt --m1 1.0e3 --m2 1.0e2 --r2 1.0
python add2BHs.py NSCcore.txt NSCcoreM1e3M1e3r1.txt --m1 1.0e3 --m2 1.0e3 --r2 1.0
python add2BHs.py NSCcore.txt NSCcoreM1e3M1e2r2.txt --m1 1.0e3 --m2 1.0e2 --r2 2.0
python add2BHs.py NSCcore.txt NSCcoreM1e4M1e2r1.txt --m1 1.0e4 --m2 1.0e2 --r2 1.0
```

### Case B: Cuspy NSC

```bash
mcluster -N 100000 -P 3 -r 1.0 -c 10.0 -g 4.0 -g 1.0 -g 2.0 -Q 0.5 -C 3 -o NSCcusp -f 0 -u 1
python add2BHs.py NSCcusp.txt NSCcuspM1e3M1e2r1.txt --m1 1.0e3 --m2 1.0e2 --r2 1.0
```

### Add 2 BHs

`_ic/add2BHs.py`
