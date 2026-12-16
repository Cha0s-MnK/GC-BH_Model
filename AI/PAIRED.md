# Fixed-window LRD comparison

Parameter choices for future runs are in AI/STATE.md. Source base 607678ba65313c19010e27f15ae34be372aef7a3. Use Python 3.12, Linux, a C compiler and src/requirements-lrd.txt. All commands below run from the model directory. The parent directory holds the selected inputs and the paired outputs. The original experiment used 37 selected trees. Supply ../data/fixed_trees/ with its id_lookup_large_dark.csv and ../data/targets_z0_dark.json separately. Use fresh output directories for the ≥100 solar mass precursor model.

## Rebuild

```bash
python -m pip install -r src/requirements-lrd.txt
JOBS=4 bash src/reproduce.sh
```

The script compiles the optional stellar-wind loop, checks its results against NumPy, checks the singleton distribution and the simultaneous arrival of three stellar products, selects the original sample, runs both arms, then builds the figures. Reuse requires matching precursor threshold and off-nuclear mode in run_metadata.json. To recompute from scratch, extract just model/ and data/ into a new parent directory. To regenerate only the figures and tables from bundled branch histories run the following.

```bash
python plot/compare.py
python plot/diagnostic.py
```

## Larger runs

Use a separate working directory with the complete uploaded fixed_trees catalogue for the following examples. The original subset alone cannot execute a full-box run. For production, partition the complete lookup using dl/batch.py in the same layout as this bundle. Use disjoint file_index sets and preserve every original halo_id_z0. Each argument after the output directory of dl/batch.py is one file_index. A single massive halo may take minutes or longer. Budget for potentially large per-branch temporary deposition files. For a full sample change postprocessing weights to 1/V for each independent simulation. The supplied plot/compare.py assumes the 37-tree design.

```bash
gcc -O3 -ffp-contract=off -shared -fPIC src/winds.c -lm -o src/winds.so
python dl/batch.py ../part 5568 5807
FINAL_Z=3.99 bash src/runpair.sh ../part ../nuclear 0 2
FINAL_Z=3.99 bash src/runpair.sh ../part ../extended 1 2
```

src/runpair.sh accepts TREE_DIR OUTPUT_DIR OFFNUCLEAR [MAIN_JOBS]. It sets GCBH_SEED=1212 and GCBH_COMPACT=1. It uses the existing 3 Myr lifetime and disables the optional gas veto. The underlying driver still supports other research workflows. Defaults in the wrapper are 20 Myr and z=3.99. Use FINAL_Z=1.9 for low-redshift data. The experimental ACCRETION_MYR override uses the existing driver convention, in which values at or below 1 denote a fraction of the dynamical time. No such fractions enter the supplied experiments.

## Definitions

* The 1 pc orbital sink defines entry. The 6 pc stellar aperture is a separate measurement. An early arrival collapses and merges at its recorded sink time. The old natural collapse is skipped. Read actual times from the branch product records and events, since sms_birth.csv records the original schedule. No live product remains in the sink.
* GCBH_OFFNUCLEAR=1 applies the same merged episodic windows and Eddington ratio to bound and wandering BHs. Mass growth is added to the carrier after each orbital step. No growth is allowed before BH birth. At a branch transfer, the current BH mass continues under the recipient clock. At sinking, only the actual arrival mass is added to the nucleus. There is no shared gas budget, supply limit, attenuation, or feedback model. The extended run tests efficient fuel supply.
* Each branch is a separate galaxy until merger. All luminosities are intrinsic. Sum the light of living collision products and the indicated active black holes in each branch before counting once. Ordinary stellar light, filters, obscuration, colour selection, aperture cuts and completeness are excluded. These are bolometric predictions, not selected LRD counts. The central light in the extended run includes the effects of changed orbital evolution and heavier arrivals.
* Formation is paired within each tree. The output directory suffix 0 means nuclear growth only, 1 includes off-centre growth. Batches beginning with r end at 3.99 and batches beginning with z end at 6.99. The latter contribute only to the 7–9 luminosity function and threshold bins starting at 7 or above. A uniform cosmic-time grid of 0.5 Myr samples the actual episodes. Weights use dV/dt proportional to comoving distance squared times (1+z) in the model cosmology.
* For TNG50, index ranges [0,50), [50,500), [500,1500), [1500,5568) supply 2, 5, 6 and 16 trees. The two larger boxes supply 2 and 1 trees in the long run, 4 and 4 when including the short runs. Use (N/n)/V per tree for each stratum and sum over disjoint descendant selections. Do not pool volumes. A single large-box tree has no measurable between-tree variance. Inspect contributions.csv before interpreting a rare bin. Missing descendants, tree resolution, and a single random realization limit any abundance inference.
* In luminosity.csv mode 0 is the nuclear baseline, 1 is the extended run counting nuclear BH light only, and 2 includes all active BHs in that run. Each mode includes the same light prescription for live stellar products. phi uses 1 dex bins centred on logL. n_ge is cumulative above logL. Densities are in comoving Mpc to the power −3, per dex for phi. Zero means no sampled detections. The observation table comes from data/lrd/obs.csv and preserves individual source identifiers. Different selections and bin widths preclude a direct likelihood fit.
* delivery.csv sums local sink events across every branch without counting subsequent nuclear transfers again. Masses are solar. paired.csv and epochs.csv contain separate descendant summaries. In paired.csv early and collapsed include EMS and SMS. The field sms_origin_sinks counts only arrivals from the collision-product channel. In delivery.csv sinks includes direct BH seeds. The two endpoints must be compared separately.
