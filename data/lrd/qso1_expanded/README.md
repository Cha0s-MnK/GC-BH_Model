# QSO1 rotation scan

The new calculation uses the 1,970 TNG50-1-Dark descendant trees from the complete stage-2 input archive. Of these, 1,925 produced 112,251 clusters by z=6.5. At z=7, 196 had no deposited profile and 290 more fell short of 160 pc. Background reconstruction excluded another 22. Of 1,417 profiles, 1,251 have finite 6 pc BC03 M_UV > −16.98 and a finite template score. This UV cut concerns the nucleus only. The original 63 trees yield 54 profiles and 50 candidates in this run. No population weights are applied.

## Results

All RMS values are in km/s. Use candidates.csv for both the original63 subset and the full search in this realization. The separate tide directory preserves the earlier longer run.

| Metric | Original subset | Expanded sample |
| --- | --- | --- |
| rotation_score | 17 (27.24) | 21 (17.15) |
| six_point_rms | 20 (12.75) | 20 (12.75) |
| max_rms | 20 (15.54) | 145 (14.24) |

The template uses a projected 10^7.7 solar mass point at 52 degrees on the saved 1–160 pc grid. The 10–160 pc coverage constants do not truncate the RMS at 10 pc. The signed diagnostics compare four resolved bins and two fiducial spectroastrometric channels at their measured offsets. The six-point statistic gives each point equal weight. The maximum takes the larger of the two group RMS values. The fine split is shown only for context. These descriptive scores ignore covariance, PSF convolution, line emissivity, slit extraction and centroid reconstruction. They are not likelihoods. Even halo 20 predicts about 23 km/s in the outer bins, above the observed amplitudes of 4–11 km/s.

The PDF and points CSV for each metric show its winner. comparison.pdf and curves.csv compare both sets of winners. Positive model grids have odd signed extensions. The mass fraction equals the squared component speed divided by squared total speed. The background uses the full deterministic SMHM normalization at z=7.04 and a spin-based effective radius with n=2.2. Deposited stars are added separately. If the SMHM mass includes cluster stars, the model may double count them. No subtraction or total host stellar mass cut was applied. The 6 pc NSC summary includes live central SMSs, whereas the historical four-component rotation prescription uses ordinary deposits, field stars, NFW and BH. Neither of the two nonzero central SMSs affects these winners. BC03 metallicities outside the grid are clipped.

Halo 17 has 1.91e9 solar masses of background stars and Re=658 pc. Only 3.21% of this mass lies inside 100 pc, still enough for half of the enclosed mass. Halo 21 has more stars but Re=2785 pc. Its corresponding fraction of enclosed mass is 12.1%. sensitivity.csv varies only Re in postprocessing and keeps the other components fixed. Doubling Re lowers the halo 17 fraction from 50.3% to 23.4% at 100 pc.

## Reproduction

Place fixed_trees, targets_z0_dark.json, target_manifest_dark.csv and snaps2redshifts_tng50_1_dark.txt from GC-BH-complete.zip under data. Run from the project root with a fresh output directory. Allow disk space for temporary branch files.

```bash
GCBH_REPLAY_Z=4 GCBH_NODES=1 GCBH_GAS_VETO=0 \
python src/run.py --seed 1212 --tree-dir data/fixed_trees --output _full65 --ex-situ tide \
  --N_S 2 --p2 7 --SMS --Eddington-mode episodic --Eddington 2 --accretion-time 0.01 \
  --out_z 10,9,8,7 --final_z 6.5 --main_jobs 7 --satellite_jobs 1
python plot/plot_Kong+2027b.py --rotation-only --out_dir _full65 --plot-dir _profiles65
python plot/plot_Kong+2027b.py --suite profiles --input-dir _profiles65 --plot-dir _scan65
```

endpoint_check.csv compares z=7 outputs using the same flags with --final_z 6.99 on IDs 12,17,20,21,32,145 and --final_z 4 on 17,20. Supply a subset tree directory with matching lookup rows. The nearest common epoch rule chooses 7 over 6.99. The 6.5 and 6.99 runs give identical birth catalogues on these six trees after removing the global row index. Some evolved quantities differ, but all three winners persist within the check. The two endpoints straddle no TNG snapshot. Extending to 4 changes which branch nodes consume random draws, so compare subsets at fixed endpoint.
