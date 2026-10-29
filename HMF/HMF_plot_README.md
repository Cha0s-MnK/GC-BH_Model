# TNG50/TNG100/TNG300 halo mass function

The scripts produce one overlaid z=0 HMF for TNG50-1-Dark, TNG100-1-Dark, and TNG300-1-Dark. Simulation points and the Tinker (2008) theoretical curve use $M_{200\mathrm{c}}$, the mass within a sphere whose average density is 200 times the critical density. TNG50 uses blue circles, TNG100 red squares, and TNG300 green triangles. Error bars show central 68% Poisson intervals.

The runtime `/home/software/miniconda3/envs/Cha0s/bin/python` needs `numpy`, `scipy`, `matplotlib`, `h5py`, `requests`, and `colossus`. Downloads also require `wget` and the `TNG_API_KEY` environment variable. Keep the key out of source files and logs.

## Download and plot

~~~bash
/home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/HMF/dl4HMF.py
/home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/HMF/plot_dl_HMF.py
~~~

Both data and figure output default to `/home/czkong/HMF`. The plotter saves only a PDF. The direct plotter uses the same default inputs and output:

~~~bash
/home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/HMF/plot_TNG_HMF.py
~~~

Override the root with `dl4HMF.py --data-dir /absolute/path` and `plot_dl_HMF.py --data-dir /absolute/path`; both accept `--data_dir` as an alias. The downloader prints a direct plotting command with the selected root. The wrapper forwards plotting flags such as `--mmin`, `--mmax`, `--dlogm`, `--min-particles`, `--no-resolution-lines`, and `--output`.

For existing raw catalogs, give `plot_TNG_HMF.py` all three `--tng50`, `--tng100`, and `--tng300` paths or quoted globs; include every shard for each simulation. All three redshifts must match.

## Retained output

~~~text
/home/czkong/HMF/
  TNG50-1-Dark/output/groups_099/fof_subhalo_tab_099.0.hdf5
  TNG100-1-Dark/output/groups_099/fof_subhalo_tab_099.0.hdf5
  TNG300-1-Dark/output/groups_099/fof_subhalo_tab_099.0.hdf5
  dl4HMF_manifest.json
  tng50_tng100_tng300_hmf_z0.pdf
~~~

Each compact HDF5 catalog contains only `Group/Group_M_Crit200` and a `Header` with redshift and selection provenance. Native masses use $10^{10} M_\odot/h$ and are converted to solar masses with $h=0.6774$. The manifest records source URLs, units, selection counts, full-box volumes, and the plotting command.

Only `Group_M_Crit200` and `GroupLen` are downloaded, one simulation at a time. `GroupLen >= 500` selects the final catalog. Downloaded fields are temporary and are removed after successful processing or a handled failure. No particle snapshots, coordinates, subhalo fields, merger trees, or target-halo manifests are downloaded or retained. Uncatchable termination can leave a hidden temporary directory; inspect it before removing it. Existing data elsewhere are not moved or deleted.

Without `--overwrite`, the downloader validates and reuses existing compact catalogs without downloading their fields again. It still contacts the API to validate snapshot metadata. `--overwrite` redownloads the fields and replaces the compact catalogs atomically.

## Scientific and plotting defaults

| Simulation | Box side [cMpc/h] | DM-particle mass [$M_\odot$] |
| --- | --- | --- |
| TNG50-1-Dark | 35 | 5.3843825e5 |
| TNG100-1-Dark | 75 | 8.8565106e6 |
| TNG300-1-Dark | 205 | 6.97839366117641e7 |

Each HMF uses its own full comoving volume $(L/h)^3$. Snapshot 99 is at z=0. TNG300 metadata were checked against the [TNG simulation API](https://www.tng-project.org/api/TNG300-1-Dark/); its native DM mass is `0.0047271638660809` in $10^{10} M_\odot/h$.

The default plotted range is $10^9$ to $5\times10^{15} M_\odot$ with 0.20 dex bins. Light background bands match the simulation colors: blue from $10^{11}$ to $10^{13} M_\odot$ for TNG50, red from $10^{13}$ to $10^{14} M_\odot$ for TNG100, and green from $10^{14}$ to $5\times10^{15} M_\odot$ for TNG300. These bands highlight mass ranges without changing the plotted samples. Dotted vertical lines mark `--min-particles 500` times each run's DM-particle mass. This visual reference applies no additional selection. The downloader's `GroupLen` cut counts FoF particles and is not identical to requiring 500 particles inside $M_{200\mathrm{c}}$.

The former `plot_dl_HMF.py` M200m target-manifest interface is replaced by this compact M200c workflow. Existing target data and other project workflows are untouched.
