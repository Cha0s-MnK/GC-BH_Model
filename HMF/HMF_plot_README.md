# TNG50/TNG100/TNG300 virial halo mass function

The three Dark simulations use `Group_M_TopHat200` for measured virial masses and Colossus `model="tinker08"` with `mdef="vir"` for the Tinker+2008 theory curve. The TNG field uses the Bryan and Norman (1998) virial definition; its historical 200 suffix does not prescribe a fixed overdensity.

$$
M_{\mathrm{vir}}=\frac{4\pi}{3}R_{\mathrm{vir}}^3\Delta_{\mathrm{vir}}(z)\rho_{\mathrm{crit}}(z),\quad \Delta_{\mathrm{vir}}(z)=18\pi^2+82x-39x^2,\quad x=\Omega_{\mathrm{m}}(z)-1.
$$

At z=0 in the TNG cosmology, $\Delta_{\mathrm{vir}}\simeq102.35553$. See the [TNG specifications](https://www.tng-project.org/data/docs/specifications/).

## Download and plot

~~~bash
/home/software/miniconda3/envs/Cha0s/bin/python -B /home/czkong/GC-BH_Model/HMF/dl4HMF.py --overwrite
/home/software/miniconda3/envs/Cha0s/bin/python -B /home/czkong/GC-BH_Model/HMF/plot_TNG_HMF.py
~~~

Use `--overwrite` for the initial migration because the existing compact files have a different mass definition. Later downloads may reuse validated virial files. Snapshot metadata are still checked with the API. Final-file replacements are atomic per simulation. The downloader prints a plotting command without running it.

The interpreter needs `numpy`, `scipy`, `matplotlib`, `h5py`, `requests`, and `colossus`. Downloads need `wget` and an exported `TNG_API_KEY`. Never include the key in code, chat, or logs. Plotting uses `text.usetex` and requires LaTeX.

Both defaults refer to `/home/czkong/GC-BH_Model/HMF`; the downloader derives the root from its own file location. Custom `--data-dir /absolute/path` roots (`--data_dir` is an alias) are supported; run the printed direct plotting command with explicit catalog globs and output. The figure is `HMF_virial.pdf`; the existing `HMF.pdf` is preserved.

~~~text
/home/czkong/GC-BH_Model/HMF/
  TNG50-1-Dark/fof_subhalo_tab_099.0.hdf5
  TNG100-1-Dark/fof_subhalo_tab_099.0.hdf5
  TNG300-1-Dark/fof_subhalo_tab_099.0.hdf5
  HMF_virial.pdf
~~~

Each compact file contains `Group/Group_M_TopHat200` and `Header` provenance: simulation, snapshot, redshift, mass field, selection, and actual input/selected row counts. `GroupLen` is temporary. No download CSV/JSON manifest is generated; a historical manifest is neither used nor automatically deleted. Actual new counts are available from file headers and terminal output; record them after the first virial download.

## Parameters to check

| Setting | Value |
| --- | --- |
| Snapshot | 99; z approximately zero; absolute redshift tolerance `1e-5` |
| Mass definition | `Group_M_TopHat200`; $M_{\mathrm{vir}}$ |
| Native unit and conversion | $10^{10}M_\odot/h$; multiply by `1e10 / 0.6774` |
| Selection | `GroupLen >= 500`, FoF DM counts in these Dark runs |
| Theory | Colossus `tinker08`, `mdef="vir"` |
| Cosmology | Flat; `H0=67.74`, `Om0=0.3089`, `Ob0=0.0486`, `sigma8=0.8159`, `ns=0.9667` |
| Mass range and bin width | $10^9$ to $5\times10^{15}M_\odot$; 0.20 dex |
| Density units | cMpc$^{-3}$ dex$^{-1}$; Colossus `dn/dlnM` multiplied by $h^3\ln(10)$, with input mass in $M_\odot/h$ |
| Error bars | Central 68% Poisson intervals |

| Simulation | Box side [cMpc/h] | Volume [cMpc$^3$] | DM-particle mass [$M_\odot$] |
| --- | --- | --- | --- |
| TNG50-1-Dark | 35 | 137933.11879725818 | 5.3843825e5 |
| TNG100-1-Dark | 75 | 1357213.63248031 | 8.8565106e6 |
| TNG300-1-Dark | 205 | 27715709.85605198 | 6.97839366117641e7 |

Each simulation uses its full volume $(L/h)^3$, with no target mass cuts. Source URLs follow `https://www.tng-project.org/api/<simulation>/files/groupcat-99/?Group=<field>` for the selected mass field and `GroupLen`.

Colors, markers, shaded bands, resolution references, and the `Tinker+2008` legend are preserved. Dotted lines mark 500 times each DM-particle mass; they do not guarantee 500 particles inside the virial sphere. Raw fields are processed one simulation at a time and removed after success or a handled failure. Uncatchable termination can leave a hidden temporary directory.

The separate tree workflow selects z=0 hosts by virial mass and keeps `SubhaloMass` for every history node. Selection does not redefine bound history masses or spins.

## First virial download counts (2026-10-30)

These counts describe the new virial catalogs; plotted masses must also be finite and positive.

| Simulation | Input groups | GroupLen-selected rows | Rejected by GroupLen | Finite positive selected masses |
| --- | --- | --- | --- | --- |
| TNG50-1-Dark | 5851049 | 402737 | 5448312 | 401844 |
| TNG100-1-Dark | 4231400 | 312886 | 3918514 | 312687 |
| TNG300-1-Dark | 13008511 | 1022665 | 11985846 | 1022416 |
