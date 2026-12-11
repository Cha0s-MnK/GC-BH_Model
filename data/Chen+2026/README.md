# Chen+2026 Fig. 5a seed-mass-function data

This directory contains the persistent reference data used for the Chen+2026 comparison in `Fig.10_BHSMF.pdf`. The source is panel 5a of

`/home/subonan/_papers/A two-phase model of galaxy formation- IV. Seeding and growing SMBHs in DM halos_Chen+2026.pdf`

and is identified as arXiv:2509.03283v3. A search of the local arXiv source package, its vector `seed-mass-func.pdf`, and the public two-phase-model repository found no usable machine-readable Paper-IV seed table. The CSV is therefore a vector-path digitisation of panel 5a, with the extraction audit recorded in `chen2026_fig05a_digitisation.json`.

Panel 5a shows the cumulative $z=20$ seed mass function. The plotted quantity follows Chen+2026 Eq. (7),

$$
\Phi(M_{\rm BH,seed},z)=\frac{1}{V_{\rm u}}\frac{dN_{\rm seed}(>z)}{d\log_{10}M_{\rm BH,seed}},
$$

in units of $\mathrm{Mpc}^{-3}\,\mathrm{dex}^{-1}$, where $N_{\rm seed}(>z)$ counts seeds formed at redshift at least $z$. The CSV stores the horizontal coordinate as $\log_{10}(M_{\rm BH,seed}/M_{\odot})$ and stores $\Phi$ as a positive linear density; the plotting code converts the former to solar masses for its logarithmic mass axis.

The eight curve roles are the central All seeds curve, its lower and upper grey support boundaries, Pop-III sub-Eddington, Pop-III Eddington, Fast halo ($\gamma_v\geq3$), LW halo ($J_{\rm LW,21}\geq7.5$), and Pop-II. The Fast-halo and LW-halo curves retain their source dashed and solid orange styles, respectively.

The grey All-seeds region in the source figure extends to the positive plotting floor at $\Phi=10^{-6}\,\mathrm{Mpc}^{-3}\,\mathrm{dex}^{-1}$; it is plotted support on the log axis rather than a separately reported statistical confidence interval. Consequently, the lower-envelope rows in the CSV describe that digitised support floor, while the upper boundary follows the black All-seeds trace. This source-plot limitation is distinct from the digitisation/calibration uncertainty recorded in the JSON audit. No analytic fit or smoothing is applied.

# Chen+2026 Fig. 6 seeding-history data

`chen2026_fig06_seeding_history.csv` stores the vector-path digitisation of the first-column panels 6a and 6d on PDF page 10 of the same Chen+2026 paper. Panel 6a contains the seeding-rate density $d n_{\rm seed}/d\log_{10}(1+z)$ in $\mathrm{Mpc}^{-3}\,\mathrm{dex}^{-1}$; panel 6d contains the cumulative seeding density $n_{\rm seed}(>z)$ in $\mathrm{Mpc}^{-3}$. The CSV uses $x=\log_{10}(1+z)$ and retains the four Fig. 12 comparison roles: All seeds, Pop-III (sub-Eddington), Pop-III (Eddington), and Pop-II.

Fast halo ($\gamma_v\geq3$) and LW halo ($J_{\rm LW,21}\geq7.5$) were deliberately excluded from the visible Fig. 12 comparison. Their inspected vector paths and the omission decision are recorded in `chen2026_fig06_digitisation.json`. The reference traces are unsmoothed, use no analytic fit or extrapolation below their native low-redshift end near $z=5$, and are source-figure digitisation rather than uncertainty bands.

## Recalibrated total curves for the log-redshift Fig. 02

`chen2026_fig06a_total.csv` and `chen2026_fig06d_total.csv` replace the legacy four-component table as the Fig. 02 inputs. They retain only the black All-seeds curves from Chen+2026 Fig. 6a and 6d, respectively, and use the standard ten-column extraction schema. The x coordinate is dimensionless redshift. The source-notation CSV y units are `Mpc^-3 dex^-1` for panel a and `Mpc^-3` for panel d; the Fig. 6 caption defines Mpc here as comoving Mpc. Fig. 02 therefore labels these quantities as `cMpc^-3 dex^-1` and `cMpc^-3` without changing numerical values. This is a notation clarification, with no redshift- or h-dependent conversion. Uncertainty bounds are `0.0` because the source curves do not provide statistical error bars.

The source is arXiv:2509.03283v3, PDF page 10, in `/home/czkong/_papers/GC-BH_Model/A two-phase model of galaxy formation- IV. Seeding and growing SMBHs in DM halos.pdf`, SHA-256 `1d1e1a10117f032066400066b3625110b6b5e0e8ee773a0baacb06521f95311d`. The legacy audit's inaccessible PDF path and different byte hash are retained for historical provenance. Independent calibration of the local PDF agrees with the overlapping old total-curve values within 1.78e-9 dex.

The SVG black paths are 985 (rate) and 1630 (cumulative), under `matrix(0.481045,0,0,-0.481045,61.01579,312.925178)`. The raw-coordinate fits are `log10(1+z)=0.0033566610629207254*X+0.5823847969251701`, `log10(rate)=0.03225445328078488*Y-13.882358698867423`, and `log10(cumulative)=0.02791917731514859*Y-5.580728904383382`. Five labeled x ticks and seven/six labeled y ticks give maximum residuals 8.18e-6, 1.38e-8, and 1.08e-4 dex. Six significant digits in the CSVs do not represent an uncertainty estimate.

The 67 rate and 57 cumulative points are recovered from actual finite physical-branch vector vertices through z=60, including portions below the source panel's clipping floor. Fill-closure points and log-zero sentinels are excluded. Boundary intersections are calculated along the original piecewise-linear vector geometry in its log coordinates. These additional points are supported by encoded PDF geometry, not an extrapolation or fit of the science curve; below-frame values cannot be visually validated as visible parts of the source plot. At z=60 the rate is approximately 1.11423e-6 Mpc^-3 dex^-1 and the cumulative density is approximately 5.98709e-9 Mpc^-3.

All 124 new points are vector-derived; no matching original numerical table was retrieved. The paper's Data Availability statement identifies `https://github.com/ChenYangyao/two-phase-galaxy-model`; access to the GitHub API/arXiv failed, while the raw master-branch README and pyproject.toml were retrieved using the Cha0s certifi CA bundle. The README lists Papers I–III and their supplementary figures without a Paper-IV data link; the old audit's negative data search was not treated as proof that numerical data can never become available. No source uncertainty bands are inferred.

Fig. 02 retains log10(1+z) as the lower coordinate and redshift as the upper coordinate, displayed from z=60 on the left to the run termination on the right. Computational bins, per-dex rates, cumulative counts, point values, and volume normalization are unchanged by this display orientation and cMpc-label clarification. The existing constant continuation of the cumulative endpoint below the native z=5 limit remains a display-only convention and is absent from these CSVs. The legacy 306-row CSV, JSON audit, and PNG are retained unchanged.


## Journal-manuscript refresh for Fig. 2 (2026-11-29)

`chen2026_fig06a_total.csv` and `chen2026_fig06d_total.csv` now supersede the preceding v3 calibration for Fig. 2. They were re-extracted directly from the black All-seeds vector paths in Figure 6a/6d on PDF page 11 of `/home/czkong/GC-BH_Model/paper/A two-phase model of galaxy formation- IV. Seeding and growing SMBHs in DM halos_Chen+2026.pdf`. This is the accepted journal manuscript created on 2026-11-05 and downloaded on 2026-11-19, identified by `https://doi.org/10.1093/mnras/stag2138`. The PDF checksum, selected paths, raw physical vertices, labeled-tick calibration, and comparison metrics are recorded in `chen2026_fig06_journal_digitisation.json`.

The earlier positive values agree within 0.00189 dex in panel a and 0.00291 dex in panel d over their overlap; these small differences include vector-coordinate quantization/calibration. The corrected tables retain all physical vertices, including the source's encoded zero bins, and remove artificial polygon-closing/baseline vertices. There are 73 rate rows and 59 cumulative rows. The physical rate trace starts at redshift 0.004781 and reaches its final zero at about 63.5184; the cumulative trace starts at redshift 0 and reaches zero at about 63.0178. A final zero point at redshift 80 extends the already-zero tail for display, not as a new positive measurement. No analytic science fit, smoothing, or fabricated uncertainty bounds are used. Eight-digit serialization does not imply eight-digit physical accuracy: the labeled-axis calibration residuals are approximately 2e-5 dex in x and 1e-4 dex in y.

The CSV x coordinate is redshift and y is linear density, with the same source comoving units and ten-column schema as before. The `SciX` field now identifies the journal DOI. Zero uncertainty-bound columns remain placeholders for absent error bars. Figure 2 uses connected lines, a maximum redshift of 80, and a symmetric-logarithmic y scale with an explicit zero baseline; positive values above the small linear region retain their logarithmic spacing. The linear thresholds are 1e-6 cMpc^-3 dex^-1 for the rate and 1e-9 cMpc^-3 for the cumulative density. This shows genuine zeros without replacing them by an arbitrary positive floor. The cumulative low-redshift plateau is now encoded in the source-derived table itself. Legacy component CSVs and audits remain unchanged.
