# LRD paired experiments, 2026-12-14

Use the following baseline for future LRD runs. Report changes to any other parameter explicitly. Use fixed 20 Myr accretion windows by default. Vary the window only in dedicated comparisons. For redshift coverage start with final_z 1.9 and raise it when the lowest observation permits, ending at or just below that redshift. Use the wrapper runpair.sh. Its default endpoint of 3.99 targets bolometric data down to z=4.

```
--accretion-time 20.0 --disrupt Jacobi --Eddington-mode episodic --Eddington 1.0 --ex-situ tide --f_h time --final_z 1.9 --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.2 --p2 7.0 --p3 0.5 --r_h evo --ts-m 0.2 --ts-r 0.2 --SMS
```

Use 1:1 conversion. A living collision product arriving at the existing 1 pc sink immediately collapses and merges. Keep natural collapse for products outside. Sample singletons from the same inverse Sérsic CDF on a separate RNG stream. Compare nuclear-only growth against GCBH_OFFNUCLEAR=1 on identical births, at one Eddington rate in both runs. Sum light by current host branch before counting sources. Keep the two arms and the extended run's nuclear-only light separate.
