#!/bin/bash
set -eu
export GCBH_FAST_WINDS=1 OPENBLAS_NUM_THREADS=1 GCBH_SEED=1212 GCBH_COMPACT=1 GCBH_GAS_VETO=0 GCBH_OFFNUCLEAR=$3
python src/run.py --tree-dir "$1" --output "$2" --SMS --accretion-time "${ACCRETION_MYR:-20.0}" --disrupt Jacobi --Eddington-mode episodic --Eddington 1.0 --ex-situ tide --f_h time --final_z "${FINAL_Z:-3.99}" --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.2 --p2 7.0 --p3 0.5 --r_h evo --ts-m 0.2 --ts-r 0.2 --main_jobs "${4:-1}" --satellite_jobs 1 --out_z 10,9,8,7,6,5,4
