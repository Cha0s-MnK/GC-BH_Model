```bash
/home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py --help

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50-1-Dark_Virial/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/Abell2744-QSO1/TNG50vir_accret20_disrupt-Jacobi_Edd1_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_Rantala \
  --accretion-time 20.0 --disrupt Jacobi --Eddington-mode episodic --Eddington 1.0 --ex-situ tide --f_h time --final_z 1.9 --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.2 --p2 7.0 --p3 0.5 --r_h evo --ts-m 0.2 --ts-r 0.2 \
  --run-all 1 --n-halos 256 --log-mh-min 10.0 --log-mh-max 16.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 32 --satellite_jobs 1 --plot_Choksi+2018 --plot_KongLi2026a \
  > ~/TNG50vir_accret20_disrupt-Jacobi_Edd1_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_Rantala.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50-1-Dark_Virial/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/Abell2744-QSO1/TNG50vir_disrupt-Jacobi_Edd0.3_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_Rantala \
  --disrupt Jacobi --Eddington-mode continuous --Eddington 0.3 --ex-situ tide --f_h time --final_z 1.9 --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.2 --p2 7.0 --p3 0.5 --r_h evo --ts-m 0.2 --ts-r 0.2 \
  --run-all 1 --n-halos 256 --log-mh-min 10.0 --log-mh-max 16.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 32 --satellite_jobs 1 --plot_Choksi+2018 --plot_KongLi2026a \
  > ~/TNG50vir_disrupt-Jacobi_Edd0.3_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_Rantala.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50-1-Dark_Virial/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/Abell2744-QSO1/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_Rantala \
  --disrupt Jacobi --Eddington-mode continuous --Eddington 0 --ex-situ tide --f_h time --final_z 1.9 --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.2 --p2 7.0 --p3 0.5 --r_h evo --ts-m 0.2 --ts-r 0.2 \
  --run-all 1 --n-halos 256 --log-mh-min 10.0 --log-mh-max 16.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 32 --satellite_jobs 1 --plot_Choksi+2018 --plot_KongLi2026a \
  > ~/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_Rantala.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50-1-Dark_Virial/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/Abell2744-QSO1/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min3e4_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.99_Rantala \
  --disrupt Jacobi --Eddington-mode continuous --Eddington 0 --ex-situ tide --f_h time --final_z 1.9 --fit "Rantala+2026" --Mmin 3.0e4 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.2 --p2 7.0 --p3 0.5 --r_h evo --ts-m 0.2 --ts-r 0.2 \
  --run-all 1 --n-halos 256 --log-mh-min 10.0 --log-mh-max 16.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 32 --satellite_jobs 1 --plot_Choksi+2018 --plot_KongLi2026a \
  > ~/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min3e4_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_Rantala.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50-1-Dark_Virial/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/Abell2744-QSO1/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min3e4_Ns2.2_p2-14_p3-0.5_r-evo_z1.99_Rantala \
  --disrupt Jacobi --Eddington-mode continuous --Eddington 0 --ex-situ tide --f_h time --final_z 1.99 --fit "Rantala+2026" --Mmin 3.0e4 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.2 --p2 14.0 --p3 0.5 --r_h evo --ts-m 0.2 --ts-r 0.2 \
  --run-all 1 --n-halos 256 --log-mh-min 10.0 --log-mh-max 16.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 64 --satellite_jobs 1 --plot_Choksi+2018 --plot_KongLi2026a \
  > ~/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min3e4_Ns2.2_p2-14_p3-0.5_r-evo_z1.99_Rantala.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50-1-Dark_Virial/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/Abell2744-QSO1/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min3e5_Ns2.2_p2-7_p3-0.5_r-evo_z0_Rantala \
  --disrupt Jacobi --Eddington-mode continuous --Eddington 0 --ex-situ tide --f_h time --final_z 0.0 --fit "Rantala+2026" --Mmin 3.0e4 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.2 --p2 7.0 --p3 0.5 --r_h evo --ts-m 0.2 --ts-r 0.2 \
  --run-all 1 --n-halos 256 --log-mh-min 10.0 --log-mh-max 16.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 32 --satellite_jobs 1 --plot_Choksi+2018 --plot_KongLi2026a \
  > ~/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min3e5_Ns2.2_p2-7_p3-0.5_r-evo_z0_Rantala.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50-1-Dark_Virial/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/Abell2744-QSO1/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_conservVergara \
  --disrupt Jacobi --Eddington-mode continuous --Eddington 0 --ex-situ tide --f_h time --final_z 1.9 --fit "Vergara+2026conservative" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.2 --p2 7.0 --p3 0.5 --r_h evo --ts-m 0.2 --ts-r 0.2 \
  --run-all 1 --n-halos 256 --log-mh-min 10.0 --log-mh-max 16.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 32 --satellite_jobs 1 --plot_Choksi+2018 --plot_KongLi2026a \
  > ~/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_conservVergara.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50-1-Dark_Virial/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/Abell2744-QSO1/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_optimisVergara \
  --disrupt Jacobi --Eddington-mode continuous --Eddington 0 --ex-situ tide --f_h time --final_z 1.9 --fit "Vergara+2026optimistic" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.2 --p2 7.0 --p3 0.5 --r_h evo --ts-m 0.2 --ts-r 0.2 \
  --run-all 1 --n-halos 256 --log-mh-min 10.0 --log-mh-max 16.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 32 --satellite_jobs 1 --plot_Choksi+2018 --plot_KongLi2026a \
  > ~/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_optimisVergara.log 2>&1 &

nohup /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/src/run.py \
  --tree-dir /lingshan/disk3/czkong/TNG50+100+300-1-Dark_Virial/fixed_trees \
  --clear-output 2 --output /lingshan/disk3/czkong/Abell2744-QSO1/TNG50+100+300vir_accret20_disrupt-Jacobi_Edd1_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.99_Rantala \
  --accretion-time 20.0 --disrupt Jacobi --Eddington-mode episodic --Eddington 1.0 --ex-situ tide --f_h time --final_z 1.99 --fit "Rantala+2026" --Mmin 1.0e5 --IMBH 1.0 --lg_cut-off_mass 7.0 --N_S 2.2 --p2 7.0 --p3 0.5 --r_h evo --ts-m 0.2 --ts-r 0.2 \
  --run-all 1 --n-halos 8192 --log-mh-min 10.0 --log-mh-max 16.0 \
  --out_z '1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0'\
  --main_jobs 64 --satellite_jobs 1 --plot_KongLi2026a \
  > ~/TNG50+100+300vir_accret20_disrupt-Jacobi_Edd1_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.99_Rantala.log 2>&1 &
```

```bash
python3 /home/subonan/GitHub/plot/plot_Choksi+2018.py --out_dir /lingshan/disk3/subonan/_outputs/TNG50+100_Eddington0.3_ll_Mc7
python3 /home/subonan/GitHub/plot/plot_Gao+2024.py --out_dir /lingshan/disk3/subonan/_outputs/TNG50_Eddington0_IMBH1_Min1e5_p2-7.0_p3-0.5_Rantala+2026
python3 -u 'plot/plot_Kong&Li2026a.py' --out_dir /lingshan/disk3/subonan/_outputs/TNG50+100_Eddington0.3_Mc7 2>&1 | tee /tmp/plot_KongLi2026a.log
/home/software/miniconda3/envs/Cha0s/bin/python -u '/home/czkong/GC-BH_Model/plot/plot_Kong&Li2026a.py' --out_dir /lingshan/disk3/czkong/GC-BH_Model/TNG50vir_e10_Eddington2_Min1e5_p2-7.0_p3-0.5_z1.9_Rantala+2026
/home/software/miniconda3/envs/Cha0s/bin/python -u '/home/czkong/GC-BH_Model/plot/plot_Kong&Li2026a.py' --out_dir /lingshan/disk3/czkong/GC-BH_Model/TNG50vir_Eddington0_Min1e5_MinHalo12_p2-7.0_p3-0.5_z0_Rantala+2026

/home/software/miniconda3/envs/Cha0s/bin/python '/home/czkong/GC-BH_Model/plot/plot_Kong&Li2026.py' --labels {Rantala,conservVergara,optimisVergara,Min3e4} --out_dir /lingshan/disk3/czkong/Abell2744-QSO1/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_Rantala/ /lingshan/disk3/czkong/Abell2744-QSO1/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_conservVergara/ /lingshan/disk3/czkong/Abell2744-QSO1/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min1e5_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_optimisVergara/ /lingshan/disk3/czkong/Abell2744-QSO1/TNG50vir_disrupt-Jacobi_Edd0_ex-tide_f-time_Min3e4_Ns2.2_p2-7.0_p3-0.5_r-evo_z1.9_Rantala
```

## Git

```bash
cd /home/czkong/GC-BH_Model
git add -A
git commit --cleanup=verbatim --file /home/czkong/AI/GitHub_log.md
git push
```