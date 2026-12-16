#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
unset GCBH_REPLAY_Z ACCRETION_MYR
gcc -O3 -ffp-contract=off -shared -fPIC src/winds.c -lm -o src/winds.so
python src/tests/test_paired.py
python dl/select_paired.py
run_case(){
    local batch=$1 off=$2 target="r$1$2" z=3.99
    case "$batch" in
        42|43|51|52|53) target="z$1$2"; z=6.99 ;;
    esac
    if [[ -f ../$target/run_metadata.json ]]; then
        PYTHONPATH=src python - "../$target/run_metadata.json" "$off" <<'PYTHON'
import json, sys
from config import MIN_SEED_MSUN
with open(sys.argv[1]) as f:
    sms = json.load(f).get("SMS", {})
if sms.get("MinProductMassMsun") != MIN_SEED_MSUN or sms.get("OffNuclearAccretion") != bool(int(sys.argv[2])):
    sys.exit(f"Incompatible or unversioned batch {sys.argv[1]}. Use a fresh output directory.")
PYTHON
    else
        FINAL_Z=$z bash src/runpair.sh ../b"$batch" ../"$target" "$off" > ../"$target".log 2>&1
    fi
}
export -f run_case
for b in 50 51 41 40 00 10 20 30 42 43 52 53; do
    for off in 0 1; do echo "$b $off"; done
done | xargs -n2 -P "${JOBS:-4}" bash -c 'run_case "$@"' _
python plot/compare.py
python plot/diagnostic.py
