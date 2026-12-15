cd ~/ports/cosmos-h-dreams-p150
source jobs/env.sh
export COSMOS_DREAMS_DATA=$D COSMOS_DREAMS_WEIGHTS_DIR=$D/weights
O=~/val/cosmos/ev; mkdir -p $O/speed $O/served $O/device_tests
L=~/val/cosmos/load.txt
note() { echo "$1 $(date -Is) $(uptime)" >> $L; }
note pcc_tests_start
flock ~/.p150.lock timeout 1500 python -m pytest -v -p no:cacheprovider -m device code/tt_cosmos_dreams/tests/test_pcc_device.py > $O/device_tests/test_pcc_device.log 2>&1; echo $? > $O/device_tests/test_pcc_device.log.exit
note e2e_tests_start
flock ~/.p150.lock timeout 1500 python -m pytest -v -p no:cacheprovider -m device code/tt_cosmos_dreams/tests/test_e2e_device.py > $O/device_tests/test_e2e_device.log 2>&1; echo $? > $O/device_tests/test_e2e_device.log.exit
for p in fast accurate; do for d in lighttae wan; do
  note bench_${p}_${d}_start
  flock ~/.p150.lock timeout 1200 python code/scripts/bench.py --backend tt --profile $p --decoder $d --steps 12 --warmup 3 --out $O/speed/bench_${p}_${d}.json > $O/speed/bench_${p}_${d}.log 2>&1; echo $? > $O/speed/bench_${p}_${d}.log.exit
  note bench_${p}_${d}_end
done; done
note smoke_acc_tae_start
bash jobs/serve_smoke.sh cz_smoke_acc_tae tt accurate lighttae; cp jobs/cz_smoke_acc_tae.json $O/served/smoke.tt.accurate.lighttae.json; cp jobs/cz_smoke_acc_tae.exit $O/served/smoke.tt.accurate.lighttae.exit
note smoke_fast_wan_start
bash jobs/serve_smoke.sh cz_smoke_fast_wan tt fast wan; cp jobs/cz_smoke_fast_wan.json $O/served/smoke.tt.fast.wan.json; cp jobs/cz_smoke_fast_wan.exit $O/served/smoke.tt.fast.wan.exit
note VAL2_DONE
