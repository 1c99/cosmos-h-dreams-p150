# device evidence for cosmos-h-dreams-p150 on this PC; every job takes ~/.p150.lock itself (jobs/run_dev.sh)
cd ~/ports/cosmos-h-dreams-p150
D=~/data/cosmos-h-dreams-p150; O=~/val/cosmos/ev; mkdir -p $O/heldout $O/negative
G="--ckpt $D/ckpt --goldens $D/goldens/v1"; H="--ckpt $D/ckpt --goldens $D/goldens/heldout1"
TRAJ=$D/upstream/assets/example_data/offline/trajectory.npy
job() { n=$1; out=$2; shift 2; echo "$n start $(date -Is) $(uptime)" >> ~/val/cosmos/load.txt
  bash jobs/run_dev.sh cz_$n "$@" --out $O/$out
  echo "$n end $(date -Is) rc=$(cat jobs/cz_$n.exit) $(uptime)" >> ~/val/cosmos/load.txt; }
S=code/scripts
job blocks_acc dit_blocks.accurate.json $S/dit_device_run.py $G --stage blocks --profile accurate
job blocks_fast dit_blocks.fast.json $S/dit_device_run.py $G --stage blocks --profile fast
job fwd_acc dit_forward.accurate.json $S/dit_device_run.py $G --stage forward --profile accurate
job fwd_fast dit_forward.fast.json $S/dit_device_run.py $G --stage forward --profile fast
job wan wan_decode.json $S/vae_decoder_run.py $G --decoder wan
job tae lighttae_decode.json $S/vae_decoder_run.py $G --decoder lighttae
job roll_acc rollout.accurate.json $S/rollout_device_run.py $G --ar-steps 14 --trajectory $TRAJ --profile accurate
job roll_fast rollout.fast.json $S/rollout_device_run.py $G --ar-steps 14 --trajectory $TRAJ --profile fast
until [ -f $D/goldens/heldout1/manifest.json ]; do sleep 10; done
job ho_roll_acc heldout/rollout.accurate.json $S/rollout_device_run.py $H --ar-steps 3 --profile accurate
job ho_roll_fast heldout/rollout.fast.json $S/rollout_device_run.py $H --ar-steps 3 --profile fast
job ho_fwd_acc heldout/dit_forward.accurate.json $S/dit_device_run.py $H --stage forward --profile accurate
job neg_fwd_acc negative/dit_forward.accurate.json $S/dit_device_run.py $G --stage forward --profile accurate --max-ar 1 --perturb 0.05
job neg_fwd_fast negative/dit_forward.fast.json $S/dit_device_run.py $G --stage forward --profile fast --max-ar 1 --perturb 0.05
job neg_blocks_fast negative/dit_blocks.fast.json $S/dit_device_run.py $G --stage blocks --profile fast --perturb 0.05
job neg_blocks_acc negative/dit_blocks.accurate.json $S/dit_device_run.py $G --stage blocks --profile accurate --perturb 0.05
job neg_wan negative/wan_decode.accurate.json $S/vae_decoder_run.py $G --decoder wan --repeat 1 --perturb 0.05
job neg_tae negative/lighttae_decode.accurate.json $S/vae_decoder_run.py $G --decoder lighttae --repeat 1 --perturb 0.05
job neg_roll_acc negative/rollout.accurate.json $S/rollout_device_run.py $G --ar-steps 3 --profile accurate --perturb 0.05
echo ALL_DONE $(date -Is) >> ~/val/cosmos/load.txt
