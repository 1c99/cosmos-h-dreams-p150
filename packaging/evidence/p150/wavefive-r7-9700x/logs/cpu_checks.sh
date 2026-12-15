cd ~/ports/cosmos-h-dreams-p150; source jobs/env.sh
O=~/ports/cosmos-h-dreams-p150/packaging/evidence/p150/wavefive-r7-9700x/cpu; mkdir -p $O
G="--goldens $D/goldens/v1"
echo "cpu start $(date -Is) $(uptime)" >> ~/val/cosmos/load.txt
flock ~/.ram.lock bash -c "
nice -n 5 python code/scripts/decoder_gap.py $G --out $O/decoder_gap.json > $O/decoder_gap.log 2>&1; echo \$? > $O/decoder_gap.log.exit
nice -n 5 python code/scripts/vae_decoder_run.py --ckpt $D/ckpt $G --cpu --decoder wan --repeat 1 --out $O/vae_cpu.json > $O/vae_cpu.log 2>&1; echo \$? > $O/vae_cpu.log.exit
nice -n 5 python code/scripts/vae_decoder_run.py --ckpt $D/ckpt $G --cpu --decoder lighttae --repeat 1 --out $O/tae_cpu.json > $O/tae_cpu.log 2>&1; echo \$? > $O/tae_cpu.log.exit
nice -n 5 python code/scripts/check_reference.py --ckpt $D/ckpt $G --threads 8 --out $O/ref_check.json > $O/ref_check.log 2>&1; echo \$? > $O/ref_check.log.exit
"
echo "cpu end $(date -Is) $(uptime)" >> ~/val/cosmos/load.txt
