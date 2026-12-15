cd ~/data/cosmos-h-dreams-p150
UP=$PWD/upstream
export PYTHONPATH=$UP/flashdreams:$UP/cosmosHDreams
S=~/ports/cosmos-h-dreams-p150/code/scripts/make_goldens.py
date -Is; echo waiting ram lock
flock ~/.ram.lock bash -c "
date -Is; nice -n 5 upvenv/bin/python $S --ckpt-dir ckpt --upstream $UP --out goldens/v1 --ar-steps 3 --threads 8; echo V1_RC=\$?
date -Is; nice -n 5 upvenv/bin/python $S --ckpt-dir ckpt --upstream $UP --out goldens/heldout1 --ar-steps 3 --threads 8 --seed 7 --action-offset 80; echo HO_RC=\$?
date -Is"
sync
