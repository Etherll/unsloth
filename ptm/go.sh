set -u
export UNSLOTH_IS_PRESENT=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NOGPU=1
mkdir -p g
one() { t=$1; v=$2; shift 2; env "$@" v$v/bin/python -u grad.py --model model --out g/$t.json --bs 4 --four 1 --steps ${STEPS:-8} > g/$t.log 2>&1; echo "RUN $t $v rc $?"; grep -m1 TRAINABLE g/$t.log || tail -5 g/$t.log; }
one a1 2.14.1 X=1; one b1 2.16.0 X=1
STEPS=3 one r14 2.14.1 UNSLOTH_CPU_BF16=0; STEPS=3 one r16 2.16.0 UNSLOTH_CPU_BF16=0
grep -h 'dtype =' g/*.log
v2.14.1/bin/python cmp.py
