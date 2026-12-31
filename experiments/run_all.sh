#!/usr/bin/env bash
# Reproduce every number of the paper. Paths: UCM, RSS = image folders; EXT = clones of ResShift and SwinIR; W = released weights.
set -euo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
: "${UCM:?}" "${RSS:?}" "${EXT:?}" "${W:?}"; O=${O:-samples}; N=${N:-105}; mkdir -p "$O" results
sed "s|^|$UCM/|" data/ucmerced_x4.txt > "$O/ucm.txt"; sed "s|^|$RSS/|" data/rsscn7_x4.txt > "$O/rss.txt"
gen() { python -m experiments.generate_resshift --list "$O/$1.txt" --resshift "$EXT/ResShift" --ckpt "$W/$2" --vq "$W/autoencoder_vq_f4.pth" --out "$O/$3" --stop "$N" "${@:4}"; }
swin() { python -m experiments.generate_swinir --list "$O/$1.txt" --swinir "$EXT/SwinIR" --ckpt "$W/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth" --out "$O/$1_swin" --stop "$N"; }
B=resshift_bicsrx4_s4.pth; R=resshift_realsrx4_s4_v3.pth
gen ucm $B ucm_bic;  gen ucm $B ucm_bic_red --reduced;  gen rss $B rss_bic;  gen rss $B rss_bic_red --reduced
gen ucm $R ucm_real; gen ucm $R ucm_real_red --reduced; swin ucm; swin rss
for c in ucm_bic rss_bic ucm_real; do python -m experiments.evaluate --list "$O/${c%%_*}.txt" --samples "$O/$c" --reduced "$O/${c}_red" --out "results/$c.npz" --stop "$N"; done
python -m experiments.summarize results/ucm_bic.npz results/rss_bic.npz results/ucm_real.npz --out results/summary.json
for d in ucm rss; do
  k=$(python -c "import json;print(json.load(open('results/summary.json'))['${d}_bic']['kappa_wald'])")
  python -m experiments.fusion_eval --list "$O/$d.txt" --samples "$O/${d}_bic" --regression "$O/${d}_swin" --kappa "$k" --stop "$N" --out "results/fusion_$d.csv"
done
python -m experiments.check_fourier --list "$O/ucm.txt" --samples "$O/ucm_bic" --stop "$N" --out results/check_fourier.json
python -m experiments.figures --list "$O/ucm.txt" --samples "$O/ucm_bic" --out paper/figures
python -m experiments.make_tables --out paper/tables
