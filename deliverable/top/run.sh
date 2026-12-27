#!/usr/bin/env bash
# One entry point for the accuracy runs of all five methods.
#
#   ./run.sh --method vector|spatial|quant|checksparse|sparsify [--model llama|qwen|codellama|all] [--calibrate]
#   ./run.sh --ours                 print our results (no GPU)
#
# Without --calibrate, a run evaluates our shipped maps on the tasks: dense first, then each map. With --calibrate,
# the maps are searched again first (many GPU hours; see README.md). Every GPU in CUDA_VISIBLE_DEVICES (or every GPU
# when it is unset) takes part. Runs resume: finished runs are skipped when the command is started again.
set -euo pipefail
cd "$(dirname "$0")"
method= model=all calibrate=0 ours=0
while [ $# -gt 0 ]; do
    case $1 in
        --method) method=$2; shift ;;
        --model) model=$2; shift ;;
        --calibrate) calibrate=1 ;;
        --ours) ours=1 ;;
        -h | --help) sed -n 2,9p "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 1 ;;
    esac
    shift
done

if [ $ours = 1 ]; then
    for f in vector_spatial_quant/ours/compression_topics/kl_greedy/results/*/vector/table.txt \
             vector_spatial_quant/ours/compression_topics/spatial/pytorch_spatial/isolated/*/table.txt; do
        cat "$f"; echo
    done
    echo "== mixed precision (quant), paired against dense"
    cat vector_spatial_quant/ours/compression_topics/mixed_precision/figures/report/summary.txt; echo
    echo "== checksparse and sparsify: checksparse_sparsify/results/summary.csv (one row per run)"
    column -s, -t < checksparse_sparsify/results/summary.csv | head -40
    exit 0
fi

case $model in llama | qwen | codellama) models=$model ;; all) models="llama qwen codellama" ;;
    *) echo "--model: llama, qwen, codellama or all" >&2; exit 1 ;; esac
case $method in
    vector)
        cd vector_spatial_quant
        python compression_topics/kl_greedy/scripts/rerun.py --methods vector --models $models \
            --from "$([ $calibrate = 1 ] && echo calibrate || echo tasks)"
        ;;
    spatial)
        cd vector_spatial_quant
        if [ $calibrate = 1 ]; then  # query weights, per-slot KL scores, then the greedy on them
            for m in $models; do python compression_topics/spatial/scripts/query_weights.py --model $m --replace; done
            python compression_topics/kl_greedy/scripts/rerun.py --methods spatial --models $models --from calibrate --through singles
            python compression_topics/spatial/scripts/pytorch_spatial.py --models $models
        else
            python compression_topics/spatial/scripts/pytorch_spatial.py --models $models --from tasks
        fi
        ;;
    quant)
        [ $calibrate = 0 ] || { echo "quant has no calibration: the format is fixed (int4 + 1 int8 per block)" >&2; exit 1; }
        [ "$model" = all ] || echo "quant runs every model and task in one list; --model is not used"
        cd vector_spatial_quant
        python compression_topics/mixed_precision/scripts/report.py
        python compression_topics/mixed_precision/scripts/report.py --summary
        ;;
    checksparse | sparsify)
        cd checksparse_sparsify
        if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then gpus=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
        else gpus=$(nvidia-smi -L 2> /dev/null | grep -c GPU || true); fi
        gpus=$((gpus > 0 ? gpus : 1))
        name() { case $1 in llama) echo llama31 ;; qwen) echo qwen35 ;; codellama) echo codellama7b ;; esac; }
        if [ $calibrate = 1 ]; then  # rebuilds the maps into maps_rebuilt/ and compares them with maps/
            for m in $models; do ONLY=$(name $m) GPUS=$gpus bash scripts/make_maps.sh; done
        fi
        launch() { if [ $gpus -gt 1 ]; then accelerate launch --multi_gpu --num_processes $gpus run_eval.py "$@"
                   else python run_eval.py "$@"; fi; }
        # The budgets of the shipped results (scripts/run_all.sh), for this method only.
        if [ $method = checksparse ]; then plain="10 20 25 30 35 40" windowed="30 35 40 45 50"
        else plain="10 20 30 35 40" windowed="30 35 40"; fi
        failed=()
        one() {  # <model> <bench> <budget or dense> [window]
            local out args
            if [ $3 = dense ]; then out=out/$1/dense/$2.json args=(--method dense)
            else out=out/$1/$method/$2_$3${4:+_window}.json args=(--method $method --budget $3 ${4:+--window}); fi
            [ -e $out ] && { echo "skip $out (exists)"; return; }
            echo "== $out"
            launch --model $1 "${args[@]}" --bench $2 --out $out || { echo "FAILED: $out"; failed+=($out); }
        }
        for m in $models; do
            n=$(name $m); benches="ceval gsm8k humaneval"; [ $n = codellama7b ] && benches=humaneval
            for b in $benches; do
                one $n $b dense
                for p in $plain; do one $n $b $p; done
                for p in $windowed; do one $n $b $p window; done
            done
        done
        python summarize.py --results out --csv out/summary.csv
        [ ${#failed[@]} = 0 ] || { echo "${#failed[@]} run(s) failed; start again to retry them:"; printf '  %s\n' "${failed[@]}"; exit 1; }
        ;;
    *) echo "--method: vector, spatial, quant, checksparse or sparsify (or --ours)" >&2; exit 1 ;;
esac
