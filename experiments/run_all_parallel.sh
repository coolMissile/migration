#!/bin/bash
# Run ALL experiments in FULL PARALLEL
# Skip already completed experiments

cd "$(dirname "$0")/.."
source venv/bin/activate

echo "=========================================="
echo "FULL PARALLEL EXPERIMENT RUNNER"
echo "All incomplete experiments run simultaneously!"
echo "Started: $(date)"
echo "=========================================="

PIDS=()

# Function to check if experiment is done
is_done() {
    local log_file=$1
    if [ -f "$log_file" ]; then
        grep -q "FINAL\|Exit code: 0" "$log_file" 2>/dev/null && return 0
    fi
    return 1
}

# Function to run baseline
run_baseline() {
    local model=$1
    local problem=$2
    local log_dir="results/v6_${model}"
    local log_file="${log_dir}/${problem}_baseline.log"
    
    mkdir -p "$log_dir"
    
    if is_done "$log_file"; then
        echo "[SKIP] $model $problem baseline (already done)"
        return
    fi
    
    echo "[START] $model $problem baseline"
    EOH_LLM_MODEL="$model" python -m progressive_eoh.runner_primitive \
        --problem "$problem" \
        --n-pop 15 \
        --pop-size 8 \
        --output-dir "${log_dir}/${problem}_baseline" \
        > "$log_file" 2>&1 &
    PIDS+=($!)
}

# Function to run progressive
run_progressive() {
    local model=$1
    local problem=$2
    local log_dir="results/v6_${model}"
    local log_file="${log_dir}/${problem}_progressive.log"
    
    mkdir -p "$log_dir"
    
    if is_done "$log_file"; then
        echo "[SKIP] $model $problem progressive (already done)"
        return
    fi
    
    echo "[START] $model $problem progressive"
    EOH_LLM_MODEL="$model" python -m progressive_eoh.runner_primitive_progressive \
        --problem "$problem" \
        --pop-size 8 \
        --phase1-gens 5 \
        --phase2-gens 5 \
        --phase3-gens 15 \
        --output-dir "${log_dir}/${problem}_progressive" \
        > "$log_file" 2>&1 &
    PIDS+=($!)
}

echo ""
echo "Launching all experiments..."
echo ""

# Launch ALL experiments for ALL models
for model in "gpt-3.5-turbo" "deepseek-v3" "qwen-max-2025-01-25" "gpt-4o-mini"; do
    echo "=== $model ==="
    for problem in bpp tsp fssp cvrp; do
        run_baseline "$model" "$problem"
        run_progressive "$model" "$problem"
    done
    echo ""
done

echo "=========================================="
echo "Total experiments launched: ${#PIDS[@]}"
echo "PIDs: ${PIDS[*]}"
echo "=========================================="
echo ""
echo "Waiting for all to complete..."

# Wait for all
wait "${PIDS[@]}"

echo ""
echo "=========================================="
echo "ALL EXPERIMENTS COMPLETED!"
echo "Finished: $(date)"
echo "=========================================="

