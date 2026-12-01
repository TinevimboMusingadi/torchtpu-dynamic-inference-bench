#!/usr/bin/env bash
# Same benchmark on one CUDA GPU.   nohup bash scripts/run_gpu.sh [steps...] > logs/run.log 2>&1 &
# Expects a venv at ~/venv with a CUDA build of torch (see README).
cd "$(dirname "$0")/.."
. ~/venv/bin/activate
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
mkdir -p logs results
B=${BATCHES:-40}
BUDGET=${BUDGET:-600}
COMMON="--device cuda --resume --batches $B --time-budget $BUDGET --repeats 2"
STEPS=${@:-smoke all graphs bf16}
for s in $STEPS; do
  case $s in
    smoke)  cmd="python -m bench.run $COMMON --batches 3 --repeats 1 --modes eager_bucket,compile_bucket --workloads W1 --tag smoke" ;;
    # every mode; compile backend inductor
    all)    cmd="python -m bench.run $COMMON --workloads W3,W1,W2,W4" ;;
    # the strongest static-shape GPU setup: inductor + CUDA graphs
    graphs) cmd="python -m bench.run $COMMON --modes compile_bucket --compile-mode reduce-overhead --workloads W3,W1,W2,W4 --tag cudagraphs" ;;
    bf16)   cmd="python -m bench.run $COMMON --dtype bfloat16 --modes eager_bucket,compile_bucket,dyncache_compile_none --workloads W3,W1 --tag bf16" ;;
    *) echo "unknown step $s"; continue ;;
  esac
  echo "STEP_START $s $(date +%T) :: $cmd"
  start=$(date +%s)
  if $cmd > logs/$s.log 2>&1; then status=OK; else status=FAIL; fi
  echo "STEP_END $s $status $(( $(date +%s) - start ))s"
  grep "^\[bench\]" logs/$s.log | tail -40
  [ $status = FAIL ] && tail -20 logs/$s.log
done
echo ALL_DONE
