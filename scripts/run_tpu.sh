#!/usr/bin/env bash
# Run the benchmark on a TPU VM, step by step. Each step logs to logs/<step>.log; a failed step is recorded and the
# next one still runs.   nohup bash scripts/run_tpu.sh [steps...] > logs/run.log 2>&1 &
# Expects a venv at ~/venv with torch_tpu installed (see README).
cd "$(dirname "$0")/.."
. ~/venv/bin/activate
export HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
mkdir -p logs results
B=${BATCHES:-40}
BUDGET=${BUDGET:-600}
COMMON="--device tpu --batches $B --time-budget $BUDGET --repeats 2"
STEPS=${@:-smoke strict defer bf16}
for s in $STEPS; do
  case $s in
    smoke)  cmd="python -m bench.run $COMMON --batches 3 --repeats 1 --modes eager_bucket,compile_bucket --workloads W1 --tag smoke" ;;
    # every mode, Strict eager (the TorchTPU default); W3 first: it is the most dynamic workload
    strict) cmd="python -m bench.run $COMMON --eager strict --workloads W3,W1,W2,W4" ;;
    # DeferAndFuse only changes eager execution, so only the eager modes are repeated
    defer)  cmd="python -m bench.run $COMMON --eager defer --modes eager_exact,eager_bucket,dyncache_eager --workloads W3,W1 --tag defer" ;;
    # bf16: batches stay <= 128 rows (known TorchTPU bf16 issue at 256, see llm-steering-tpu); ours max out at 32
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
