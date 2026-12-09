#!/usr/bin/env bash
# CUDA validation for microtorch's device seam — run on Colab (T4 is fine),
# never locally. Usage in a Colab cell:
#
#   !git clone https://github.com/JohnnyTeutonic/paperkiln.git
#   # transformer_cpp must sit next to microtorch (same layout as the repo):
#   !git clone <transformer_cpp remote> transformer_cpp
#   !bash microtorch/tools/colab_cuda_validate.sh
#
# Pass --devcheck for a separate build and the additional materialization checks.
#
# Pass = the SAME gradcheck suite that gates the CPU path passes with
# device::matmul dispatching to CudaMatrix::matmul. That is the whole
# contract: numerics agree with the finite-difference oracle on GPU.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

devcheck=OFF
build="$ROOT/build_cuda"
if [[ $# -eq 1 && $1 == --devcheck ]]; then
    devcheck=ON
    build="$ROOT/build_cuda_devcheck"
elif [[ $# -ne 0 ]]; then
    echo "Usage: $0 [--devcheck]" >&2
    exit 2
fi

echo "== 1/3 configure (MICROTORCH_CUDA=ON, MICROTORCH_DEVCHECK=$devcheck) =="
mkdir -p "$build" && cd "$build"
cmake .. -DCMAKE_BUILD_TYPE=Release -DMICROTORCH_CUDA=ON -DMICROTORCH_DEVCHECK="$devcheck"

echo "== 2/3 build =="
make microtorch test_gradcheck test_nn test_lora_quant test_resident_parity \
     test_step_residency test_cuda_ops test_recursion test_mor test_state_tokens test_llama_attnres test_mixed_precision \
     test_pooled_gemm test_gpt2_device test_thirdparty_ops test_fused_head test_score_batch -j"$(nproc)"

if [[ "$devcheck" == ON ]]; then
    materialization_tests=(
        test_devcheck_host_read test_fallback_materialization test_layernorm_materialization
        test_add_bias_materialization test_host_helper_gate optimizer_host_fixed
        gemm_fallback_fixed legacy_matmul_fixed test_studio_grpo_materialization
        test_selective_scan_cuda test_embedding_fallback
    )
    make "${materialization_tests[@]}" test_device_rope -j"$(nproc)"
    git -C "$ROOT" rev-parse HEAD
    (cd "$ROOT" && sha256sum CMakeLists.txt include/microtorch/coherence.hpp src/cuda_resident.cu)
    # The first test rejects CPU fallback and a build without DEVCHECK before the main suite.
    for test in "${materialization_tests[@]}"; do
        "./$test" --require-cuda
    done
    MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 ./test_device_rope
fi

echo "== 3/3 run gradchecks on CUDA =="
# device::set(CUDA) is process-wide; MICROTORCH_DEVICE=cuda is read by the
# test mains when present (CPU remains the default everywhere else).
MICROTORCH_DEVICE=cuda ./test_gradcheck
MICROTORCH_DEVICE=cuda ./test_nn
MICROTORCH_DEVICE=cuda ./test_lora_quant
# Phase B1 gate (docs/CUDA_PHASE_B.md): residency parity incl. the
# mutate->invalidate->re-resident contract leg.
MICROTORCH_DEVICE=cuda ./test_resident_parity
# Phase B2.0 gate (docs/CUDA_PHASE_B2.md): training pin + staleness probe
# (sets its own device internally; legs 2-3 activate on CUDA builds).
./test_step_residency
# Phase B2.1a gate (docs/CUDA_PHASE_B2.md section 4): the device op set --
# kernel parity vs the CPU formulas + composed-tape parity OFF vs ON.
# Leg 9 (24 Oct 2026) is the SFT loss: masked cross-entropy on the device
# vs the host op, kept-row gradient bitwise vs device cross_entropy, the
# all-ones mask bitwise vs cross_entropy, and matmul -> masked CE under
# deferral with the logits still device-only after the loss.
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 ./test_cuda_ops
# The FULL suites again with the op set live: same FD oracle, ops on GPU.
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 ./test_gradcheck
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 ./test_nn
# Phase B2.1b gate: deferred downloads. test_cuda_ops leg 3 covers the
# staleness contract; the full suites then rerun with deferral live --
# step-windowed paths defer, everything else must be untouched.
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 MICROTORCH_STEP_RESIDENCY=1   MICROTORCH_DEFER_DOWNLOADS=1 ./test_cuda_ops
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 MICROTORCH_STEP_RESIDENCY=1   MICROTORCH_DEFER_DOWNLOADS=1 ./test_step_residency
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 MICROTORCH_STEP_RESIDENCY=1   MICROTORCH_DEFER_DOWNLOADS=1 ./test_gradcheck
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 MICROTORCH_STEP_RESIDENCY=1   MICROTORCH_DEFER_DOWNLOADS=1 ./test_nn
# Tied-block recursion: gradcheck, tied vs untied, and training steps with the
# op set, step residency and deferred downloads against the host path.
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 ./test_recursion
# Mixture-of-Recursions (schedule mor): routing, causality, gradcheck, and the
# training-step comparison (first micro-batch depths identical on both paths).
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 ./test_mor
# Phase A GEMMs through the device pool (25 Oct 2026; device_cache.hpp
# pooled_matmul): bitwise against transformer_core's cuda::matmul on score
# shapes and every transpose flag, nothing live and at most MICROTORCH_POOL_MB
# cached after 300 row counts, and a MoR model scored one sequence per call
# (as mtstudio score: NoGrad, no step window) on the device vs the CPU, with
# and without the op set.
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 ./test_pooled_gemm
MICROTORCH_DEVICE=cuda ./test_pooled_gemm
# Attention residuals on the llama block (llama_attnres): the depth_attend
# kernels against the host loop at d 320 / 33 sources, and training steps with
# the op set, step residency and deferred downloads against the host path.
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 ./test_llama_attnres
# Per-turn state tokens (turn_state mask, IR_SPEC_DRAFT section 1): the device
# turn_state softmax kernel against the host loops (forward and backward), the
# gradchecks and prefill = decode with the op set live, the KV cache with and
# without eviction, and training steps with the op set, step residency and
# deferred downloads against the host path.
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 ./test_state_tokens
# Mixed precision and flash attention (24 Oct 2026; train.precision bf16,
# train.attention_kernel flash): the device BF16 GEMM (cublasGemmEx) against
# the host emulation (1e-5), the device flash kernels against the host flash
# loops and the tiled path on every mask (y 2e-6, dqkv 1e-5), FD gradchecks of
# the flash op on the device, and device training runs (step residency +
# deferred downloads) against the host: FP32 rerun bitwise, flash vs tiled 1e-4,
# BF16 vs FP32 2e-2, device vs host 1e-4 (BF16 5e-3). Then without the op set
# (the Phase A emulation and the host flash loops on a CUDA build).
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 ./test_mixed_precision
MICROTORCH_DEVICE=cuda ./test_mixed_precision
# The gpt2 family under deferred downloads (defect D1, 25 Oct 2026) and NoGrad forwards in a step
# window (mtstudio's device SFT evaluation): eval forwards in a window vs outside on ParityLM exact,
# swa, kimi, srd, flex and llama (loss 1e-6, logits 1e-5, no value-cache entry left stale), then
# training steps under deferral vs the host. glibc's checks turn a write into freed memory (D1's
# symptom) into an abort.
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 MALLOC_CHECK_=3 MALLOC_PERTURB_=85 ./test_gpt2_device
# The third-party ops (26 Oct 2026): RoPE with NEOX pairs and partial rotary, repeat_heads and
# rmsnorm_group through their device kernels (RoPE and repeat_heads bit for bit against the host
# loops, rmsnorm_group as rmsnorm), gradchecks and the llama block with the options; Mamba-1 on the host.
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 ./test_thirdparty_ops
# The fused LM head + cross-entropy (26 Oct 2026; train.fused_head, ops::linear_cross_entropy): the host
# legs, then devops::linear_ce against the unfused device path. Inside step windows with the tiled GEMM
# every output bit for bit (chunks of 32, all rows and the default; chunks of 7 up to the sign of zero),
# write-through and BF16 to rounding, pool memory flat over 60 fused steps. Again under cuBLAS (the
# production GEMM): float rounding.
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 ./test_fused_head
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 MICROTORCH_CUBLAS=1 ./test_fused_head
# Packed scoring (28 Oct 2026; mtstudio score --batch-tokens, nn::Llama::forward_packed_hidden): the host legs,
# then several sequences packed in a step window against each packed alone, bit for bit with the tiled GEMM,
# and against forward() written through (the unbatched scorer's kernels) to float rounding; again under cuBLAS.
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 MICROTORCH_STEP_RESIDENCY=1 MICROTORCH_DEFER_DOWNLOADS=1 ./test_score_batch
MICROTORCH_DEVICE=cuda MICROTORCH_DEVICE_OPS=1 MICROTORCH_STEP_RESIDENCY=1 MICROTORCH_DEFER_DOWNLOADS=1 MICROTORCH_CUBLAS=1 ./test_score_batch
echo "CUDA validation PASSED (Phase A + B1 + B2.0 + B2.1a op set + B2.1b deferred downloads + masked CE + bf16/flash + pooled Phase A GEMM + gpt2 family under deferral + third-party ops + fused head + packed scoring)"
