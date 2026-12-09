# microtorch â€” autograd tape + nn API over transformer_core's primitives.
#
# The seam docs/DESIGN.md section 1 proposed: consume transformer_cpp via
# add_subdirectory and link the existing transformer_core STATIC target.
# EXCLUDE_FROM_ALL so only transformer_core is built (as a dependency),
# not that repo's executables. CUDA stays off here: phase 1a is CPU-first
# per docs/history/PHASE0_KERNEL_AUDIT.md section 6.
cmake_minimum_required(VERSION 3.18)
project(microtorch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# CUDA support (docs/DESIGN.md section 8.2). OFF by default: the local machine
# never builds or runs CUDA (validated on Colab). ON: transformer_cpp's
# CUDA_ENABLED kernel tree is compiled and device::matmul can dispatch to
# CudaMatrix::matmul after device::set(Device::CUDA).
option(MICROTORCH_CUDA "Route device::matmul through transformer_core CUDA kernels" OFF)
if(MICROTORCH_CUDA)
    set(CUDA_ENABLED ON CACHE BOOL "transformer_cpp CUDA kernels" FORCE)
endif()

# transformer_core source resolution. The VENDORED copy in
# third_party/transformer_cpp is canonical: paperkiln's additions to
# transformer_core (the uninitialised Matrix constructor, the GGUF int32
# array writer, the GEMM changes) land there first, and a sibling
# coalfire.cpp or transformer_cpp checkout can lag it. A configure that
# preferred a lagging sibling failed in src/gguf.cpp (25 Oct 2026), so the
# sibling is used only when asked for:
#   -DMICROTORCH_TCPP_DIR=<path>    any transformer_core tree
#   -DMICROTORCH_TCPP_SIBLING=ON    ../coalfire.cpp, else ../transformer_cpp
option(MICROTORCH_TCPP_SIBLING "Build transformer_core from a sibling checkout, not third_party/" OFF)
if(MICROTORCH_TCPP_DIR)
    if(NOT EXISTS ${MICROTORCH_TCPP_DIR}/CMakeLists.txt)
        message(FATAL_ERROR "MICROTORCH_TCPP_DIR=${MICROTORCH_TCPP_DIR} has no CMakeLists.txt")
    endif()
elseif(MICROTORCH_TCPP_SIBLING)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../coalfire.cpp/CMakeLists.txt)
        set(MICROTORCH_TCPP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../coalfire.cpp)
    elseif(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../transformer_cpp/CMakeLists.txt)
        set(MICROTORCH_TCPP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../transformer_cpp)
    else()
        message(FATAL_ERROR "MICROTORCH_TCPP_SIBLING=ON but no ../coalfire.cpp or ../transformer_cpp")
    endif()
    message(WARNING "Building transformer_core from the SIBLING ${MICROTORCH_TCPP_DIR}; "
                    "it may lag the vendored third_party/transformer_cpp")
elseif(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/transformer_cpp/CMakeLists.txt)
    set(MICROTORCH_TCPP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/transformer_cpp)
else()
    message(FATAL_ERROR "third_party/transformer_cpp is missing (pass -DMICROTORCH_TCPP_DIR=<path> "
                        "or -DMICROTORCH_TCPP_SIBLING=ON)")
endif()
message(STATUS "transformer_core from: ${MICROTORCH_TCPP_DIR}")
add_subdirectory(${MICROTORCH_TCPP_DIR}
                 ${CMAKE_BINARY_DIR}/transformer_cpp EXCLUDE_FROM_ALL)

# IR_SPEC.md section 4.1 (Q15): paperkiln's own translation units never
# contract a * b + c into a fused multiply-add, whatever -march a build adds
# (arm64, -march=native, the x86-64-v3 wheels), so the specification's EXACT
# statements hold on every build. Added after transformer_core's directory,
# so the vendored core keeps its own flags (-ffast-math: ROUNDING, IR_SPEC.md
# Appendix A). C++ only: nvcc's device code keeps --fmad=true (the CUDA paths
# are ROUNDING). MSVC's default /fp:precise does not contract (no /fp:contract
# or /fp:fast is passed to paperkiln's targets).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()

# The core keeps -ffast-math, but not glibc's vector maths: under __FAST_MATH__
# glibc declares libmvec variants of expf, logf and the like, and GCC 15
# vectorises some core loops into them. Their results differ from the scalar
# calls, so one loop rounds differently depending on its length at the call
# site, and paperkiln's EXACT path comparisons (step_residency, fused_head,
# llama_attnres, recursion, mor) fail. Undefining the macro drops only those
# declarations; every fast-math code-generation flag stays.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(transformer_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-U__FAST_MATH__>)
endif()

add_library(microtorch STATIC
    src/autograd.cpp
    src/ops.cpp
    src/expr.cpp
    src/recurrence.cpp
    src/nn.cpp
    src/device.cpp
    src/device_cache.cpp
    src/safetensors.cpp
    src/gguf.cpp
    src/quant.cpp
    src/ir.cpp
    src/llama.cpp
    src/llama_attnres.cpp
    src/depth_attend.cpp
    src/moe.cpp
    src/kimi_linear.cpp
    src/srd.cpp
    src/cerebellum.cpp
    src/mamba.cpp
    src/posttrain/verifier.cpp
)
target_include_directories(microtorch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
option(MICROTORCH_DEVCHECK "Assert materialization at audited host-read boundaries" OFF)
if(MICROTORCH_DEVCHECK)
    target_compile_definitions(microtorch PUBLIC MICROTORCH_DEVCHECK)
endif()
# nlohmann_json is PUBLIC: module headers declare their IR export
# (microtorch/ir.hpp) through <nlohmann/json_fwd.hpp>.
target_link_libraries(microtorch PUBLIC transformer_core nlohmann_json::nlohmann_json)
if(MICROTORCH_CUDA)
    # USE_CUDA/CUDA_AVAILABLE mirror transformer_cpp's own compile defs
    # (its add_compile_definitions is directory-scoped and does not reach
    # microtorch's translation units).
    target_compile_definitions(microtorch PUBLIC MICROTORCH_CUDA USE_CUDA CUDA_AVAILABLE)
    # Phase B1 residency (docs/CUDA_PHASE_B.md): microtorch-owned CUDA TU.
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    target_sources(microtorch PRIVATE src/cuda_resident.cu)
    # Phase B2.1a op set (docs/CUDA_PHASE_B2.md section 4): same TU rules.
    target_sources(microtorch PRIVATE src/cuda_ops.cu)
    # ops::depth_attend's kernels (llama_attnres; its own TU, the same seam).
    target_sources(microtorch PRIVATE src/cuda_depth_attend.cu)
    # Flash attention (ops::attention_heads* with attention_kernel Flash; 24 Oct 2026).
    target_sources(microtorch PRIVATE src/cuda_flash.cu)
    # Training GEMMs may run as cublasSgemm (MICROTORCH_CUBLAS=1), 18 Oct 2026.
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(microtorch PRIVATE CUDA::cublas)
endif()

enable_testing()
add_executable(test_gradcheck tests/test_gradcheck.cpp)
target_link_libraries(test_gradcheck PRIVATE microtorch)
add_test(NAME gradcheck COMMAND test_gradcheck)

add_executable(test_nn tests/test_nn.cpp)
target_link_libraries(test_nn PRIVATE microtorch)

add_executable(test_resident_parity tests/test_resident_parity.cpp)
target_link_libraries(test_resident_parity PRIVATE microtorch)

add_executable(test_step_residency tests/test_step_residency.cpp)
target_link_libraries(test_step_residency PRIVATE microtorch)

# B2 adoption-gate benchmark (a measurement, not a test â€” no add_test).
add_executable(bench_b2 tools/bench_b2.cpp)
target_link_libraries(bench_b2 PRIVATE microtorch)

add_executable(test_cuda_ops tests/test_cuda_ops.cpp)
target_link_libraries(test_cuda_ops PRIVATE microtorch)
add_test(NAME step_residency COMMAND test_step_residency)

add_executable(test_highway tests/test_highway.cpp)
target_link_libraries(test_highway PRIVATE microtorch)
add_test(NAME highway COMMAND test_highway)

add_executable(test_deep_swa tests/test_deep_swa.cpp)
target_link_libraries(test_deep_swa PRIVATE microtorch)
add_test(NAME deep_swa COMMAND test_deep_swa)

# Third-party ops in training (GQA, NEOX/partial RoPE, per-head RMSNorm, Mamba-1's conv and scan).
add_executable(test_mamba1_composed tests/test_mamba1_composed.cpp)
target_link_libraries(test_mamba1_composed PRIVATE microtorch)

add_executable(test_thirdparty_ops tests/test_thirdparty_ops.cpp)
target_link_libraries(test_thirdparty_ops PRIVATE microtorch)
add_test(NAME thirdparty_ops COMMAND test_thirdparty_ops)
# The fused LM head + cross-entropy (ops::linear_cross_entropy, 26 Oct 2026).
add_executable(test_fused_head tests/test_fused_head.cpp)
target_link_libraries(test_fused_head PRIVATE microtorch)
add_test(NAME fused_head COMMAND test_fused_head)
# Packed scoring (mtstudio score --batch-tokens; nn::Llama::forward_packed_hidden, 28 Oct 2026).
add_executable(test_score_batch tests/test_score_batch.cpp)
target_link_libraries(test_score_batch PRIVATE microtorch)
add_test(NAME score_batch COMMAND test_score_batch)
add_test(NAME nn COMMAND test_nn)

add_executable(test_kimi_linear tests/test_kimi_linear.cpp)
target_link_libraries(test_kimi_linear PRIVATE microtorch)
add_test(NAME kimi_linear COMMAND test_kimi_linear)

add_executable(test_cerebellum tests/test_cerebellum.cpp)
target_link_libraries(test_cerebellum PRIVATE microtorch)
add_test(NAME cerebellum COMMAND test_cerebellum)

add_executable(test_mamba tests/test_mamba.cpp)
target_link_libraries(test_mamba PRIVATE microtorch)
add_test(NAME mamba COMMAND test_mamba)

add_executable(test_train_utils tests/test_train_utils.cpp)
target_link_libraries(test_train_utils PRIVATE microtorch)
add_test(NAME train_utils COMMAND test_train_utils)

add_executable(test_gguf_export tests/test_gguf_export.cpp)
target_link_libraries(test_gguf_export PRIVATE microtorch)
add_test(NAME gguf_export COMMAND test_gguf_export)
# Q8_0 GGUF export: block quantiser vectors + tiny exports parsed back.
add_executable(test_gguf_q8 tests/test_gguf_q8.cpp)
target_link_libraries(test_gguf_q8 PRIVATE microtorch)
add_test(NAME gguf_q8 COMMAND test_gguf_q8)

add_executable(test_gguf_q4 tests/test_gguf_q4.cpp)
target_link_libraries(test_gguf_q4 PRIVATE microtorch)
add_test(NAME gguf_q4 COMMAND test_gguf_q4)
# Every export_gguf_* variant against its recorded SHA-256 (the shared byte writer, ROADMAP C3).
add_executable(test_gguf_byte_identity tests/test_gguf_byte_identity.cpp)
target_link_libraries(test_gguf_byte_identity PRIVATE microtorch)
add_test(NAME gguf_byte_identity COMMAND test_gguf_byte_identity)

add_executable(test_attention_blocked tests/test_attention_blocked.cpp)
target_link_libraries(test_attention_blocked PRIVATE microtorch)
add_test(NAME attention_blocked COMMAND test_attention_blocked)

add_executable(test_device_rope tests/test_device_rope.cpp)
target_link_libraries(test_device_rope PRIVATE microtorch)
add_test(NAME device_rope COMMAND test_device_rope)

add_executable(test_posttrain_losses tests/test_posttrain_losses.cpp)
target_link_libraries(test_posttrain_losses PRIVATE microtorch)
add_test(NAME posttrain_losses COMMAND test_posttrain_losses)

add_executable(test_verifier tests/test_verifier.cpp)
target_link_libraries(test_verifier PRIVATE microtorch)
add_test(NAME verifier COMMAND test_verifier)

add_executable(test_lora_quant tests/test_lora_quant.cpp)
target_link_libraries(test_lora_quant PRIVATE microtorch)
add_test(NAME lora_quant COMMAND test_lora_quant)
add_executable(test_bitlinear tests/test_bitlinear.cpp)
target_link_libraries(test_bitlinear PRIVATE microtorch)
add_test(NAME bitlinear COMMAND test_bitlinear)

add_executable(test_llama tests/test_llama.cpp)
target_link_libraries(test_llama PRIVATE microtorch)
add_test(NAME llama COMMAND test_llama)
add_executable(test_llama_attnres tests/test_llama_attnres.cpp)
target_link_libraries(test_llama_attnres PRIVATE microtorch)
add_test(NAME llama_attnres COMMAND test_llama_attnres)

add_executable(test_recursion tests/test_recursion.cpp)
target_link_libraries(test_recursion PRIVATE microtorch)
add_test(NAME recursion COMMAND test_recursion)
add_executable(test_mor tests/test_mor.cpp)
target_link_libraries(test_mor PRIVATE microtorch)
add_test(NAME mor COMMAND test_mor)
add_executable(test_pooled_gemm tests/test_pooled_gemm.cpp)
target_link_libraries(test_pooled_gemm PRIVATE microtorch)
add_test(NAME pooled_gemm COMMAND test_pooled_gemm)
add_executable(test_kv_cache tests/test_kv_cache.cpp)
target_link_libraries(test_kv_cache PRIVATE microtorch)
add_test(NAME kv_cache COMMAND test_kv_cache)
add_executable(test_state_tokens tests/test_state_tokens.cpp)
target_link_libraries(test_state_tokens PRIVATE microtorch)
add_test(NAME state_tokens COMMAND test_state_tokens)
add_executable(test_chat_template tests/test_chat_template.cpp)
target_link_libraries(test_chat_template PRIVATE nlohmann_json::nlohmann_json)
target_include_directories(test_chat_template PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME chat_template COMMAND test_chat_template ${CMAKE_CURRENT_SOURCE_DIR}/tests/chat_template_cases.json)
add_executable(test_mixed_precision tests/test_mixed_precision.cpp)
target_link_libraries(test_mixed_precision PRIVATE microtorch)
add_test(NAME mixed_precision COMMAND test_mixed_precision)
add_executable(test_moe tests/test_moe.cpp)
target_link_libraries(test_moe PRIVATE microtorch)
add_test(NAME moe COMMAND test_moe)
add_executable(test_moe_device tests/test_moe_device.cpp)
target_link_libraries(test_moe_device PRIVATE microtorch)
add_test(NAME moe_device COMMAND test_moe_device)
add_executable(test_rope_heads tests/test_rope_heads.cpp)
target_link_libraries(test_rope_heads PRIVATE microtorch)
add_test(NAME rope_heads COMMAND test_rope_heads)

add_executable(test_batching tests/test_batching.cpp)
target_link_libraries(test_batching PRIVATE microtorch)
add_test(NAME batching COMMAND test_batching)

add_executable(test_checkpointing tests/test_checkpointing.cpp)
target_link_libraries(test_checkpointing PRIVATE microtorch)
add_test(NAME checkpointing COMMAND test_checkpointing)

add_executable(test_muon tests/test_muon.cpp)
target_link_libraries(test_muon PRIVATE microtorch)
add_test(NAME muon COMMAND test_muon)

add_executable(test_inplace tests/test_inplace.cpp)
target_link_libraries(test_inplace PRIVATE microtorch)
add_test(NAME inplace COMMAND test_inplace)

add_executable(test_flex tests/test_flex.cpp)
target_link_libraries(test_flex PRIVATE microtorch)
add_test(NAME flex COMMAND test_flex)

# Shaw-style relative positions (ops::shaw_attention; keramos IR_SPEC 5.15 relative_kv).
add_executable(test_shaw_attention tests/test_shaw_attention.cpp)
target_link_libraries(test_shaw_attention PRIVATE microtorch)
add_test(NAME shaw_attention COMMAND test_shaw_attention)

# The gpt2 family under deferred downloads (defect D1) and NoGrad forwards in
# a step window (the device SFT evaluation); host vs host on a CPU build.
add_executable(test_gpt2_device tests/test_gpt2_device.cpp)
target_link_libraries(test_gpt2_device PRIVATE microtorch)
add_test(NAME gpt2_device COMMAND test_gpt2_device)

# Runtime-defined ops (the IR's expr op): parser, primitives, gradients, a
# flex run with an expr activation. expr_eval is the CLI spec/tests/test_ir_expr.py
# compares against the numpy reference (spec/tools/ir_expr.py).
add_executable(test_expr tests/test_expr.cpp)
target_link_libraries(test_expr PRIVATE microtorch)
add_test(NAME expr COMMAND test_expr)
add_executable(expr_eval tools/expr_eval.cpp)
target_link_libraries(expr_eval PRIVATE microtorch nlohmann_json::nlohmann_json)

# The IR's recurrence op (spec/IR_SPEC.md 6.10): bit equality with the hand-written
# kimi and ssm_scan ops, prefill = decode, FD gradchecks, refusals. ir_eval answers the
# conformance suite's node-level requests (digest, recurrence nodes and their gradients)
# for tools/ir_conformance_mtstudio.py (mtstudio's adapter); test_ir_digest checks the digest vectors.
add_executable(test_recurrence_op tests/test_recurrence_op.cpp)
target_link_libraries(test_recurrence_op PRIVATE microtorch)
add_test(NAME recurrence_op COMMAND test_recurrence_op)
add_executable(ir_eval tools/ir_eval.cpp)
target_link_libraries(ir_eval PRIVATE microtorch nlohmann_json::nlohmann_json)
add_executable(test_ir_digest tests/test_ir_digest.cpp)
target_link_libraries(test_ir_digest PRIVATE microtorch nlohmann_json::nlohmann_json)
add_test(NAME ir_digest COMMAND test_ir_digest ${CMAKE_CURRENT_SOURCE_DIR}/spec/conformance/digest/vectors.json)

add_executable(test_swa tests/test_swa.cpp)
target_link_libraries(test_swa PRIVATE microtorch)
add_test(NAME swa COMMAND test_swa)

add_executable(test_attn_res tests/test_attn_res.cpp)
target_link_libraries(test_attn_res PRIVATE microtorch)
add_test(NAME attn_res COMMAND test_attn_res)

add_executable(test_srd tests/test_srd.cpp)
target_link_libraries(test_srd PRIVATE microtorch)
add_test(NAME srd COMMAND test_srd)

# Phase-1c success test; needs a checkpoint + reference on disk, so it is a
# tool rather than a registered test (tools/make_gpt2_reference.py builds
# the reference).
add_executable(gpt2_parity tools/gpt2_parity.cpp)
target_link_libraries(gpt2_parity PRIVATE microtorch nlohmann_json::nlohmann_json)

# C2 (docs/ECOSYSTEM.md): paperkiln's leg of the coalfire cross-engine logit pin
add_executable(c2_parity tools/c2_parity.cpp)
target_link_libraries(c2_parity PRIVATE microtorch nlohmann_json::nlohmann_json)

# Phase-2b Llama-family test: load Qwen 2B safetensors and verify RMSNorm + RoPE
# work end-to-end. Needs a checkpoint on disk (downloaded separately).
add_executable(qwen_parity tools/qwen_parity.cpp)
target_link_libraries(qwen_parity PRIVATE microtorch nlohmann_json::nlohmann_json)

# Phase 3a: Benchmark Kimi Linear vs standard attention
add_executable(benchmark_attention tools/benchmark_attention.cpp)
target_link_libraries(benchmark_attention PRIVATE microtorch)

# Phase 3c: Benchmark Mamba vs Kimi vs standard attention
add_executable(benchmark_mamba tools/benchmark_mamba.cpp)
target_link_libraries(benchmark_mamba PRIVATE microtorch)

# Phase 3 Integration: Unified test of all three mechanisms
add_executable(phase3_integration tools/phase3_integration_test.cpp)
target_link_libraries(phase3_integration PRIVATE microtorch)

# Semantic E2E: trained GGUF -> state_dict -> re-export (gguf + safetensors);
# tinyllama.cpp generation parity between original and re-export is the gate.
add_executable(gguf_roundtrip tools/gguf_roundtrip.cpp)
target_link_libraries(gguf_roundtrip PRIVATE microtorch)

# ember.cpp TTFT timing subject: seeded random weights at a chosen shape.
add_executable(make_timing_gguf tools/make_timing_gguf.cpp)
target_link_libraries(make_timing_gguf PRIVATE microtorch)

# SRD graduation gate: TinyStories training parity, 4 lanes
# (exact / kimi / srd / srd-falsifier) on identical batches.
add_executable(srd_parity tools/srd_parity.cpp)
target_link_libraries(srd_parity PRIVATE microtorch)

# SRD needle-in-haystack: synthetic associative recall, the retrieval-
# structured eval the T=256 regime negative pointed to.
add_executable(srd_needle tools/srd_needle.cpp)
target_link_libraries(srd_needle PRIVATE microtorch)

# M1 (docs/STUDIO_PLAN.md): the run-spec driver. One JSON describes the
# lifecycle; the driver executes it and emits the JSONL event stream.
add_executable(bpe_encode tools/bpe_encode.cpp)
target_include_directories(bpe_encode PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_executable(llama3_encode tools/llama3_encode.cpp)
target_include_directories(llama3_encode PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(posttrain_verify tools/posttrain_verify.cpp)
target_link_libraries(posttrain_verify PRIVATE microtorch nlohmann_json::nlohmann_json)

add_executable(mtstudio tools/mtstudio.cpp)
target_link_libraries(mtstudio PRIVATE microtorch nlohmann_json::nlohmann_json)
# HTTP for `serve` and `chat`: cpp-httplib, vendored single header
# (third_party/httplib, MIT, tag v0.59.0 from
# raw.githubusercontent.com/yhirose/cpp-httplib/v0.59.0/httplib.h). No
# Boost, no OpenSSL (plain http on localhost); threads, plus winsock on
# Windows.
find_package(Threads REQUIRED)
target_include_directories(mtstudio PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/httplib)
target_link_libraries(mtstudio PRIVATE Threads::Threads)
if(WIN32)
    target_link_libraries(mtstudio PRIVATE ws2_32)
endif()
# The chat page is compiled into the binary (a byte array generated from
# studio/chat.html at configure time), so `mtstudio chat` serves it from
# any working directory. Editing the page re-runs configure on the next
# build.
set(MTSTUDIO_CHAT_HTML ${CMAKE_CURRENT_SOURCE_DIR}/studio/chat.html)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${MTSTUDIO_CHAT_HTML})
file(READ ${MTSTUDIO_CHAT_HTML} MTSTUDIO_CHAT_HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," MTSTUDIO_CHAT_BYTES "${MTSTUDIO_CHAT_HEX}")
file(WRITE ${CMAKE_BINARY_DIR}/generated/mtstudio_chat_html.hpp
     "#pragma once\n// Generated from studio/chat.html by CMakeLists.txt; do not edit.\n"
     "#include <cstddef>\n"
     "static const unsigned char kChatHtml[] = {${MTSTUDIO_CHAT_BYTES}};\n"
     "static const size_t kChatHtmlSize = sizeof(kChatHtml);\n")
target_include_directories(mtstudio PRIVATE ${CMAKE_BINARY_DIR}/generated)

# Debug host-read boundaries: CPU predicate/macro checks and real CUDA negatives.
add_executable(test_devcheck_host_read tests/test_devcheck_host_read.cpp)
target_link_libraries(test_devcheck_host_read PRIVATE microtorch)
add_test(NAME devcheck_host_read COMMAND test_devcheck_host_read)
# This target deliberately does not inherit microtorch's PUBLIC debug definition.
add_executable(test_devcheck_disabled tests/test_devcheck_disabled.cpp)
target_include_directories(test_devcheck_disabled PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${MICROTORCH_TCPP_DIR}/include)
add_test(NAME devcheck_disabled COMMAND test_devcheck_disabled)
# Host/device coherence bookkeeping (include/microtorch/coherence.hpp) against
# a fake device backend: the value-cache rules the CUDA build uses, on CPU.
add_executable(test_coherence tests/test_coherence.cpp)
target_include_directories(test_coherence PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME coherence COMMAND test_coherence)


# Word tokenizer pins: end-of-text as one token, legacy vocabs unchanged.
add_executable(test_word_tokenizer tests/test_word_tokenizer.cpp)
target_link_libraries(test_word_tokenizer PRIVATE microtorch)
add_test(NAME word_tokenizer COMMAND test_word_tokenizer)

# Python bindings (optional; requires Python dev headers). pybind11 is
# fetched at configure time so no vendored copy lives in-tree.
option(MICROTORCH_BUILD_PYTHON "Build the pybind11 Python module" OFF)
# Replace the core's -march=native with the x86-64-v3 baseline (AVX2 + FMA, which
# its matmul kernels already require). Wheels need it to run on other CPUs; the
# Valgrind CI job needs it because Valgrind cannot execute AVX-512.
option(MICROTORCH_PORTABLE_ARCH "Build transformer_core for x86-64-v3 instead of -march=native" OFF)
if((MICROTORCH_PORTABLE_ARCH OR MICROTORCH_BUILD_PYTHON)
   AND NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    get_target_property(_tc_opts transformer_core COMPILE_OPTIONS)
    list(REMOVE_ITEM _tc_opts -march=native)
    list(APPEND _tc_opts -march=x86-64-v3)
    set_target_properties(transformer_core PROPERTIES COMPILE_OPTIONS "${_tc_opts}")
endif()
if(MICROTORCH_BUILD_PYTHON)
    # The extension is a shared object, so the static libraries it links
    # must be position-independent.
    set_target_properties(microtorch transformer_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
    include(FetchContent)
    FetchContent_Declare(pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG        v2.13.6)
    FetchContent_MakeAvailable(pybind11)
    pybind11_add_module(_microtorch python/bindings.cpp)
    target_link_libraries(_microtorch PRIVATE microtorch)
    # scikit-build-core packs whatever is installed; the extension sits at
    # the wheel root beside the pure-python microtorch package.
    install(TARGETS _microtorch LIBRARY DESTINATION .)
endif()

# Channelwise ELU-mixer non-causal backward: independent dense64/FD, batched autograd.
add_executable(test_kimi_noncausal tests/test_kimi_noncausal.cpp)
target_link_libraries(test_kimi_noncausal PRIVATE microtorch)
add_test(NAME kimi_noncausal COMMAND test_kimi_noncausal)

add_executable(test_evaluation_probes_helpers tests/test_evaluation_probes_helpers.cpp)
target_link_libraries(test_evaluation_probes_helpers PRIVATE microtorch)
add_test(NAME evaluation_probes_helpers COMMAND test_evaluation_probes_helpers)
set_tests_properties(evaluation_probes_helpers PROPERTIES TIMEOUT 120)

# Shared parity model depth: preserve the historical two-block default.
add_executable(test_parity_depth tests/test_parity_depth.cpp)
target_link_libraries(test_parity_depth PRIVATE microtorch)
add_test(NAME parity_depth COMMAND test_parity_depth)

# Computed bias host materialization: CPU reference plus opt-in real CUDA regression.
add_executable(test_add_bias_materialization tests/test_add_bias_materialization.cpp)
target_link_libraries(test_add_bias_materialization PRIVATE microtorch)
add_test(NAME add_bias_materialization COMMAND test_add_bias_materialization)
add_executable(bench_layernorm_cpu tools/bench_layernorm_cpu.cpp)
target_link_libraries(bench_layernorm_cpu PRIVATE microtorch)

add_executable(test_layernorm_host tests/test_layernorm_host.cpp)
target_link_libraries(test_layernorm_host PRIVATE microtorch)
add_test(NAME layernorm_host COMMAND test_layernorm_host)
set_tests_properties(layernorm_host PROPERTIES TIMEOUT 120)

add_executable(test_conv1d_cuda tests/test_conv1d_cuda.cpp)
target_link_libraries(test_conv1d_cuda PRIVATE microtorch)
add_test(NAME conv1d_cuda_cpu COMMAND test_conv1d_cuda)
set_tests_properties(conv1d_cuda_cpu PROPERTIES TIMEOUT 120)
add_executable(test_layernorm_materialization tests/test_layernorm_materialization.cpp)
target_link_libraries(test_layernorm_materialization PRIVATE microtorch)
add_test(NAME layernorm_materialization COMMAND test_layernorm_materialization)
set_tests_properties(layernorm_materialization PROPERTIES TIMEOUT 120)

# Compile the real CLI helpers into an isolated materialization regression.
add_executable(test_studio_grpo_materialization tests/test_studio_grpo_materialization.cpp)
target_link_libraries(test_studio_grpo_materialization PRIVATE microtorch nlohmann_json::nlohmann_json Threads::Threads)
target_include_directories(test_studio_grpo_materialization PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/httplib ${CMAKE_BINARY_DIR}/generated)
# This test embeds the full CLI; avoid optimizing unrelated HTTP/training code.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(test_studio_grpo_materialization PRIVATE -O0 -g0)
endif()
if(WIN32)
    target_link_libraries(test_studio_grpo_materialization PRIVATE ws2_32)
endif()
add_test(NAME studio_grpo_materialization COMMAND test_studio_grpo_materialization)
set_tests_properties(studio_grpo_materialization PROPERTIES TIMEOUT 120)

add_executable(test_fallback_materialization tests/test_fallback_materialization.cpp)
target_link_libraries(test_fallback_materialization PRIVATE microtorch)
add_test(NAME fallback_materialization COMMAND test_fallback_materialization)
set_tests_properties(fallback_materialization PROPERTIES TIMEOUT 120)
add_executable(test_attention_precision tests/test_attention_precision.cpp)
target_link_libraries(test_attention_precision PRIVATE microtorch)
add_test(NAME attention_precision COMMAND test_attention_precision)
set_tests_properties(attention_precision PROPERTIES TIMEOUT 120)

add_executable(test_selective_scan_cuda tests/test_selective_scan_cuda.cpp)
target_link_libraries(test_selective_scan_cuda PRIVATE microtorch)
add_test(NAME selective_scan_cuda_cpu COMMAND test_selective_scan_cuda)
set_tests_properties(selective_scan_cuda_cpu PROPERTIES TIMEOUT 120)
add_executable(test_scan_chunk_switch tests/test_scan_chunk_switch.cpp)
add_test(NAME scan_chunk_switch COMMAND test_scan_chunk_switch)
add_executable(test_selective_scan_chunked tests/test_selective_scan_chunked.cpp)
add_test(NAME selective_scan_chunked_cpu COMMAND test_selective_scan_chunked)
set_tests_properties(selective_scan_chunked_cpu PROPERTIES TIMEOUT 120)
add_executable(test_selective_scan_chunked_backward tests/test_selective_scan_chunked_backward.cpp)
target_link_libraries(test_selective_scan_chunked_backward PRIVATE microtorch)
add_test(NAME selective_scan_chunked_backward_cpu COMMAND test_selective_scan_chunked_backward)
set_tests_properties(selective_scan_chunked_backward_cpu PROPERTIES TIMEOUT 300)
# End-to-end Mamba-1 prefill, ordered against chunked scan
# (experiments/mamba_parallel_scan_2026-11-03/PROTOCOL_PREFILL.md). On the host: the helpers and the model
# code at the tiny shape, and the tool's own modes as dry runs on the CPU path.
add_executable(mamba_prefill_bench tools/mamba_prefill_bench.cpp)
target_link_libraries(mamba_prefill_bench PRIVATE microtorch nlohmann_json::nlohmann_json)
add_executable(test_mamba_prefill_bench tests/test_mamba_prefill_bench.cpp)
target_link_libraries(test_mamba_prefill_bench PRIVATE microtorch)
add_test(NAME mamba_prefill_bench_host COMMAND test_mamba_prefill_bench)
set_tests_properties(mamba_prefill_bench_host PROPERTIES TIMEOUT 120)
foreach(mode gate time profile calibrate)
    add_test(NAME mamba_prefill_bench_dry_${mode} COMMAND mamba_prefill_bench --mode ${mode} --host-dry-run)
    set_tests_properties(mamba_prefill_bench_dry_${mode} PROPERTIES TIMEOUT 120)
endforeach()
add_test(NAME mamba_prefill_bench_refuses_bad_mode COMMAND mamba_prefill_bench --mode sideways)
set_tests_properties(mamba_prefill_bench_refuses_bad_mode PROPERTIES WILL_FAIL TRUE)
if(NOT MICROTORCH_CUDA)
    # a GPU mode on a CPU build is refused, never run on the CPU and reported as a GPU result
    add_test(NAME mamba_prefill_bench_refuses_gpu_mode_on_cpu COMMAND mamba_prefill_bench --mode time)
    set_tests_properties(mamba_prefill_bench_refuses_gpu_mode_on_cpu PROPERTIES WILL_FAIL TRUE)
endif()
add_executable(test_gpt2_attention_precision tests/test_gpt2_attention_precision.cpp)
target_link_libraries(test_gpt2_attention_precision PRIVATE microtorch)
add_test(NAME gpt2_attention_precision COMMAND test_gpt2_attention_precision)

add_executable(test_embedding_fallback tests/test_embedding_fallback.cpp)
target_link_libraries(test_embedding_fallback PRIVATE microtorch nlohmann_json::nlohmann_json)
add_test(NAME embedding_fallback COMMAND test_embedding_fallback)

# Test-only production-CLI embedding for the bounded precision model gate.
add_executable(gpt2_precision_gate tests/gpt2_precision_gate.cpp)
target_link_libraries(gpt2_precision_gate PRIVATE microtorch nlohmann_json::nlohmann_json Threads::Threads)
target_include_directories(gpt2_precision_gate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/httplib ${CMAKE_BINARY_DIR}/generated)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(gpt2_precision_gate PRIVATE -O0 -g0)
endif()
if(WIN32)
    target_link_libraries(gpt2_precision_gate PRIVATE ws2_32)
endif()

add_executable(test_host_helper_gate tests/test_host_helper_gate.cpp)
target_link_libraries(test_host_helper_gate PRIVATE microtorch nlohmann_json::nlohmann_json)
add_test(NAME host_helper_gate_cpu COMMAND test_host_helper_gate)

add_executable(test_ternary_scale_boundary tests/test_ternary_scale_boundary.cpp)
target_link_libraries(test_ternary_scale_boundary PRIVATE microtorch)
add_test(NAME ternary_scale_boundary_cpu COMMAND test_ternary_scale_boundary)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT MICROTORCH_CUDA)
    add_executable(test_ternary_scale_boundary_emulated tests/test_ternary_scale_boundary.cpp)
    target_compile_definitions(test_ternary_scale_boundary_emulated PRIVATE TERNARY_BOUNDARY_WRAP=1)
    target_link_libraries(test_ternary_scale_boundary_emulated PRIVATE microtorch)
    target_link_options(test_ternary_scale_boundary_emulated PRIVATE
        "-Wl,--wrap=_ZN10microtorch6device11materializeERK6Matrix")
    add_test(NAME ternary_scale_boundary_emulated COMMAND test_ternary_scale_boundary_emulated)
endif()
# Bounded plain Flex attention precision semantic/model harness.
add_executable(flex_precision_gate tests/flex_precision_gate.cpp)
target_link_libraries(flex_precision_gate PRIVATE microtorch nlohmann_json::nlohmann_json)
add_test(NAME flex_precision_cpu COMMAND flex_precision_gate)

# Test-only CLI factory/LoadedLM precision provenance, never a product flag.
add_executable(flex_precision_factory tests/flex_precision_factory.cpp)
target_include_directories(flex_precision_factory PRIVATE third_party/httplib "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(flex_precision_factory PRIVATE microtorch nlohmann_json::nlohmann_json)
add_test(NAME flex_precision_factory_cpu COMMAND flex_precision_factory)

# Checkpoint copy boundary old/fixed proof. Baseline is an exact historical Git blob.
add_executable(checkpoint_copy_fixed tests/checkpoint_copy_gate.cpp src/autograd.cpp)
target_link_libraries(checkpoint_copy_fixed PRIVATE microtorch)
target_compile_definitions(checkpoint_copy_fixed PRIVATE CHECKPOINT_VARIANT="fixed")
add_executable(checkpoint_copy_old tests/checkpoint_copy_gate.cpp tests/checkpoint_copy_baseline.cpp)
target_link_libraries(checkpoint_copy_old PRIVATE microtorch)
target_compile_definitions(checkpoint_copy_old PRIVATE CHECKPOINT_VARIANT="old")

# Public KL constant-reference host-copy proof, isolated old/fixed ops objects.
add_executable(policy_reference_fixed tests/policy_reference_gate.cpp src/ops.cpp)
target_link_libraries(policy_reference_fixed PRIVATE microtorch)
target_compile_definitions(policy_reference_fixed PRIVATE POLICY_REFERENCE_VARIANT="fixed")
add_executable(policy_reference_old tests/policy_reference_gate.cpp tests/policy_reference_baseline.cpp)
target_link_libraries(policy_reference_old PRIVATE microtorch)
target_compile_definitions(policy_reference_old PRIVATE POLICY_REFERENCE_VARIANT="old")

# Bounded GEMM fallback host-authority proof; old source retained exactly.
add_executable(gemm_fallback_fixed tests/test_gemm_fallback_materialization.cpp src/device.cpp)
target_link_libraries(gemm_fallback_fixed PRIVATE microtorch)
add_executable(gemm_fallback_old tests/test_gemm_fallback_materialization.cpp tests/gemm_fallback_baseline.cpp)
target_link_libraries(gemm_fallback_old PRIVATE microtorch)
add_test(NAME gemm_fallback_cpu_fresh COMMAND gemm_fallback_fixed)
if(UNIX AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT APPLE)
    add_executable(gemm_fallback_emulated tests/test_gemm_fallback_materialization.cpp src/device.cpp)
    target_link_libraries(gemm_fallback_emulated PRIVATE microtorch)
    target_compile_definitions(gemm_fallback_emulated PRIVATE GEMM_FALLBACK_WRAP)
    target_link_options(gemm_fallback_emulated PRIVATE "-Wl,--wrap=_ZN10microtorch6device11materializeERK6Matrix")
    add_test(NAME gemm_fallback_cpu_authority COMMAND gemm_fallback_emulated --synthetic)
endif()

# Public Matrix matmul coherence boundary, separate from tape GEMM fallback.
add_executable(legacy_matmul_fixed tests/test_legacy_matmul_materialization.cpp src/device.cpp)
target_link_libraries(legacy_matmul_fixed PRIVATE microtorch)
add_executable(legacy_matmul_old tests/test_legacy_matmul_materialization.cpp docs/receipts/legacy_matmul_materialization_20261102/baseline_device.cpp)
target_link_libraries(legacy_matmul_old PRIVATE microtorch)
add_test(NAME legacy_matmul_cpu_fresh COMMAND legacy_matmul_fixed)
if(UNIX AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT APPLE)
    add_executable(legacy_matmul_emulated tests/test_legacy_matmul_materialization.cpp src/device.cpp)
    target_link_libraries(legacy_matmul_emulated PRIVATE microtorch)
    target_compile_definitions(legacy_matmul_emulated PRIVATE LEGACY_MATMUL_WRAP)
    target_link_options(legacy_matmul_emulated PRIVATE "-Wl,--wrap=_ZN10microtorch6device11materializeERK6Matrix")
    add_test(NAME legacy_matmul_cpu_authority COMMAND legacy_matmul_emulated --synthetic)
endif()

# Host optimizer fallback authority, isolated from real device validation.
if(UNIX AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT APPLE)
    add_executable(optimizer_host_fixed tests/test_optimizer_host_boundary.cpp src/nn.cpp)
    target_link_libraries(optimizer_host_fixed PRIVATE microtorch)
    target_link_options(optimizer_host_fixed PRIVATE "-Wl,--wrap=_ZN10microtorch6device11materializeERK6Matrix")
    add_executable(optimizer_host_old tests/test_optimizer_host_boundary.cpp docs/receipts/optimizer_host_boundary_20261103/baseline_nn.cpp)
    target_link_libraries(optimizer_host_old PRIVATE microtorch)
    target_compile_definitions(optimizer_host_old PRIVATE OPTIMIZER_HOST_BASELINE)
    target_link_options(optimizer_host_old PRIVATE "-Wl,--wrap=_ZN10microtorch6device11materializeERK6Matrix")
    add_test(NAME optimizer_host_fixed_fresh COMMAND optimizer_host_fixed)
    add_test(NAME optimizer_host_fixed_authority COMMAND optimizer_host_fixed --deferred)
    add_test(NAME optimizer_host_old_fresh COMMAND optimizer_host_old)
    add_test(NAME optimizer_host_old_authority COMMAND optimizer_host_old --deferred)
endif()
