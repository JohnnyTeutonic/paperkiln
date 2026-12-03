#include "microtorch/device.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "microtorch/device_cache.hpp"

#ifdef MICROTORCH_CUDA
// transformer_core's REAL CUDA surface is namespace cuda in include/cuda/
// (cuda::matmul: host Matrix in/out, device round-trip inside). The
// global-namespace CudaMatrix in include/cuda_kernels.hpp is a stale
// declaration with no definitions in the archive -- linking against it
// was the round-2 Colab failure (2026-07-30).
#include "cuda/matrix_ops.cuh"
#endif

namespace microtorch {
namespace device {

namespace {
Device g_device = Device::CPU;
bool g_device_ops = false;  // B2.1a master switch (docs/CUDA_PHASE_B2.md)
}  // namespace

void set_device_ops(bool on) {
    g_device_ops = on;
}
bool device_ops_enabled() {
    return g_device_ops;
}

Device get() {
    return g_device;
}

namespace {
// Matrix(rows, cols, Matrix::uninitialized) when the vendored Matrix has
// it (third_party/transformer_cpp since 20 Oct 2026), the zero-filling
// constructor when an older sibling coalfire.cpp is built instead.
template <class M>
auto make_uninit(size_t r, size_t c, int) -> decltype(M(r, c, M::uninitialized)) {
    return M(r, c, M::uninitialized);
}
template <class M>
M make_uninit(size_t r, size_t c, long) {
    return M(r, c);
}
}  // namespace

bool out_matrix_uninit() {
    return g_device_ops && g_device == Device::CUDA;
}

Matrix out_matrix(size_t rows, size_t cols) {
    Matrix m = out_matrix_uninit() ? make_uninit<Matrix>(rows, cols, 0) : Matrix(rows, cols);
#ifdef MICROTORCH_CUDA
    // A new buffer has no device copy: drop any cache entry left at its
    // address by a tensor that died without discard() (coherence.hpp).
    if (rows * cols != 0) detail::forget_dead(m.get_data());
#endif
    return m;
}

bool cuda_compiled() {
#ifdef MICROTORCH_CUDA
    return true;
#else
    return false;
#endif
}

void set(Device d) {
    if (d == Device::CUDA && !cuda_compiled()) {
        throw std::runtime_error("device::set(CUDA): built without -DMICROTORCH_CUDA=ON");
    }
    g_device = d;
}

void set_from_env() {
    // Phase B2: opt into step residency from the environment, so sweep
    // configs can flip it without a rebuild (no-op in CPU builds).
    if (const char* r = std::getenv("MICROTORCH_STEP_RESIDENCY")) {
        if (std::strcmp(r, "1") == 0) set_step_residency(true);
    }
    // B2.1a: opt the tape's op set onto the device from the environment,
    // same no-rebuild rule as step residency (no-op in CPU builds).
    if (const char* o = std::getenv("MICROTORCH_DEVICE_OPS")) {
        if (std::strcmp(o, "1") == 0) set_device_ops(true);
    }
    // B2.1b: defer downloads inside step windows (no-op in CPU builds;
    // inert without step residency, since deferral is window-scoped).
    if (const char* dd = std::getenv("MICROTORCH_DEFER_DOWNLOADS")) {
        if (std::strcmp(dd, "1") == 0) set_defer_downloads(true);
    }
    // Profiling: host waits for the device block instead of spinning, so
    // process CPU time counts host work only (no-op in CPU builds).
    if (const char* bs = std::getenv("MICROTORCH_BLOCKING_SYNC")) {
        if (std::strcmp(bs, "1") == 0) set_blocking_sync();
    }
    const char* v = std::getenv("MICROTORCH_DEVICE");
    if (!v) return;
    if (std::strcmp(v, "cuda") == 0)
        set(Device::CUDA);
    else if (std::strcmp(v, "cpu") == 0)
        set(Device::CPU);
    else
        throw std::runtime_error("MICROTORCH_DEVICE must be cpu or cuda");
}

Matrix matmul(const Matrix& a, const Matrix& b) {
    // Matrix-level callers can supply values deferred by the op set.
    // Both CPU reads and Phase-A/B1 uploads require coherent host operands.
    materialize(a);
    materialize(b);
#ifdef MICROTORCH_CUDA
    if (g_device == Device::CUDA) {
        Matrix c(a.rows(), b.cols());
        // Phase B1 first (no-op branch unless residency is enabled):
        // resident operands stay on device (docs/CUDA_PHASE_B.md).
        if (resident_matmul(a, b, c)) return c;
        // Phase A: host-resident tensors, per-call round trip. Correctness
        // is gradcheck-gated (the same suite runs under either device).
        // cuda::matmul's arithmetic through this library's pool
        // (device_cache.hpp pooled_matmul).
        pooled_matmul(a, b, c);
        return c;
    }
#endif
    return matmul_optimized(a, b);
}

// Phase B2.0 (docs/CUDA_PHASE_B2.md): gemm with transpose flags. The
// dispatch chain per call: step-resident path (flags native, operands
// cached in Variable-owned DevState within an open window) -> B1/Phase A
// with materialized transposes -> CPU with materialized transposes. The
// fallbacks run the exact ops today's code runs, so numerics off the B2
// path are bit-identical to the pre-B2 tape.
Matrix gemm(const Matrix& A, DevState** devA, Trans tA, const Matrix& B, DevState** devB,
            Trans tB) {
    const size_t M = (tA == Trans::T) ? A.cols() : A.rows();
    const size_t Ka = (tA == Trans::T) ? A.rows() : A.cols();
    const size_t Kb = (tB == Trans::T) ? B.cols() : B.rows();
    const size_t N = (tB == Trans::T) ? B.rows() : B.cols();
    if (Ka != Kb) throw std::runtime_error("gemm: inner dimensions disagree");
#ifdef MICROTORCH_CUDA
    if (g_device == Device::CUDA) {
        Matrix C = out_matrix(M, N);  // the B2 gemm writes every element
        if (step_resident_gemm(A, devA, tA, B, devB, tB, C)) return C;
        // A previously deferred value remains authoritative when runtime
        // step residency is disabled. Phase-A/B1 fallbacks may transpose or
        // upload host bytes, so make both operands coherent first.
        materialize(A);
        materialize(B);
        zero_if_uninit(C);
        auto run = [&C](const Matrix& a, const Matrix& b) {
            if (resident_matmul(a, b, C)) return;
            pooled_matmul(a, b, C);
        };
        if (tA == Trans::N && tB == Trans::N)
            run(A, B);
        else if (tA == Trans::T && tB == Trans::N)
            run(A.transpose(), B);
        else if (tA == Trans::N && tB == Trans::T)
            run(A, B.transpose());
        else
            run(A.transpose(), B.transpose());
        return C;
    }
#endif
    (void)devA;
    (void)devB;
    (void)M;
    (void)N;
    // Changing the runtime device does not flush an already open CUDA
    // window. CPU GEMM and its explicit transposes consume host storage.
    materialize(A);
    materialize(B);
    if (tA == Trans::N && tB == Trans::N) return matmul_optimized(A, B);
    if (tA == Trans::T && tB == Trans::N) return matmul_optimized(A.transpose(), B);
    if (tA == Trans::N && tB == Trans::T) return matmul_optimized(A, B.transpose());
    return matmul_optimized(A.transpose(), B.transpose());
}

// ---- Mixed precision (device_cache.hpp) ----

namespace {
Precision g_matmul_precision = Precision::FP32;
const char* g_profile_tag = nullptr;
}  // namespace

void set_matmul_precision(Precision p) { g_matmul_precision = p; }
Precision matmul_precision() { return g_matmul_precision; }
const char* precision_name(Precision p) { return p == Precision::BF16 ? "bf16" : "fp32"; }
const char* profile_tag() { return g_profile_tag; }
void set_profile_tag(const char* tag) { g_profile_tag = tag; }

Matrix bf16_rounded(const Matrix& m) {
    Matrix r(m.rows(), m.cols());
    const float* s = m.get_data();
    float* d = r.get_data();
    const size_t n = m.rows() * m.cols();
    for (size_t i = 0; i < n; ++i) d[i] = bf16_round(s[i]);
    return r;
}

Matrix gemm(const Matrix& A, DevState** devA, Trans tA, const Matrix& B, DevState** devB, Trans tB,
            Precision prec) {
    if (prec == Precision::FP32) return gemm(A, devA, tA, B, devB, tB);
#ifdef MICROTORCH_CUDA
    if (g_device == Device::CUDA) {
        const size_t M = (tA == Trans::T) ? A.cols() : A.rows();
        const size_t Ka = (tA == Trans::T) ? A.rows() : A.cols();
        const size_t Kb = (tB == Trans::T) ? B.cols() : B.rows();
        const size_t N = (tB == Trans::T) ? B.rows() : B.cols();
        if (Ka != Kb) throw std::runtime_error("gemm: inner dimensions disagree");
        Matrix C = out_matrix(M, N);
        if (step_resident_gemm(A, devA, tA, B, devB, tB, C, prec)) return C;
    }
#endif
    // The emulation: bfloat16-rounded copies through the FP32 path (no
    // DevState: the copies are temporaries). Host storage is current here
    // (deferral lives only inside a step window, where the device path ran).
    materialize(A);
    materialize(B);
    return gemm(bf16_rounded(A), nullptr, tA, bf16_rounded(B), nullptr, tB);
}

}  // namespace device
}  // namespace microtorch
