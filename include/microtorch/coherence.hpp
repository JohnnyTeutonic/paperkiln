// Host/device coherence bookkeeping: the one place that decides which copy
// of a tensor's storage is current (docs/CUDA_PHASE_B2.md, "Structural
// coherence", 4 Dec 2026).
//
// Internal header. src/cuda_resident.cu instantiates Table with the CUDA
// backend; tests/test_coherence.cpp instantiates it with a host-memory fake
// backend, so every rule below runs in the CPU test suite even though no
// CPU build ever holds a device copy. It holds no Matrix and no CUDA type:
// a tensor is its host storage pointer (the key) and its element count.
//
// THE INVARIANT. For every key, exactly one copy is authoritative:
//   * a value-cache entry with `stale` set: the device copy (host storage is
//     behind until materialize/materialize_all downloads it);
//   * a `released` entry: neither (the value is gone; every read throws);
//   * otherwise host storage. A DevState slot or a B1 table copy is only a
//     cache of host storage, trusted while host storage has not changed:
//     slots for the step window that stamped them, B1 copies until
//     invalidate() or make_resident() refreshes them.
// Every transition goes through this class: device writes through output(),
// device reads through operand()/window_operand()/b1_operand(), downloads
// through materialize()/materialize_all()/step_end*(). No other code reads
// or writes the tables.
//
// WHAT THE TYPES CANNOT SEE. The vendored Matrix has no hook on host reads
// or writes, so a host loop that touches storage while the device copy is
// authoritative cannot be stopped at compile time. With devcheck on
// (MICROTORCH_DEVCHECK builds, and the CPU test) the table makes the common
// failures self-reporting instead:
//   * when an entry becomes device-fresh, its host storage is filled with a
//     signalling-NaN poison pattern, so a host read that skipped materialize
//     computes NaN instead of a plausible stale value (the B2.3 flat-loss
//     class: loss exactly ln(vocab) from zeros, 30 Aug 2026);
//   * a parameter kept on the device between windows (step_end_keeping) must
//     still hold the poison when step_begin adopts it; a host write there
//     (a checkpoint load straight into storage) would be lost, so it throws;
//   * slot and B1 copies record a fingerprint of the host bytes they uploaded;
//     a hit whose host bytes have changed throws (host mutation of a cached
//     operand without invalidate, or inside the window that stamped it);
//   * forget_dead() throws instead of dropping a dead entry, to find the
//     tensor that skipped discard().
// Host WRITES to an ordinary device-fresh value are not checked: the GPU
// materialization tests write their own poison over device-fresh storage on
// purpose, to prove the path under test downloads it.
// The poison and fingerprints cost O(n) host work per transition, so they
// are debug-only. Release builds keep the cheap structural rules: step_end
// always flushes, write-through outputs retire stale entries, in-place writes
// to released values throw, materialize refuses to overflow, and out_matrix
// allocations drop dead entries at their address.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace microtorch {
namespace device {

// Phase B2.0: Variable-owned device copy of `data` (opaque in
// device_cache.hpp). Epoch-scoped: trusted only inside the step window that
// stamped it; buffers are reused across windows when the shape matches.
struct DevState {
    float* d = nullptr;
    size_t rows = 0, cols = 0;
    unsigned long long epoch = 0;
    uint64_t host_fp = 0;  // devcheck: fingerprint of the host bytes uploaded
};

namespace coherence {

// A signalling NaN with a recognisable payload: any arithmetic on it yields
// NaN, and a memory dump shows 0x7fbadbad.
constexpr uint32_t kPoisonBits = 0x7fbadbadu;

inline void poison(const float* key, size_t n) {
    float* p = const_cast<float*>(key);
    for (size_t i = 0; i < n; ++i) std::memcpy(p + i, &kPoisonBits, sizeof(float));
}

inline bool poisoned(const float* key, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, key + i, sizeof(float));
        if (u != kPoisonBits) return false;
    }
    return true;
}

// FNV-1a over 32-bit words: a debug-build version stamp for host storage
// (the vendored Matrix has no write counter to read instead).
inline uint64_t fingerprint(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, p + i, sizeof(float));
        h = (h ^ u) * 1099511628211ull;
    }
    return h ^ static_cast<uint64_t>(n);
}

[[noreturn]] inline void released_read(const char* where) {
    throw std::runtime_error(std::string("device: read of a released activation at ") + where +
                             " (device::release was called on a tensor that is still read)");
}

// Backend requirements (see CudaBackend in src/cuda_resident.cu and
// FakeBackend in tests/test_coherence.cpp):
//   float* alloc(size_t n, const char* what);   // throws on failure
//   void free(float* d);                        // accepts nullptr
//   void h2d(float* d, const float* h, size_t n, const char* what);
//   void d2h(float* h, const float* d, size_t n, const char* what);
//   bool ops_live() const;                      // device op set live
template <class Backend>
class Table {
public:
    struct VBuf {
        float* d = nullptr;
        size_t n = 0;
        unsigned long long epoch = 0;
        bool stale = false;     // the device copy is fresher than host storage
        bool kept = false;      // stale across a step_end_keeping() boundary
        bool released = false;  // device-only value freed by release(): reads throw
    };
    struct B1Buf {
        float* d = nullptr;
        size_t rows = 0, cols = 0;
        uint64_t host_fp = 0;
    };

    explicit Table(Backend backend = Backend(), bool devcheck = false) : be_(backend), devcheck_(devcheck) {}
    Table(const Table&) = delete;
    Table& operator=(const Table&) = delete;

    Backend& backend() { return be_; }
    bool devcheck() const { return devcheck_; }
    void set_devcheck(bool on) { devcheck_ = on; }

    // ---- switches and the step window ----------------------------------
    void set_residency(bool on) { residency_ = on; }
    bool residency() const { return residency_; }
    void set_step_residency(bool on) { step_residency_ = on; }
    bool step_residency() const { return step_residency_; }
    void set_defer(bool on) { defer_ = on; }
    bool defer() const { return defer_; }
    bool in_step() const { return in_step_; }
    unsigned long long epoch() const { return epoch_; }
    // Device op outputs written now stay on the device.
    bool defer_active() const { return defer_ && in_step_ && be_.ops_live(); }

    void step_begin() {
        // Check every kept entry before changing any state, so a throw leaves
        // the table as it was.
        for (const auto& kv : vc_)
            if (kv.second.kept && kv.second.stale)
                check_untouched(kv.first, kv.second, "step_begin (a parameter kept on the device)");
        ++epoch_;
        in_step_ = true;
        // Entries kept across the last boundary join this window as its own
        // device-fresh values, so every epoch check downstream is unchanged.
        for (auto& kv : vc_) {
            if (!kv.second.kept) continue;
            kv.second.kept = false;
            if (kv.second.stale) kv.second.epoch = epoch_;
        }
    }
    // The window edge is a materialize boundary: the optimizer, eval and
    // checkpointing read host storage between windows. Unconditional, so a
    // defer switch turned off inside the window cannot strand a stale entry.
    void step_end() {
        in_step_ = false;
        materialize_all();
    }
    // step_end() that leaves the device-fresh values of `keep` on the device;
    // the next step_begin() adopts them. Until then they still serve device
    // reads (operand()), and materialize() still brings them home.
    void step_end_keeping(const std::vector<const float*>& keep) {
        for (const float* key : keep) {
            auto it = vc_.find(key);
            if (it != vc_.end() && it->second.stale) it->second.kept = true;
        }
        in_step_ = false;
        for (auto& kv : vc_) {
            if (!kv.second.stale || kv.second.kept) continue;
            download(kv.first, kv.second, "D2H step_end_keeping");
        }
    }

    // ---- Phase B1: explicit residency table ----------------------------
    void make_resident(const float* key, size_t rows, size_t cols) {
        const size_t n = rows * cols;
        auto it = b1_.find(key);
        if (it != b1_.end()) {
            if (it->second.rows == rows && it->second.cols == cols) {  // refresh in place
                be_.h2d(it->second.d, key, n, "H2D refresh");
                it->second.host_fp = devcheck_ ? fingerprint(key, n) : 0;
                return;
            }
            be_.free(it->second.d);
            b1_.erase(it);
        }
        B1Buf b;
        b.d = upload(key, n);
        b.rows = rows;
        b.cols = cols;
        b.host_fp = devcheck_ ? fingerprint(key, n) : 0;
        b1_[key] = b;
    }
    void invalidate(const float* key) {
        auto it = b1_.find(key);
        if (it == b1_.end()) return;
        be_.free(it->second.d);
        b1_.erase(it);
    }
    size_t resident_count() const { return b1_.size(); }
    // resident_matmul's operand: table hit, else a temporary upload (owned).
    float* b1_operand(const float* key, size_t rows, size_t cols, bool& owned) {
        if (float* r = b1_hit(key, rows, cols)) {
            owned = false;
            return r;
        }
        owned = true;
        return upload(key, rows * cols);
    }

    // Free every device copy. Anything still stale is lost by request: the
    // caller is saying device state is disposable (materialize first).
    void evict_all() {
        for (auto& kv : b1_) be_.free(kv.second.d);
        b1_.clear();
        for (auto& kv : vc_) be_.free(kv.second.d);
        vc_.clear();
    }

    // ---- Phase B2.1b: the value cache ------------------------------------
    bool host_stale(const float* key) const {
        auto it = vc_.find(key);
        return it != vc_.end() && it->second.stale;
    }
    void host_read_state(const float* key, bool& stale, bool& released) const {
        auto it = vc_.find(key);
        stale = it != vc_.end() && it->second.stale;
        released = it != vc_.end() && it->second.released;
    }
    // Download the device-fresh copy into host storage of n_host elements.
    // An entry larger than the tensor belongs to a dead tensor at a reused
    // address: downloading it would overflow the new one.
    void materialize(const float* key, size_t n_host) {
        auto it = vc_.find(key);
        if (it == vc_.end()) return;
        if (it->second.released) released_read("materialize");
        if (!it->second.stale) return;
        if (it->second.n > n_host)
            throw std::runtime_error("device::materialize: the cache entry holds " + std::to_string(it->second.n) +
                                     " floats but the tensor holds " + std::to_string(n_host) +
                                     " (an entry left by a dead tensor at a reused address)");
        download(key, it->second, "D2H materialize");
    }
    void materialize_all() {
        for (auto& kv : vc_) {
            if (!kv.second.stale) continue;
            download(kv.first, kv.second, "D2H materialize_all");
        }
    }
    size_t stale_count() const {
        size_t n = 0;
        for (const auto& kv : vc_) n += kv.second.stale ? 1 : 0;
        return n;
    }
    size_t entry_count() const { return vc_.size(); }
    // Drop the entry WITHOUT downloading (a deferred output nobody reads on
    // the host, about to die).
    void discard(const float* key) {
        auto it = vc_.find(key);
        if (it == vc_.end()) return;
        be_.free(it->second.d);
        vc_.erase(it);
    }
    // Free the device copy of an activation nothing reads again. A device-only
    // value is marked released: later reads throw. No-op unless deferring.
    void release(const float* key) {
        if (!defer_active()) return;
        auto it = vc_.find(key);
        if (it == vc_.end() || it->second.released) return;
        if (!it->second.stale) {  // host holds the value: the device copy is a spare
            be_.free(it->second.d);
            vc_.erase(it);
            return;
        }
        be_.free(it->second.d);
        it->second.d = nullptr;
        it->second.stale = false;
        it->second.kept = false;
        it->second.released = true;  // kept (n too) until the owner's destructor discards it
    }
    // A freshly allocated host buffer (device::out_matrix) cannot have a
    // device-fresh copy or a resident copy: an entry at its address belongs
    // to a tensor that died without discard() or invalidate(). Release builds
    // drop it (so it can neither be served for the new tensor nor downloaded
    // over it at step_end); devcheck builds throw, to find the dead owner.
    void forget_dead(const float* key) {
        auto it = vc_.find(key);
        if (it != vc_.end() && (it->second.stale || it->second.released)) {
            if (devcheck_)
                throw std::runtime_error(
                    "DEVCHECK: a new tensor's storage reuses the address of a device-fresh value that was "
                    "never discarded (a temporary died stale inside the step window: the D1 class)");
            be_.free(it->second.d);
            vc_.erase(it);
        }
        auto b = b1_.find(key);
        if (b != b1_.end()) {
            if (devcheck_)
                throw std::runtime_error(
                    "DEVCHECK: a new tensor's storage reuses the address of a resident (B1) tensor that "
                    "died without device::invalidate()");
            be_.free(b->second.d);
            b1_.erase(b);
        }
    }

    // Device pointer for an input: stale-value hit, B1 hit, else a temporary
    // upload (owned: the caller frees it with the backend).
    float* operand(const float* key, size_t n, bool& owned) {
        if (float* v = stale_hit(key, n)) {
            owned = false;
            return v;
        }
        auto it = b1_.find(key);
        if (it != b1_.end() && it->second.rows * it->second.cols == n) {
            check_fingerprint(key, n, it->second.host_fp, "B1 resident operand");
            owned = false;
            return it->second.d;
        }
        owned = true;
        return upload(key, n);
    }

    // Device buffer for an output. Deferring: the retained cache buffer
    // (deferred = true; the caller must not free it or download it), preloaded
    // from host_src when need_current unless the cache already holds this
    // window's fresh copy. Not deferring: nullptr and deferred = false (the
    // caller writes host storage through a temporary); any stale entry is
    // retired first, so the write-through value is the authoritative one.
    float* output(const float* key, size_t n, bool& deferred, bool need_current, const float* host_src) {
        if (!defer_active()) {
            auto it = vc_.find(key);
            if (it != vc_.end()) {
                if (it->second.released) {
                    if (need_current) released_read("in-place device write");
                    vc_.erase(it);  // written whole on the host: a value once more
                } else if (it->second.stale) {
                    // Host becomes current before the write: an in-place write
                    // reads it, and an operand fetched after this call for the
                    // same storage uploads it. (Reached only by a kept
                    // parameter between windows.)
                    download(key, it->second, "D2H write-through");
                }
            }
            deferred = false;
            return nullptr;
        }
        VBuf& v = vc_[key];
        if (need_current && v.released) released_read("in-place device write");
        v.released = false;  // written again: a value once more
        const bool had_fresh = v.d != nullptr && v.stale && v.epoch == epoch_ && v.n == n;
        if (v.d != nullptr && v.n != n) {
            be_.free(v.d);
            v.d = nullptr;
        }
        if (v.d == nullptr) {
            v.d = be_.alloc(n, "malloc vcache");
            v.n = n;
        }
        if (need_current && !had_fresh) be_.h2d(v.d, host_src, n, "H2D vcache inout");
        v.epoch = epoch_;
        v.stale = true;
        v.kept = false;
        if (devcheck_) poison(key, n);
        deferred = true;
        return v.d;
    }

    // B2 operand under an open window. THE VALUE CACHE OUTRANKS EVERYTHING,
    // slotted or not: a stale hit means host storage is behind, so uploading
    // it would inject the stale value. (It used to be checked only for
    // slotless operands: the B2.3 flat-loss bug, 30 Aug 2026.) Otherwise the
    // slot is hit iff this window stamped it; else upload and stamp it.
    // Slotless operands fall back to the B1 table before uploading.
    float* window_operand(const float* key, size_t rows, size_t cols, DevState** slot, bool& owned) {
        const size_t n = rows * cols;
        if (float* v = stale_hit(key, n)) {
            // A parameter kept on the device across the step boundary lives
            // here from now on: its slot copy is dead weight.
            if (slot != nullptr && *slot != nullptr && (*slot)->d != nullptr) {
                be_.free((*slot)->d);
                (*slot)->d = nullptr;
                (*slot)->epoch = 0;
            }
            owned = false;
            return v;
        }
        if (slot == nullptr) return b1_operand(key, rows, cols, owned);
        DevState*& s = *slot;
        if (s != nullptr && s->epoch == epoch_ && s->rows == rows && s->cols == cols) {
            check_fingerprint(key, n, s->host_fp, "step-window operand (slot stamped this window)");
            owned = false;
            return s->d;
        }
        if (s == nullptr) s = new DevState{};
        if (s->d != nullptr && (s->rows != rows || s->cols != cols)) {
            be_.free(s->d);
            s->d = nullptr;
        }
        if (s->d == nullptr) s->d = be_.alloc(n, "malloc devstate");
        be_.h2d(s->d, key, n, "H2D devstate");
        s->rows = rows;
        s->cols = cols;
        s->epoch = epoch_;
        s->host_fp = devcheck_ ? fingerprint(key, n) : 0;
        owned = false;
        return s->d;
    }
    // A GEMM operand: window_operand inside an open step window (with step
    // residency on), operand() outside one.
    float* step_operand(const float* key, size_t rows, size_t cols, DevState** slot, bool& owned) {
        if (step_residency_ && in_step_) return window_operand(key, rows, cols, slot, owned);
        return operand(key, rows * cols, owned);
    }
    void release_slot(DevState* s) {
        if (s->d != nullptr) be_.free(s->d);
        delete s;
    }

    // Test access: the entry for a key, or nullptr.
    const VBuf* entry(const float* key) const {
        auto it = vc_.find(key);
        return it == vc_.end() ? nullptr : &it->second;
    }

private:
    float* upload(const float* key, size_t n) {
        float* d = be_.alloc(n, "malloc");
        be_.h2d(d, key, n, "H2D");
        return d;
    }
    float* b1_hit(const float* key, size_t rows, size_t cols) {
        auto it = b1_.find(key);
        if (it == b1_.end() || it->second.rows != rows || it->second.cols != cols) return nullptr;
        check_fingerprint(key, rows * cols, it->second.host_fp, "B1 resident operand");
        return it->second.d;
    }
    // A stale entry of the current epoch is the only correct source for its
    // storage. Between windows that includes kept entries (the epoch moves
    // only at step_begin, which adopts them). The epoch guard kills the
    // recycled-address class across windows: step_end() un-staled every
    // entry it did not keep, so a prior window's stamp cannot match.
    float* stale_hit(const float* key, size_t n) {
        auto it = vc_.find(key);
        if (it == vc_.end()) return nullptr;
        VBuf& v = it->second;
        if (v.released && v.n == n) released_read("device operand");
        if (v.stale && v.n == n && v.epoch == epoch_) return v.d;
        return nullptr;
    }
    void download(const float* key, VBuf& v, const char* what) {
        be_.d2h(const_cast<float*>(key), v.d, v.n, what);
        v.stale = false;
        v.kept = false;
    }
    void check_untouched(const float* key, const VBuf& v, const char* where) const {
        if (!devcheck_ || poisoned(key, v.n)) return;
        throw std::runtime_error(std::string("DEVCHECK: host storage of a device-fresh tensor was written before ") +
                                 where + " (a host write that skipped materialize(): it would be lost)");
    }
    void check_fingerprint(const float* key, size_t n, uint64_t fp, const char* where) const {
        if (!devcheck_ || fingerprint(key, n) == fp) return;
        throw std::runtime_error(std::string("DEVCHECK: host storage changed after its device copy was cached, at ") +
                                 where + " (host mutation without device::invalidate(), or inside the step window)");
    }

    Backend be_;
    bool devcheck_ = false;
    bool residency_ = false;       // B1 master switch
    bool step_residency_ = false;  // B2 master switch
    bool defer_ = false;           // B2.1b master switch
    bool in_step_ = false;         // inside step_begin()/step_end()
    unsigned long long epoch_ = 0;  // window stamp; 0 = never opened
    std::unordered_map<const float*, B1Buf> b1_;  // key: host data pointer
    std::unordered_map<const float*, VBuf> vc_;   // key: host data pointer
};

}  // namespace coherence
}  // namespace device
}  // namespace microtorch
