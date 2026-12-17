// Host/device coherence bookkeeping on CPU (microtorch/coherence.hpp).
//
// A CPU build never holds a device copy, so before 4 Dec 2026 none of the
// value-cache rules ran in the CPU suite: they lived inline in
// src/cuda_resident.cu. coherence::Table now carries them, and this test
// drives it with a fake backend whose "device" is host memory and whose
// transfers are counted. Kernels are simulated by writing the device buffer.
//
// Two tables run the scenarios:
//   * LegacyTable: the bookkeeping of src/cuda_resident.cu at b083498c
//     (the B1 table and its operand(), vcache_hit, window_operand,
//     vc_operand, vc_output, step_begin/end/end_keeping, materialize,
//     materialize_all, discard, release, step_operand), ported line for line
//     onto the same backend. It reproduces the latent defects found in the
//     4 Dec 2026 audit (docs/CUDA_PHASE_B2.md, "Structural coherence");
//   * coherence::Table, the replacement, with devcheck off (release builds)
//     and on (MICROTORCH_DEVCHECK builds).
// A randomised comparison then runs long operation sequences that avoid the
// defects' triggers through both, in release mode, and requires identical
// values, host storage, staleness and throws at every step.
#include "check.hpp"
#include "microtorch/coherence.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using microtorch::device::DevState;
namespace coh = microtorch::device::coherence;

namespace {

struct Counters {
    size_t allocs = 0, frees = 0, h2d = 0, d2h = 0;
    long live = 0;
};

// Device memory is host heap; every transfer is a counted memcpy.
struct FakeBackend {
    Counters* c = nullptr;
    const bool* ops = nullptr;
    float* alloc(size_t n, const char*) {
        ++c->allocs;
        ++c->live;
        return new float[n ? n : 1];
    }
    void free(float* d) {
        if (d == nullptr) return;
        ++c->frees;
        --c->live;
        delete[] d;
    }
    void h2d(float* d, const float* h, size_t n, const char*) {
        ++c->h2d;
        std::memcpy(d, h, n * sizeof(float));
    }
    void d2h(float* h, const float* d, size_t n, const char*) {
        ++c->d2h;
        std::memcpy(h, d, n * sizeof(float));
    }
    bool ops_live() const { return *ops; }
};

// ---- the b083498c logic, line for line but for the backend calls --------
class LegacyTable {
public:
    explicit LegacyTable(FakeBackend b) : be_(b) {}
    void set_defer(bool on) { defer_ = on; }
    void set_step_residency(bool on) { step_residency_ = on; }
    bool defer_active() const { return defer_ && in_step_ && be_.ops_live(); }
    // B1
    void make_resident(const float* key, size_t rows, size_t cols) {
        auto it = b1_.find(key);
        if (it != b1_.end()) {
            if (it->second.rows == rows && it->second.cols == cols) {
                be_.h2d(it->second.d, key, rows * cols, "");
                return;
            }
            be_.free(it->second.d);
            b1_.erase(it);
        }
        b1_[key] = B{upload(key, rows * cols), rows, cols};
    }
    void invalidate(const float* key) {
        auto it = b1_.find(key);
        if (it == b1_.end()) return;
        be_.free(it->second.d);
        b1_.erase(it);
    }
    float* b1_operand(const float* key, size_t rows, size_t cols, bool& owned) {  // operand()
        auto it = b1_.find(key);
        if (it != b1_.end() && it->second.rows == rows && it->second.cols == cols) {
            owned = false;
            return it->second.d;
        }
        owned = true;
        return upload(key, rows * cols);
    }
    // B2
    void step_begin() {
        ++epoch_;
        in_step_ = true;
        for (auto& kv : vc_)
            if (kv.second.kept) {
                kv.second.kept = false;
                if (kv.second.stale) kv.second.epoch = epoch_;
            }
    }
    void step_end() {
        if (defer_) materialize_all();
        in_step_ = false;
    }
    void step_end_keeping(const std::vector<const float*>& keep) {
        if (defer_) {
            for (const float* k : keep) {
                auto it = vc_.find(k);
                if (it != vc_.end() && it->second.stale) it->second.kept = true;
            }
            for (auto& kv : vc_) {
                if (!kv.second.stale || kv.second.kept) continue;
                be_.d2h(const_cast<float*>(kv.first), kv.second.d, kv.second.n, "");
                kv.second.stale = false;
            }
        }
        in_step_ = false;
    }
    bool host_stale(const float* k) const {
        auto it = vc_.find(k);
        return it != vc_.end() && it->second.stale;
    }
    void materialize(const float* k, size_t /*n_host: unused, defect D-c*/) {
        auto it = vc_.find(k);
        if (it != vc_.end() && it->second.released) coh::released_read("materialize");
        if (it == vc_.end() || !it->second.stale) return;
        be_.d2h(const_cast<float*>(k), it->second.d, it->second.n, "");
        it->second.stale = false;
    }
    void materialize_all() {
        for (auto& kv : vc_) {
            if (!kv.second.stale) continue;
            be_.d2h(const_cast<float*>(kv.first), kv.second.d, kv.second.n, "");
            kv.second.stale = false;
            kv.second.kept = false;
        }
    }
    void discard(const float* k) {
        auto it = vc_.find(k);
        if (it == vc_.end()) return;
        be_.free(it->second.d);
        vc_.erase(it);
    }
    void release(const float* k) {
        if (!defer_active()) return;
        auto it = vc_.find(k);
        if (it == vc_.end() || it->second.released) return;
        if (!it->second.stale) {
            be_.free(it->second.d);
            vc_.erase(it);
            return;
        }
        be_.free(it->second.d);
        it->second.d = nullptr;
        it->second.stale = false;
        it->second.kept = false;
        it->second.released = true;
    }
    void forget_dead(const float*) {}  // b083498c's out_matrix had no hook
    float* operand(const float* k, size_t n, bool& owned) {  // vc_operand
        if (float* v = hit(k, n)) {
            owned = false;
            return v;
        }
        auto it = b1_.find(k);
        if (it != b1_.end() && it->second.rows * it->second.cols == n) {
            owned = false;
            return it->second.d;
        }
        owned = true;
        return upload(k, n);
    }
    float* window_operand(const float* k, size_t rows, size_t cols, DevState** slot, bool& owned) {
        if (float* v = hit(k, rows * cols)) {
            if (slot != nullptr && *slot != nullptr && (*slot)->d != nullptr) {
                be_.free((*slot)->d);
                (*slot)->d = nullptr;
                (*slot)->epoch = 0;
            }
            owned = false;
            return v;
        }
        if (slot == nullptr) return b1_operand(k, rows, cols, owned);
        DevState*& s = *slot;
        if (s != nullptr && s->epoch == epoch_ && s->rows == rows && s->cols == cols) {
            owned = false;
            return s->d;
        }
        if (s == nullptr) s = new DevState{};
        if (s->d != nullptr && (s->rows != rows || s->cols != cols)) {
            be_.free(s->d);
            s->d = nullptr;
        }
        if (s->d == nullptr) s->d = be_.alloc(rows * cols, "");
        be_.h2d(s->d, k, rows * cols, "");
        s->rows = rows;
        s->cols = cols;
        s->epoch = epoch_;
        owned = false;
        return s->d;
    }
    float* step_operand(const float* k, size_t rows, size_t cols, DevState** slot, bool& owned) {
        if (step_residency_ && in_step_) return window_operand(k, rows, cols, slot, owned);
        return operand(k, rows * cols, owned);
    }
    float* output(const float* k, size_t n, bool& deferred, bool need_current, const float* src) {
        if (!defer_active()) {
            deferred = false;
            return nullptr;
        }
        V& v = vc_[k];
        v.released = false;
        const bool had_fresh = v.d != nullptr && v.stale && v.epoch == epoch_ && v.n == n;
        if (v.d != nullptr && v.n != n) {
            be_.free(v.d);
            v.d = nullptr;
        }
        if (v.d == nullptr) {
            v.d = be_.alloc(n, "");
            v.n = n;
        }
        if (need_current && !had_fresh) be_.h2d(v.d, src, n, "");
        v.epoch = epoch_;
        v.stale = true;
        deferred = true;
        return v.d;
    }
    void release_slot(DevState* s) {
        if (s->d != nullptr) be_.free(s->d);
        delete s;
    }
    void evict_all() {
        for (auto& kv : b1_) be_.free(kv.second.d);
        b1_.clear();
        for (auto& kv : vc_) be_.free(kv.second.d);
        vc_.clear();
    }

private:
    struct V {
        float* d = nullptr;
        size_t n = 0;
        unsigned long long epoch = 0;
        bool stale = false, kept = false, released = false;
    };
    struct B {
        float* d = nullptr;
        size_t rows = 0, cols = 0;
    };
    float* upload(const float* k, size_t n) {
        float* d = be_.alloc(n, "");
        be_.h2d(d, k, n, "");
        return d;
    }
    float* hit(const float* k, size_t n) {  // vcache_hit
        auto it = vc_.find(k);
        if (it != vc_.end() && it->second.released && it->second.n == n) coh::released_read("device operand");
        if (it != vc_.end() && it->second.stale && it->second.epoch == epoch_ && it->second.n == n)
            return it->second.d;
        return nullptr;
    }
    FakeBackend be_;
    bool defer_ = false, step_residency_ = false, in_step_ = false;
    unsigned long long epoch_ = 0;
    std::unordered_map<const float*, B> b1_;
    std::unordered_map<const float*, V> vc_;
};

using Table = coh::Table<FakeBackend>;

bool throws_with(const std::function<void()>& fn, const std::string& needle) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find(needle) != std::string::npos) return true;
        std::fprintf(stderr, "unexpected message: %s\n", e.what());
        return false;
    }
    return false;
}

// A simulated device op on y (cuda_ops.cu's Out): y = value, or y += value
// in place. Written on the device when the table defers, else through a
// temporary and a download.
template <class T>
void dev_fill(T& t, FakeBackend& be, std::vector<float>& y, float value, bool need_current = false) {
    bool deferred = false;
    float* d = t.output(y.data(), y.size(), deferred, need_current, y.data());
    if (!deferred) {
        d = be.alloc(y.size(), "tmp");
        if (need_current) be.h2d(d, y.data(), y.size(), "tmp");
    }
    for (size_t i = 0; i < y.size(); ++i) d[i] = need_current ? d[i] + value : value + static_cast<float>(i);
    if (!deferred) {
        be.d2h(y.data(), d, y.size(), "tmp");
        be.free(d);
    }
}

// The first element a device op reading x would see (cuda_ops.cu's In).
template <class T>
float dev_read0(T& t, FakeBackend& be, const std::vector<float>& x) {
    bool owned = false;
    float* d = t.operand(x.data(), x.size(), owned);
    const float v = d[0];
    if (owned) be.free(d);
    return v;
}

struct Rig {
    Counters c;
    bool ops = true;
    FakeBackend be;
    Rig() {
        be.c = &c;
        be.ops = &ops;
    }
};

// ---- the five latent defects: legacy wrong, replacement right ------------

// D-a. A released device-only value read IN PLACE (an output with
// need_current) silently uploaded host storage that was never written.
void defect_released_inplace() {
    {
        Rig r;
        LegacyTable t(r.be);
        t.set_defer(true);
        t.step_begin();
        std::vector<float> y(4, -1.0f);  // host never written by the device value
        dev_fill(t, r.be, y, 3.0f);
        t.release(y.data());
        dev_fill(t, r.be, y, 1.0f, /*need_current=*/true);  // legacy: no throw
        t.materialize(y.data(), y.size());
        CHECK(y[0] == 0.0f);  // -1 + 1 from never-written host storage, not 3 + 1
        t.discard(y.data());
        t.step_end();
        t.evict_all();
    }
    for (bool dc : {false, true}) {
        Rig r;
        Table t(r.be, dc);
        t.set_defer(true);
        t.step_begin();
        std::vector<float> y(4, -1.0f);
        dev_fill(t, r.be, y, 3.0f);
        t.release(y.data());
        CHECK(throws_with([&] { dev_fill(t, r.be, y, 1.0f, true); }, "released activation"));
        // A whole overwrite makes it a value again.
        dev_fill(t, r.be, y, 5.0f);
        t.materialize(y.data(), y.size());
        CHECK(y[0] == 5.0f);
        t.step_end();
        t.evict_all();
        CHECK(r.c.live == 0);
    }
}

// D-b. A defer switch turned off inside the window stranded stale entries:
// step_end skipped the flush, and the next window's epoch hid them, so a
// device op uploaded the old host value.
void defect_switch_strands_stale() {
    {
        Rig r;
        LegacyTable t(r.be);
        t.set_defer(true);
        t.step_begin();
        std::vector<float> x(4, 0.0f);
        dev_fill(t, r.be, x, 7.0f);
        t.set_defer(false);
        t.step_end();
        CHECK(t.host_stale(x.data()));  // stranded
        CHECK(x[0] == 0.0f);
        t.step_begin();
        CHECK(dev_read0(t, r.be, x) == 0.0f);  // the old host value, not 7
        t.evict_all();
    }
    for (bool dc : {false, true}) {
        Rig r;
        Table t(r.be, dc);
        t.set_defer(true);
        t.step_begin();
        std::vector<float> x(4, 0.0f);
        dev_fill(t, r.be, x, 7.0f);
        t.set_defer(false);
        t.step_end();
        CHECK(!t.host_stale(x.data()));
        CHECK(x[0] == 7.0f);
        t.step_begin();
        CHECK(dev_read0(t, r.be, x) == 7.0f);
        t.step_end();
        t.evict_all();
        CHECK(r.c.live == 0);
    }
}

// D-c. materialize() downloaded the entry's element count into the tensor
// without comparing it with the tensor's own: an entry left by a dead,
// larger tensor at a reused address overflowed the new one.
void defect_materialize_overflow() {
    {
        Rig r;
        LegacyTable t(r.be);
        t.set_defer(true);
        t.step_begin();
        std::vector<float> buf(8, 0.0f);  // a 4-element tensor followed by 4 canary floats
        dev_fill(t, r.be, buf, 9.0f);     // the dead 8-element tensor's entry
        for (size_t i = 0; i < 8; ++i) buf[i] = -2.0f;
        t.materialize(buf.data(), 4);
        CHECK(buf[7] == 16.0f);  // the canary past the 4-element tensor was overwritten
        t.discard(buf.data());
        t.step_end();
        t.evict_all();
    }
    {
        Rig r;
        Table t(r.be, false);
        t.set_defer(true);
        t.step_begin();
        std::vector<float> buf(8, 0.0f);
        dev_fill(t, r.be, buf, 9.0f);
        for (size_t i = 0; i < 8; ++i) buf[i] = -2.0f;
        CHECK(throws_with([&] { t.materialize(buf.data(), 4); }, "holds 8 floats but the tensor holds 4"));
        CHECK(buf[7] == -2.0f);
        // An entry no larger than the tensor downloads as before.
        t.materialize(buf.data(), 9);
        CHECK(buf[7] == 16.0f);
        t.step_end();
        t.evict_all();
        CHECK(r.c.live == 0);
    }
}

// D-d. A device op that wrote a parameter kept on the device
// (step_end_keeping) through to the host between the windows was
// overwritten by the kept copy at the next step_begin. (Device READS of a
// kept parameter between the windows were already right: the epoch moves
// only at step_begin, so the kept entry still matched.)
void defect_kept_between_windows() {
    {
        Rig r;
        LegacyTable t(r.be);
        t.set_defer(true);
        t.step_begin();
        std::vector<float> p(4, 1.0f);
        dev_fill(t, r.be, p, 2.0f);  // the optimizer's update, on the device
        t.step_end_keeping({p.data()});
        CHECK(dev_read0(t, r.be, p) == 2.0f);  // reads: served from the kept copy
        dev_fill(t, r.be, p, 5.0f);            // D-d: written through to the host
        CHECK(p[0] == 5.0f);
        t.step_begin();
        CHECK(dev_read0(t, r.be, p) == 2.0f);  // the write is lost to the kept copy
        t.step_end();
        CHECK(p[0] == 2.0f);
        t.evict_all();
    }
    for (bool dc : {false, true}) {
        Rig r;
        Table t(r.be, dc);
        t.set_defer(true);
        t.step_begin();
        std::vector<float> p(4, 1.0f);
        dev_fill(t, r.be, p, 2.0f);
        const size_t d2h_before = r.c.d2h;
        t.step_end_keeping({p.data()});
        CHECK(r.c.d2h == d2h_before);  // kept: not downloaded
        CHECK(t.host_stale(p.data()));
        CHECK(dev_read0(t, r.be, p) == 2.0f);
        dev_fill(t, r.be, p, 5.0f);  // write-through retires the kept copy
        CHECK(!t.host_stale(p.data()));
        CHECK(p[0] == 5.0f);
        t.step_begin();
        CHECK(dev_read0(t, r.be, p) == 5.0f);  // D-d fixed
        t.step_end();
        CHECK(p[0] == 5.0f);
        // In place between windows: the kept value is brought home first.
        t.step_begin();
        dev_fill(t, r.be, p, 1.0f);  // 1, 2, 3, 4 on the device
        t.step_end_keeping({p.data()});
        dev_fill(t, r.be, p, 0.5f, /*need_current=*/true);
        CHECK(p[0] == 1.5f && p[3] == 4.5f);
        t.evict_all();
        CHECK(r.c.live == 0);
    }
}

// D-e. A temporary that died stale inside the window (no discard) left its
// entry at an address the allocator then reused: the new tensor's device
// readers got the dead value, and step_end downloaded it over the new
// tensor's host value. Fixed for tensors allocated through out_matrix (its
// forget_dead hook); a plain Matrix(r, c) at a reused address is not covered.
void defect_dead_entry_at_reused_address() {
    {
        Rig r;
        LegacyTable t(r.be);
        t.set_defer(true);
        t.step_begin();
        std::vector<float> mem(4, 0.0f);
        dev_fill(t, r.be, mem, 6.0f);  // the temporary, deferred; it dies without discard
        t.forget_dead(mem.data());      // the new tensor at the same address (out_matrix)
        for (float& v : mem) v = 4.0f;  // host fallback writes it
        CHECK(dev_read0(t, r.be, mem) == 6.0f);  // the dead value
        t.step_end();
        CHECK(mem[0] == 6.0f);  // and step_end overwrote the new tensor
        t.evict_all();
    }
    {
        Rig r;
        Table t(r.be, false);
        t.set_defer(true);
        t.step_begin();
        std::vector<float> mem(4, 0.0f);
        dev_fill(t, r.be, mem, 6.0f);
        t.forget_dead(mem.data());
        for (float& v : mem) v = 4.0f;
        CHECK(dev_read0(t, r.be, mem) == 4.0f);
        t.step_end();
        CHECK(mem[0] == 4.0f);
        t.evict_all();
        CHECK(r.c.live == 0);
    }
    {
        Rig r;
        Table t(r.be, true);
        t.set_defer(true);
        t.step_begin();
        std::vector<float> mem(4, 0.0f);
        dev_fill(t, r.be, mem, 6.0f);
        CHECK(throws_with([&] { t.forget_dead(mem.data()); }, "never discarded"));
        t.discard(mem.data());
        t.step_end();
        // A non-stale entry is a spare buffer, not a value: forget_dead keeps it.
        t.step_begin();
        std::vector<float> y(4, 0.0f);
        dev_fill(t, r.be, y, 1.0f);
        t.materialize(y.data(), y.size());
        t.forget_dead(y.data());
        CHECK(t.entry(y.data()) != nullptr);
        t.step_end();
        // A resident (B1) tensor that died without invalidate().
        std::vector<float> w(4, 3.0f);
        t.make_resident(w.data(), 2, 2);
        CHECK(throws_with([&] { t.forget_dead(w.data()); }, "invalidate"));
        t.set_devcheck(false);
        t.forget_dead(w.data());
        CHECK(t.resident_count() == 0);
        t.evict_all();
        CHECK(r.c.live == 0);
    }
}

// ---- rules pinned (correct before and after) -----------------------------

// The B2.3 flat-loss shape (30 Aug 2026): a deferred activation feeding a
// slotted GEMM operand must be served from the value cache, never uploaded
// from host storage (which is behind: zeros then, loss exactly ln(vocab)).
void pin_value_cache_outranks_slot() {
    for (bool dc : {false, true}) {
        Rig r;
        Table t(r.be, dc);
        t.set_defer(true);
        t.set_step_residency(true);
        t.step_begin();
        std::vector<float> act(6, 0.0f);
        dev_fill(t, r.be, act, 0.25f);  // the deferred activation
        DevState* slot = nullptr;
        const size_t h2d_before = r.c.h2d;
        bool owned = true;
        float* d = t.step_operand(act.data(), 2, 3, &slot, owned);
        CHECK(!owned && d[0] == 0.25f);
        CHECK(r.c.h2d == h2d_before);  // no upload of the stale host bytes
        CHECK(slot == nullptr);         // and no slot stamped from them
        // A host-fresh parameter goes through its slot, once per window.
        std::vector<float> w(6, 2.0f);
        DevState* wslot = nullptr;
        float* dw = t.step_operand(w.data(), 3, 2, &wslot, owned);
        CHECK(!owned && dw[0] == 2.0f && wslot != nullptr);
        CHECK(t.step_operand(w.data(), 3, 2, &wslot, owned) == dw);
        CHECK(r.c.h2d == h2d_before + 1);
        t.step_end();
        CHECK(act[0] == 0.25f);
        // Next window: the slot is restamped (host may have changed between).
        w[0] = 4.0f;
        t.step_begin();
        CHECK(t.step_operand(w.data(), 3, 2, &wslot, owned)[0] == 4.0f);
        // The parameter updated on the device and kept: its slot copy is freed
        // at the first stale hit, and the kept copy serves from then on.
        dev_fill(t, r.be, w, 8.0f);
        t.step_end_keeping({w.data()});
        t.step_begin();
        const long live_before = r.c.live;
        CHECK(t.step_operand(w.data(), 3, 2, &wslot, owned)[0] == 8.0f);
        CHECK(wslot->d == nullptr && r.c.live == live_before - 1);
        t.step_end();
        t.release_slot(wslot);
        t.evict_all();
        CHECK(r.c.live == 0);
    }
}

void pin_released_reads_throw() {
    Rig r;
    Table t(r.be, false);
    t.set_defer(true);
    t.step_begin();
    std::vector<float> a(4, 0.0f);
    dev_fill(t, r.be, a, 1.0f);
    t.release(a.data());
    CHECK(!t.host_stale(a.data()));
    bool stale = true, released = false;
    t.host_read_state(a.data(), stale, released);
    CHECK(!stale && released);
    CHECK(throws_with([&] { dev_read0(t, r.be, a); }, "released activation at device operand"));
    CHECK(throws_with([&] { t.materialize(a.data(), a.size()); }, "released activation at materialize"));
    t.discard(a.data());
    t.step_end();
    t.evict_all();
    CHECK(r.c.live == 0);
}

// Deferral needs the device op set: with it off nothing defers, outputs
// write through and the host stays authoritative.
void pin_no_defer_without_ops() {
    Rig r;
    r.ops = false;
    Table t(r.be, true);
    t.set_defer(true);
    t.step_begin();
    CHECK(!t.defer_active());
    std::vector<float> y(3, 0.0f);
    dev_fill(t, r.be, y, 2.0f);
    CHECK(y[0] == 2.0f && !t.host_stale(y.data()) && t.entry_count() == 0);
    t.step_end();
    CHECK(r.c.live == 0);
}

// ---- the debug guards (devcheck on) ------------------------------------

void guard_poison_makes_raw_reads_nan() {
    Rig r;
    Table t(r.be, true);
    t.set_defer(true);
    t.step_begin();
    std::vector<float> x(5, 1.0f);
    dev_fill(t, r.be, x, 3.0f);
    CHECK(coh::poisoned(x.data(), x.size()));
    float sum = 0.0f;  // a host loop that forgot materialize()
    for (float v : x) sum += v;
    CHECK(std::isnan(sum));
    t.materialize(x.data(), x.size());
    CHECK(x[0] == 3.0f && x[4] == 7.0f);
    t.step_end();
    t.evict_all();
    // Release builds leave host storage alone.
    Rig r2;
    Table t2(r2.be, false);
    t2.set_defer(true);
    t2.step_begin();
    std::vector<float> y(5, 1.0f);
    dev_fill(t2, r2.be, y, 3.0f);
    CHECK(y[0] == 1.0f);
    t2.step_end();
    CHECK(y[0] == 3.0f);
    t2.evict_all();
}

// Host writes over an ordinary device-fresh value are NOT checked: the GPU
// materialization tests (test_fallback_materialization and others) write
// their own poison there on purpose, and the device copy stays authoritative.
void pin_host_write_over_device_fresh_value() {
    Rig r;
    Table t(r.be, true);
    t.set_defer(true);
    t.step_begin();
    std::vector<float> x(4, 0.0f);
    dev_fill(t, r.be, x, 3.0f);
    for (float& v : x) v = 13.0f;  // a test's host poison
    CHECK(t.host_stale(x.data()));
    CHECK(dev_read0(t, r.be, x) == 3.0f);
    t.materialize(x.data(), x.size());
    CHECK(x[0] == 3.0f);
    t.step_end();
    t.evict_all();
    CHECK(r.c.live == 0);
}

void guard_kept_parameter_written_between_windows() {
    Rig r;
    Table t(r.be, true);
    t.set_defer(true);
    t.step_begin();
    std::vector<float> p(4, 1.0f);
    dev_fill(t, r.be, p, 2.0f);
    t.step_end_keeping({p.data()});
    const unsigned long long epoch = t.epoch();
    p[0] = 9.0f;  // e.g. a checkpoint load straight into host storage
    CHECK(throws_with([&] { t.step_begin(); }, "kept on the device"));
    CHECK(t.epoch() == epoch && !t.in_step());  // the throw changed nothing
    t.materialize(p.data(), p.size());          // the device value wins, as before
    CHECK(p[0] == 2.0f);
    t.step_begin();
    t.step_end();
    t.evict_all();
    CHECK(r.c.live == 0);
}

void guard_slot_mutated_inside_window() {
    for (bool dc : {false, true}) {
        Rig r;
        Table t(r.be, dc);
        t.set_step_residency(true);
        t.step_begin();
        std::vector<float> w(4, 2.0f);
        DevState* slot = nullptr;
        bool owned = false;
        t.window_operand(w.data(), 2, 2, &slot, owned);
        w[1] = 3.0f;  // host mutation after the window stamped the slot
        if (dc) {
            CHECK(throws_with([&] { t.window_operand(w.data(), 2, 2, &slot, owned); }, "stamped this window"));
        } else {
            // Release builds serve the stale slot: the contract the guard checks.
            CHECK(t.window_operand(w.data(), 2, 2, &slot, owned)[1] == 2.0f);
        }
        t.step_end();
        // Between windows the mutation is legitimate: the next window restamps.
        t.step_begin();
        CHECK(t.window_operand(w.data(), 2, 2, &slot, owned)[1] == 3.0f);
        t.step_end();
        t.release_slot(slot);
        t.evict_all();
        CHECK(r.c.live == 0);
    }
}

void guard_b1_missed_invalidate() {
    Rig r;
    Table t(r.be, true);
    std::vector<float> w(4, 2.0f);
    t.make_resident(w.data(), 2, 2);
    bool owned = true;
    CHECK(t.b1_operand(w.data(), 2, 2, owned)[0] == 2.0f && !owned);
    w[0] = 5.0f;
    CHECK(throws_with([&] { t.b1_operand(w.data(), 2, 2, owned); }, "B1 resident operand"));
    CHECK(throws_with([&] { dev_read0(t, r.be, w); }, "B1 resident operand"));
    t.make_resident(w.data(), 2, 2);  // the refresh restamps it
    CHECK(t.b1_operand(w.data(), 2, 2, owned)[0] == 5.0f);
    t.invalidate(w.data());
    CHECK(t.resident_count() == 0);
    t.evict_all();
    CHECK(r.c.live == 0);
}

// ---- randomised equivalence with the legacy logic --------------------------
//
// Operation sequences that avoid every defect's trigger (no in-place write to
// a released value, no defer toggle, one size per tensor, no device write
// outside a window to a kept or released tensor, no forget_dead) must behave
// identically under both tables in release mode: the same values served to
// device readers, the same host storage, the same staleness and the same
// throws after every operation.

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 33);
    }
    uint32_t below(uint32_t n) { return next() % n; }
};

struct Side {
    std::vector<std::vector<float>> host;  // one tensor per key
    std::vector<DevState*> slots;
};

template <class T>
std::string apply(T& t, Rig& rig, Side& side, uint32_t op, size_t k, const std::vector<size_t>& cols, float val,
                  bool in_step, std::vector<float>& seen) {
    std::vector<float>& h = side.host[k];
    const size_t rows = h.size() / cols[k];
    try {
        switch (op) {
            case 0: t.step_begin(); break;
            case 1: t.step_end(); break;
            case 2: {
                std::vector<const float*> keep;
                for (size_t j = 0; j < side.host.size(); j += 2) keep.push_back(side.host[j].data());
                t.step_end_keeping(keep);
                break;
            }
            case 3: dev_fill(t, rig.be, h, val, false); break;
            case 4: dev_fill(t, rig.be, h, val, true); break;
            case 5: seen.push_back(dev_read0(t, rig.be, h)); break;
            case 6: {
                bool owned = false;
                float* d = t.step_operand(h.data(), rows, cols[k], &side.slots[k], owned);
                seen.push_back(d[h.size() - 1]);
                if (owned) rig.be.free(d);
                break;
            }
            case 7: {
                bool owned = false;
                float* d = t.step_operand(h.data(), rows, cols[k], nullptr, owned);
                seen.push_back(d[0]);
                if (owned) rig.be.free(d);
                break;
            }
            case 8: t.materialize(h.data(), h.size()); break;
            case 9: t.discard(h.data()); break;
            case 10: t.release(h.data()); break;
            case 11:
                for (float& v : h) v = val;  // a legitimate host write (host authoritative)
                break;
            case 12: t.make_resident(h.data(), rows, cols[k]); break;
            case 13: t.invalidate(h.data()); break;
            case 14: t.materialize_all(); break;
        }
    } catch (const std::runtime_error& e) {
        (void)in_step;
        return std::string("throw:") + (std::strstr(e.what(), "released") ? "released" : e.what());
    }
    return "ok";
}

void equivalence_with_legacy() {
    const std::vector<size_t> cols = {3, 2, 5, 1, 4};
    const std::vector<size_t> sizes = {6, 8, 5, 3, 12};
    size_t ops_run = 0, reads = 0;
    for (uint64_t seed = 1; seed <= 300; ++seed) {
        Lcg g{seed};
        Rig ra, rb;
        LegacyTable a(ra.be);
        Table b(rb.be, false);
        a.set_defer(true);
        b.set_defer(true);
        const bool sr = g.below(2) == 0;
        a.set_step_residency(sr);
        b.set_step_residency(sr);
        Side sa, sb;
        for (size_t s : sizes) {
            sa.host.emplace_back(s, 0.5f);
            sb.host.emplace_back(s, 0.5f);
        }
        sa.slots.assign(sizes.size(), nullptr);
        sb.slots.assign(sizes.size(), nullptr);
        bool in_step = false;
        for (int i = 0; i < 400; ++i) {
            uint32_t op = g.below(15);
            const size_t k = g.below(static_cast<uint32_t>(sizes.size()));
            const float val = static_cast<float>(g.below(1000)) * 0.25f;
            const float* kb = sb.host[k].data();
            const auto* e = b.entry(kb);
            const bool released = e != nullptr && e->released;
            const bool stale = b.host_stale(kb);
            // Avoid the defects' triggers and host writes over device-fresh
            // values (a lost update under both: not a comparison of interest).
            if (op == 0 && in_step) op = 1;
            if ((op == 1 || op == 2) && !in_step) op = 0;
            if (op == 4 && released) op = 3;
            if ((op == 3 || op == 4) && !in_step && (released || stale)) continue;
            if (op == 11 && (stale || released)) continue;
            std::vector<float> seen_a, seen_b;
            const std::string ra_s = apply(a, ra, sa, op, k, cols, val, in_step, seen_a);
            const std::string rb_s = apply(b, rb, sb, op, k, cols, val, in_step, seen_b);
            if (op == 0) in_step = true;
            if (op == 1 || op == 2) in_step = false;
            ++ops_run;
            reads += seen_b.size();
            if (ra_s != rb_s || seen_a != seen_b) {
                std::fprintf(stderr, "seed %llu op %d (%u on key %zu): legacy %s, new %s\n",
                             static_cast<unsigned long long>(seed), i, op, k, ra_s.c_str(), rb_s.c_str());
                CHECK(false);
            }
            for (size_t j = 0; j < sizes.size(); ++j) {
                CHECK(sa.host[j] == sb.host[j]);
                CHECK(a.host_stale(sa.host[j].data()) == b.host_stale(sb.host[j].data()));
            }
        }
        if (in_step) {
            a.step_end();
            b.step_end();
        }
        for (size_t j = 0; j < sizes.size(); ++j) CHECK(sa.host[j] == sb.host[j]);
        for (DevState* s : sa.slots)
            if (s) a.release_slot(s);
        for (DevState* s : sb.slots)
            if (s) b.release_slot(s);
        a.evict_all();
        b.evict_all();
        CHECK(ra.c.live == 0 && rb.c.live == 0);
        CHECK(ra.c.h2d == rb.c.h2d && ra.c.d2h == rb.c.d2h);
    }
    std::printf("equivalence: %zu operations, %zu device reads compared over 300 sequences\n", ops_run, reads);
}

}  // namespace

int main() {
    defect_released_inplace();
    defect_switch_strands_stale();
    defect_materialize_overflow();
    defect_kept_between_windows();
    defect_dead_entry_at_reused_address();
    pin_value_cache_outranks_slot();
    pin_released_reads_throw();
    pin_no_defer_without_ops();
    guard_poison_makes_raw_reads_nan();
    pin_host_write_over_device_fresh_value();
    guard_kept_parameter_written_between_windows();
    guard_slot_mutated_inside_window();
    guard_b1_missed_invalidate();
    equivalence_with_legacy();
    std::puts("{\"pass\":true,\"legacy_defects_reproduced\":5,\"fixed\":4,\"narrowed\":1,\"guards\":4,"
              "\"equivalence_sequences\":300}");
    return 0;
}
