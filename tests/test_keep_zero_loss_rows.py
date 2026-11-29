"""data.keep_zero_loss_rows (the transfer programme's Stage 2 pads): a segments row with no loss segment is kept at its
position, adds nothing to the loss, its normaliser or the gradient, and nothing changes when the flag is off. Claude
Opus 5.5, 30 Nov 2026. CPU only (CUDA_VISIBLE_DEVICES empty); tiny model, so each run takes seconds.

    MTSTUDIO_VOCAB=<vocab.gguf> [MTSTUDIO=build/mtstudio] [MTSTUDIO_REF=<a c5295cd1 build>] python3 -m pytest -q \\
        tests/test_keep_zero_loss_rows.py

MTSTUDIO_REF is the trainer at c5295cd1 (before the flag); without it the byte-identity tests against it are skipped.
"""
import hashlib
import json
import os
import struct
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("MTSTUDIO", os.path.join(HERE, "..", "build", "mtstudio"))
REF = os.environ.get("MTSTUDIO_REF", "")
VOCAB = os.environ.get("MTSTUDIO_VOCAB", "")
pytestmark = pytest.mark.skipif(not (VOCAB and os.path.exists(VOCAB) and os.path.exists(BIN)),
                                reason="needs MTSTUDIO_VOCAB and a built mtstudio")
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


class MT19937:
    """std::mt19937 (init_genrand), the trainer's draw stream."""

    def __init__(self, seed):
        self.mt = [0] * 624
        self.i = 624
        self.mt[0] = seed & 0xFFFFFFFF
        for k in range(1, 624):
            self.mt[k] = (1812433253 * (self.mt[k - 1] ^ (self.mt[k - 1] >> 30)) + k) & 0xFFFFFFFF

    def __call__(self):
        if self.i >= 624:
            for k in range(624):
                y = (self.mt[k] & 0x80000000) | (self.mt[(k + 1) % 624] & 0x7FFFFFFF)
                self.mt[k] = self.mt[(k + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            self.i = 0
        y = self.mt[self.i]
        self.i += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        return y ^ (y >> 18)


def draws(n_rows, seed, steps, batch):
    val_start = n_rows - max(1, n_rows // 20)
    g = MT19937((123 + 1000003 * seed) & 0xFFFFFFFF)
    return [[g() % val_start for _ in range(batch)] for _ in range(steps)], val_start


def fnv(step_draws):
    h = 1469598103934665603
    for e in step_draws:
        h = ((h ^ e) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def row(k):
    a, b = 3 + k % 17, 5 + (7 * k) % 23
    words = " ".join(["please"] * (k % 5))
    return {"segments": [{"text": f"<|user|>{words} Add {a} and {b}.<|assistant|>", "loss": False},
                         {"text": f"The sum is {a + b}." if k % 2 else str(a + b), "loss": True}]}


PAD = {"segments": [{"text": "<|user|>Hello there.<|assistant|>Hi, how can I help?", "loss": False}]}


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def spec(tmp, name, packet, keep=None, steps=3, batch=4, T=128, seed=1, clip=1.0, lr=1e-3):
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    data = {"vocab": VOCAB, "vocab_cap": 16384, "T": T, "sft_examples": packet}
    if keep is not None:
        data["keep_zero_loss_rows"] = keep
    s = {"arch": {"preset": "llama-tiny", "rope_heads": "all", "custom": {"d": 32, "layers": 2, "heads": 2, "d_ff": 64},
                  "state_tokens": {"k": 4, "mask": "causal"}},
         "data": data,
         "train": {"objective": "sft", "steps": steps, "lr": lr, "batch": batch, "accum": 1, "clip": clip,
                   "eval_every": 1000, "eval_batch": 2, "checkpoint_every": 1000, "gradmap_every": 0, "seed": seed,
                   "optimizer": "adamw", "eval_examples": 2},
         "export": {"formats": []}, "out_dir": os.path.join(d, "out")}
    p = os.path.join(d, "spec.json")
    json.dump(s, open(p, "w"), indent=1)
    return p, d


def run(binary, sp, d, grad_dump=False):
    env = dict(ENV)
    if grad_dump:
        env["MTSTUDIO_GRAD_DUMP"] = os.path.join(d, "grads")
    p = subprocess.run([binary, "run", sp], capture_output=True, text=True, cwd=d, env=env)
    assert p.returncode == 0, p.stderr[-2000:]
    return open(os.path.join(d, "out", "events.jsonl"), "rb").read()


def dump(binary, sp, d):
    out = os.path.join(d, "rows.jsonl")
    p = subprocess.run([binary, "sft-dump", sp, "--out", out], capture_output=True, text=True, env=ENV)
    return p, (open(out, "rb").read() if p.returncode == 0 else None)


def stable(events):
    """The events, less the two fields that differ between identical runs: the done event's wall_seconds and the export
    event's absolute path (its file name is kept)."""
    out = []
    for x in events.decode().splitlines():
        e = json.loads(x)
        e.pop("wall_seconds", None)
        if "path" in e:
            e["path"] = os.path.basename(e["path"])
        out.append(e)
    return out


def steps_of(events):
    return [json.loads(x) for x in events.decode().splitlines() if '"event":"step"' in x]


def grads(d, step):
    base = os.path.join(d, "grads", f"grads_{step}")
    names = json.load(open(base + ".json"))
    raw = open(base + ".f32", "rb").read()
    out, off = {}, 0
    for name, r, c in names:
        n = r * c
        out[name] = struct.unpack_from(f"<{n}f", raw, off)
        off += 4 * n
    assert off == len(raw)
    return out


def trace_rows():
    body = [row(k) for k in range(22)]
    pads_at = (2, 5, 9, 13, 17, 21, 26)
    it = iter(body)
    return [PAD if i in pads_at else next(it) for i in range(29)], pads_at


def test_flag_on_keeps_every_row_in_order(tmp_path):
    rows, pads_at = trace_rows()
    pk = write(os.path.join(tmp_path, "trace.jsonl"), rows)
    p_on, d_on = spec(str(tmp_path), "on", pk, keep=True)
    r, out = dump(BIN, p_on, d_on)
    assert r.returncode == 0, r.stderr
    summ = json.loads([x for x in r.stdout.splitlines() if x.startswith("{")][-1])
    assert summ["rows"] == 29 and summ["val_start"] == 29 - max(1, 29 // 20) == 28
    assert summ["zero_loss_rows"] == 7 and summ["state_rows_dropped"] == 0
    m = [sum(json.loads(x)["m"]) for x in out.decode().splitlines()]
    assert [i for i, k in enumerate(m) if k == 0] == list(pads_at)
    # the rows with targets are the control packet's rows, in order, with the same targets
    pc = write(os.path.join(tmp_path, "nopads.jsonl"), [x for x in rows if x is not PAD])
    p_c, d_c = spec(str(tmp_path), "control", pc)
    r2, out2 = dump(BIN, p_c, d_c)
    assert r2.returncode == 0
    kept = [x for x, k in zip(out.decode().splitlines(), m) if k]
    assert kept == out2.decode().splitlines()
    ev = run(BIN, p_on, d_on)
    z = [e for e in stable(ev) if e.get("event") == "zero_loss_rows"]
    assert z == [{"event": "zero_loss_rows", "kept": 7, "train_rows_with_targets": sum(1 for k in m[:28] if k)}]
    data = [e for e in stable(ev) if e.get("event") == "data"][0]
    assert data["examples"] == 29 and data["val_examples"] == 1


def test_flag_off_refuses_or_drops_as_before(tmp_path):
    rows, _ = trace_rows()
    pk = write(os.path.join(tmp_path, "trace.jsonl"), rows)
    p_off, d_off = spec(str(tmp_path), "off", pk, keep=False)
    p_abs, d_abs = spec(str(tmp_path), "absent", pk)
    r1, o1 = dump(BIN, p_off, d_off)
    r2, o2 = dump(BIN, p_abs, d_abs)
    assert r1.returncode == 0 and r1.stdout == r2.stdout and o1 == o2
    summ = json.loads([x for x in r1.stdout.splitlines() if x.startswith("{")][-1])
    assert summ["rows"] == 22 and summ["state_rows_dropped"] == 7 and "zero_loss_rows" not in summ
    assert stable(run(BIN, p_off, d_off)) == stable(run(BIN, p_abs, d_abs))


def test_flag_rejects_a_non_boolean(tmp_path):
    pk = write(os.path.join(tmp_path, "p.jsonl"), [row(k) for k in range(8)])
    sp, d = spec(str(tmp_path), "bad", pk, keep="yes")
    p = subprocess.run([BIN, "sft-dump", sp, "--out", os.path.join(d, "x.jsonl")], capture_output=True, text=True, env=ENV)
    assert p.returncode != 0 and "keep_zero_loss_rows" in p.stderr


def test_flag_on_without_pads_changes_nothing_but_its_event(tmp_path):
    pk = write(os.path.join(tmp_path, "p.jsonl"), [row(k) for k in range(60)])
    p_on, d_on = spec(str(tmp_path), "on", pk, keep=True, steps=4)
    p_off, d_off = spec(str(tmp_path), "off", pk, steps=4)
    on = [e for e in stable(run(BIN, p_on, d_on)) if e.get("event") != "zero_loss_rows"]
    off = stable(run(BIN, p_off, d_off))
    assert on == off


@pytest.mark.skipif(not (REF and os.path.exists(REF)), reason="needs MTSTUDIO_REF, the trainer at c5295cd1")
@pytest.mark.parametrize("packet", ["trace", "production_like"])
def test_flag_off_byte_identical_to_c5295cd1(tmp_path, packet):
    if packet == "trace":
        rows, _ = trace_rows()
    else:
        rows = [row(k) for k in range(300)]
    pk = write(os.path.join(tmp_path, f"{packet}.jsonl"), rows)
    p_new, d_new = spec(str(tmp_path), "new", pk, steps=5)
    p_ref, d_ref = spec(str(tmp_path), "ref", pk, steps=5)
    rn, on = dump(BIN, p_new, d_new)
    rr, orf = dump(REF, p_ref, d_ref)
    assert (rn.returncode, rn.stdout, on) == (rr.returncode, rr.stdout, orf)
    en, er = run(BIN, p_new, d_new), run(REF, p_ref, d_ref)
    assert stable(en) == stable(er)
    assert [(s["step"], s["loss"], s["grad_norm"], s["sft_rows_hash"]) for s in steps_of(en)] == \
        [(s["step"], s["loss"], s["grad_norm"], s["sft_rows_hash"]) for s in steps_of(er)]


def paired_packets(seed, steps, batch_a, pads_a, n_a, n_b):
    """Packet A (batch_a, pads at the given draw slots of each step) and packet B (batch_a - len(pads_a), A's non-pad
    rows of each step at B's draws of that step, in order). Rows never drawn in these steps are fresh trained rows."""
    da, _ = draws(n_a, seed, steps, batch_a)
    batch_b = batch_a - len(pads_a)
    db, _ = draws(n_b, seed, steps, batch_b)
    flat_a = [e for s in da for e in s]
    flat_b = [e for s in db for e in s]
    assert len(set(flat_a)) == len(flat_a) and len(set(flat_b)) == len(flat_b), "choose sizes with distinct draws"
    A = [row(1000 + i) for i in range(n_a)]
    content = 0
    for t in range(steps):
        for j, e in enumerate(da[t]):
            A[e] = PAD if j in pads_a else row(content)
            content += 1
    B = [row(5000 + i) for i in range(n_b)]
    for t in range(steps):
        keep = [A[e] for j, e in enumerate(da[t]) if j not in pads_a]
        for j, e in enumerate(db[t]):
            B[e] = keep[j]
    return A, B, da, db, batch_b


def distinct_seed(steps, batch_a, n_pads, n_a, n_b):
    """The first trainer seed at which both packets' draws over these steps hit distinct rows."""
    for seed in range(1, 200):
        fa = [e for s in draws(n_a, seed, steps, batch_a)[0] for e in s]
        fb = [e for s in draws(n_b, seed, steps, batch_a - n_pads)[0] for e in s]
        if len(set(fa)) == len(fa) and len(set(fb)) == len(fb):
            return seed
    raise AssertionError("no seed with distinct draws")


def test_pads_contribute_exactly_zero_gradient(tmp_path):
    steps, batch_a, pads_a = 2, 8, (1, 5)
    seed = distinct_seed(steps, batch_a, len(pads_a), 400, 500)
    A, B, da, db, batch_b = paired_packets(seed, steps, batch_a, pads_a, 400, 500)
    pa = write(os.path.join(tmp_path, "a.jsonl"), A)
    pb = write(os.path.join(tmp_path, "b.jsonl"), B)
    sa, dA = spec(str(tmp_path), "a", pa, keep=True, steps=steps, batch=batch_a, clip=1e9, lr=1e-4, seed=seed)
    sb, dB = spec(str(tmp_path), "b", pb, keep=True, steps=steps, batch=batch_b, clip=1e9, lr=1e-4, seed=seed)
    ea, eb = steps_of(run(BIN, sa, dA, grad_dump=True)), steps_of(run(BIN, sb, dB, grad_dump=True))
    # the replay is the trainer's draw rule
    assert [s["sft_rows_hash"] for s in ea] == [fnv(x) for x in da]
    assert [s["sft_rows_hash"] for s in eb] == [fnv(x) for x in db]
    for t in (1, 2):
        ga, gb = grads(dA, t), grads(dB, t)
        assert ga.keys() == gb.keys()
        for k in ga:
            scale = max(1e-12, max(abs(v) for v in ga[k]))
            worst = max(abs(x - y) for x, y in zip(ga[k], gb[k]))
            assert worst <= 1e-5 * scale + 1e-10, (t, k, worst, scale)
        la, lb = ea[t - 1]["loss"], eb[t - 1]["loss"]
        assert abs(la - lb) <= 1e-6 * abs(la), (t, la, lb)
    # power: replacing one of B's rows in step 1 by another trained row moves the gradient well past the tolerance
    B2 = list(B)
    B2[db[0][0]] = row(9999)
    pb2 = write(os.path.join(tmp_path, "b2.jsonl"), B2)
    sb2, dB2 = spec(str(tmp_path), "b2", pb2, keep=True, steps=1, batch=batch_b, clip=1e9, lr=1e-4, seed=seed)
    run(BIN, sb2, dB2, grad_dump=True)
    ga, gb2 = grads(dA, 1), grads(dB2, 1)
    assert any(max(abs(x - y) for x, y in zip(ga[k], gb2[k])) > 1e-3 * max(1e-12, max(abs(v) for v in ga[k]))
               for k in ga)


def test_packets_are_written_deterministically(tmp_path):
    seed = distinct_seed(2, 8, 2, 400, 500)
    a1, b1, *_ = paired_packets(seed, 2, 8, (1, 5), 400, 500)
    a2, b2, *_ = paired_packets(seed, 2, 8, (1, 5), 400, 500)
    assert hashlib.sha256(json.dumps(a1).encode()).digest() == hashlib.sha256(json.dumps(a2).encode()).digest()
    assert b1 == b2
