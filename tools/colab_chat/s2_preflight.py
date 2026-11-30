#!/usr/bin/env python3
"""The transfer programme's Stage 2 main arms: A1's CUDA preflight, on the pod before any arm job (the research tree's
AI_ML/transfer_programme/stage2/REGISTRATION_MAIN.md, section 10 row 10: the coordinator's ruling of 30 Nov 2026).
Claude Opus 5.5, 30 Nov 2026. Every arm job of A1 runs "after" this one, so a failure here marks them FAILED and the
session ends before any arm trains.

    python3 tools/colab_chat/s2_preflight.py --out DIR --upload DIR [--bin MTSTUDIO] [--ref-bin REF | --build-ref]

  (a) data.keep_zero_loss_rows on, on this build (the CUDA build on the pod): two steps of pf_a.jsonl (batch 8, pads in
      two slots a step) against pf_b.jsonl (the same steps' other rows at batch 6) and one step of pf_b2.jsonl (one row
      changed), at the jobs' D1 spec from sft_tlN250; every parameter's gradient before clipping (MTSTUDIO_GRAD_DUMP).
      Passes when both runs' draws are the replayed ones (sft_rows_hash), every value is finite, the worst relative
      gradient difference over every tensor and both steps is at most GRAD_TOL and the loss difference at most LOSS_TOL
      relative, and the one-row control moves the gradient by more than POWER_MIN (so the comparison can see a row).
  (b) the flag off, on this build and on c5295cd1's (built here from the same clone with the same CUDA settings, or
      --ref-bin): three steps of pf_trace.jsonl at the jobs' batch; the step losses within the parity rule (5e-5
      nats) and the loader's events equal.
Writes DIR/preflight.json; exits 1 unless (a) and (b) both pass.
"""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s2_jobs as J  # noqa: E402

GRAD_TOL, LOSS_TOL, POWER_MIN, PARITY = 1e-2, 1e-3, 0.1, 5e-5
REF_COMMIT = "c5295cd1"
TINY = False


def spec(upload, packet, out_dir, batch, steps, seed, keep, clip=1e9):
    s = J.main_spec("F1I100", "N250", seed)
    s["data"]["vocab"] = f"{upload}/vocab.gguf"
    s["data"]["sft_examples"] = f"{upload}/{packet}"
    s["train"]["init_from"] = f"{upload}/sft_tlN250.safetensors"
    if keep:
        s["data"]["keep_zero_loss_rows"] = True
    else:
        s["data"].pop("keep_zero_loss_rows", None)
    s["train"].update({"steps": steps, "batch": batch, "clip": clip, "eval_every": 100000, "checkpoint_every": 100000})
    s["export"] = {"formats": []}
    s["out_dir"] = out_dir
    if TINY:            # a home dry run of this script's logic on CPU only: tiny dimensions, no start weights
        s["arch"]["custom"] = {"d": 64, "layers": 2, "heads": 2, "d_ff": 128}
        s["train"].pop("init_from", None)
        if packet != "pf_trace.jsonl":
            s["data"]["T"] = 256         # (a)'s rows are short; the logits at T 1,024 would pass the home memory rule
    return s


def run(binary, s, d, grads=False):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "spec.json")
    json.dump(s, open(p, "w"), indent=1)
    env = dict(os.environ)
    env.pop("MTSTUDIO_GRAD_DUMP", None)
    if grads:
        env["MTSTUDIO_GRAD_DUMP"] = os.path.join(d, "grads")
    r = subprocess.run([binary, "run", p], cwd=d, env=env, capture_output=True, text=True, timeout=3600)
    ev = [json.loads(x) for x in open(os.path.join(s["out_dir"], "events.jsonl"))] if os.path.exists(
        os.path.join(s["out_dir"], "events.jsonl")) else []
    return r.returncode, r.stderr[-1500:], ev


def grads(d, step):
    base = os.path.join(d, "grads", f"grads_{step}")
    names = json.load(open(base + ".json"))
    raw = np.fromfile(base + ".f32", dtype="<f4")
    out, off = {}, 0
    for name, r, c in names:
        out[name] = raw[off:off + r * c]
        off += r * c
    if off != raw.size:
        raise ValueError("gradient dump size mismatch")
    return out


def worst_rel(ga, gb):
    w = 0.0
    for k in ga:
        a, b = ga[k].astype(np.float64), gb[k].astype(np.float64)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return float("inf")
        w = max(w, float(np.max(np.abs(a - b)) / max(1e-30, float(np.max(np.abs(a))))))
    return w


def steps_of(ev):
    return [e for e in ev if e.get("event") == "step"]


def build_ref(repo, root):
    ref = os.path.join(root, "pk_ref")
    binp = os.path.join(ref, "build_cuda", "mtstudio")
    if os.path.exists(binp):
        return binp
    subprocess.run(["git", "-C", repo, "worktree", "add", "-f", ref, REF_COMMIT], check=True)
    cap = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True,
                         text=True, check=True).stdout.split()[0].replace(".", "")
    b = os.path.join(ref, "build_cuda")
    os.makedirs(b, exist_ok=True)
    subprocess.run(["cmake", "..", "-DCMAKE_BUILD_TYPE=Release", "-DMICROTORCH_CUDA=ON", "-DCUDA_ENABLED=ON",
                    f"-DCMAKE_CUDA_ARCHITECTURES={cap}"], cwd=b, check=True, capture_output=True)
    subprocess.run(["make", f"-j{os.cpu_count()}", "mtstudio"], cwd=b, check=True, capture_output=True, timeout=3600)
    return binp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--upload", required=True)
    ap.add_argument("--bin", default="/content/pk/build_cuda/mtstudio")
    ap.add_argument("--ref-bin")
    ap.add_argument("--repo", default="/content/pk")
    ap.add_argument("--root", default="/content")
    ap.add_argument("--tiny", action="store_true", help="home dry run of the logic only (CPU, tiny model)")
    a = ap.parse_args(argv)
    global TINY
    TINY = a.tiny
    os.makedirs(a.out, exist_ok=True)
    pf = json.load(open(os.path.join(a.upload, "preflight_packets.json")))
    rec = {"producer": "tools/colab_chat/s2_preflight.py, Claude Opus 5.5, 30 Nov 2026", "tolerances":
           {"grad_rel": GRAD_TOL, "loss_rel": LOSS_TOL, "power_min": POWER_MIN, "parity_nats": PARITY},
           "cpu_reference": {"grad_worst_relative": 4.1e-7, "source": "stage2/checks/trainer_flag_trace.json"}}
    # (a) pads in against pads removed, with the flag on
    seed, ba, bb = pf["seed"], pf["batch_a"], pf["batch_b"]
    runs = {}
    for name, packet, batch, steps in (("a", "pf_a.jsonl", ba, 2), ("b", "pf_b.jsonl", bb, 2), ("b2", "pf_b2.jsonl", bb, 1)):
        d = os.path.join(a.out, f"run_{name}")
        rc, err, ev = run(a.bin, spec(a.upload, packet, os.path.join(d, "out"), batch, steps, seed, True), d, grads=True)
        runs[name] = {"rc": rc, "err": err, "ev": ev, "dir": d}
    ok_a, why = True, []
    if any(r["rc"] for r in runs.values()):
        ok_a, why = False, [f"{k}: exit {r['rc']}: {r['err'][-300:]}" for k, r in runs.items() if r["rc"]]
    else:
        ha = [e.get("sft_rows_hash") for e in steps_of(runs["a"]["ev"])]
        hb = [e.get("sft_rows_hash") for e in steps_of(runs["b"]["ev"])]
        if ha != pf["fnv_a"] or hb != pf["fnv_b"]:
            ok_a, why = False, why + ["the drawn rows differ from the replay"]
        la = [e["loss"] for e in steps_of(runs["a"]["ev"])]
        lb = [e["loss"] for e in steps_of(runs["b"]["ev"])]
        loss_rel = max(abs(x - y) / abs(x) for x, y in zip(la, lb)) if la and lb else float("inf")
        g_worst = max(worst_rel(grads(runs["a"]["dir"], t), grads(runs["b"]["dir"], t)) for t in (1, 2))
        power = worst_rel(grads(runs["a"]["dir"], 1), grads(runs["b2"]["dir"], 1))
        rec["a"] = {"grad_worst_relative": g_worst, "loss_worst_relative": loss_rel, "power_one_row_changed": power,
                    "losses_pads_in": la, "losses_pads_removed": lb,
                    "zero_loss_rows": [e for e in runs["a"]["ev"] if e.get("event") == "zero_loss_rows"]}
        if not (math.isfinite(g_worst) and g_worst <= GRAD_TOL and loss_rel <= LOSS_TOL and power > POWER_MIN):
            ok_a, why = False, why + [f"grad {g_worst}, loss {loss_rel}, power {power}"]
    rec["a_pass"], rec["a_why"] = ok_a, why
    # (b) the flag off against c5295cd1, on the trace packet
    ok_b, why_b = True, []
    try:
        ref = a.ref_bin or build_ref(a.repo, a.root)
        out = {}
        for name, binary in (("new", a.bin), ("ref", ref)):
            d = os.path.join(a.out, f"trace_{name}")
            batch = 2 if TINY else 16        # the jobs' batch on the pod; 2 for a home dry run's memory
            rc, err, ev = run(binary, spec(a.upload, "pf_trace.jsonl", os.path.join(d, "out"), batch, 3, 1, False,
                                           clip=1.0), d)
            out[name] = (rc, err, ev)
        if out["new"][0] or out["ref"][0]:
            ok_b, why_b = False, [f"exit codes {out['new'][0]}, {out['ref'][0]}"]
        else:
            ln = [e["loss"] for e in steps_of(out["new"][2])]
            lr_ = [e["loss"] for e in steps_of(out["ref"][2])]
            diff = max(abs(x - y) for x, y in zip(ln, lr_)) if len(ln) == len(lr_) == 3 else float("inf")
            lo = [{k: v for k, v in e.items() if k != "wall_seconds"} for e in out["new"][2]
                  if e.get("event") in ("data", "state_tokens")]
            lr2 = [{k: v for k, v in e.items() if k != "wall_seconds"} for e in out["ref"][2]
                   if e.get("event") in ("data", "state_tokens")]
            rec["b"] = {"losses_new": ln, "losses_ref": lr_, "worst_abs_nats": diff, "loader_events_equal": lo == lr2,
                        "ref_bin": ref}
            if not (diff <= PARITY and lo == lr2):
                ok_b, why_b = False, [f"loss difference {diff} nats or loader events differ"]
    except Exception as e:  # noqa: BLE001
        ok_b, why_b = False, [f"{type(e).__name__}: {e}"]
    rec["b_pass"], rec["b_why"] = ok_b, why_b
    rec["pass"] = ok_a and ok_b
    with open(os.path.join(a.out, "preflight.json"), "w") as f:
        json.dump(rec, f, indent=1)
    for name in ("a", "b", "b2"):                 # the dumps are large; the record holds what they showed
        subprocess.run(["rm", "-rf", os.path.join(a.out, f"run_{name}", "grads")])
    print(json.dumps({"pass": rec["pass"], "a": rec.get("a", {}).get("grad_worst_relative"),
                      "b": rec.get("b", {}).get("worst_abs_nats")}))
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
