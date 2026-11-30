#!/usr/bin/env python3
"""The transfer programme's Stage 2 main arms: A1's CUDA preflight, on the pod before any arm job (the research tree's
AI_ML/transfer_programme/stage2/REGISTRATION_MAIN.md, section 10 row 10: the coordinator's ruling of 30 Nov 2026).
Claude Opus 5.5, 30 Nov 2026; hardened the same day for GPT's delta audit (points 1 and 2). Every A1 arm job runs
"after" this one, so a failure marks them FAILED and the session ends before any arm trains.

    python3 tools/colab_chat/s2_preflight.py --out DIR --upload DIR [--bin MTSTUDIO] [--ref-bin REF] [--tiny]

Every run starts in a fresh directory; every value is required: exact step ids, finite losses, non-empty gradients with
the same tensor names and shapes, the draws equal to the replay (sft_rows_hash), the trainer's kept-pad count.
  (a) the flag on, this build, the jobs' D1 spec from sft_tlN250, gradients dumped before clipping (clip off):
      A    pf_a.jsonl at the production batch of 16, four pads a step (the main packets' own pad row), 2 steps;
      Arep A again (CUDA's own repeatability, reported);
      B    pf_b.jsonl: the same steps' other rows, in order, at batch 12, 2 steps;
      B2   pf_b2.jsonl: B with one supervised row changed, 1 step (power: B against B2);
      A3   pf_a3.jsonl: A with the pads' reply supervised, 1 step (sensitivity to a pad that trains: A against A3).
      Pass: A against B within GRAD_TOL (worst relative over every tensor and both steps) and LOSS_TOL; B2 and A3 each
      move the gradient by more than POWER_MIN.
  (a2) the update path the arms use (dump unset, production clipping at 1): A and B for 2 steps and B2 for 2 steps,
      exported; per tensor the relative L2 difference of the two updates (weights minus the start weights). Pass: A
      against B within UPD_TOL, B against B2 above UPD_POWER_MIN.
  (b) the flag off, this build against c5295cd1 built fresh here (the full hash resolved, its worktree's HEAD checked):
      pf_trace.jsonl, 3 steps at the jobs' batch and clipping. Pass: three step losses each within the parity rule
      (5e-5 nats), the draws equal, and the loader's events non-empty and equal.
The record names the build (both binaries' sha256, which must differ), the GPU, the pod and whether --tiny was set (a
home dry run of the logic, never a pass for A1). Writes DIR/preflight.json; exits 1 unless (a), (a2) and (b) pass.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s2_jobs as J  # noqa: E402

GRAD_TOL, LOSS_TOL, POWER_MIN, PARITY = 1e-2, 1e-3, 0.1, 5e-5
UPD_TOL, UPD_POWER_MIN = 1e-2, 0.05
REF_COMMIT = "c5295cd1"
TINY = False


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def spec(upload, packet, out_dir, batch, steps, seed, keep, clip=1e9, export=False):
    s = J.main_spec("F1I100", "N250", seed)
    s["data"]["vocab"] = f"{upload}/vocab.gguf"
    s["data"]["sft_examples"] = f"{upload}/{packet}"
    s["train"]["init_from"] = f"{upload}/sft_tlN250.safetensors"
    if keep:
        s["data"]["keep_zero_loss_rows"] = True
    else:
        s["data"].pop("keep_zero_loss_rows", None)
    # one evaluation at the last step: its event's eval_device is the trainer's own evidence that it ran on the device
    # (evaluation draws from its own stream and changes no training draw)
    s["train"].update({"steps": steps, "batch": batch, "clip": clip, "eval_every": steps, "eval_examples": 2,
                       "checkpoint_every": 100000})
    s["export"] = {"formats": ["safetensors"] if export else []}
    s["out_dir"] = out_dir
    if TINY:            # a home dry run of this script's logic on CPU only: tiny dimensions, no start weights
        s["arch"]["custom"] = {"d": 64, "layers": 2, "heads": 2, "d_ff": 128}
        s["train"].pop("init_from", None)
        if packet != "pf_trace.jsonl":
            s["data"]["T"] = 256         # the rows are short; the logits at T 1,024 would pass the home memory rule
    return s


def run(binary, s, d, grads=False):
    if os.path.exists(d):
        shutil.rmtree(d)                 # fresh: never an earlier attempt's outputs
    os.makedirs(d)
    p = os.path.join(d, "spec.json")
    json.dump(s, open(p, "w"), indent=1)
    env = dict(os.environ)
    env.pop("MTSTUDIO_GRAD_DUMP", None)
    if grads:
        env["MTSTUDIO_GRAD_DUMP"] = os.path.join(d, "grads")
    r = subprocess.run([binary, "run", p], cwd=d, env=env, capture_output=True, text=True, timeout=3600)
    evp = os.path.join(s["out_dir"], "events.jsonl")
    ev = [json.loads(x) for x in open(evp)] if os.path.exists(evp) else []
    return {"rc": r.returncode, "err": r.stderr[-800:], "ev": ev, "dir": d, "out": s["out_dir"], "steps": s["train"]["steps"]}


def steps_ok(r, n, hashes=None):
    st = [e for e in r["ev"] if e.get("event") == "step"]
    if r["rc"] != 0 or [e.get("step") for e in st] != list(range(1, n + 1)) or not all(finite(e.get("loss")) for e in st):
        return False
    return hashes is None or [e.get("sft_rows_hash") for e in st] == list(hashes[:n])


def losses(r):
    return [e["loss"] for e in r["ev"] if e.get("event") == "step"]


def data_tokens(r):
    d = [e for e in r["ev"] if e.get("event") == "data"]
    return d[0].get("tokens") if len(d) == 1 else None


def on_device(r):
    ev = [e for e in r["ev"] if e.get("event") == "eval"]
    return bool(ev) and all(e.get("eval_device") is True for e in ev)


def kept(r):
    z = [e for e in r["ev"] if e.get("event") == "zero_loss_rows"]
    return z[0].get("kept") if len(z) == 1 else None


def grads(d, step):
    base = os.path.join(d, "grads", f"grads_{step}")
    names = json.load(open(base + ".json"))
    raw = np.fromfile(base + ".f32", dtype="<f4")
    out, off = {}, 0
    for name, r, c in names:
        out[name] = (raw[off:off + r * c], (r, c))
        off += r * c
    if off != raw.size or not out:
        raise ValueError(f"gradient dump {base}: empty or of the wrong size")
    return out


def worst_rel(ga, gb):
    """Worst over tensors of max|a - b| / max|a|; infinite unless both sides hold the same non-empty tensors, finite."""
    if not ga or set(ga) != set(gb):
        return float("inf")
    w = 0.0
    for k in ga:
        (a, sa), (b, sb) = ga[k], gb[k]
        if sa != sb or a.size == 0:
            return float("inf")
        a, b = a.astype(np.float64), b.astype(np.float64)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return float("inf")
        w = max(w, float(np.max(np.abs(a - b)) / max(1e-30, float(np.max(np.abs(a))))))
    return w


def safetensors(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
        data = f.read()
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        if v["dtype"] != "F32":
            raise ValueError(f"{path}: {k} is {v['dtype']}, not F32")
        a, b = v["data_offsets"]
        out[k] = np.frombuffer(data[a:b], dtype="<f4").astype(np.float64)
    if not out:
        raise ValueError(f"{path}: no tensors")
    return out


def exported(r):
    """The weights the trainer's own export event names (the out folder also holds the final checkpoint)."""
    ex = [e for e in r["ev"] if e.get("event") == "export" and e.get("format") == "safetensors"]
    if len(ex) != 1:
        raise ValueError(f"{r['out']}: not one safetensors export event")
    return safetensors(os.path.join(r["out"], os.path.basename(ex[0]["path"])))


def upd_rel(wa, wb, w0):
    """Worst over tensors of ||(wa - w0) - (wb - w0)|| / ||wa - w0||; infinite on a mismatch or a non-finite value."""
    if not wa or set(wa) != set(wb) or (w0 is not None and set(wa) != set(w0)):
        return float("inf")
    w = 0.0
    for k in wa:
        if wa[k].shape != wb[k].shape:
            return float("inf")
        da = wa[k] - (w0[k] if w0 is not None else 0.0)
        db = wb[k] - (w0[k] if w0 is not None else 0.0)
        if not (np.isfinite(da).all() and np.isfinite(db).all()):
            return float("inf")
        na, nb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
        if na == 0.0:
            if nb != 0.0:                 # one run moved a tensor the other did not: never skipped
                return float("inf")
            continue
        w = max(w, float(np.linalg.norm(da - db)) / na)
    return w


def build_ref(repo, root, log_dir):
    """c5295cd1 built fresh in its own worktree with the boot script's CUDA settings; returns (binary, full commit)."""
    full = subprocess.run(["git", "-C", repo, "rev-parse", f"{REF_COMMIT}^{{commit}}"], capture_output=True, text=True,
                          check=True).stdout.strip()
    ref = os.path.join(root, "pk_ref")
    subprocess.run(["git", "-C", repo, "worktree", "remove", "--force", ref], capture_output=True)
    shutil.rmtree(ref, ignore_errors=True)
    subprocess.run(["git", "-C", repo, "worktree", "prune"], capture_output=True)
    subprocess.run(["git", "-C", repo, "worktree", "add", "--detach", ref, full], check=True, capture_output=True)
    if subprocess.run(["git", "-C", ref, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() != full:
        raise RuntimeError("the reference worktree is not c5295cd1")
    cap = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True,
                         text=True, check=True).stdout.split()[0].replace(".", "")
    b = os.path.join(ref, "build_cuda")
    os.makedirs(b)
    ncpu = len(os.sched_getaffinity(0))
    for name, cmd, to in (("cmake", ["cmake", "..", "-DCMAKE_BUILD_TYPE=Release", "-DMICROTORCH_CUDA=ON", "-DCUDA_ENABLED=ON",
                                     f"-DCMAKE_CUDA_ARCHITECTURES={cap}"], 600),
                          ("make", ["make", f"-j{ncpu}", "mtstudio"], 3000)):
        with open(os.path.join(log_dir, f"ref_{name}.log"), "w") as lf:
            p = subprocess.run(cmd, cwd=b, stdout=lf, stderr=subprocess.STDOUT, timeout=to)
        if p.returncode:
            tail = open(os.path.join(log_dir, f"ref_{name}.log")).read()[-800:]
            raise RuntimeError(f"the reference {name} failed: {tail}")
    return os.path.join(b, "mtstudio"), full


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--upload", required=True)
    ap.add_argument("--bin", default="/content/pk/build_cuda/mtstudio")
    ap.add_argument("--ref-bin")
    ap.add_argument("--repo", default="/content/pk")
    ap.add_argument("--root", default="/content")
    ap.add_argument("--tiny", action="store_true", help="home dry run of the logic only (CPU, tiny model): never a pass")
    a = ap.parse_args(argv)
    global TINY
    TINY = a.tiny
    if os.path.exists(a.out):
        for f in os.listdir(a.out):          # a fresh record every attempt
            p = os.path.join(a.out, f)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    os.makedirs(a.out, exist_ok=True)
    pf = json.load(open(os.path.join(a.upload, "preflight_packets.json")))
    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True) if shutil.which("nvidia-smi") else None
    rec = {"producer": "tools/colab_chat/s2_preflight.py, Claude Opus 5.5, 30 Nov 2026", "tiny": TINY,
           "tolerances": {"grad_rel": GRAD_TOL, "loss_rel": LOSS_TOL, "power_min": POWER_MIN, "parity_nats": PARITY,
                          "update_rel": UPD_TOL, "update_power_min": UPD_POWER_MIN},
           "cpu_reference": {"grad_worst_relative": 4.1e-7, "source": "stage2/checks/trainer_flag_trace.json"},
           "bin": a.bin, "bin_sha256": sha(a.bin), "gpu": smi.stdout.strip() if smi else None,
           "pod_id": os.environ.get("RUNPOD_POD_ID"), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "packets_record_sha256": sha(os.path.join(a.upload, "preflight_packets.json"))}
    seed, ba, bb = pf["seed"], pf["batch_a"], pf["batch_b"]
    # (a) gradients, the flag on
    runs = {}
    for name, packet, batch, steps in (("A", "pf_a.jsonl", ba, 2), ("Arep", "pf_a.jsonl", ba, 2), ("B", "pf_b.jsonl", bb, 2),
                                       ("B2", "pf_b2.jsonl", bb, 1), ("A3", "pf_a3.jsonl", ba, 1)):
        d = os.path.join(a.out, f"run_{name}")
        runs[name] = run(a.bin, spec(a.upload, packet, os.path.join(d, "out"), batch, steps, seed, True), d, grads=True)
    why = []
    want_h = {"A": pf["fnv_a"], "Arep": pf["fnv_a"], "A3": pf["fnv_a"], "B": pf["fnv_b"], "B2": pf["fnv_b"]}
    for k, r in runs.items():
        if not steps_ok(r, r["steps"], want_h[k]):
            why.append(f"{k}: exit {r['rc']}, or not steps 1 to {r['steps']} with finite losses and the replayed draws: "
                       f"{r['err'][-200:]}")
    want_kept = {"A": pf["pads_a"], "Arep": pf["pads_a"], "B": 0, "B2": 0, "A3": 0}
    pkt_of = {"A": "pf_a.jsonl", "Arep": "pf_a.jsonl", "B": "pf_b.jsonl", "B2": "pf_b2.jsonl", "A3": "pf_a3.jsonl"}
    for k, n in want_kept.items():
        if kept(runs[k]) != n:
            why.append(f"{k}: the trainer kept {kept(runs[k])} zero-loss rows, not {n}")
        if data_tokens(runs[k]) != pf["targets"][pkt_of[k]]:
            why.append(f"{k}: the trainer loaded {data_tokens(runs[k])} targets, not {pf['targets'][pkt_of[k]]}")
    try:
        g = {k: {t: grads(runs[k]["dir"], t) for t in range(1, runs[k]["steps"] + 1)} for k in runs}
        ab = max(worst_rel(g["A"][t], g["B"][t]) for t in (1, 2))
        rep = max(worst_rel(g["A"][t], g["Arep"][t]) for t in (1, 2))
        p_row = worst_rel(g["B"][1], g["B2"][1])
        p_pad = worst_rel(g["A"][1], g["A3"][1])
        la, lb = losses(runs["A"]), losses(runs["B"])
        lrel = max(abs(x - y) / abs(x) for x, y in zip(la, lb)) if len(la) == len(lb) == 2 else float("inf")
        rec["a"] = {"grad_worst_relative": ab, "repeat_worst_relative": rep, "loss_worst_relative": lrel,
                    "power_one_row_changed": p_row, "power_supervised_pad": p_pad, "losses_pads_in": la,
                    "losses_pads_removed": lb}
        if not (ab <= GRAD_TOL and lrel <= LOSS_TOL and finite(rep) and rep <= GRAD_TOL and finite(p_row)
                and p_row > POWER_MIN and finite(p_pad) and p_pad > POWER_MIN):
            why.append(f"(a): grad {ab}, loss {lrel}, repeat {rep}, power {p_row} and {p_pad}")
    except Exception as e:  # noqa: BLE001
        why.append(f"(a): {type(e).__name__}: {e}")
    rec["a_pass"], rec["a_why"] = not why, why
    # (a2) the update path the arms use: dump unset, production clipping, exported weights
    why2 = []
    up = {}
    for name, packet, batch in (("A", "pf_a.jsonl", ba), ("B", "pf_b.jsonl", bb), ("B2", "pf_b2.jsonl", bb)):
        d = os.path.join(a.out, f"upd_{name}")
        up[name] = run(a.bin, spec(a.upload, packet, os.path.join(d, "out"), batch, 2, seed, True, clip=1.0, export=True), d)
        if not steps_ok(up[name], 2, pf["fnv_a"] if name == "A" else pf["fnv_b"]):
            why2.append(f"upd {name}: exit {up[name]['rc']} or not two finite replayed steps: {up[name]['err'][-200:]}")
        if kept(up[name]) != (pf["pads_a"] if name == "A" else 0):
            why2.append(f"upd {name}: the trainer kept {kept(up[name])} zero-loss rows")
        if data_tokens(up[name]) != pf["targets"][packet]:
            why2.append(f"upd {name}: the trainer loaded {data_tokens(up[name])} targets, not {pf['targets'][packet]}")
    try:
        if TINY:      # no start weights in a dry run: the start is a learning-rate-0 run's export at the same seed
            d0 = os.path.join(a.out, "upd_W0")
            s0 = spec(a.upload, "pf_b.jsonl", os.path.join(d0, "out"), bb, 2, seed, True, clip=1.0, export=True)
            s0["train"]["lr"] = 1e-12     # the trainer refuses 0; a 1e-12 step is nothing beside a 1e-4 update
            up["W0"] = run(a.bin, s0, d0)
            if up["W0"]["rc"]:
                raise RuntimeError(f"the dry run's start-weights run failed: {up['W0']['err'][-200:]}")
            w0 = exported(up["W0"])
        else:
            w0 = safetensors(os.path.join(a.upload, "sft_tlN250.safetensors"))
        wa, wb, wb2 = exported(up["A"]), exported(up["B"]), exported(up["B2"])
        u_ab, u_pow = upd_rel(wa, wb, w0), upd_rel(wb, wb2, w0)
        rec["a2"] = {"update_worst_relative_l2": u_ab, "power_one_row_changed_l2": u_pow}
        if not (u_ab <= UPD_TOL and finite(u_pow) and u_pow > UPD_POWER_MIN):
            why2.append(f"(a2): update difference {u_ab}, power {u_pow}")
    except Exception as e:  # noqa: BLE001
        why2.append(f"(a2): {type(e).__name__}: {e}")
    for name in up:
        shutil.rmtree(os.path.join(a.out, f"upd_{name}", "out"), ignore_errors=True)    # the exports are large
    rec["a2_pass"], rec["a2_why"] = not why2, why2
    # (b) the flag off against c5295cd1
    why_b = []
    trace_out = {}
    try:
        if a.ref_bin:
            ref, full = a.ref_bin, None
        else:
            ref, full = build_ref(a.repo, a.root, a.out)
        rec["ref_bin"], rec["ref_bin_sha256"], rec["ref_commit"] = ref, sha(ref), full
        if rec["ref_bin_sha256"] == rec["bin_sha256"]:
            why_b.append("the reference binary is the build under test")
        out = trace_out
        for name, binary in (("new", a.bin), ("ref", ref)):
            d = os.path.join(a.out, f"trace_{name}")
            batch = 2 if TINY else 16
            out[name] = run(binary, spec(a.upload, "pf_trace.jsonl", os.path.join(d, "out"), batch, 3, 1, False, clip=1.0), d)
        if not (steps_ok(out["new"], 3) and steps_ok(out["ref"], 3)):
            why_b.append(f"(b): a run failed or lacks three finite steps: {out['new']['err'][-200:]} {out['ref']['err'][-200:]}")
        ln, lr_ = losses(out["new"]), losses(out["ref"])
        hn = [e.get("sft_rows_hash") for e in out["new"]["ev"] if e.get("event") == "step"]
        hr = [e.get("sft_rows_hash") for e in out["ref"]["ev"] if e.get("event") == "step"]
        diff = max(abs(x - y) for x, y in zip(ln, lr_)) if len(ln) == len(lr_) == 3 else float("inf")
        lo = [{k: v for k, v in e.items() if k != "wall_seconds"} for e in out["new"]["ev"]
              if e.get("event") in ("data", "state_tokens")]
        lr2 = [{k: v for k, v in e.items() if k != "wall_seconds"} for e in out["ref"]["ev"]
               if e.get("event") in ("data", "state_tokens")]
        want_hb = pf["fnv_trace_off_b2" if TINY else "fnv_trace_off_b16"]
        rec["b"] = {"losses_new": ln, "losses_ref": lr_, "worst_abs_nats": diff, "draws_equal": hn == hr,
                    "draws_replayed": hn == want_hb, "loader_events_equal": lo == lr2, "loader_events": lo}
        ev_ok = (len(lo) == 2 and [e.get("event") for e in lo] == ["data", "state_tokens"] and
                 lo[0].get("examples") == pf["trace_rows_flag_off"] and
                 lo[0].get("tokens") == pf["targets"]["pf_trace.jsonl (flag off)"] and
                 lo[1].get("rows_dropped_over_T") == len(pf["trace_pad_positions"]))
        if not (diff <= PARITY and hn == hr == want_hb and ev_ok and lo == lr2):
            why_b.append(f"(b): loss difference {diff} nats, or the draws, or the loader's events, differ or are missing")
    except Exception as e:  # noqa: BLE001
        why_b.append(f"(b): {type(e).__name__}: {e}")
    rec["b_pass"], rec["b_why"] = not why_b, why_b
    # positive evidence of the launch path: a CUDA build of the trainer on an A40, against the resolved c5295cd1
    cache = os.path.join(os.path.dirname(a.bin), "CMakeCache.txt")
    rec["bin_cuda_build"] = os.path.exists(cache) and "MICROTORCH_CUDA:BOOL=ON" in open(cache).read()
    # the trainer's own evidence that every run of the build under test ran on the device
    tested = list(runs.values()) + [r for k, r in up.items() if k != "W0"] + ([trace_out["new"]] if "new" in trace_out else [])
    rec["runs_on_device"] = bool(tested) and all(on_device(r) for r in tested)
    rec["launch_path"] = bool(rec["bin_cuda_build"] and rec["runs_on_device"] and "A40" in (rec["gpu"] or "") and
                              len(rec.get("ref_commit") or "") == 40 and rec["ref_commit"].startswith(REF_COMMIT)
                              and not TINY)
    rec["pass"] = rec["a_pass"] and rec["a2_pass"] and rec["b_pass"] and rec["launch_path"]
    tmp = os.path.join(a.out, "preflight.json.tmp")
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, os.path.join(a.out, "preflight.json"))
    for name in runs:                     # the dumps are large; the record holds what they showed
        shutil.rmtree(os.path.join(a.out, f"run_{name}", "grads"), ignore_errors=True)
    print(json.dumps({"pass": rec["pass"], "tiny": TINY, "a": rec.get("a", {}).get("grad_worst_relative"),
                      "a2": rec.get("a2", {}).get("update_worst_relative_l2"), "b": rec.get("b", {}).get("worst_abs_nats"),
                      "why": why + why2 + why_b}))
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
