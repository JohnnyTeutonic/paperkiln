#!/usr/bin/env python3
"""The transfer programme's Stage 2 variance pilot (the research tree's AI_ML/transfer_programme/stage2/REGISTRATION.md):
nine post-training runs on N250's stage-1 SFT model, three arms of format diversity at three chat seeds. Claude Opus 5.5,
28 Nov 2026. A32's renderer (b2cue_jobs.py) imported unchanged: its arm spec (S71's spec at D1) and its training job.

    python3 tools/colab_chat/s2_jobs.py            # writes s2_pilot.json
    python3 tools/colab_chat/s2_jobs.py --check    # compares it with the file on disk; non-zero on any difference

Every run is S71's spec at D1 (batch 16, lr 1e-4, warm-up 64, cosine to a tenth, T 1,024) from sft_tlN250 (uploaded and
bound by hash at launch), on its arm's packet (S2F1, S2F10 or S2F100: the five tasks' answer-only rows from one instance
pool, built and audited by stage2/s2_build.py) at its chat seed; only the packet, the seed, the arm's step count (equal
sampled supervised tokens a task across arms) and the export (safetensors only: the models are read at home with
harness.py) differ from b2cue's plain arm. No gate job (the plain SFT path of this trainer, c5295cd1, is the token ladder's and the crossed curriculum's), no
score jobs, no rung snapshots. Jobs run seed by seed, the three arms within a seed, so a cut leaves whole seeds.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b2cue_jobs as B  # noqa: E402  (A32's renderer, unchanged)

U = B.U
START = f"{U}/sft_tlN250.safetensors"
ARMS = (1, 10, 100)
SEEDS = (1, 2, 3)
# Each arm's step count, so that every arm draws the same sampled supervised tokens a task (stage2/s2_packets.json "steps",
# s2_build.py's rule: round(target x sum over tasks of 1 / mean supervised tokens a row / 16)); the launcher checks equality.
STEPS = {1: 1244, 10: 1011, 100: 988}
OUT = os.path.join(HERE, "s2_pilot.json")


def name(f, seed):
    return f"S2P_F{f}_N250_{seed}"


def spec(f, seed):
    s = B.arm_spec("D1", START, seed, "P", packet=f"S2F{f}.jsonl")
    s["train"]["steps"] = STEPS[f]      # warm-up 64 and the cosine to a tenth follow the arm's own length
    s["export"] = {"formats": ["safetensors"]}
    return s


def render():
    jobs = []
    for seed in SEEDS:
        for f in ARMS:
            j = B.train_job(name(f, seed), spec(f, seed))
            j.pop("after")
            j.pop("snapshot_steps")
            jobs.append(j)
    return {"_comment": "Transfer programme Stage 2 variance pilot, rendered by tools/colab_chat/s2_jobs.py; edit that file.",
            "max_parallel": 1, "max_parallel_light": 1, "home_markers": True, "jobs": jobs}


def text():
    return json.dumps(render(), indent=1) + "\n"


# ------------------------------------------------------------------------------------------------------------------------
# Stage 2's main arms (the research tree's AI_ML/transfer_programme/stage2/REGISTRATION_MAIN.md), Claude Opus 5.5,
# 30 Nov 2026. Every run is the pilot's spec (b2cue's plain arm at D1: batch 16, lr 1e-4, warm-up 64, cosine to a tenth,
# T 1,024) at 1,400 steps, from its base's SFT1500 model, on its arm's packet (stage2/s2_build_main.py) with
# data.keep_zero_loss_rows on (this branch's trainer, MAIN_TRAINER_COMMIT), at its base's trainer seed. One jobs file a
# component; a component's jobs run base by base, so a cut leaves whole bases.
#
#     python3 tools/colab_chat/s2_jobs.py --main            # writes s2_main_<component>.json for every component
#     python3 tools/colab_chat/s2_jobs.py --main --check    # compares them with the files on disk
MAIN_TRAINER_COMMIT = "52ed21c82b8a6a8dc9690050d911e2ddd652d162"   # data.keep_zero_loss_rows (pinned by the launcher)
MAIN_STEPS = 1400
MAIN_ARMS = ("F1I100", "F3I100", "F10I100", "F30I100", "F100I100", "F1I1", "F1I3", "F1I10", "F1I30")
BASES = {"N250": 1, "N250s2": 2, "S250": 3, "S250s2": 4, "N1B": 5, "S1B": 6}     # first trainer seed; second = + 6
# component -> [(base, seed, what)], what = "arms" (the nine arms) or "control" (the S71-only control)
COMPONENTS = {
    "A1": [("N250", 1, "arms")],
    "A2": [("N250s2", 2, "arms"), ("S250", 3, "arms"), ("S250s2", 4, "arms")],
    "A3": [("N1B", 5, "arms"), ("S1B", 6, "arms")],
    "X1": [("N250", 7, "arms"), ("N250s2", 8, "arms"), ("N250", 1, "control"), ("N250s2", 2, "control")],
    "X2": [("S250", 9, "arms"), ("S250s2", 10, "arms"), ("S250", 3, "control"), ("S250s2", 4, "control")],
    "X3": [("N1B", 11, "arms"), ("S1B", 12, "arms"), ("N1B", 5, "control"), ("S1B", 6, "control")],
}
# Recipe 2 (the research tree's stage2/REGISTRATION_MAIN_R2.md, Claude Opus 5.5, 30 Nov 2026): the same specs on the
# re-placed packets S2R2_<arm>.jsonl at fresh trainer seeds, base k at 12 + k and its second run at 18 + k (no A1 seed)
R2_PREFIX = "S2R2"
R2_COMPONENTS = {
    "W1": [("N250", 13, "arms")],
    "W2a": [("N250s2", 14, "arms"), ("S250", 15, "arms"), ("S250s2", 16, "arms")],
    "W2b": [("N1B", 17, "arms"), ("S1B", 18, "arms")],
    "XR1": [("N250", 19, "arms"), ("N250s2", 20, "arms"), ("N250", 13, "control"), ("N250s2", 14, "control")],
    "XR2": [("S250", 21, "arms"), ("S250s2", 22, "arms"), ("S250", 15, "control"), ("S250s2", 16, "control")],
    "XR3": [("N1B", 23, "arms"), ("S1B", 24, "arms"), ("N1B", 17, "control"), ("S1B", 18, "control")],
}
ALL_COMPONENTS = {**COMPONENTS, **R2_COMPONENTS}
PREFLIGHT_FIRST = ("A1", "W1")          # each recipe's first wave runs the CUDA preflight first


def prefix_of(component):
    return R2_PREFIX if component in R2_COMPONENTS else "S2M"


def main_out(component):
    return os.path.join(HERE, f"s2_main_{component}.json")


def main_name(arm, base, seed, prefix="S2M"):
    return f"{prefix}_{arm}_{base}_s{seed}"


def main_spec(arm, base, seed, prefix="S2M"):
    s = B.arm_spec("D1", f"{U}/sft_tl{base}.safetensors", seed, "P", packet=f"{prefix}_{arm}.jsonl")
    s["train"]["steps"] = MAIN_STEPS
    s["data"]["keep_zero_loss_rows"] = True
    s["export"] = {"formats": ["safetensors"]}
    return s


# A1's CUDA preflight (the coordinator's ruling of 30 Nov 2026): the first job of A1, and every A1 arm runs after it, so a
# failed preflight marks them FAILED and the session ends before any arm trains (jobs_vm.py's "after" rule).
PREFLIGHT = "s2_preflight"
PREFLIGHT_JOB = {"name": PREFLIGHT, "cmd": ["python3", "tools/colab_chat/s2_preflight.py", "--out", "{out}", "--upload",
                                            "{upload}", "--bin", B.BIN], "outputs": ["preflight.json"]}


def main_render(component):
    pre = prefix_of(component)
    jobs = [dict(PREFLIGHT_JOB)] if component in PREFLIGHT_FIRST else []
    for base, seed, what in ALL_COMPONENTS[component]:
        for arm in (MAIN_ARMS if what == "arms" else ("CTRL",)):
            j = B.train_job(main_name(arm, base, seed, pre), main_spec(arm, base, seed, pre))
            j.pop("after")
            j.pop("snapshot_steps")
            if component in PREFLIGHT_FIRST:
                j["after"] = PREFLIGHT
            jobs.append(j)
    return {"_comment": f"Transfer programme Stage 2 {'R2 ' if component in R2_COMPONENTS else 'main '}component "
                        f"{component}, rendered by tools/colab_chat/s2_jobs.py "
                        "--main; edit that file.",
            "_trainer_commit": MAIN_TRAINER_COMMIT,
            "max_parallel": 1, "max_parallel_light": 1, "home_markers": True, "jobs": jobs}


def main_text(component):
    return json.dumps(main_render(component), indent=1) + "\n"


def main_files(argv):
    bad = []
    for c in ALL_COMPONENTS:
        t = main_text(c)
        if "--check" in argv:
            if not (os.path.exists(main_out(c)) and open(main_out(c), encoding="utf-8").read() == t):
                bad.append(c)
        else:
            with open(main_out(c), "w", encoding="utf-8", newline="\n") as f:
                f.write(t)
    if "--check" in argv:
        print(json.dumps({"check": "equal" if not bad else f"different: {bad}"}))
        return 0 if not bad else 1
    print(f"s2_main_<component>.json written for {sorted(ALL_COMPONENTS)}")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--main" in argv:
        return main_files(argv)
    t = text()
    if "--check" in argv:
        same = os.path.exists(OUT) and open(OUT, encoding="utf-8").read() == t
        print(json.dumps({"check": "equal" if same else "different"}))
        return 0 if same else 1
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(t)
    print("s2_pilot.json written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
