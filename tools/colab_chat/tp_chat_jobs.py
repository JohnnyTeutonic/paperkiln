#!/usr/bin/env python3
"""Stage 3(a)'s chat fine-tune (the research tree's AI_ML/transfer_programme/stage3a/chat/AMENDMENT_CHAT.md): the token ladder's
standard chat campaign on four transfer bases, at chat seed 1, on one pod. Claude Opus 5.5, 2 Dec 2026.

    python3 tools/colab_chat/tp_chat_jobs.py [--check]        writes tp_chat_TP.json

R1A, R2A, R2B and R2C are 70M bases at D1's shape (18 layers, width 512, k = 4 state tokens), trained for N1B's 60,000 steps on
base 2's natural corpus mixed with the transfer programme's task text. Each base's campaign is N1B's jobs file
(ladder_chat_jobs.py, imported and not edited) with the base's name changed wherever it occurs (the uploaded base
base_tl<B>.safetensors, the jobs sft_tl<B> and TL_<B>_1), at chat seed 1 only: the seed-2 stage, its early readouts and its
scoring job are left out. The four campaigns share one reproduction job and its gate, which every ladder campaign runs first.
Nothing else changes: the shape, steps, rates, batches, packets, the early readouts, the watch and the scoring jobs are N1B's.
Scheduling, and only scheduling: a later base's stage-1 watch waits for the previous base's chat stage to be terminal, so
four watches never hold both light slots while only one base trains (the Explore and GPT reviews, 2 Dec 2026).
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ladder_chat_jobs as J  # noqa: E402  (the ladder's renderer, unchanged)

BASES = ("R1A", "R2A", "R2B", "R2C")
LIKE = "N1B"
OUT = os.path.join(HERE, "tp_chat_TP.json")
NAME_FORMS = (f"tl{LIKE}", f"TL_{LIKE}_")       # the only strings that may carry the ladder base's name
SHARED = ("repro_A", "gate")


def seed2(name):
    return re.search(r"TL_[A-Za-z0-9]+_2(_|$)", name) is not None


def base_jobs(base):
    d = J.render(LIKE)
    d.pop("_comment")
    t = json.dumps(d)
    stray = re.sub("|".join(re.escape(x) for x in NAME_FORMS), "", t)
    if LIKE in stray or base in t:
        raise ValueError(f"{LIKE} occurs outside the job and file names, or {base} occurs already: no rendering")
    d = json.loads(t.replace(LIKE, base))
    return d, [j for j in d["jobs"] if j["name"] not in SHARED and not seed2(j["name"])]


def render():
    ref, _ = base_jobs(BASES[0])
    shared = [j for j in ref["jobs"] if j["name"] in SHARED]
    if [j["name"] for j in shared] != list(SHARED):
        raise ValueError("N1B's file does not open with the reproduction job and its gate")
    jobs = list(shared)
    for i, b in enumerate(BASES):
        d, own = base_jobs(b)
        if {k: v for k, v in d.items() if k != "jobs"} != {k: v for k, v in ref.items() if k != "jobs"}:
            raise ValueError("the campaigns' settings differ")
        if i:   # scheduling only: a later base's watch starts once the previous base's chat stage is terminal (WATCH_AFTER)
            w = next(j for j in own if j["name"] == f"watch_sft_tl{b}")
            if w.get("after") != ["gate"] or w.get("after_terminal") is not True:
                raise ValueError(f"watch_sft_tl{b} is not N1B's watch (after the gate, terminal)")
            w["after"] = ["gate", f"TL_{BASES[i - 1]}_1"]
        jobs += own
    out = {"_comment": "Stage 3(a)'s chat fine-tune (stage3a/chat/AMENDMENT_CHAT.md): the token ladder's N1B campaign on R1A, "
                       "R2A, R2B and R2C with the base's name changed, chat seed 1, one pod; rendered by "
                       "tools/colab_chat/tp_chat_jobs.py; edit that file, not this one."}
    out.update({k: v for k, v in ref.items() if k != "jobs"})
    out["jobs"] = jobs
    return out


def text():
    return json.dumps(render(), indent=1) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        if not os.path.exists(OUT) or open(OUT).read() != text():
            sys.exit("tp_chat_TP.json differs from its rendering")
        print("1 jobs file matches")
        return
    with open(OUT, "w", newline="\n") as f:
        f.write(text())
    print("1 jobs file written")


if __name__ == "__main__":
    main()
