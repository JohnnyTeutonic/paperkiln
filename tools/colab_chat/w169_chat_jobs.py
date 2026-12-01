#!/usr/bin/env python3
"""W169's chat campaign (the research tree's AI_ML/chat_screens_claude/base2/w169/REGISTRATION.md, sections 3 and 6): the token
ladder's standard chat campaign on N250 with the base changed. Claude Opus 5.5, 2 Dec 2026.

    python3 tools/colab_chat/w169_chat_jobs.py [--check]        writes w169_chat_W169.json

W169 is base 2's arm N at the same 250,000 steps with the model's shape changed (12 layers, width 1,024, 16 heads of 64,
SwiGLU d_ff 2,752, k = 4 state tokens; 168,588,288 parameters). Its campaign is N250's jobs file (ladder_chat_jobs.py, imported
and not edited) with two things changed and nothing else:
  the names    the base's name, wherever it occurs: the uploaded base base_tlW169.safetensors, the jobs sft_tlW169 and
               TL_W169_<seed>, and the comment. The name N250 occurs in N250's file only inside those names (checked here and in
               tests/test_w169_chat_jobs.py);
  the shape    every spec that carries D1's architecture (b2cue_jobs.D1_ARCH: the SFT1500 stage and the two S71 stages) carries
               W169's instead: D1's with arch.custom set to W169's four numbers. The reproduction job repro_A keeps A's shape: it
               checks the trainer on base A, as in every ladder campaign.
Everything else (steps, rates, batches, packets, seeds, the early readouts, the watch, the scoring jobs and their limits) is N250's.
Scheduling, and only scheduling: each scoring job waits for both training jobs (its `after` names both), so a GPU
scoring process never runs beside a training process at 2.4 times D1's parameters on the 48 GB card (Explore and GPT
reviews of the W169 chat package, 2 Dec 2026), once both are terminal (finished or failed), so a failed seed
never strands the other seed's score (GPT's delta review). No spec, input or command changes.
"""
import argparse
import copy
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b2cue_jobs as B  # noqa: E402  (A32's renderer, unchanged)
import ladder_chat_jobs as J  # noqa: E402  (the ladder's renderer, unchanged)

BASE, LIKE = "W169", "N250"
OUT = os.path.join(HERE, f"w169_chat_{BASE}.json")
NAME_FORMS = (f"tl{LIKE}", f"TL_{LIKE}_")       # the only strings that may carry the ladder base's name
W169_CUSTOM = {"d": 1024, "layers": 12, "heads": 16, "d_ff": 2752}
W169_ARCH = dict(copy.deepcopy(B.D1_ARCH), custom=dict(W169_CUSTOM))


def render():
    d = J.render(LIKE)
    d.pop("_comment")
    t = json.dumps(d)
    stray = re.sub("|".join(re.escape(x) for x in NAME_FORMS), "", t)
    if LIKE in stray or BASE in t:
        raise ValueError(f"{LIKE} occurs outside the job and file names, or {BASE} occurs already: no rendering")
    d = json.loads(t.replace(LIKE, BASE))
    n = 0
    for j in d["jobs"]:
        spec = j.get("spec")
        if isinstance(spec, dict) and spec.get("arch") == B.D1_ARCH:
            spec["arch"] = copy.deepcopy(W169_ARCH)
            n += 1
    if n != 3 or "512" in json.dumps([j.get("spec", {}).get("arch") for j in d["jobs"]]):
        raise ValueError(f"{n} specs carried D1's shape, not 3, or a D1 width is left: no rendering")
    out = {"_comment": f"W169's chat campaign (lane base2/w169/REGISTRATION.md sections 3 and 6): the token ladder's campaign "
                       f"on base {LIKE} with the base's name and shape changed, rendered by tools/colab_chat/w169_chat_jobs.py; "
                       "edit that file, not this one."}
    for j in d["jobs"]:
        if j["name"] in ('score_TL_W169_1', 'score_TL_W169_2'):
            j["after"] = ['TL_W169_1', 'TL_W169_2']
            j["after_terminal"] = True     # a failed seed never strands the other seed's score
    out.update(d)
    return out


def text():
    return json.dumps(render(), indent=1) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        if not os.path.exists(OUT) or open(OUT).read() != text():
            sys.exit("w169_chat_W169.json differs from its rendering")
        print("1 jobs file matches")
        return
    with open(OUT, "w", newline="\n") as f:
        f.write(text())
    print("1 jobs file written")


if __name__ == "__main__":
    main()
