#!/usr/bin/env python3
"""W169's QA-SFT campaign (the research tree's AI_ML/chat_screens_claude/base2/w169/REGISTRATION.md, sections 3 and 6): the
QA-SFT arm's campaign on N250 with the base changed. Claude Opus 5.5, 2 Dec 2026.

    python3 tools/colab_chat/qa_sft_w169_jobs.py [--check]        writes qa_sft_W169.json

The QA-SFT arm's jobs file (qa_sft_chat_jobs.py, imported and not edited: two S71 chat stages on S71QA.jsonl at chat seeds 1 and
2 from the base's own stage-1 weights, with the reproduction check, its gate and the binding score jobs) with two things changed
and nothing else:
  the names    the base's name, wherever it occurs: the uploaded start sft_tlW169.safetensors (W169's own SFT1500 stage, the
               chat campaign's sft_tlW169, bound by hash at launch), the jobs QA_W169_<seed>, and the comment. The name N250
               occurs in N250's file only inside those names (checked here and in tests/test_qa_sft_w169_package.py);
  the shape    every spec that carries D1's architecture (the two QA stages) carries W169's instead: D1's with arch.custom set
               to W169's four numbers (12 layers, width 1,024, 16 heads, d_ff 2,752). repro_A keeps A's shape.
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
import qa_sft_chat_jobs as Q  # noqa: E402  (the QA-SFT arm's renderer, unchanged)

BASE, LIKE = "W169", "N250"
OUT = os.path.join(HERE, f"qa_sft_{BASE}.json")
NAME_FORMS = (f"tl{LIKE}", f"QA_{LIKE}_")       # the only strings that may carry N250's name
W169_CUSTOM = {"d": 1024, "layers": 12, "heads": 16, "d_ff": 2752}
W169_ARCH = dict(copy.deepcopy(B.D1_ARCH), custom=dict(W169_CUSTOM))


def render():
    d = Q.render()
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
    if n != 2 or "512" in json.dumps([j.get("spec", {}).get("arch") for j in d["jobs"]]):
        raise ValueError(f"{n} specs carried D1's shape, not 2, or a D1 width is left: no rendering")
    out = {"_comment": f"W169's QA-SFT campaign (lane base2/w169/REGISTRATION.md sections 3 and 6): the QA-SFT arm's campaign on "
                       f"{LIKE} with the base's name and shape changed, rendered by tools/colab_chat/qa_sft_w169_jobs.py; edit "
                       "that file, not this one."}
    for j in d["jobs"]:
        if j["name"] in ('score_QA_W169_1', 'score_QA_W169_2'):
            j["after"] = ['QA_W169_1', 'QA_W169_2']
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
            sys.exit("qa_sft_W169.json differs from its rendering")
        print("1 jobs file matches")
        return
    with open(OUT, "w", newline="\n") as f:
        f.write(text())
    print("1 jobs file written")


if __name__ == "__main__":
    main()
