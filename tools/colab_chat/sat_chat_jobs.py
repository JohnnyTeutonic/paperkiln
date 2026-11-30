#!/usr/bin/env python3
"""SAT's chat campaign (the research tree's AI_ML/chat_screens_claude/base2/token_ladder/symbols_as_targets/REGISTRATION.md,
section 11): the token ladder's standard chat campaign with the base changed. Claude Opus 5.5, 30 Nov 2026, from
the symbolic warm-up arm's renderer (Claude Fable 5.2, 26 Nov 2026) with the base's name changed.

    python3 tools/colab_chat/sat_chat_jobs.py [--check]        writes sat_chat_SAT.json

SAT is the ladder's arm N1B with symbol targets during a scaffold (same D1 shape, same steps, and an end checkpoint
holding exactly N1B's tensors), so its campaign is N1B's jobs file
(ladder_chat_jobs.py, imported and not edited) with the base's name changed wherever it occurs and nothing else: the
uploaded base base_tlSAT.safetensors, the jobs sft_tlSAT and TL_SAT_<seed>, and the comment. The name N1B occurs in
N1B's file only inside those names (checked here and in tests/test_sat_chat_jobs.py).
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ladder_chat_jobs as J  # noqa: E402  (the ladder's renderer, unchanged)

BASE, LIKE = "SAT", "N1B"
OUT = os.path.join(HERE, f"sat_chat_{BASE}.json")
NAME_FORMS = (f"tl{LIKE}", f"TL_{LIKE}_")       # the only strings that may carry the ladder base's name


def render():
    d = J.render(LIKE)
    d.pop("_comment")
    t = json.dumps(d)
    stray = re.sub("|".join(re.escape(x) for x in NAME_FORMS), "", t)
    if LIKE in stray or BASE in t:
        raise ValueError(f"{LIKE} occurs outside the job and file names, or {BASE} occurs already: no rendering")
    out = {"_comment": f"SAT's chat campaign (lane base2/token_ladder/symbols_as_targets/REGISTRATION.md section 11): the token "
                       f"ladder's campaign on base {LIKE} with the base's name changed, rendered by "
                       "tools/colab_chat/sat_chat_jobs.py; edit that file, not this one."}
    out.update(json.loads(t.replace(LIKE, BASE)))
    return out


def text():
    return json.dumps(render(), indent=1) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        if not os.path.exists(OUT) or open(OUT).read() != text():
            sys.exit("sat_chat_SAT.json differs from its rendering")
        print("1 jobs file matches")
        return
    with open(OUT, "w", newline="\n") as f:
        f.write(text())
    print("1 jobs file written")


if __name__ == "__main__":
    main()
