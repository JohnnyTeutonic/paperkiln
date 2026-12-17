"""Re-score the synthetic journals offline. The original per-panel hashes bind every line."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import io
import json
import re

from corpus import check, digest, serial
from diagnostics import cluster_change, ranked
from evaluate import compare, public, score
from isolate_panel import MAIN, key
from isolate_verbs import extended, PROBES, VERBS
from prepare import HERE, file_hash, verified_data
from results import competition

ROOT = HERE / "receipts"
MODELS = ("rec_repeat_1", "rec_switch_1", "rec_switch_2", "rec_repeat_2")
CELLS = MAIN + PROBES + VERBS


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def take(stream, size, expected):
    block = b"".join(stream.readline() for _ in range(size))
    check(sha256(block).hexdigest() == expected, "prediction hash mismatch")
    return [json.loads(line) for line in block.splitlines()]


def pilot_scores(stream, xs, ref):
    free = take(stream, len(xs), ref["free_predictions"])
    ranks = take(stream, len(xs), ref["rank_predictions"])
    f = score(xs, free)
    r = ranked(xs, ranks)
    check(ref["steps"] == 1176, "wrong training budget")
    for mode, result in (("free", f), ("rank", r)):
        check(result["all"] == ref[mode] and result["splits"] == ref[mode+"_splits"],
              "pilot score changed")
    for split, counts in ref["two_choice"].items():
        subset = [x for x in xs if split == "all" or x["split"] == split]
        check(competition(subset, ranks, free) == counts, "pilot two-choice score changed")
    return f, {v["id"]: v["reply"] for v in free}, {v["id"]: v for v in ranks}


def check_pairs(xs, scores, pilot):
    for seed in ("1", "2"):
        left, right = (scores[f"rec_{arm}_{seed}"] for arm in ("repeat", "switch"))
        changes = Counter()
        for split in compare(xs, left, right).values():
            changes.update(split["whole_families"])
        pairs = Counter(tuple(s["labels"][x["id"]] == "correct" for s in (left, right))
                        for x in xs if x["kind"] == "current")
        result = dict(families=changes, bootstrap=cluster_change(xs, left, right),
                      questions_gained=pairs[False, True], questions_lost=pairs[True, False])
        check(result == pilot["switch_vs_repeat"][seed], "paired pilot result changed")


def cell_scores(xs, rows, ref):
    check([v["id"] for v in rows] == [x["id"] for x in xs], "unexpected prompt order")
    free = [dict(id=v["id"], reply=v["reply"]) for v in rows]
    ranks = [{k:v[k] for k in ("id", "scores", "alternatives")} for v in rows]
    f=score(xs,free)
    examples=[dict(x,reply=r["reply"],status=f["labels"][x["id"]])for x,r in zip(xs,free)]
    mentions=sum(x["gold"] in re.findall(r"\b\d+\b",x["reply"]) for x in examples)
    sole=Counter()
    for x in examples:
        vals=set(re.findall(r"\b\d+\b",x["reply"]))
        facts=set(e["value"] for e in x["events"])
        present=vals & facts
        if present=={x["gold"]}:sole["only_gold"]+=1
        elif x["gold"] in present:sole["gold_among_others"]+=1
        elif not present:sole["no_fact"]+=1
        else:sole["other_fact"]+=1
    rr=ranked(xs,ranks)
    winners=competition(xs,ranks,free)
    check(f["all"] == ref["free"] and rr["all"] == ref["rank"] and winners == ref["two"],
          "isolation score changed")
    check(dict(contains_gold=mentions, **sole) == ref["mention"], "mention score changed")
    check(max(r["parity"] or 0 for r in rows) == ref["parity"], "parity changed")
    return examples


def check_model(name, xs, panels, pilot, study, checks, show):
    ref = pilot["models"][name]
    cells = study["models"][name]
    native = checks["native"][name]
    records = {}
    with gzip.open(ROOT / f"{name}.jsonl.gz", "rb") as stream:
        scored, free, ranks = pilot_scores(stream, xs, ref)
        replies = {}
        for cell, cases in panels.items():
            expected = cells["scores"][cell]
            meta = expected["verification"]
            check(meta["rows"] == len(cases) == 128, "wrong cell size")
            rows = take(stream, len(cases), meta["sha256"])
            records[cell] = cell_scores(cases, rows, expected)
            for x, row in zip(cases, rows, strict=True):
                replies[cell, x["id"]] = row["reply"]
                if show == (name, cell):
                    print(serial(dict(**public(x, True), reply=row["reply"], scores=row["scores"],
                                      expected=x["answer"])))
            if cell == "DIUCQ":
                check(native["original"] == meta, "native receipt mismatch")
                for v in rows:
                    old = ranks[v["id"]]
                    check(free[v["id"]] == v["reply"], "native response changed")
                    check(old["alternatives"] == v["alternatives"], "alternative order")
                    check(all(abs(a-b) < 0.001 for a,b in zip(old["scores"], v["scores"], strict=True)),
                          "ranking drift")
        extra = native["extra"]
        check(extra["checked"] == 28 and extra["model"] == ref["hashes"][name+".gguf"], "native model")
        for v in take(stream, 28, extra["sha256"]):
            check(replies[v["cell"], v["id"]] == v["reply"], "native discrepancy")
        check(not stream.read(1), "unexpected extra rows")
    contrasts = {a+" -> "+b: contrast(records[a], records[b])
                 for a in MAIN for b in CELLS if a != b}
    check(contrasts == cells["contrasts"], "paired isolation result changed")
    return scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", metavar="CHECKPOINT/CELL", help="Print one matched panel as JSONL")
    args = parser.parse_args()
    show = tuple(args.show.split("/")) if args.show else None
    check(show is None or show in {(n, k) for n in MODELS for k in CELLS}, "unknown checkpoint/cell")
    _, xs, _, _ = verified_data()
    pilot = load("pilot1176.json")
    study = load("isolation.json")
    checks = load("isolation_checks.json")
    check(file_hash(ROOT/"isolation.json") == checks["receipt"], "study receipt changed")
    check(file_hash(HERE/"isolation_results.csv") == checks["table"], "CSV changed")
    check(digest(xs) == pilot["panel"] and list(CELLS) == study["cells"], "panel mismatch")
    panels = {cell: extended(cell) for cell in CELLS}
    check({k:digest(v) for k,v in panels.items()} == study["panels"], "renderer changed")
    scores = {n:check_model(n, xs, panels, pilot, study, checks, show) for n in MODELS}
    check_pairs(xs, scores, pilot)
    check_table(study)
    if not show:
        print("CPU replay passed. Four pilot checkpoints, 60 matched cells, 624 native comparisons.")


def contrast(a,b):
    check(len(a)==len(b)==128,"pair count")
    counts=Counter()
    changes=Counter()
    for l,r in zip(a,b):
        check(key(l)==key(r) and l["gold"]==r["gold"],"match")
        first,second=l["status"]=="correct",r["status"]=="correct"
        counts["both" if first and second else "lost" if first else "gained" if second else "neither"]+=1
        changes[r["family"].split("-")[1]]+=int(second)-int(first)
    return dict(paired=counts,change_by_block=changes)

NAMES=("Familiar vocabulary and wording","Transfer vocabulary only","Transfer wording only","Original transfer",
       "Initial wording","Revision wording","Count wording","Question wording","Revision record first",
       "Original with familiar revisions","Original with record first","Original with familiar revisions and count",
       "Both revision verbs","Record A verb","Record B verb")

def check_table(result):
    out=io.StringIO()
    writer=csv.writer(out,lineterminator="\n")
    writer.writerow(["condition","code","checkpoint","free_hits_128","free_both_64","free_families_16",
        "gold_anywhere_128","gold_only_stated_value_128","free_review_128","rank_six_hits_128",
        "rank_six_old_target_128","rank_six_old_rival_128","rank_six_count_128","rank_two_hits_128",
        "rank_two_both_64","rank_two_same_64","gained_vs_familiar","lost_vs_familiar"])
    for k,name in zip(MAIN+PROBES+VERBS,NAMES,strict=True):
        for n in MODELS:
            v=result["models"][n]
            s=v["scores"][k]
            f=s["free"]
            a=f["by_task"]["current"]
            b=s["rank"]["by_task"]["current"]
            t=s["two"]
            check(sum(a.values())==sum(b.values())==128 and f["families"]==16,"incomplete cell")
            diff=v["contrasts"]["----- -> "+k]["paired"] if k!="-----" else {}
            writer.writerow([name,k,n,a.get("correct",0),f["query_pairs"],f["eight"],s["mention"]["contains_gold"],
                s["mention"].get("only_gold",0),a.get("review",0),b.get("correct",0),b.get("wrong_time",0),b.get("old_rival",0),
                b.get("wrong_field",0),t["wins"],t["both_correct"],t["same_value"],diff.get("gained",0),diff.get("lost",0)])
    check((HERE/"isolation_results.csv").read_text(encoding="utf-8") == out.getvalue(), "table mismatch")


if __name__ == "__main__":
    main()
