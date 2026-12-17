"""Paired diagnostics and optional fully ranked candidate scores, offline only."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import math
import random
import statistics

from corpus import SEED, check, dev, digest, verify
from evaluate import candidates, public, read_rows, save, score

def ranked(xs, rows):
    """A strict win requires the correct *complete* candidate to outrank all others."""
    data = {r["id"]:r for r in rows}
    check(len(data)==len(rows)==len(xs) and set(data)=={x["id"] for x in xs},"ranking coverage")
    replies, details = [], {}
    for x in xs:
        verify(x)
        r=data[x["id"]]
        check(set(r)=={"id","scores","alternatives"},"ranking fields")
        check(r["alternatives"]==public(x,True)["alternatives"],"candidate mismatch")
        scores = r["scores"]
        values=candidates(x)
        check(isinstance(scores,list) and len(scores)==len(values) and all(
            type(y) in (int,float) and math.isfinite(y) and y<=0 for y in scores),"sum log probabilities required")
        best=max(scores)
        wins=[i for i,v in enumerate(scores) if abs(v-best)<=1e-6]
        gold=values.index(x["gold"])
        other=max(v for i,v in enumerate(scores) if i!=gold)
        winner=values[wins[0]] if len(wins)==1 else None
        replies.append(dict(id=x["id"],reply=winner or ""))
        details[x["id"]]=dict(winner=winner,margin=scores[gold]-other,
                              rank=1+sum(v>scores[gold]+1e-6 for v in scores))
    report=score(xs,replies)
    report.update(mode="fixed frame",ties=sum(not v["winner"] for v in details.values()),details=details)
    return report

def paired(xs, scores):
    # Only assess success when the *two* required answers are both correct.
    labels=scores["labels"]
    families=defaultdict(dict)
    for x in xs:
        families[x["family"]][x["kind"],x["swap"],x["order"],x["who"]]=labels[x["id"]]=="correct"
    out=defaultdict(Counter)
    for f,p in families.items():
        check(len(p)==17,"paired diagnostics need complete families")
        total=out[f.split("-")[0]]
        for i in (0,1):
            a=p["before",0,0,i]
            b=p["untouched",0,0,i]
            c=p["changed",0,0,i]
            d=p["current",0,0,i]
            total["records"]+=1
            total["correct_before"]+=a
            total["correct_before_and_after_rival_only"]+=a and b
            total["lost_after_rival_only"]+=a and not b
            total["correct_before_and_after_own_change"]+=a and c
            total["correct_after_own_and_after_both"]+=c and d
            total["correct_current_and_original"]+=d and p["original",0,0,i]
            if ("count",0,0,i) in p:
                total["correct_across_fields"]+=d and p["count",0,0,i]
            for j in (0,1):
                # Switch owner labels on the two revision sentences, fixing
                # both the query and the textual positions of their values.
                total["owner_permutation_pairs"]+=1
                total["owner_permutation_both_correct"]+=p["current",0,j,i] and p["current",1,1-j,i]
    return dict(out)

def cluster_change(xs,left,right):
    """Cluster the four rotations together. Stratify resampling by development split."""
    check(left["panel_sha256"]==right["panel_sha256"]==digest(xs)
          and left["evidence"]==right["evidence"],"incompatible comparison")
    groups=defaultdict(list)
    for x in xs:
        if x["kind"]=="current":
            groups[x["family"]].append(x["id"])
    blocks=defaultdict(lambda:defaultdict(list))
    for family,ids in groups.items():
        check(len(ids)==8,"missing primary prompts")
        delta=[int(all(s["labels"][i]=="correct" for i in ids))for s in (left,right)]
        split,block,_=family.split("-")
        blocks[split][block].append(delta[1]-delta[0])
    check(all(len(v)==4 for b in blocks.values() for v in b.values()),"incomplete rotations")
    strata=[[statistics.mean(v) for v in b.values()]for b in blocks.values()]
    means=[m for stratum in strata for m in stratum]
    rng=random.Random(SEED)
    draws=sorted(sum(sum(rng.choices(s,k=len(s)))for s in strata)/len(means) for _ in range(4000))
    return dict(blocks=len(means),families=len(groups),right_minus_left=statistics.mean(means),
                descriptive_percentiles=[draws[99],draws[3899]],
                caveat="Resamples rotation blocks within split. Small synthetic panel, no training-seed uncertainty.")

def review(xs, rows):
    scores=score(xs,rows)
    by_id={p["id"]:p["reply"] for p in rows}
    flagged=[]
    for x in xs:
        reason=scores["labels"][x["id"]]
        if reason=="review":
            flagged.append(dict(**public(x),reply=by_id[x["id"]]))
    return sorted(flagged,key=lambda z:z["id"])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("ranked","paired","change","review"))
    ap.add_argument("files",nargs="+",type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--blocks",type=int,default=4)
    ap.add_argument("--seed",type=int,default=SEED)
    a=ap.parse_args()
    check(a.blocks>0 and len(a.files)==(2 if a.mode=="change" else 1),"wrong panel or file count")
    xs=list(dev(a.blocks,a.seed))
    rows=read_rows(a.files[0])
    if a.mode=="ranked":
        report=ranked(xs,rows)
    elif a.mode=="paired":
        report=paired(xs,score(xs,rows))
    elif a.mode=="review":
        report=review(xs,rows)
    else:
        report=cluster_change(xs,score(xs,rows),score(xs,read_rows(a.files[1])))
    save(a.out,json.dumps(report,indent=2,sort_keys=True)+"\n")

if __name__=="__main__":
    main()
