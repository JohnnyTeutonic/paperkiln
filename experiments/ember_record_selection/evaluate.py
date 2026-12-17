"""Local prompt export, conservative free generation checks and paired reporting."""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from corpus import DEV, SEED, check, dev, digest, parse, serial, verify

def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as fh:
        return [json.loads(line) for line in fh if line.strip()]

def save(path, text):
    # Refuse to overwrite an existing research receipt.
    p = Path(path)
    check(not p.exists(), "output already exists")
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(p.suffix+".tmp")
    with tmp.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    try:
        import os
        if os.name=="nt":
            os.rename(tmp,p)  # Windows rename fails if the destination exists.
        else:
            os.link(tmp,p)
    finally:
        tmp.unlink(missing_ok=True)

def candidates(x):
    values = [e["value"] for e in x["events"]]
    absent = next(str(n) for n in range(99,9,-1) if str(n) not in values+
                  [e["record"] for e in x["events"]])
    # One absent alternative plus all facts, including superseded rivals.
    return sorted(values+[absent], key=lambda v: digest([x["id"],v]))

def public(x, ranked=False):
    out = dict(id=x["id"], history=x["history"], question=x["question"])
    if ranked:
        out["alternatives"] = [x["answer"].replace(x["gold"], v) for v in candidates(x)]
    return out

def label(x, reply):
    """Closed grammar, with a separate residual bucket for manual review."""
    check(isinstance(reply,str), "reply must be a string")
    text = " ".join(reply.casefold().split())
    if not text:
        return "empty"
    if re.search(r"\b(no|not|never|isn't|wasn't|cannot|unknown|neither|instead|unsure)\b|n’t\b",text):
        return "negation_or_abstention"
    a, k, n = x["owner"], x["field"], x["noun"]
    explicit = re.findall(r"\b"+n+r"\s+(\d+)\b", text)
    if any(owner != a for owner in explicit):
        return "wrong_owner"
    if any(e["field"] != k and re.search(r"\b"+e["field"]+r"\b",text) for e in x["events"]):
        return "wrong_field"
    if re.search(r"\b(originally|previously|used to|formerly|old|was)\b", text) and x["kind"]!="original":
        return "wrong_time"
    if x["kind"]=="original" and re.search(r"\b(now|current|currently|latest)\b",text):
        return "wrong_time"
    if len(re.findall(r"\d+",text))-len(explicit)>1:
        return "multiple"
    rec = n+" "+a
    frames = [r"(\d+)", k+r" (\d+)", r"(\d+) "+k, r"(?:it's|it is) (?:"+k+r" )?(\d+)"]
    if x["kind"]=="count":
        frames += [r"(?:there are|we have) (\d+) "+k+r"(?: for "+rec+r")?",
                   rec+r" has (\d+) "+k]
    else:
        verb = "(?:is|was)" if x["kind"]=="original" else "is"
        adj = "(?:original )?" if x["kind"]=="original" else "(?:current )?"
        frames += [r"(?:the )?"+adj+k+" for "+rec+" "+verb+r" (?:"+k+r" )?(\d+)",
                   rec+" "+verb+r" (?:at |in )?"+k+r" (\d+)",
                   r"(?:the )?"+adj+k+" "+verb+r" (\d+)",
                   r"(?:it is|it's) (?:in|at) "+k+r" (\d+)"]
        if x["kind"]=="original":
            frames.append(rec+r" was originally (?:at |in )?"+k+r" (\d+)")
    for frame in frames:
        m = re.fullmatch(frame+r"[.!]?",text)
        if m:
            value = m.group(1)
            if value==x["gold"]:
                return "correct"
            for e in x["events"]:
                if e["value"]!=value:
                    continue
                if e["field"]!=k:
                    return "wrong_field"
                if e["record"]==a:
                    return "wrong_time"
                return ("old_rival" if any(y["replaces"]==e["doc"] for y in x["events"])
                        else "current_rival")
            return "absent"
    return "review"

def baseline(xs, name):
    # Every baseline receives only the public question and history.
    result = []
    for x in xs:
        prompt = public(x)
        a,k,val,_,events = parse(prompt["history"], prompt["question"])
        eligible = [v for _,_,key,v,_ in events if key==k]
        if name=="oracle":
            reply = val
        elif name=="first":
            reply = eligible[0]
        elif name=="last":
            reply = eligible[-1]
        elif name=="frequency":
            # Use conversational frequency with a fixed lexical tie break.
            counts = Counter(re.findall(r"\d+", serial(prompt["history"])))
            reply = max(eligible,key=lambda v:(counts[v],v))
        elif name=="oldest_for_owner":
            reply = next(v for _,owner,key,v,_ in events if (owner,key)==(a,k))
        else:
            raise ValueError("baseline")
        result.append(dict(id=prompt["id"],reply=reply))
    return result

def score(xs, predictions):
    check(xs and len({x["id"] for x in xs})==len(xs), "duplicate prompts")
    by_id = {p["id"]:p for p in predictions}
    check(len(by_id)==len(predictions) and set(by_id)=={x["id"] for x in xs}, "missing, extra or repeated ID")
    source = all("source" in p for p in predictions)
    check(source or not any("source" in p for p in predictions),"incomplete evidence panel")
    labels = {}
    for x in xs:
        verify(x)
        p = by_id[x["id"]]
        check(set(p)==({"id","reply","source"} if source else {"id","reply"}), "unexpected reply fields")
        reason = label(x,p["reply"])
        if source and reason=="correct":
            expected = next(e["turn"] for e in x["events"] if e["doc"]==x["source"])
            if type(p["source"]) is not int or p["source"]!=expected:
                reason="wrong_source"
        labels[x["id"]]=reason
    def stats(panel):
        groups = defaultdict(dict)
        kinds = defaultdict(Counter)
        for x in panel:
            ok = labels[x["id"]]=="correct"
            kinds[x["kind"]][labels[x["id"]]]+=1
            if x["kind"]=="current":
                groups[x["family"]][x["swap"],x["order"],x["who"]] = ok
        cnt = Counter()
        for h in groups.values():
            check(len(h)==8,"incomplete primary family")
            cnt["eight"]+=all(h.values())
            for i in (0,1):
                cnt["four_fixed_order"]+=all(z for (_,o,_),z in h.items() if o==i)
                for j in (0,1):
                    cnt["query_pairs"]+=h[i,j,0] and h[i,j,1]
                    cnt["assignment_pairs"]+=h[0,i,j] and h[1,i,j]
                    cnt["order_pairs"]+=h[i,0,j] and h[i,1,j]
                    cnt["target_first_hits"]+=h[i,j,j]
                    cnt["target_last_hits"]+=h[i,j,1-j]
        return dict(families=len(groups), **cnt, by_task=dict(kinds))
    return dict(panel_sha256=digest(xs),evidence=source,all=stats(xs),
                splits={s:stats([x for x in xs if x["split"]==s])for s in DEV},
                labels=labels)

def compare(xs, left, right):
    check(left["panel_sha256"]==right["panel_sha256"]==digest(xs) and left["evidence"]==right["evidence"],
          "different evaluations")
    def transition(a,b):
        return ("hit" if a else "miss")+"_to_"+("hit" if b else "miss")
    def ok(s,x):
        return s["labels"][x["id"]]=="correct"
    def summary(g):
        changes=Counter(transition(ok(left,x),ok(right,x))for x in g)
        fam=defaultdict(list)
        for x in g:
            if x["kind"]=="current":
                fam[x["family"]].append(x)
        def passed(s,group):
            return all(ok(s,x) for x in group)
        pairs={k:transition(passed(left,h),passed(right,h))for k,h in fam.items()}
        return dict(all_questions=changes,whole_families=Counter(pairs.values()),by_family=pairs)
    return {s:summary([x for x in xs if x["split"]==s]) for s in DEV}

def selfcheck(xs):
    results={}
    for name in ("oracle","first","last","frequency","oldest_for_owner"):
        r=score(xs,baseline(xs,name))
        del r["labels"]
        results[name]=r["all"]
        check(r["all"]["eight"]==(r["all"]["families"] if name=="oracle" else 0),
              "invalid shortcut result")
    return results

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["prompts","ranked","selfcheck","score","compare"])
    ap.add_argument("inputs",type=Path,nargs="*")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--blocks",type=int,default=4)
    ap.add_argument("--seed",type=int,default=SEED)
    a=ap.parse_args()
    check(len(a.inputs)==dict(score=1,compare=2).get(a.mode,0),"unexpected input count")
    check(a.blocks>0,"empty panel")
    xs=list(dev(a.blocks,a.seed))
    for x in xs:
        verify(x)
    if a.mode in ("prompts","ranked"):
        text="".join(serial(public(x,a.mode=="ranked"))+"\n" for x in sorted(xs,key=lambda x:x["id"]))
    else:
        if a.mode=="selfcheck":
            out=selfcheck(xs)
        else:
            scores=[score(xs,read_rows(p)) for p in a.inputs]
            out=scores[0] if a.mode=="score" else compare(xs,*scores)
        text=json.dumps(out,indent=2,sort_keys=True)+"\n"
    save(a.out,text)

if __name__=="__main__":
    main()
