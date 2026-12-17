"""Exploratory verb substitutions, held fixed across the two queries for a history."""
from isolate_probes import expanded, PROBES
from isolate_panel import invariant
from corpus import check, verify, digest
from copy import deepcopy

VERBS=("--V--","--1--","--2--")
def substitute(x,changed):
    y=deepcopy(x)
    edits=0
    for e in y["events"]:
        if not e["replaces"] or e["record"] not in changed:continue
        t=e["turn"]
        prev=x["history"][t][0]
        new=prev.replace(" has moved to "," has shifted to ").replace("We reassigned ","We relocated ")
        check(len(prev.split())==len(new.split()) and sum(a!=b for a,b in zip(prev.split(),new.split()))==1,"one verb only")
        edits+=1
        y["history"][t][0]=new
        pos=new.index(e["value"])
        e["span"]=[pos,pos+len(e["value"])]
        e["doc"]=f"{y['family']}/{t}/{digest(new)[:12]}"
        if e["value"]==y["gold"]:y["source"]=e["doc"]
    y["id"]=digest([y["history"],y["question"]])[:24]
    verify(y)
    check(edits==len(changed) and invariant(x)==invariant(y),"fact mismatch")
    return y

def extended(cell):
    if cell not in VERBS:return expanded(cell)
    xs=expanded("-----")
    out=[]
    for i in range(0,len(xs),2):
        owners=[x["owner"]for x in xs[i:i+2]]
        changed=owners if cell==VERBS[0] else [owners[VERBS.index(cell)-1]]
        out.extend(substitute(x,changed) for x in xs[i:i+2])
        check(out[-1]["history"]==out[-2]["history"],"query leakage")
    return out
