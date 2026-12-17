"""Follow-up update-order contrast, separate from the four-cell comparison."""
from copy import deepcopy
from isolate_panel import panel, invariant
from corpus import check, verify, digest

PROBES=("-I---","--U--","---C-","----Q","--R--","DI-CQ","DIRCQ","DI--Q")

def fronted(x):
    # Same words as 'Please note the new allocation of stand 75 for flight 70.'
    # Move 'for flight 70' to the front. Punctuation and initial capitals also change.
    y=deepcopy(x)
    for e in y["events"]:
        if e["replaces"] is None:continue
        t=e["turn"]
        old=x["history"][t][0]
        rec=y["noun"]+" "+e["record"]
        expected=f"Please note the new allocation of {e['field']} {e['value']} for {rec}."
        check(old==expected,"unexpected revision")
        text=f"For {rec}, please note the new allocation of {e['field']} {e['value']}."
        check(sorted(text.lower().replace(",","").strip(".").split())==sorted(old.lower().strip(".").split()),"changed words")
        y["history"][t][0]=text
        pos=text.index(e["value"])
        e["span"]=[pos,pos+len(e["value"])]
        e["doc"]=f"{y['family']}/{t}/{digest(text)[:12]}"
        if e["value"]==y["gold"]:y["source"]=e["doc"]
    y["id"]=digest([y["history"],y["question"]])[:24]
    verify(y)
    check(invariant(x)==invariant(y) and x["answer"]==y["answer"],"facts changed")
    return y

def expanded(cell):
    if "R" in cell:
        return [fronted(x)for x in panel(cell.replace("R","U"))]
    return panel(cell)
