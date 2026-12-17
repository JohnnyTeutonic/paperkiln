"""Paired counterfactuals on the 16 transfer families. The pilot itself stays frozen."""
from collections import Counter
from corpus import families, item, verify, digest, check, DOMAINS, parse
from evaluate import candidates

# Each letter means use the transfer form. A dash means use the familiar form.
# D domain, I initial assignment, U update, C count, Q question.
MAIN=("-----","D----","-IUCQ","DIUCQ")
SINGLES=tuple("".join(ch if ch in sub else "-" for ch in "DIUCQ")
              for sub in ("I","U","C","Q","DI","DU","DC","DQ","DIUC","DIUQ","DICQ","DUCQ"))
def variant(f,swap,order,who,cell):
    check(len(cell)==5 and all(a in ("-",b) for a,b in zip(cell,"DIUCQ")),"bad cell")
    block,rot=map(int,f["family"].split("-")[1:])
    domain=f["domain"] if "D" in cell else DOMAINS[(rot+2*(block//2))%4]
    twin=dict(f,domain=domain)
    t=item(twin,swap,order,who,f["offset"])
    k=item(dict(twin,split="familiar"),swap,order,who,f["offset"])
    # Keep all acknowledgements, distractor placement and the intervening exchange.
    x=dict(t,history=[turn[:] for turn in t["history"]],events=[])
    mapped={}
    for a,b in zip(t["events"],k["events"],strict=True):
        check(all(a[j]==b[j] for j in ("record","value","field","dtype")),"role drift")
        tag="C" if a["dtype"]=="count" else ("U" if a["replaces"] else "I")
        text=t["history"][a["turn"]][0] if tag in cell else k["history"][b["turn"]][0]
        x["history"][a["turn"]][0]=text
        pos=text.index(a["value"])
        doc=f"{x['family']}/{a['turn']}/{digest(text)[:12]}"
        mapped[a["doc"]]=doc
        x["events"].append(dict(a,span=[pos,pos+len(a["value"])],doc=doc,replaces=mapped.get(a["replaces"])))
    x["source"]=mapped[t["source"]]
    if "Q" not in cell:x["question"]=k["question"]
    x["id"]=digest([x["history"],x["question"]])[:24]
    verify(x)
    return x

def key(x):
    return x["family"],x["swap"],x["order"],x["who"]

def invariant(x):
    owner,field,gold,pos,facts=parse(x["history"],x["question"])
    return (key(x),owner,gold,pos,sorted(candidates(x)),
            [(o,k==field,v,i)for n,o,k,v,i in facts],
            [(a,None if any(ch.isdigit() for ch in u) else u) for u,a in x["history"]])

def panel(cell):
    xs=[]
    for f in families("transfer",4):
        for swap in range(2):
            for order in range(2):
                for who in range(2):
                    x=variant(f,swap,order,who,cell)
                    orig=item(f,swap,order,who,f["offset"])
                    check(invariant(x)==invariant(orig),"unmatched intervention")
                    if cell=="DIUCQ":check(x==orig,"original changed")
                    xs.append(x)
    check(len({x["id"] for x in xs})==128 and len({key(x) for x in xs})==128,"incomplete")
    check(set(Counter(digest(x["history"])for x in xs).values())=={2},"unpaired histories")
    return xs
