"""Two-way selection between the two current values."""
from collections import Counter, defaultdict
from corpus import check

def competition(xs,rankings,generated):
    # Compare just the two current values in the same complete sentence.
    # The conditioning history and reply frame remain exactly as scored.
    by_group=defaultdict(dict)
    free={r["id"]:r["reply"] for r in generated}
    records={r["id"]:r for r in rankings}
    counts=Counter()
    joint=Counter()
    for x in xs:
        if x["kind"]!="current":
            continue
        r=records[x["id"]]
        values=[e["value"]for e in x["events"] if e["replaces"] and e["field"]==x["field"]]
        rival,=[v for v in values if v!=x["gold"]]
        h=r["alternatives"].index(x["answer"])
        other=r["alternatives"].index(x["answer"].replace(x["gold"],rival))
        margin=r["scores"][h]-r["scores"][other]
        chosen=None if abs(margin)<=1e-6 else (x["gold"] if margin>0 else rival)
        counts["questions"]+=1
        counts["wins"]+=chosen==x["gold"]
        counts["ties"]+=chosen is None
        by_group[x["family"]][x["swap"],x["order"],x["who"]]=(x,chosen)
    for group in by_group.values():
        check(len(group)==8,"incomplete comparison")
        counts["families"]+=1
        counts["all_eight"]+=all(x["gold"]==winner for x,winner in group.values())
        for swap in (0,1):
            for order in (0,1):
                x,a=group[swap,order,0]
                y,b=group[swap,order,1]
                check(x["history"]==y["history"] and x["gold"]!=y["gold"],"owner contrast")
                counts["pairs"]+=1
                counts["both_correct"]+=a==x["gold"] and b==y["gold"]
                counts["same_value"]+=a is not None and a==b
                counts["identical_free_text"]+=free[x["id"]]==free[y["id"]]
                counts["both_reversed"]+=a==y["gold"] and b==x["gold"]
                counts["pairs_with_tie"]+=a is None or b is None
    return counts
