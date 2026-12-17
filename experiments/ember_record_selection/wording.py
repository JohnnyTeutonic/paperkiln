"""Exploratory sensitivity only. Never substitutes for the strict scorer."""
import re
from evaluate import label

def normalise(x, reply):
    """Unwrap a small set of full-sentence forms without inspecting the gold value."""
    if label(x,reply)!="review":
        return reply
    s=" ".join(reply.lower().split())
    k=x["field"]
    a=x["noun"]+" "+x["owner"]
    if x["kind"]=="count":
        patterns=[r"there are (\d+)",r"yes, (\d+) "+k]
    elif x["kind"]=="original":
        patterns=[r"the original (?:one )?was (?:"+k+r" )?(\d+)",
                  r"the original "+k+" was "+k+r" (\d+)",
                  r"(?:the )?"+k+r" (\d+) was originally assigned to "+a]
    else:
        patterns=[r"yes, (?:it is |it's )?(?:(?:at|on|in) )?"+k+r" (\d+)",
                  r"the current one is "+k+r" (\d+)",
                  r"the (?:current )?"+k+r" is (?:at |in )?"+k+r" (\d+)",
                  r"the one (?:on|at|in) "+k+r" (\d+) (?:should be used now|is the correct one)",
                  r"(?:the )?"+k+r" (\d+)",r"the current "+k+" for "+a+" is for "+k+r" (\d+)"]
    for p in patterns:
        m=re.fullmatch(p+r"[.!]?",s)
        if m:
            return m.group(1)
    return reply
