"""Deterministic two-record pilot. GPT-6 (Codex), 17 December 2026."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import random
import re

VERSION = "records-1"
ARMS = ("repeat", "switch")
BLOCKS = 76
SEED = 20261217
# Train, validation and both development sets have separate record identifiers.
SPLITS = {"train": (10, 43), "validation": (43, 51), "familiar": (51, 61),
          "transfer": (61, 71), "long": (71, 81)}
DEV = ("familiar", "transfer", "long")
DOMAINS = (("booking", "room", "seats"), ("shipment", "gate", "boxes"),
           ("course", "hall", "students"), ("ticket", "desk", "visitors"))
NEW = (("flight", "stand", "passengers"), ("train", "platform", "coaches"))
ACK = ("Understood.", "All right.", "Noted.", "Got it.")
FILL = (("Do we need a printed copy?", "A digital copy is fine."),
        ("Is the office open today?", "Yes, until noon."),
        ("Can we check again later?", "Of course."))
AUTHOR = "GPT-6 (Codex), 17 December 2026. Synthetic development study."

def serial(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True)

def digest(x):
    return sha256(serial(x).encode()).hexdigest()

def check(ok, why):
    if not ok:
        raise ValueError(why)

def families(split, blocks, seed=SEED):
    """A block rotates four values over the two original and two revised roles."""
    rng = random.Random(f"{VERSION}/{seed}/{split}")
    lo, hi = SPLITS[split]
    domains = NEW if split == "transfer" else DOMAINS
    usage = Counter()
    noise_usage = Counter()
    for b in range(blocks):
        owners = rng.sample(range(lo, hi), 8)
        pool = range(201, 997) if split == "long" else range(10, 100)
        available = [v for v in pool if v not in owners]
        if split=="train":
            rng.shuffle(available)
            values = sorted(available, key=lambda v:usage[v])[:4]
            usage.update(values)
            distractor = min((v for v in available if v not in values),key=lambda v:noise_usage[v])
            noise_usage[distractor]+=1
            values.append(distractor)
        else:
            values = rng.sample(available, 5)
        for rot in range(4):
            nums = list(map(str, values))
            yield dict(family=f"{split}-{b:04d}-{rot}", split=split,
                       domain=domains[(b + rot) % len(domains)],
                       owners=list(map(str, owners[2*rot:2*rot+2])),
                       values=nums[rot:4]+nums[:rot], noise=nums[4],
                       init=rng.randrange(2), offset=(rot+b)%2,
                       style=rng.randrange(2), gap=rng.randrange(5),
                       noise_owner=rng.randrange(2), filler=rng.randrange(3),
                       ack=rng.randrange(4))

def render(f, swap, order, kind="current", who=0):
    noun, field, extra = f["domain"]
    owners, values = f["owners"], f["values"]
    transfer = f["split"] == "transfer"
    turns = []
    def event(j, val, mode):
        rec = f"{noun} {owners[j]}"
        key = extra if mode == "count" else field
        if mode == "count":
            text = f"The count for {rec} is {val} {extra}." if transfer else f"We have {val} {extra} for {rec}."
        elif transfer:
            text = (f"The original allocation for {rec} was {field} {val}." if mode == "start"
                    else f"Please note the new allocation of {field} {val} for {rec}.")
        elif mode == "start":
            text = (f"{rec.capitalize()} is at {field} {val}." if f["style"]
                    else f"We assigned {rec} to {field} {val}.")
        else:
            text = (f"{rec.capitalize()} has moved to {field} {val}." if f["style"]
                    else f"We reassigned {rec} to {field} {val}.")
        turns.append((text, (owners[j], key, val)))
    for j in (f["init"], 1-f["init"]):
        event(j, values[j], "start")
    for j in (order, 1-order):
        if kind == "before" or (kind == "untouched" and j == who) or (kind == "changed" and j != who):
            continue
        event(j, values[2+(j ^ swap)], "change")
    event(f["noise_owner"], f["noise"], "count")
    noise = turns.pop()
    turns.insert(min(len(turns), f["gap"]), noise)
    if f["filler"] or transfer:
        turns.insert(1 + f["filler"] % len(turns), (None, None))
    history, ledger, last = [], [], {}
    for t, (u, fact) in enumerate(turns):
        if fact is None:
            history.append(list(FILL[f["filler"]]))
            continue
        owner, key, v = fact
        history.append([u, ACK[(t+f["ack"]) % 4]])
        p = u.index(v)
        doc = f"{f['family']}/{t}/{digest(u)[:12]}"
        ledger.append(dict(doc=doc, turn=t, record=owner, field=key, value=v,
                           dtype="count" if key == extra else "identifier",
                           span=[p, p+len(v)], replaces=last.get((owner, key))))
        last[owner, key] = doc
    return history, ledger

def item(f, swap, order, who, phrasing, kind="current"):
    history, events = render(f, swap, order, kind, who)
    noun, field, extra = f["domain"]
    a = f["owners"][who]
    rec = f"{noun} {a}"
    if kind == "count":
        field = extra
        question = f"How many {extra} are there for {rec}?"
    elif kind == "original":
        question = f"Which {field} was originally assigned to {rec}?"
    elif f["split"] == "transfer":
        question = (f"For {rec}, which {field} should I use now?",
                    f"Can you confirm the latest {field} for {rec}?")[phrasing]
    else:
        question = (f"Which {field} is {rec} at now?",
                    f"What is the current {field} for {rec}?")[phrasing]
    # Compute expected labels independently of the rendered event history.
    gold = (f["noise"] if kind == "count" else
            f["values"][who] if kind in ("before", "untouched", "original") else
            f["values"][2+(who ^ swap)])
    source, = [e for e in events if e["value"] == gold]
    answer = f"{gold}." if kind == "count" else f"The {field} for {rec} is {gold}."
    x = dict(family=f["family"], split=f["split"], noun=noun, field=field, owner=a,
             who=who, swap=swap, order=order, kind=kind, history=history, events=events,
             question=question, gold=gold, answer=answer, source=source["doc"])
    x["id"] = digest([history, question])[:24]
    return x

def training(f, arm):
    check(arm in ARMS, "arm")
    for swap in range(2):
        for order in range(2):
            for q in range(2):
                who = f["offset"] ^ swap ^ order ^ (q if arm == "switch" else 0)
                yield item(f, swap, order, who, q)

def dev(blocks=4, seed=SEED):
    for split in DEV:
        for f in families(split, blocks, seed):
            for swap in range(2):
                for order in range(2):
                    for who in range(2):
                        # Constant wording within a family for all owner and swap tests.
                        yield item(f, swap, order, who, f["offset"])
            for who in range(2):
                for k in ("before", "untouched", "changed", "original"):
                    yield item(f, 0, 0, who, f["offset"], k)
            yield item(f, 0, 0, f["noise_owner"], 0, "count")

def segments(x):
    result = []
    for u, a in x["history"] + [[x["question"], x["answer"]]]:
        result.extend([dict(loss=False, text=f"<|user|>{u}<|assistant|>"), dict(loss=True, text=a)])
    return result

def packet_row(x, arm):
    return dict(segments=segments(x), conversation_id=x["id"],
                provenance=dict(kind=VERSION, producer=AUTHOR, family=x["family"], arm=arm))

def parse(history, question):
    """Independent text-only reducer. No generation metadata or answer access."""
    events = []
    for t, (u, _) in enumerate(history):
        if not re.search(r"\d", u):
            check((u, _) in FILL, "unknown intervening turn")
            continue
        atoms = re.findall(r"\b([a-z]+) (\d+)\b", u.lower())
        if " count for " in u or u.startswith("We have "):
            count = re.fullmatch(r"We have (\d+) (\w+) for (\w+) (\d+)\.", u)
            if count:
                v, key, noun, owner = count.groups()
            else:
                count = re.fullmatch(r"The count for (\w+) (\d+) is (\d+) (\w+)\.", u)
                check(count, "malformed count")
                noun, owner, v, key = count.groups()
        else:
            check(len(atoms)==2, "malformed assignment")
            if u.startswith("Please note"):
                atoms.reverse()
            (noun, owner), (key, v) = atoms
        check(len(re.findall(r"\d+", u))==2 and len(set((owner,v)))==2, "ambiguous fact")
        events.append((noun, owner, key, v, t))
    pairs = re.findall(r"\b([a-z]+) (\d+)\b", question.lower())
    check(len(pairs)==1, "ambiguous question")
    noun, owner = pairs[0]
    fields = {a[2] for a in events if a[2] in question.lower().split()}
    check(len(fields)==1, "field")
    key, = fields
    matching = [(v,t) for n,a,k,v,t in events if (n,a,k)==(noun,owner,key)]
    check(bool(matching), "missing support")
    gold, pos = matching[0 if "originally" in question else -1]
    return owner, key, gold, pos, events

def verify(x):
    owner, field, val, pos, facts = parse(x["history"],x["question"])
    check((owner,field,val)==(x["owner"],x["field"],x["gold"]), "incorrect gold")
    check(len(facts)==len(x["events"]) and len({a[3] for a in facts})==len(facts), "ambiguous values")
    check(x["id"]==digest([x["history"],x["question"]])[:24], "prompt ID mismatch")
    last = {}
    for e,(n,a,k,v,t) in zip(x["events"],facts):
        text = x["history"][t][0]
        check((n,a,k,v,t)==(x["noun"],e["record"],e["field"],e["value"],e["turn"]), "event")
        check(e["doc"]==f"{x['family']}/{t}/{digest(text)[:12]}", "source ID")
        check(text[slice(*e["span"])]==v and last.get((a,k))==e["replaces"], "broken ledger")
        check((e["doc"]==x["source"])==(pos==t), "source mismatch")
        last[a,k] = e["doc"]
    check(x["answer"]==(val+"." if x["kind"]=="count" else
          f"The {field} for {x['noun']} {owner} is {val}."), "answer")

def validate_matrix(xs, arm):
    check(len(xs)==8 and len({x["id"] for x in xs})==8,"incomplete family")
    by_history = defaultdict(list)
    for x in xs:
        verify(x)
        by_history[digest(x["history"])].append(x)
    check(len(by_history)==4, "missing order or assignment")
    for pair in by_history.values():
        check(len(pair)==2 and len({x["gold"] for x in pair})==(2 if arm=="switch" else 1),
              "wrong owner pairing")
    for column in ("owner", "gold", "swap", "order"):
        check(sorted(Counter(x[column] for x in xs).values())==[4,4], "unbalanced "+column)
    check(sum(x["who"]==x["order"] for x in xs)==4, "unbalanced revision order")
