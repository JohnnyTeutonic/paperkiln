"""Prepare synthetic packets and reproduce the two Paperkiln sampling schedules."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from corpus import (ARMS, BLOCKS, SEED, check, dev, digest, families, packet_row,
                    segments, serial, training, validate_matrix, verify)
from evaluate import save

HERE = Path(__file__).resolve().parent
N = 21551
ADD = 32*BLOCKS
CUT = N+ADD
TAIL = 1134
STEPS = (1024, 1176)

def stream(seed):
    # MT19937, matching the paperkiln sampler
    state=[seed]
    for n in range(1,624):
        state.append((1812433253*(state[-1]^(state[-1]>>30))+n)&0xffffffff)
    while True:
        for k in range(624):
            y=(state[k]&0x80000000)|(state[(k+1)%624]&0x7fffffff)
            state[k]=state[(k+397)%624]^(y>>1)^(0x9908b0df if y&1 else 0)
        for y in state:
            y^=y>>11
            y^=(y<<7)&0x9d2c5680
            y^=(y<<15)&0xefc60000
            yield y^(y>>18)

def file_hash(p):
    with p.open("rb") as f:
        return sha256_file(f)

def sha256_file(f):
    import hashlib
    return hashlib.file_digest(f,"sha256").hexdigest()

def schedule(seed, n=CUT, steps=1024):
    g=stream(123+1000003*seed)
    return [next(g)%n for _ in range(steps*16)]

def row_hash(batch):
    h=1469598103934665603
    for idx in batch:
        h=((h ^ idx)*1099511628211) % (1<<64)
    return h

def check_log(path, seed, steps=1024, cut=CUT):
    expected = schedule(seed,n=cut,steps=steps)
    logs={}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row=json.loads(line)
            if row.get("event")=="step":
                step=row["step"]
                check(step not in logs and type(step) is int, "duplicate step")
                logs[step]=int(row["sft_rows_hash"])
    check(set(logs)==set(range(1,steps+1)), "incomplete step receipt")
    for step in range(1,steps+1):
        check(logs[step]==row_hash(expected[(step-1)*16:step*16]),f"row mismatch at step {step}")

def positions(steps=1024):
    # Use only sampler information, before any labels, metrics or model output.
    g=stream(5489)
    check([next(g) for _ in range(10000)][-1]==4123659995,"sampler")
    draws=[Counter(schedule(s,steps=steps)) for s in (1,2)]
    slots=[i for i in range(CUT) if all(d[i]==1 for d in draws)]
    check(len(slots)>=ADD,"not enough matched positions")
    return random.Random(SEED).sample(slots,ADD)

def panels():
    tasks={a:[] for a in ARMS}
    histories={}
    for split,blocks in (("train",BLOCKS),("validation",4)):
        for f in families(split,blocks):
            arms={a:list(training(f,a)) for a in ARMS}
            for arm,xs in arms.items():
                validate_matrix(xs,arm)
                tasks[arm].extend(xs)
            for r,s in zip(*arms.values()):
                check(r["history"]==s["history"] and r["events"]==s["events"],"unequal exposure")
                check(r["question"].replace(r["owner"],"#")==s["question"].replace(s["owner"],"#"),
                      "different question form")
                key=digest(r["history"])
                check(histories.setdefault(key, f["family"])==f["family"],"shared history")
    for arm,xs in tasks.items():
        check(len(xs)==ADD+128 and len({x["id"] for x in xs})==len(xs),"duplicate prompt")
        check(len({digest(x["history"]) for x in xs})==len(xs)//2,"history collision")
    evals=list(dev())
    check(len({x["id"]for x in evals})==len(evals),"duplicate evaluation prompt")
    for x in evals:
        verify(x)
        check(digest(x["history"]) not in histories,"evaluation contamination")
    return tasks,evals

def make_layout(slots):
    # Negative indices encode synthetic rows, nonnegative ones point into immutable S71.
    layout=[None]*CUT
    for idx,pos in enumerate(slots):
        layout[pos]=-1-idx
    order=iter(range(N))
    layout=[next(order) if v is None else v for v in layout]
    layout.extend(range(N,N+TAIL))
    layout.extend(-1-i for i in range(ADD, ADD+128))
    check(len(layout)-len(layout)//20==CUT and sorted(layout)==list(range(-ADD-128,N+TAIL)),
          "layout lost, duplicated or leaked a row")
    return layout

def packet(base,layout,tasks,arm,out):
    with out.open("xb") as dest:
        for i in layout:
            if i>=0:
                dest.write(base[i])
            else:
                dest.write((serial(packet_row(tasks[-i-1],arm))+"\n").encode())
    return file_hash(out)

def roles(xs):
    counts=defaultdict(Counter)
    for x in xs:
        for e in x["events"]:
            if e["field"]==x["field"]:
                role=("revised" if e["replaces"] else "original")+("_target" if e["record"]==x["owner"] else "_rival")
                counts[e["value"]][role]+=1
    check(all(len(c)==4 and len(set(c.values()))==1 for c in counts.values()),"value shortcut imbalance")
    return counts


def verified_data():
    receipt = json.loads((HERE / "receipts/replay.json").read_text(encoding="utf-8"))
    tasks, xs = panels()
    layout = make_layout(positions(1176))
    check(digest(layout) == receipt["layout_sha256"], "layout changed")
    check(digest(xs) == receipt["panel_sha256"], "development panel changed")
    for arm, rows in tasks.items():
        ref = receipt["arms"][arm]
        check(digest(rows) == ref["source_ledger_sha256"], "ledger changed")
        check(roles(rows[:ADD]) == ref["roles"], "unbalanced roles")
        for seed in (1, 2):
            draws = schedule(seed, steps=1176)
            hashes = [row_hash(draws[i:i+16]) for i in range(0, len(draws), 16)]
            check(digest(hashes) == ref["exposure"][str(seed)]["step_hashes_sha256"], "schedule changed")
            check(sorted(layout[i] for i in draws if layout[i] < 0) == list(range(-ADD, 0)),
                  "synthetic rows must be seen exactly once")
    return tasks, xs, layout, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--s71", type=Path, help="Optional original S71 packet, SHA-256 checked")
    args = parser.parse_args()
    tasks, xs, layout, receipt = verified_data()
    if args.s71:
        check(file_hash(args.s71) == receipt["inputs"]["packet"], "wrong S71 packet")
        base = args.s71.read_bytes().splitlines(keepends=True)
        check(len(base) == N + TAIL and base[-1].endswith(b"\n"), "base split")
        ordinary = {digest([s["text"] for s in json.loads(row)["segments"]
                            if s["text"].startswith("<|user|>")]) for row in base}
        for x in tasks["repeat"] + tasks["switch"] + xs:
            check(digest([s["text"] for s in segments(x) if not s["loss"]]) not in ordinary,
                  "replay overlap")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "layout.json", serial(layout) + "\n")
    for arm, rows in tasks.items():
        for split in ("train", "validation"):
            save(args.output / f"{arm}.{split}.jsonl", "".join(
                serial(packet_row(x, arm)) + "\n" for x in rows if x["split"] == split))
        if args.s71:
            actual = packet(base, layout, rows, arm, args.output / f"{arm}.jsonl")
            check(actual == receipt["arms"][arm]["packet_sha256"], "packet mismatch")
    print("Verified both synthetic arms and schedules." if not args.s71 else "Both full packet hashes match.")


if __name__ == "__main__":
    main()
