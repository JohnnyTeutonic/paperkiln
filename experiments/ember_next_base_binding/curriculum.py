"""Build staged, Paperkiln-compatible binding documents and a sealed test panel."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import secrets
import sys

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from chat_template import from_pairs, render_document

EOT = "<|endoftext|>\n"
TRAIN_NAMES = (
    "Aaron Ada Aisha Alex Alice Anders Ana Andre Anna Anya April Arthur Ava Ben Blair Bob "
    "Boris Cara Carlos Cass Chen Chris Clara Colin Cora Dana Dan David Deb Dina Drew Eden "
    "Elle Elsa Emma Eric Esme Eva Evan Fay Felix Fern Finn Fran Fred Gabe Gail Gina Glen "
    "Grace Gus Hana Hans Hari Harry Hazel Helen Hugo Ian Imani Iris Ivan Ivy Jack Jade Jane "
    "Jill Joan Joel Judy Kai Kara Kate Ken Kim Kira Lana Lara Lena Leo Liam Lily Lina Lois "
    "Luca Luis Mae Maya Mia Mina Mira Mona Nadia Nancy Neil Nina Noah Nora Omar Owen Paige "
    "Paul Pete Pia Quinn Raj Ray Rena Rita Robin Rosa Rose Ruby Ruth Sam Sasha Sean Seth "
    "Sofia Stan Sue Tara Tess Tim Tina Tom Vera Vic Will Wren Yuri Zara Zoe"
).split()
DEV_NAMES = "Adela Amos Bastian Cleo Darcy Etta Fiona Harold Iona Jonah Keira Leif Maia Niall Opal Petar Rhys Selma Una Zane".split()
SEALED_NAMES = (
    "Adrian Aelia Alina Alicea Annika Beatrice Bellamy Bree Caspian Celine Darian Devin Eamon "
    "Emilia Estelle Eudora Ferel Gaia Hester Ivo Janelle Jarrett Joelle Justine Kellan Kent Landon "
    "Lilia Lucien Lyra Maren Marius Miro Oona Saskia Tycho"
).split()
FAMILIAR = (
    "red green blue pink orange yellow black white purple grey brown cream gold silver "
    "beige teal navy violet tan mint coral plum amber peach bronze salmon jade indigo "
    "sand lime charcoal scarlet lavender turquoise apricot"
).split()
SEALED_COLOURS = "aubergine burgundy cassis crimson cyan khaki magenta periwinkle rust sepia umber vermilion".split()
POOLS = {
    "colour": FAMILIAR,
    "item": "backpack book bottle brush camera cap diary flask folder hat jacket map mug notebook parcel scarf torch umbrella".split(),
    "drink": "chai cider cocoa coffee cola espresso juice kefir latte lemonade milk mocha soda tea water".split(),
}
FILLERS = (
    ("Did you find the keys?", "I left them by the door."),
    ("The roadworks have finished.", "The bus should be quicker now."),
    ("Can we sit by the window?", "There's a table near it."),
    ("Have you heard the new album?", "I heard the first track."),
    ("I need to take the boxes upstairs.", "I'll hold the door."),
    ("Was the gallery busy?", "Only around the entrance."),
    ("I took the longer way home.", "At least it was quiet."),
    ("The radio is still on.", "I'll turn it down."),
    ("The parcel came this morning.", "I'll open it later."),
    ("Can you see the clock from there?", "I think it says three."),
    ("The window was open again.", "I can close it if you like."),
    ("I might leave before the rain.", "That sounds sensible."),
)
ACKS = ("I see.", "Go on.", "Thanks for telling me.", "I've got that.")
LAYOUTS = ("same-turn", "question-first", "earlier-facts", "consecutive-facts")
NEW_LAYOUTS = ("events-across-turns", "fact-with-acknowledgement", "answer-after-detour", "listed-in-reverse")
WRONG = ("I remember the name.", "Can you remind me what you asked?", "I missed that detail.")
SPEC = {
    "foundation": {"scenes": 1024, "seed": 62161, "docs_per_scene": 4},
    "context": {"scenes": 1024, "seed": 62162, "docs_per_scene": 8},
    "transfer": {"scenes": 768, "seed": 62163, "docs_per_scene": 8},
}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def scene_key(names, values, kind):
    key = ":".join((kind, "/".join(sorted(n.casefold() for n in names)), "/".join(sorted(values))))
    return hashlib.sha256(key.encode()).hexdigest()


def facts(names, values, kind, style):
    verbs = {"colour": ("was wearing", "wore", "was dressed in", "had on"),
             "item": ("brought the", "was carrying the", "showed up with the", "had the"),
             "drink": ("ordered", "asked for", "was drinking", "had")}
    return [f"{name} {verbs[kind][(style + i) % 4]} {value}." for i, (name, value) in enumerate(zip(names, values, strict=True))]


def wording(owner, kind, style):
    options = {
        "colour": (f"What colour was {owner} wearing?", f"Which colour did {owner} have on?",
                   f"Could you tell me the colour of {owner}'s clothes?", f"Remind me what colour {owner} wore."),
        "item": (f"What did {owner} bring?", f"Which item was {owner} carrying?",
                 f"Remind me what {owner} had with them.", f"What thing did {owner} bring along?"),
        "drink": (f"What did {owner} order to drink?", f"Which drink did {owner} have?",
                  f"Remind me what {owner} asked to drink.", f"What was {owner} drinking?"),
    }
    return options[kind][style % 4]


def render(layout, statements, question, style, filler):
    text = " ".join(statements)
    ack = ACKS[style % 4]
    prefix = list(filler)
    if layout == "same-turn":
        return prefix, f"{text} {question}"
    if layout == "question-first":
        return prefix, f"{question} Here is what I remember. {text}"
    if layout == "earlier-facts":
        return prefix + [(text, ack)], question
    if layout == "consecutive-facts":
        return prefix + [(fact, ack) for fact in statements], question
    if layout == "events-across-turns":
        detour = FILLERS[(style + 7) % len(FILLERS)]
        return prefix + [(f"One observation from the afternoon. {statements[0]}", "Thanks."),
                         detour, (f"I can add one detail. {statements[1]}", "Understood.")], question
    if layout == "fact-with-acknowledgement":
        return prefix + [(f"One thing I noticed. {statements[0]}", "I follow.")], f"I also saw this. {statements[1]} {question}"
    if layout == "answer-after-detour":
        return prefix + [(f"I have a question about what I saw. {question}", "Tell me what happened.")], (
            f"{text} Can you answer the earlier question?"
        )
    if layout == "listed-in-reverse":
        return prefix, f"I remember it starting with the second person. {statements[1]} My other observation was that {statements[0]} {question}"
    raise ValueError(layout)


def answer(owner, value, kind, style):
    if kind == "colour":
        options = (f"{value.capitalize()}.", f"It was {value}.", f"{owner} was wearing {value}.",
                   f"The colour was {value}.")
    elif kind == "item":
        options = (f"The {value}.", f"It was the {value}.", f"{owner} brought the {value}.", f"They had the {value}.")
    else:
        options = (f"{value.capitalize()}.", f"It was {value}.", f"{owner} ordered {value}.", f"The drink was {value}.")
    return options[style % 4]


def prompt_document(history, user, reply):
    return render_document(from_pairs([*history, (user, reply)]))


def training_stage(stage, used):
    cfg = SPEC[stage]
    rng = random.Random(cfg["seed"])
    docs, counts = [], Counter()
    keys = []
    while len(keys) < cfg["scenes"]:
        kind = rng.choices(("colour", "item", "drink"), weights=(6, 2, 2))[0]
        pair = rng.sample(TRAIN_NAMES, 2)
        values = rng.sample(POOLS[kind], 2)
        key = scene_key(pair, values, kind)
        if key in used:
            continue
        used.add(key)
        scene = len(keys)
        keys.append(key)
        style = rng.randrange(400)
        if scene % 5 == 0:
            pair = [name.lower() for name in pair]
        layout = style % (2 if stage == "foundation" else 4)
        prefix = rng.sample(FILLERS, 0 if stage == "foundation" else (1 + scene % 2))
        third = None
        prior_fact = None
        if stage == "transfer":
            third_name = rng.choice([n for n in TRAIN_NAMES if n.casefold() not in {a.casefold() for a in pair}])
            third_value = rng.choice([v for v in POOLS[kind] if v not in values])
            third = facts([third_name], [third_value], kind, style)[0]
            if scene % 2:
                old_value = rng.choice([v for v in POOLS[kind] if v not in values and v != third_value])
                prior_fact = facts([pair[style % 2]], [old_value], kind, style)[0]
        counts[kind] += 1
        for assignment in (values, values[::-1]):
            for slot, owner in enumerate(pair):
                target = assignment[slot]
                statements = facts(pair, assignment, kind, style)
                if prior_fact is not None:
                    revised = style % 2
                    statements[revised] = f"Later, {statements[revised]}"
                question = wording(owner, kind, style // 4)
                if third is not None and scene % 2 == 0:
                    statements.insert(style % 3, third)
                history, user = render(LAYOUTS[layout], statements, question, style, prefix)
                if prior_fact is not None:
                    history = [(f"Earlier, {prior_fact}", "I see. That was earlier."), (third, "I follow.")] + history
                reply = answer(owner, target, kind, style // 7)
                docs.append(prompt_document(history, user, reply))
                if stage != "foundation":
                    unhelpful = (owner + ".", pair[1 - slot] + ".", WRONG[style % 3])[scene % 3]
                    followup = {"colour": "And the actual colour?", "item": "Which item, though?",
                                "drink": "Which drink, though?"}[kind]
                    docs.append(prompt_document(history + [(user, unhelpful)], followup, reply))
    if len(docs) != cfg["scenes"] * cfg["docs_per_scene"] or len(set(docs)) != len(docs):
        raise ValueError(f"{stage}: corpus contains duplicate or missing documents")
    rng.shuffle(docs)
    return docs, keys, counts


def variants(group, cell, names, values, layout, style, filler, vocabulary):
    cases = []
    for j, assigned in enumerate((values, values[::-1])):
        statements = facts(names, assigned, "colour", style)
        for i, person in enumerate(names):
            q = wording(person, "colour", style // 4)
            history, prompt = render(layout, statements, q, style, filler)
            decoy = (person + ".", names[1 - i] + ".", WRONG[style % 3])[(style // 12) % 3]
            cases.append({"id": f"{group}/{cell}/{j}/{i}", "group": group, "cell": cell, "layout": layout,
                          "vocabulary": vocabulary, "assignment": j, "slot": i, "names": names, "values": assigned,
                          "target": assigned[i], "other": assigned[1-i], "question": q, "statements": statements,
                          "history": history, "user": prompt, "supplied": decoy,
                          "recovery_user": "Which colour was it?", "recall_user": "And what colour was it again?"})
    return cases


def make_panel(split, seed):
    rng = random.Random(seed)
    cases, used = [], set()
    sealed = split == "sealed"
    while len(used) < (24 if sealed else 16):
        group = len(used)
        names = rng.sample(SEALED_NAMES if sealed else DEV_NAMES, 2)
        familiar = rng.sample(FAMILIAR, 2)
        novel = rng.sample(SEALED_COLOURS, 2) if sealed else familiar
        keys = (scene_key(names, familiar, "colour"), scene_key(names, novel, "colour"))
        if keys in used:
            continue
        used.add(keys)
        if group % 5 in (1, 3):
            names = [n.lower() for n in names]
        style = rng.randrange(400)
        filler = rng.sample(FILLERS, group % 3)
        layout_index = group % len(LAYOUTS)
        other_layout = ("held_layout", NEW_LAYOUTS[layout_index]) if sealed else (
            "alternate_layout", LAYOUTS[(layout_index + 2) % len(LAYOUTS)]
        )
        for lv, layout in (("familiar_layout", LAYOUTS[layout_index]), other_layout):
            for voc, values in (("familiar_colours", familiar), ("held_colours", novel)) if sealed else (("familiar_colours", familiar),):
                cases.extend(variants(group, f"{lv}/{voc}", names, values, layout, style, filler, voc))
    audit_panel(cases, split)
    return cases


def audit_panel(cases, split):
    names = set(SEALED_NAMES if split == "sealed" else DEV_NAMES)
    groups = 24 if split == "sealed" else 16
    cells = 4 if split == "sealed" else 2
    if len(cases) != groups * cells * 4 or len({x["id"] for x in cases}) != len(cases):
        raise ValueError(f"{split}: malformed case count or IDs")
    plans = Counter((r["group"], r["cell"]) for r in cases)
    if len(plans) != groups * cells or set(plans.values()) != {4}:
        raise ValueError(f"{split}: missing crossed variants")
    for row in cases:
        pair = row["names"]
        if not all(x.capitalize() in names for x in pair) or len(row["history"]) > 5:
            raise ValueError(f"{split}: unexpected owner or conversation length")
        expected = FAMILIAR if row["vocabulary"] == "familiar_colours" else SEALED_COLOURS
        if not set(row["values"]) <= set(expected):
            raise ValueError(f"{split}: value appears in the wrong vocabulary cell")
    for offset in range(0, len(cases), 4):
        a, b, c, d = cases[offset:offset + 4]
        if not (
            a["names"] == b["names"] == c["names"] == d["names"] and
            a["values"] == b["values"] == c["values"][::-1] == d["values"][::-1] and
            a["statements"] == b["statements"] and c["statements"] == d["statements"] and
            a["question"] == c["question"] and b["question"] == d["question"] and
            a["supplied"] == c["supplied"] and b["supplied"] == d["supplied"] and
            {r["target"] == r["values"][r["slot"]] and r["other"] == r["values"][1-r["slot"]]
             for r in (a, b, c, d)} == {True}
        ):
            raise ValueError(f"{split}: owner/assignment invariance failed")
        for left, right in ((a, c), (b, d)):
            values = sorted(left["values"], key=len, reverse=True)
            def mask(text):
                return re.sub(r"\b(?:" + "|".join(map(re.escape, values)) + r")\b", "_COLOUR_", text)
            def neutral(row):
                return [mask(x) for pair in row["history"] for x in pair] + [mask(row["user"])]
            if neutral(left) != neutral(right):
                raise ValueError(f"{split}: fixed-owner swap changed non-colour text")
        for left, right in ((a, b), (c, d)):
            def neutral_question(row):
                return [part.replace(row["question"], "_QUESTION_")
                        for pair in row["history"] for part in pair] + [row["user"].replace(row["question"], "_QUESTION_")]
            if neutral_question(left) != neutral_question(right):
                raise ValueError(f"{split}: switching the question changed the scene")


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def build():
    data = HERE / "data"
    data.mkdir(exist_ok=False)
    inventory = {}
    used = set()
    for stage in SPEC:
        docs, keys, kind = training_stage(stage, used)
        path = data / f"{stage}.txt"
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.writelines(docs)
        inventory[stage] = {"file": path.name, "sha256": sha(path), "bytes": path.stat().st_size,
                            "largest_document_bytes": max(len(x.encode()) for x in docs),
                            "documents": len(docs), "scenes": len(keys), "by_attribute": dict(kind)}
    dev = data / "development.jsonl"
    write_jsonl(dev, make_panel("development", 62164))
    write_json(data / "manifest.json", {"version": 1, "generator_sha256": sha(Path(__file__)),
                                         "renderer_sha256": sha(TOOLS / "chat_template.py"),
                                         "training_sources": inventory, "development_sha256": sha(dev)})
    print(json.dumps(inventory, indent=2))


def seal():
    folder = HERE / "sealed"
    folder.mkdir(exist_ok=False)
    data = make_panel("sealed", secrets.randbits(192))
    held = folder / "colour_swaps.jsonl"
    write_jsonl(held, data)
    manifest = HERE / "seal.json"
    write_json(manifest, {"version": 1, "file": "sealed/colour_swaps.jsonl", "sha256": sha(held),
                          "independent_groups": 24, "cases": len(data),
                          "scorer_sha256": sha(HERE / "benchmark.py"),
                          "speaker_reference": speaker_reference(),
                          "training_manifest_sha256": sha(HERE / "data" / "manifest.json")})
    print(f"Sealed {len(data)} colour-swap cases without exposing their contents.")


def load_panel(split):
    path = HERE / "data" / "development.jsonl"
    if split == "sealed":
        pinned = read_json(HERE / "seal.json")
        path = HERE / pinned["file"]
        expected = pinned["sha256"]
        if sha(HERE / "data" / "manifest.json") != pinned["training_manifest_sha256"]:
            raise ValueError("Training manifest changed after sealing.")
        if sha(HERE / "benchmark.py") != pinned["scorer_sha256"] or speaker_reference() != pinned["speaker_reference"]:
            raise ValueError("Scorer or speaker references changed after sealing.")
    else:
        expected = read_json(HERE / "data" / "manifest.json")["development_sha256"]
    if sha(path) != expected:
        raise ValueError(f"{split}: panel digest mismatch")
    return lines(path), expected


SPEAKERS = HERE / "speaker_reference"


def speaker_reference():
    if not SPEAKERS.exists():
        return None
    return {name: sha(SPEAKERS / name) for name in ("panel.json", "analysis.json")}


def verify():
    inventories = [set(x.casefold() for x in names) for names in (TRAIN_NAMES, DEV_NAMES, SEALED_NAMES)]
    if any(a & b for a, b in itertools.combinations(inventories, 2)) or set(FAMILIAR) & set(SEALED_COLOURS):
        raise ValueError("Vocabulary partitions are not disjoint.")
    spec = read_json(HERE / "data" / "manifest.json")
    if sha(Path(__file__)) != spec["generator_sha256"]:
        raise ValueError("Curriculum generator differs from its build receipt.")
    if sha(TOOLS / "chat_template.py") != spec["renderer_sha256"]:
        raise ValueError("Paperkiln renderer differs from its build receipt.")
    seen_docs = set()
    for stage, item in spec["training_sources"].items():
        path = HERE / "data" / item["file"]
        payload = path.read_bytes()
        raw_docs = payload.decode("utf-8").split(EOT)
        docs = set(raw_docs[:-1])
        if (raw_docs[-1] or len(docs) != item["documents"] or len(raw_docs) != len(docs) + 1 or
                seen_docs & docs or not all(x.startswith("<|user|>") and "<|assistant|>" in x for x in docs) or
                sha(path) != item["sha256"]):
            raise ValueError(f"{stage}: corpus failed integrity or format validation")
        seen_docs.update(docs)
    for split in ("development", "sealed"):
        panel, _ = load_panel(split)
        audit_panel(panel, split)
        if any(prompt_document(r["history"], r["user"], answer(r["names"][r["slot"]], r["target"], "colour", style)).removesuffix(EOT)
               in seen_docs for r in panel for style in range(4)):
            raise ValueError(f"{split}: exact conversation overlap with curriculum")
        print(f"{split}: verified {len(panel)} crossed cases")
    print(f"Verified {len(seen_docs)} unique training documents and every pinned digest.")


def ratios(text):
    items = {key: float(value) for key, value in (entry.split("=", 1) for entry in text.split(","))}
    if any(k in SPEC or v < 0 for k, v in items.items()) or not sum(items.values()) > 0:
        raise ValueError("Base ratios must be non-negative and omit binding sources.")
    return {k: v / sum(items.values()) for k, v in items.items()}


def plan(options):
    manifest = read_json(HERE / "data" / "manifest.json")["training_sources"]
    weights = {"foundation": (.65, 0), "context": (.35, .20), "transfer": (0, .80)}
    t = options.tail_fraction
    if not (0 < t < 1 and options.total_bytes > 0):
        raise ValueError("Provide a positive mix size and a tail fraction between zero and one.")
    limits = [(manifest[k]["bytes"] - 2 * manifest[k]["largest_document_bytes"]) /
              (options.total_bytes * ((1 - t) * v[0] + t * v[1])) for k, v in weights.items()]
    maximum = min(.95, *limits)
    share = min(.005, .90 * maximum) if options.share is None else options.share
    if not 0 < share <= maximum:
        raise ValueError(f"Requested share exceeds the available corpus (maximum {maximum:.8f}).")
    def part(text, j):
        return {k: (1 - share) * v for k, v in ratios(text).items()} | {k: share * v[j] for k, v in weights.items()}
    result = {"binding_byte_share": share, "max_supported_byte_share": maximum,
              "sources": {k: str(HERE / "data" / v["file"]) for k, v in manifest.items()},
              "main": part(options.main, 0), "tail": part(options.tail, 1)}
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "seal", "verify"):
        sub.add_parser(command)
    recipe = sub.add_parser("plan", help="Add the binding sources to the existing byte-ratio mixer.")
    recipe.add_argument("--main", required=True)
    recipe.add_argument("--tail", required=True)
    recipe.add_argument("--total-bytes", type=int, required=True)
    recipe.add_argument("--tail-fraction", type=float, default=.15)
    recipe.add_argument("--share", type=float)
    args = parser.parse_args()
    if args.command == "plan":
        plan(args)
    else:
        {"build": build, "seal": seal, "verify": verify}[args.command]()


if __name__ == "__main__":
    main()
