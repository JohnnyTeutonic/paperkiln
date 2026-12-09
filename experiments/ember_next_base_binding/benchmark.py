"""Score native colour swaps and the existing speaker-name regression cases."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import curriculum as data

PHASES = ("direct", "recovery", "recall")


def normal(text):
    return re.sub(r"[^\w]+", " ", text.casefold()).strip()


def colour_correct(case, reply):
    text = normal(reply)
    value, other = (re.escape(normal(case[k])) for k in ("target", "other"))
    who = re.escape(normal(case["names"][case["slot"]]))
    if re.search(rf"\b{other}\b", text):
        return False
    forms = (
        rf"(?:it (?:s|is|was) |(?:the )?(?:colour|color) (?:is|was) |"
        rf"(?:he|she|they) (?:was|were|is|are) (?:wearing|dressed in) )?{value}",
        rf"{who} (?:wore|wears|had on|(?:was|is) (?:wearing|in|dressed in)|"
        rf"(?:came|arrived|turned up|showed up) in|s (?:(?:colour|color) (?:is|was)|clothes (?:are|were))) {value}(?: on)?",
        rf"{value} (?:is|was) the (?:colour|color) (?:that|of) {who}(?: wore| had on| was wearing)?",
    )
    return any(re.fullmatch(pattern, text) for pattern in forms)


def speaker_cases():
    rows = data.read_json(data.SPEAKERS / "panel.json")["test"]
    starting = data.read_json(data.SPEAKERS / "analysis.json")["after"]["test"]["records"]
    if len(rows) != 72 or len(starting) != 72:
        raise ValueError("Speaker-name reference must contain 72 cases.")
    material = []
    for i, (row, before) in enumerate(zip(rows, starting, strict=True)):
        if any(row[k] != before[k] for k in ("role", "prompt", "gold", "competitor")):
            raise ValueError("Speaker-name panel and baseline differ.")
        turns = re.findall(r"<\|(user|assistant)\|>([^<>]*)", row["prompt"])
        rebuilt = "".join(f"<|{role}|>{part}" for role, part in turns)
        roles = [role for role, _ in turns]
        if rebuilt != row["prompt"] or roles[::2] != ["user"] * (len(turns) // 2) or (
            roles[1::2] != ["assistant"] * (len(turns) // 2) or turns[-1] != ("assistant", "")
        ):
            raise ValueError("Invalid reference chat framing.")
        history = [[turns[k][1], turns[k + 1][1]] for k in range(0, len(turns) - 2, 2)]
        material.append({"id": str(i), "baseline": before["correct"], "role": row["role"],
                         "gold": row["gold"], "competitor": row["competitor"], "history": history,
                         "user": turns[-2][1]})
    return material


def name_correct(case, reply):
    raw = normal(reply)
    gold = re.search(rf"\b{re.escape(normal(case['gold']))}\b", raw)
    foil = re.search(rf"\b{re.escape(normal(case['competitor']))}\b", raw)
    inverted = (case["role"] == "user" and re.match(r"^(?:my name is|i am|i m)\b", raw)
                or case["role"] == "assistant" and re.match(r"^(?:your name is|you are|you re)\b", raw))
    return bool(gold and not foil and not inverted)


def grouped(rows, phase, fields):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in fields)].append(row["correct"][phase])
    return {"correct": sum(all(items) for items in buckets.values()), "n": len(buckets)}


def score(cases, replies, speakers, names, sealed):
    if set(replies) != {item["id"] for item in cases} or set(names) != {item["id"] for item in speakers}:
        raise ValueError("Missing or unexpected response IDs.")
    records, by_cell = [], defaultdict(list)
    for case in cases:
        outputs = replies[case["id"]]
        if set(outputs) != set(PHASES) or any(not isinstance(v, str) for v in outputs.values()):
            raise ValueError(f"Invalid replies for case {case['id']}.")
        record = {key: case[key] for key in ("id", "cell", "group", "assignment", "slot", "layout", "target", "other")}
        record["correct"] = {phase: colour_correct(case, outputs[phase]) for phase in PHASES}
        record["both_generated"] = record["correct"]["direct"] and record["correct"]["recall"]
        records.append(record)
        by_cell[case["cell"]].append(record)
    cells = {}
    for cell, rows in by_cell.items():
        phase_counts = {phase: {
            "answers": grouped(rows, phase, ("id",)),
            "colour_swaps": grouped(rows, phase, ("group", "slot")),
            "owner_swaps": grouped(rows, phase, ("group", "assignment")),
            "all_four": grouped(rows, phase, ("group",)),
            "by_slot": [sum(r["correct"][phase] for r in rows if r["slot"] == i) for i in (0, 1)],
        } for phase in PHASES}
        cells[cell] = phase_counts | {"both_generated": sum(r["both_generated"] for r in rows)}
    speaker = {}
    lost = []
    for role in ("assistant", "user"):
        rows = [r for r in speakers if r["role"] == role]
        values = [name_correct(r, names[r["id"]]) for r in rows]
        speaker[role] = {"correct": sum(values), "baseline": sum(r["baseline"] for r in rows), "n": len(rows)}
        lost.extend(r["id"] for r, correct in zip(rows, values, strict=True) if r["baseline"] and not correct)
    gates = None
    if sealed:
        gates = {
            "both_owners_at_both_assignments": all(cell["direct"]["all_four"]["correct"] >= 12 for cell in cells.values()),
            "native_direct_and_recovery": all(cell[phase]["answers"]["correct"] >= 60 and
                                             min(cell[phase]["by_slot"]) >= 26
                                             for cell in cells.values() for phase in ("direct", "recovery")),
            "two_turn_conversation": all(cell["both_generated"] >= 48 for cell in cells.values()),
            "speaker_names": bool(speakers) and not lost and all(r["correct"] >= r["baseline"] for r in speaker.values()),
        }
    return {"colour": cells, "speaker": speaker, "lost_speaker_ids": lost, "case_scores": records,
            "gates": gates, "passed": all(gates.values()) if gates is not None else None}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


class Ember:
    def __init__(self, url):
        parts = urlparse(url)
        if (parts.scheme != "http" or parts.hostname not in ("localhost", "127.0.0.1", "::1")
                or parts.username or parts.password or parts.path not in ("", "/") or parts.query or parts.fragment):
            raise ValueError("Use the root URL of a local native-only Ember preview.")
        self.url = url.rstrip("/")
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def call(self, path, body=None):
        request = Request(self.url + path)
        if body is not None:
            request = Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with self.opener.open(request, timeout=90) as response:
            return json.load(response)

    def health(self):
        value = self.call("/health")
        if value.get("native_only") is not True or not value.get("model"):
            raise ValueError("This endpoint must report native_only=true and identify the model.")
        return value

    def reply(self, history, question):
        result = self.call("/chat", {"message": question, "history": [
            {"user": u, "assistant": a} for u, a in history]})
        if result.get("route") != "model" or not isinstance(result.get("reply"), str):
            raise ValueError("Expected a native model reply.")
        return result["reply"]


def save_progress(path, state):
    temporary = path.with_suffix(".tmp")
    if temporary.exists():
        temporary.unlink()
    data.write_json(temporary, state)
    temporary.replace(path)


def run(args):
    panel, digest = data.load_panel(args.split)
    sealed = args.split == "sealed"
    speakers = speaker_cases() if sealed and data.speaker_reference() else []
    engine = Ember(args.url)
    health = engine.health()
    identity = {"split": args.split, "panel_sha256": digest, "checkpoint": args.checkpoint,
                "server": args.url, "health": health, "benchmark_sha256": data.sha(Path(__file__))}
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    progress = out.with_suffix(".progress.json")
    state = data.read_json(progress) if progress.exists() else {"identity": identity, "replies": {}, "speakers": {}}
    if state["identity"] != identity:
        raise ValueError("Progress belongs to a different panel or model.")
    try:
        for i, case in enumerate(panel, 1):
            key = case["id"]
            if key not in state["replies"]:
                history, prompt = case["history"], case["user"]
                first = engine.reply(history, prompt)
                response = {
                    "direct": first,
                    "recovery": engine.reply(history + [(prompt, case["supplied"])], case["recovery_user"]),
                    "recall": engine.reply(history + [(prompt, first)], case["recall_user"]),
                }
                state["replies"][key] = response
            if i % 8 == 0:
                save_progress(progress, state)
                print(f"Completed {i}/{len(panel)} colour cases", flush=True)
        for case in speakers:
            key = case["id"]
            if key not in state["speakers"]:
                state["speakers"][key] = engine.reply(case["history"], case["user"])
            if (int(key) + 1) % 8 == 0:
                save_progress(progress, state)
    except Exception:
        save_progress(progress, state)
        raise
    if engine.health() != health:
        save_progress(progress, state)
        raise ValueError("The model or server configuration changed during the run.")
    result = score(panel, state["replies"], speakers, state["speakers"], sealed)
    data.write_json(out, state | {"scores": result})
    progress.unlink(missing_ok=True)
    print(json.dumps({key: result[key] for key in ("colour", "speaker", "gates")}, indent=2))


def self_test():
    cases, _ = data.load_panel("development")
    perfect = {r["id"]: {phase: r["target"] + "." for phase in PHASES} for r in cases}
    repeated = {r["id"]: {phase: min(r["values"]) + "." for phase in PHASES} for r in cases}
    perfect_score = score(cases, perfect, [], {}, False)
    repeated_score = score(cases, repeated, [], {}, False)
    for cell in perfect_score["colour"].values():
        assert cell["direct"]["all_four"] == {"correct": 16, "n": 16}
    for cell in repeated_score["colour"].values():
        assert cell["direct"]["colour_swaps"] == {"correct": 0, "n": 32}
        assert cell["direct"]["all_four"] == {"correct": 0, "n": 16}
    first = cases[0]
    owner, other = (first["names"][i] for i in (first["slot"], 1-first["slot"]))
    assert colour_correct(first, f"{owner} was wearing {first['target']}.")
    assert not colour_correct(first, f"{other} was wearing {first['target']}.")
    assert not colour_correct(first, f"It was {first['target']}, or maybe {first['other']}.")
    speaker_fixture = {"role": "user", "gold": "Irene", "competitor": "Celine"}
    assert name_correct(speaker_fixture, "Your name is Irene.")
    assert not name_correct(speaker_fixture, "My name is Irene.")
    assert not name_correct(speaker_fixture, "Your name is Celine.")
    if data.speaker_reference():
        assert len(speaker_cases()) == 72
    print("Validated semantic scoring, both swap axes, constant-colour failure and speaker references.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    evaluation = sub.add_parser("run")
    evaluation.add_argument("--split", choices=("development", "sealed"), required=True)
    evaluation.add_argument("--url", required=True)
    evaluation.add_argument("--checkpoint", required=True, help="Record the checkpoint identifier or SHA-256.")
    evaluation.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
    else:
        run(args)


if __name__ == "__main__":
    main()
