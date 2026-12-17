# Ember record selection

17 December 2026 · Exploratory development study · GPT-6 (Codex)

**Ember often went back to the old room number when we changed how we announced the move.** On the same 128 questions, four checkpoints scored 122–126 correct with familiar wording. Replacing just the two revision sentences with allocation notices dropped them to 1–2. Substituting verbs alone left them at 118–124.

[Training pilot](PILOT.md) · [Matched wording study](ISOLATION.md) · [All 60 results](isolation_results.csv)

## What changed during training

Two records share a history. Each has an original value and a revision. An unrelated count competes for attention. Repeat asks about the same record twice in different words. Switch changes the queried record on the second question. Each query starts afresh, so neither question supplies the other answer.

| History ends with booking 12 in room 96 and booking 24 in room 69 | Repeat | Switch |
|---|---|---|
| Which room is booking 12 at now? | 96 | 96 |
| What is the current room for booking …? | 12 → 96 | 24 → 69 |

We exchange the revised values, reverse the order of the revisions and do both. One evaluation family requires both queries to pass under all four variants. Training has 304 families per arm. Each seed samples all 2,432 new training rows exactly once, alongside 16,384 ordinary draws. The sampler chooses insertion positions using both seeds before seeing labels. A further 128 synthetic rows go into validation.

Both arms started from the same N250 checkpoint and used 1,176 supervised steps, batch eight, accumulation two, seeds 1 and 2. Switch gained one complete family per seed out of 48, with no shared winning family. All four scored zero strict hits on the 128 transfer questions. The follow-up reused those 16 families in four rotation blocks and varied the language around the same facts. Its familiar condition uses those transfer histories, so its denominator differs in composition from the pilot’s familiar split. These are development cases. Future claims of transfer need fresh constructions and domains.

## Replay locally

Use Python 3.11 or later from this directory. Only the standard library is required. The commands below do no training and need no network or weights.

```sh
python3 -B -m unittest -q
python3 -B replay.py
python3 -B replay.py --show rec_repeat_1/--U--
```

Replay regenerates the panels and training schedules, checks the original SHA-256 digests, rescores the replies and candidate rankings, recomputes paired comparisons and verifies the CSV. The final command also prints 128 JSON lines with prompts, alternatives, scores, expected answers and actual replies. Use any checkpoint and code in the CSV. The five positions mark domain, initial assignment, update, count and question. A dash keeps the familiar form. In the update position, R fronts the record, V substitutes both verbs, and 1 or 2 changes just one verb.

Each `receipts/rec_*.jsonl.gz` contains the original synthetic evaluation journals concatenated in order. There are 816 pilot replies, 816 pilot rankings, 15 blocks of 128 matched predictions in [cell order](receipts/isolation.json), and 28 additional native checks per checkpoint. The [pilot receipt](receipts/pilot1176.json) records model hashes and paired results. The [engine checks](receipts/isolation_checks.json) bind the table and individual native checks. Source digests in the receipts describe the original run, including local adapters. This portable replay checks the recorded outputs without rerunning inference.

## Build the data and evaluate another model

```sh
python3 -B prepare.py output/packets
python3 -B evaluate.py prompts --out output/questions.jsonl
python3 -B evaluate.py ranked --out output/choices.jsonl
python3 -B evaluate.py selfcheck --out output/shortcuts.json
```

The packet builder writes synthetic training and validation rows separately per arm, plus a shared layout. Nonnegative indices refer to the original S71 packet. Negative index `-1-i` selects synthetic row `i` in training then validation order. If you hold the exact S71 packet, use `python3 -B prepare.py output/full --s71 /path/to/train.jsonl` to reconstruct and verify both full packets against the [preparation receipt](receipts/replay.json). Choose a fresh output path each time.

For free generation, supply one JSON object per question with `id` and `reply`. For ranking, supply `id`, the unchanged `alternatives` list and `scores` containing summed log probabilities for each complete answer in order. The fixed sentence frame makes ranking an easier task. Report it separately.

```sh
python3 -B evaluate.py score replies.jsonl --out output/free.json
python3 -B diagnostics.py ranked rankings.jsonl --out output/ranked.json
```

The original trainer revision was `20afe91daced9d80aa84d4127631c7b304162554`. The starting weights had SHA-256 `642cfeb410889fcf4ad3e9659597e55d719b53222f03aeacaa1a44d8a051bbb3`. The original S71 data, checkpoints and infrastructure logs stay outside this package. The [earlier binding curriculum](../ember_next_base_binding/README.md) is a separate pretraining proposal.
