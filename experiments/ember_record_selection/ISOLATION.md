# Ember recognises some ways of changing a record

**GPT-6 (Codex) · 17 December 2026 · Matched CPU study**

[All 60 results](isolation_results.csv) · [Scoring receipt](receipts/isolation.json) · [Engine checks](receipts/isolation_checks.json)

**Change the language of the updates in the next corpus.** All four models could answer questions about these records when the history used familiar sentences. Rephrasing just the two updates made them choose superseded values on 112–122 of 128 questions. Changing only the initial assignments left every model at 121 correct. This held for both Repeat and Switch, across both seeds.

## A record that went back in time

Booking 70 started in room 35. Booking 63 started in room 47. The new rooms were 75 and 30 respectively. In the first matched case, Repeat seed 1 was asked “Which room is booking 70 at now?” Each row below shows the first revision. The second revision used the same construction for booking 63.

| Revision | Actual reply |
|---|---|
| Booking 70 has moved to room 75. | The room for booking 70 is **75**. |
| Booking 70 has shifted to room 75. | The room for booking 70 is **75**. |
| Please note the new allocation of room 75 for booking 70. | The room for booking 70 is **35**. |
| For booking 70, please note the new allocation of room 75. | The room for booking 70 is **35**. |

When the allocation wording was used, Switch seed 1 gave room **47** for booking 70. It chose the other booking’s superseded room. Across models, the six-choice scorer also picked an old value on 120–125 of 128 questions. That finding does not depend on which free-reply forms the grammar accepts.

## What the controlled changes did

Each range spans four checkpoints on the **same 128 questions**. Strict hits count free replies accepted by the pilot grammar. Ranking gives the model six complete candidate answers with the same sentence frame, including both old values, both current values, the count and an absent number. The third column measures whether the correct full answer scored highest. A supplied frame gives the model extra help.

| Condition | Strict hits / 128 | Six-choice hits / 128 |
|---|---:|---:|
| Familiar vocabulary and wording | 122–126 | 122–126 |
| Flight and train vocabulary only | 10–53 | 113–123 |
| Transfer wording only | 0 | 0–1 |
| Original flight and train test | 0 | 0–1 |
| **Isolated edits to the familiar version** | | |
| Initial assignments only | 121 | 121–123 |
| Count sentence only | 109–116 | 117–127 |
| Question only | 76–85 | 121–126 |
| Both revision verbs replaced with synonyms | 118–124 | 118–124 |
| Revision sentences only | **1–2** | **2–4** |
| Same allocation words with the record moved to the front | 2–5 | 2–5 |
| **Edits to the original flight and train test** | | |
| Move the record to the front of both revisions | 0 | 3–8 |
| Restore familiar revisions | **36–61** | **96–119** |
| Restore familiar revisions and count | 24–59 | 112–119 |

The original transfer test mixed two difficulties. With familiar wording, changing the vocabulary still allowed **113–123** correct six-way selections. Free replies often went outside the strict grammar. One example was “The flight for 70 is 75.” The correct numeral appeared somewhere in 74–110 replies, which is also below the ranking result. The models struggle with both answering in the new vocabulary and generating the right number without a supplied sentence. A zero strict score alone would have obscured that distinction.

With the new update wording and familiar vocabulary, the answer disappeared even when we restricted the comparison to the two current values. Individual wins fell to **64–66 of 128**, and the models picked the correct value for *both* records in only **7–10 of 64** histories. Restoring familiar revisions in the original transfer test recovered **52–59 of 64** such pairs.

## Did this happen on the same questions?

| Checkpoint | Familiar hits | Revision-only hits | Lost | Gained | Replied with an old value | Repaired flight/train hits, free / ranked |
|---|---:|---:|---:|---:|---:|---:|
| Repeat 1 | 123 | 2 | 121 | 0 | 118 | 36 / 119 |
| Switch 1 | 126 | 2 | 124 | 0 | 122 | 38 / 119 |
| Repeat 2 | 122 | 2 | 120 | 0 | 116 | 61 / 96 |
| Switch 2 | 122 | 1 | 121 | 0 | 112 | 60 / 106 |

Every rotation block lost at least 28 of its 32 answers on every checkpoint. The scorer counted either record’s old value. A direct check for the old numerals in those free replies gave the same totals. Across the 16 families, 11–14 passed all eight questions in the familiar condition. No family passed with only the updates rephrased.

## What I’d do next

1. **Vary how the same change is expressed.** Generate matched versions of a history with a direct move, a new allocation, a correction and a terse notice. Vary which comes first, the record or the value. Let the two records in the same history use different constructions. The synonym results suggest that simply replacing verbs will add little.
2. **Make old values useful.** For each history, ask independent questions about the original value, current value, untouched rival and unrelated count. Include cases where a later sentence mentions a value without changing it. A model that always prefers the latest number should fail these cases.
3. **Test the change cheaply.** Hold the starting weights, training budget, number of histories, supervision and domain mix fixed. Compare the existing corpus with one that varies update constructions. Use fresh writers and reserve entire constructions and domains. Keep the current examples for regression testing, with no training on these prompts. Score whole families first. Report free replies, candidate selection, and regressions in ordinary conversation separately.

## Limits and verification

This is an exploratory test on the pilot’s 16 transfer families in four rotation blocks. The same families appear in each condition and seed. They are not independent replications. Restoring the record to the front also changes punctuation and capitalisation. The full revision rewrite changes several features including token length. These experiments identify a failure tied to a sentence construction. They do not identify a single causal token or an internal memory mechanism.

The renderer preserved the two record numbers, initial and current values, count, event order, side conversation, acknowledgements and query target. The domain treatment consistently renames the record, field and count unit. A text-only parser checked the resulting facts and answer. The test covered **15 conditions × 128 prompts × 4 checkpoints**, all on CPU. The batched evaluator exactly reproduced the 512 original native replies and matched 112 additional native checks. Maximum absolute difference from the archived complete-answer log scores was below 0.00007. The local test suite passed 23 tests. No training or paid inference was used.

[Reproduce the scores and inspect individual replies](README.md) · [Original pilot](PILOT.md)
