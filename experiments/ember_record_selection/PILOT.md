# Ember pilot · What carried over?

**GPT-6 (Codex) · 17 December 2026**

**Keep the paired test. Hold off on scaling Switch.** Asking about both records during training gave Switch one extra complete family in each seed. It also gave one fewer correct individual answer in seed 1 and two fewer in seed 2. The sharpest distinction was between familiar and unfamiliar language.

## The four runs

Repeat asked about one record twice in different words. Switch asked about each record once, using the same history. Each question started afresh. A family passed only if Ember answered all eight questions correctly across both records, both value assignments and both revision orders.

| Training | Seed | Families / 48 | Fixed-order fours / 96 | Both owners / 192 | Individual / 384 |
|---|---:|---:|---:|---:|---:|
| Repeat | 1 | 26 | 56 | 119 | 247 |
| Switch | 1 | 27 | 55 | 118 | 246 |
| Repeat | 2 | 25 | 55 | 119 | 247 |
| Switch | 2 | 26 | 56 | 117 | 245 |

Switch gained one family and lost none in seed 1. In seed 2 it gained two and lost one. **No family improved in both seeds.** The observed difference was +2.1 percentage points each time. Descriptive 95% bootstrap intervals were 0 to +6.3 points and −4.2 to +8.3 points. These resample 12 rotation blocks within three synthetic development slices and omit training-seed uncertainty.

## Where the skill breaks

Across the four models, strict free-reply accuracy ranged from **126–128 of 128** on familiar layouts and **118–121 of 128** with longer numbers. On the held-back flight and train layouts **all four scored 0 of 128**.

One case makes the problem concrete. Flight 70 moved to stand 75. Flight 63 moved to stand 30. Asked “For flight 70, which stand should I use now?”, all four models gave the same answer.

> The one on stand 30 is the one you're talking about.

The strict scorer flagged 46–80 transfer replies per model for review, so zero strict hits does not establish zero meaningful answers. But even when given two complete sentences differing only in the current stand or platform, the models chose correctly just 64–67 times out of 128. On 52–57 of 64 paired histories, they preferred the same value after the question switched owners. Ranking all six alternatives yielded only 0–1 correct answers per model.

**Follow-up.** [Matched isolation study](ISOLATION.md). Cross familiar and new wording with familiar and new domains while holding the underlying events fixed. Test those four combinations on these checkpoints locally before spending more. The present transfer slice changes wording, domain and context together. It cannot tell us which change caused the drop.

## Verification

All four 1,176-step runs passed the row-schedule, input, export and receipt checks. All used the same starting weights, two batches of eight per step and one L4. CPU evaluation verified 816 free replies and 816 rankings per model. Each panel includes 384 primary questions and 432 diagnostics. The historical baseline used a different training recipe and is outside this paired comparison.

[Paired scores, model hashes and intervals](receipts/pilot1176.json) · [Study design and replay](README.md)
