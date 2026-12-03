# The crossing theorem (sketch)

*Why S1c-budget-reversal looks the way it does, what it forbids, and
the one assumption that can break — which is a runnable experiment,
not a philosophical caveat. Written 31 Aug 2026 against the banked
S1c / S1e data; the long-budget test, run on 10 Oct 2026, is
experiments/sparse_s1_longbudget/.*

## The object

For two attention lanes compared at training budget `b`:

    Delta(b) = L_swa(b) - L_exact(b)

on held-out loss, paired within seed. `Delta < 0` = sparse dominates,
`Delta > 0` = dense dominates. S1c registered the fact that this sign
REVERSES with `b`; S1e registered that the reversal budget is a
distribution over seeds, not a point.

## Decomposition

For a lane class `C`, write

    L_C(b) = L*_C + G_C(b)

- `L*_C` — the best held-out loss achievable in class `C` (the
  approximation term). A property of the class and the data, not of
  the run.
- `G_C(b) >= 0` — everything the finite run has not yet closed:
  optimization progress plus estimation error. `G_C(b) -> 0` as the
  run approaches the best the class can do.

Then

    Delta(b) = A + [G_swa(b) - G_exact(b)],     A := L*_swa - L*_exact.

## Assumption (i): NESTING — an assumption, not a fact

What the repo pins: sliding-window attention with window `w >= T` and
`sinks = 0` computes exactly what causal full attention computes; it
visits the same range in the same order (`tests/test_swa.cpp`, the SWA
equivalence pin, bitwise). That makes full attention a member of the
windowed family. It is the opposite inclusion from the one needed here,
and it says nothing about a fixed narrow window (`w = 64` in these
studies).

The theorem's limit ordering needs

    A = L*_swa - L*_exact >= 0,

that is, that the dense architecture can do at least as well as the
narrow-window one. Dense softmax attention cannot put exactly zero
weight on the tokens a window excludes; at best it approximates the
mask with attention scores that penalise distance, which depends on the
position scheme and spends capacity. So `A >= 0` holds if the dense
class can approximate the windowed computation arbitrarily well (then
the infimum over the dense class is no worse), and that needs its own
argument, which is not given here. Until it is, `A >= 0` is assumption
(i).

What depends on it: only conclusion 3 (dense wins or ties in the
limit). Conclusions 1, 2 and 4 follow from (iii) alone, and the zone
corollary uses neither.

## Assumptions (ii) and (iii)

- **(ii) Decay.** `G_swa(b), G_exact(b) -> 0`.
- **(iii) Ordered decay.** `D(b) := G_exact(b) - G_swa(b)` is
  non-increasing in `b`.

(iii) is the substantive one. It says the *larger* class starts with
the larger unclosed gap — more parameters to fit, more variance to
average down — and that this disadvantage only ever shrinks. It is
exactly the classical bias/variance intuition, stated as a monotonicity
condition on the difference rather than on each term. It also carries
the theorem: conclusions 1, 2 and 4 below are (iii) restated about
`Delta`, so their content lies in whether (iii) holds. That is why it
has a falsifier (below).

## Theorem (sketch)

*Assume (ii) and (iii) for conclusions 1, 2 and 4; add (i) for
conclusion 3. Then:*

1. `Delta(b) = A - D(b)` is **non-decreasing** in `b`.
2. `Delta` has **at most one sign change**, and if it has one it runs
   **sparse-favoured -> dense-favoured**, never the reverse.
3. `Delta(b) -> A >= 0`: dense wins or ties in the limit.
4. Consequently **no basin exists** — no "sparse wins, then dense, then
   sparse again" shape is admissible.

*Proof sketch.* (1) is immediate: `A` is constant in `b` and `D` is
non-increasing by (iii), so `A - D` is non-decreasing. (2) follows
because a non-decreasing function crosses any level at most once, and
the crossing direction is forced by the sign of the difference. (3) is
(ii) applied to `Delta(b) = A + G_swa - G_exact`. (4) is (2) restated.
QED (modulo the population/expectation framing below).

**Match to data.** The pooled S1e trajectory at d=256, n=15, is
monotone across all nine slices — -0.0633, -0.0524, -0.0328, -0.0213,
-0.0006, +0.0042, +0.0135, +0.0173, +0.0195 — one crossing near 2000,
no return. Four independent pre-committed replications of the
direction (S1c, boundary, Rung B, S1e).

## Corollary (the undetermined zone)

Near the crossing `|E Delta|` passes through zero while the
between-seed SD does not. With `n` seeds and critical value `t`, an
effect is detectable only when `|E Delta| > t * SD / sqrt(n)`. Since
`Delta` is differentiable in `b` with slope `s = dDelta/db` near the
crossing, the budgets at which the comparison is UNDETERMINED form an
interval of width

    W  ~=  2 t SD / ( sqrt(n) * |s| ).

Measured at d=256: `SD ~ 0.035`, `s ~ 2.6e-5` per step, `n = 15`,
`t = 2.145` gives `W ~ 1500 steps`. Observed: the zone opens between
b=1200 and b=1600 and has NOT closed by b=3600.

Three consequences worth stating plainly:

- The zone is **structural, not sloppiness**. It exists for every
  finite seed budget.
- It closes only as `sqrt(n)`: **halving the zone costs four times the
  seeds.**
- A single-seed experiment has `W` inflated by `sqrt(n)` relative to a
  15-seed one and no way to know it is inside the zone. This is the
  seed lottery (atlas/SEED_LOTTERY.md) in closed form.

## Empirical check on banked data (31 Aug 2026)

`python tools/basin_check.py` tests the theorem against receipts the
repo already owns — 15 paired seeds at d=256, no new compute. It uses
the pre-registered running-best convention
(`analyze.py::bestval_by`), and reproduces the registered pooled
trajectory exactly.

**On the expectation, the theorem holds:**

    -0.0633  -0.0524  -0.0328  -0.0213  -0.0006  +0.0042  +0.0135  +0.0173  +0.0195
    monotone non-decreasing: True        sign changes: 1

**On single seeds, it appears to fail 40% of the time — and does not:**

| | seeds showing >= 2 sign changes |
|---|---|
| raw trajectory | **6 / 15** |
| ignoring `\|Delta\| <= 0.0298` (mean between-seed SD) | **0 / 15** |

Six of fifteen seeds display an apparent basin — sparse, then dense,
then sparse again — a shape the theorem forbids in expectation. Every
one of them disappears once excursions smaller than the between-seed
SD are treated as zero. **Not one seed contains a basin larger than
noise.**

This is the seed lottery restated for SHAPE rather than for sign, and
it is the sharpest single-seed warning in the registry: a one-seed
experiment at this protocol has a ~40% chance of showing a
qualitative phenomenon that is not there. The corollary above says a
finite seed budget leaves an interval where the sign has no answer;
this says the same budget can invent a whole shape.

Methodological note worth keeping: an earlier version of this tool
read the LAST eval at each slice instead of the running best and
produced pooled Delta(3600) = +0.0359 with a 13+/2- split, against the
registered +0.0195 and 9+/6-. Same receipts, byte-identical to source;
only the convention differed. It looked like a contradiction in a
registered finding and was a convention mismatch in a supplementary
script. Any tool that reports on a pre-registered result must adopt
that result's conventions explicitly, or it manufactures
disagreements.

## Companion note: confluence, and why "the same code" isn't

The zone corollary says a finite SEED budget leaves an interval where
the comparison has no answer. There is a second, stranger version of the
same problem, and it comes in through the backend.

Church-Rosser (confluence) says: if a term reduces two ways, the results
rejoin — so evaluation order cannot change the normal form. Summation
obeys it under EXACT arithmetic, because real addition is associative:
`(a+b)+c` and `a+(b+c)` are the same term.

**Floating-point addition is not associative.**
`fl(fl(a+b)+c) != fl(a+fl(b+c))` in general. So the rewrite system a GPU
reduction actually implements is NOT confluent: that critical pair never
joins. A parallel tree reduction and a serial loop are two reduction
strategies for a term with no unique normal form, and they differ by
~1e-7. Training then does what chaotic systems do to unjoined critical
pairs: it amplifies them until they are a published verdict.

This forces a distinction the field routinely conflates:

- **Reproducibility** — same backend, same seed, same answer. Bought by
  fixing the reduction order. Deterministic kernels give exactly this.
- **Portability** — any backend, same answer. This is what confluence
  would give you, and floating point does not have it.

Deterministic GPU kernels make the GPU agree WITH ITSELF. They cannot
make it agree with the CPU, because the non-associativity is in the
semantics, not the scheduling. So "we ran the same code" is a confluence
claim about a system that is not confluent — lambda-calculus reasoning
applied to a machine that does not obey it.

It also states precisely what transfer_s1's numerics bridge can and
cannot test. It is NOT asking whether two backends reached the same
normal form; they cannot. It asks whether the divergence stays the size
non-associativity predicts (~1e-7 at step 100) rather than the size a
wrong kernel produces — the CPU-only regression of 30 Aug 2026 gave
loss = ln(vocab) from the first step, which is not a rounding
difference. That is why the gate's primary criterion is an EARLY-step
tolerance rather than a late-step agreement (see the pre-registration's
Amendment 1: a backend change behaves like a reseed, so demanding
per-seed agreement at 3600 steps would have halted the study four times
in five on a correct engine).

## What can break — and where to look

**(iii) must fail once the larger class overfits.** Held-out loss is
not monotone forever: past its own minimum, `G_exact` turns UPWARD
while `G_swa` (smaller class, later minimum) is still falling. Then
`D(b)` rises again, `Delta` turns back down, and a **second crossing**
appears — sparse retakes the lead not by being better but by
overfitting later.

So the theorem's falsifier is sharp and cheap:

> **A second sign change of `Delta(b)` at long budget falsifies (iii),
> and it should appear if and only if the exact lane reaches its
> held-out minimum at a smaller budget than the swa lane.**

That is a conditional prediction with real content — it names both the
consequence AND the condition, so it can fail in two distinguishable
ways. It was pre-registered and run in
`experiments/sparse_s1_longbudget/` (12000 steps, ~30 epochs of the
corpus, both lanes, 10 seeds; `RESULTS.md`, 10 Oct 2026):

- **No second crossing to 12000 steps.** Pooled `Delta` keeps rising,
  from -0.052 at 1000 to about +0.21 by 9000; (iii) survived a real
  chance to fail, at this protocol.
- **The condition did not occur either.** Every seed overfit (held-out
  minimum between 3800 and 5800 steps), but the exact lane reached its
  minimum first in only 2 of 10 seeds; the swa lane was first in 7, one
  tied. So the premise above, that the larger class overfits first, was
  wrong at this protocol, and the "if" half of the prediction was not
  tested. The consequence and its absence agree.
- **The zone closed:** the comparison is undetermined at 2000 and 3000
  steps and determined (dense ahead) from 4000 on.

## Scope and honesty

This is a statement about EXPECTED held-out loss under a decomposition,
not a finite-sample guarantee about any single run — per-seed
trajectories are noisy and S1e shows their crossings scatter across
1600->never. It is a conditional model of crossover behaviour, not an
established property of sparse against dense attention. Conclusion 3
needs the dense class to match the windowed one (assumption (i), not
proven here); for mechanism swaps with no plausible inclusion (Kimi,
SSM, gating) `A` has no sign and a basin IS admissible. And it is a
sketch: (1)-(4) are elementary once the decomposition is granted, and
the decomposition is the modelling step, not a derivation.

The contribution is not the algebra. It is that the algebra **forbids a
shape** (the basin), **names a reversal condition** (the larger class
overfitting first; it did not occur at this protocol), and **quantifies
the zone** where no experiment of a given size can answer the question
at all.
