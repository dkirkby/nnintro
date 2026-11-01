---
paths:
  - src/nnintro/*.py
  - tests/*.py
---

# Curation: why training alone is not a teaching asset

Moved out of `CLAUDE.md` so it loads only with the files it governs.

## An invariant that is easy to break

- **Training alone does not produce a teaching asset.** Plain training on the
  tilted plane reliably routes everything through one hidden unit and leaves
  the rest with ~1e-6 output weights: it fits perfectly and demonstrates
  nothing. `train.curate` trains 256 times and keeps the lowest training loss
  among the attempts that pass `SELECTION_CRITERIA`, and the report is
  exported under `selection` so the choice can be audited. Do not "simplify"
  this back to a single `train()` call, and do not lower the attempt count.
  The hardest entry is the tilted plane at 2-4-4-1 with ReLU: eight hidden
  units fitting a two-parameter plane leaves most of them with nothing to
  do, so only about **one attempt in fifty** is acceptable and its first
  acceptable seed is the **114th** — 96 attempts leaves that configuration a
  hole, which is how the budget came to be 256 rather than 96. The extra is
  not rounding: at 128 that entry would rest on two seeds, and the
  acceptance pattern moves with numpy and torch.
  - The criteria are about **legibility, not accuracy**, and they have to be:
    a linear model on XOR and a 2-2-1 on the curved surface cannot fit their
    datasets, and those imperfect fits are intended assets (PLAN.md section
    3). An absolute loss threshold was the Stage 0 criterion and only ever
    worked because there was one dataset. The checks are: no vestigial unit
    (`relative_output_weight`), no dead or saturated unit
    (`relative_variation` — the std of the unit's activation over a domain
    grid, which catches a dead ReLU, a saturated tanh and a ~0-weight unit
    alike), and at least one hidden unit whose transition crosses the domain
    (`positive_fraction` strictly inside (0, 1), which for ReLU is exactly
    the kink crossing). Every hidden layer is diagnosed, not just the first.
  - The objective is the **training** loss, deliberately not the held-out
    loss: the explorer shows both, and picking the attempt with the best
    held-out loss would bias that number below its training counterpart and
    make the gap an artefact of selection.
