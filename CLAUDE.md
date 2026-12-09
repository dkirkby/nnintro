# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

An interactive browser explorer for **dense neural networks** — inputs, weights, biases,
activations, predictions, loss, and derivatives — for students with a science background.
Part of UCI's AI4SCI Deep Learning course; `../infoplane`, `../mutual`, `../ntk`,
`../polyfit` are sibling course projects and the closest models for how this one should be
built.

The central interaction is **change one thing, predict what will happen, inspect the
consequences**: load random or pre-trained parameters, trace one input through the network,
edit a single weight or bias, and compare the local derivative's prediction against the
actual change.

## Status: Stage 0, plus Stage 1's catalog and controls

`PLAN.md` is the design spec; **read it before writing anything**, since its
scope boundaries are settled decisions rather than defaults. The sections most
often needed are §3 (dataset/architecture catalog), §7 (technical design), §8
(asset pipeline), and §11 (milestones).

Stage 0 — the numerical and visual spike — is done: the PyTorch export with
golden fixtures, the nnet-svg adapter, editable weights and biases, and the
downstream-effect analysis. The catalog is now complete too: **four datasets
x nineteen variants = 76 checkpoints**, selected by the controls described
below. `README.md` documents the export schema that joins the two halves and
the deviations from `PLAN.md`; keep both current when that contract changes.

### Where the per-panel rationale lives

Most of what this file used to hold was the design rationale for one panel at
a time — why it is built the way it is, and what is easy to undo by accident.
That now lives in `.claude/rules/`, one file per concern, each scoped with
`paths` frontmatter so it loads when you work on the files it governs and
stays out of context otherwise. **It is binding where it applies**: those
paragraphs are there because the obvious simplification was tried and was
wrong, so if you are about to change one of these areas and its file has not
loaded, read it first.

| File | Governs |
| --- | --- |
| `workspace.md` | `view/workspace.ts`, `view/layout.ts` — the panel canvas, what pushes what, and the three things easy to undo |
| `session-and-catalog.md` | `main.ts`'s shell/session split, `view/selector.ts`, `model/catalog.ts` |
| `panel-inputs-output.md` | `view/inputoutput.ts`, `model/thresholds.ts`, `model/surface.ts` — the shared axes, the thresholds, probe snapping |
| `panel-network.md` | `view/network.ts`, `view/adapter.ts` — the five toggles (the closed box among them), the output scale gutter, edge visibility, the selection hairline |
| `panel-paramspace.md` | `view/paramspace.ts`, `view/plotbox.ts`, `model/curves.ts` — the sweeps, and the output bar opened out |
| `panel-paramloss.md` | `view/paramloss.ts`, `view/plotbox.ts`, `model/curves.ts` — the loss sweeps, the tangent, and the gradient step |
| `panel-tensors-and-help.md` | `view/tensors.ts`, `view/help.ts` |
| `panel-inspector.md` | `view/inspector.ts` (the neuron panel; "Prediction and loss" is gone) |
| `colormaps.md` | `view/colormap.ts` — the two maps, each limit, and what a classifier reads differently |
| `pipeline-curation.md` | `src/nnintro/` — why `train.curate` runs 256 attempts |

**Selection is a *unit*, not a single parameter, and may be empty.**
Clicking a node selects that neuron and every edge feeding it; clicking an
edge selects the neuron it *feeds*, with its siblings into the same neuron.
The explorer **opens with nothing selected**, on the network as a whole, and
a click anywhere in the network figure that is not a node or an edge clears
the selection again — the figure's own background included, and an input
node, which owns no parameters and so selects none. `Snapshot.selection` is
therefore `UnitRef | null`, and the panels that are about one unit (the
sweeps, the neuron panel, the tensor panel's band, the diagram's ring and
rails) clear themselves on it. `UnitRef` and
`unitParameters` (`model/types.ts`) are the whole vocabulary; the latter
orders a unit's parameters the way the UI lists them — the bias first, then
the weights by source index, which is top to bottom as nnet-svg draws them.

What is left of Stage 1 is the dataset-specific display work the catalog now
makes reachable: the p = 0.5 decision contour, and whether anything else
should read differently for a classifier.

## Commands

```bash
uv sync                  # create .venv from uv.lock (Python 3.12)
uv run nnintro train     # curate + train the catalog -> data/
uv run nnintro publish   # data/ -> frontend/public/data (the tracked snapshot)
uv run nnintro verify    # re-check the published snapshot
uv run pytest            # 26 pipeline tests, ~1 s
                         # `nnintro train` runs 76 configurations x 256
                         # attempts over a process pool: ~40 minutes, and it
                         # exits non-zero if any configuration ends up with
                         # no checkpoint. `--only <substring>` restricts it.

cd frontend
npm ci                   # npm install needs --legacy-peer-deps on a fresh
                         # resolve; see README
npm run test             # vitest, including the golden fixtures for every
                         # one of the 76 checkpoints
npm run typecheck
npm run build            # static site -> frontend/dist
```

No linter or formatter is configured, matching the siblings.

Pushing `main` deploys: `.github/workflows/pages.yml` runs `npm ci`, `npm run
test` and `npm run build` and publishes `frontend/dist` to
<https://dkirkby.github.io/nnintro/>. **No Python runs in CI**, so the site's
checkpoints are whatever `frontend/public/data` holds at that commit — new
numbers get there by running `uv run nnintro publish` locally and committing
the snapshot. The fixtures run before the build because they are what
certifies it; a snapshot the browser disagrees with should fail the job rather
than reach the site.

## Expected stack and conventions (from the sibling projects)

`PLAN.md` §7 proposes TypeScript + Vite + a thin React layer, with pure numerical modules
independent of the UI, plus an offline PyTorch pipeline. The siblings establish how that is
normally done here:

- **Frontend** (`../mutual`): Vite + TypeScript + vitest, `npm run dev` / `build` / `test`,
  **exact pinned versions** in `package.json` (no `^`), d3 for plots, deployed to GitHub
  Pages by a `.github/workflows/` job on push to `main`.
- **Python** (`../infoplane`, `../ntk`): `uv` with `pyproject.toml` + `uv.lock`, Python
  3.12, `uv sync` / `uv run pytest` / `uv run <console-script>`, pytest only — no linter or
  formatter is configured in any sibling.
- **Committed asset snapshots**: `../infoplane` keeps gitignored working output in `data/`
  and a separate *tracked* snapshot under `frontend/public/`, written only by an explicit
  `publish` command. The Pages build runs no Python, so a push deploys the snapshot. Expect
  the same split here for checkpoints, and the same rule: never hand-edit the snapshot.
- **Torch seeding** uses `torch.random.fork_rng` so constructing a model never perturbs the
  caller's RNG (`../ntk`, `../infoplane` both do this).

`nnet-svg` and `zipline` are the user's own packages (`zipline` is also checked out at
`~/UCI/AI4SCI/code/MLP/zipline`). Verify their APIs against pinned commits during the
Stage 0 spike; their READMEs on `main` are mutable and are what `PLAN.md` was written from.

## Architecture

Two halves joined by the JSON contract in `README.md`.

**Pipeline** (`src/nnintro/`), a straight line, each module independently
testable: `datasets.py` (fixed seeded samples) → `model.py` (`DenseNet`,
losses) → `train.py` (train one config, then **curate**) → `export.py` (the
asset contract and the golden probes) → `cli.py` (`train`/`publish`/`verify`).

**Browser** (`frontend/src/`), with the numerics kept free of the DOM:

- `model/evaluate.ts` is the source of mathematical truth — forward pass,
  input sensitivity, point and mean-loss gradients. No DOM import belongs here.
- `model/ripple.ts` decides what an edit actually changed. Nothing in the UI
  displays it any more: its animated counterpart (`view/ripple.ts`, zipline)
  and then the inspector's "Downstream effect" table were both removed at
  the user's request. The module and `tests/ripple.test.ts` are kept, as is
  `@dkirkby/zipline` in `package.json`, against the animation coming back.
- `model/surface.ts` evaluates the prediction surface over the input domain,
  and the one-input slices through the probe. `main.ts` recomputes the
  surface only when the parameters change; the slices follow the probe and
  are recomputed every render.
- `model/thresholds.ts` clips each first-hidden-layer unit's `z = 0` line to
  the input domain, for the map's dotted thresholds. Every intersection with
  the rectangle's four edges, keeping the two furthest apart: that needs no
  case analysis, and a line that grazes a corner comes out as a point and is
  dropped rather than drawn.
- `model/curves.ts` sweeps one parameter at a time with everything else
  held, for both parameter panels: `parameterCurves` measures the output at
  the probe, `lossCurves` the mean loss over a split. The caller names the
  parameters to sweep (the selected unit's). It mutates a private copy: the
  explorer's own parameters must come back untouched. The loss sweeps are
  by far the most expensive thing on screen; `.claude/rules/panel-paramloss.md`
  has the numbers.
- `state.ts` owns the baseline/working split, the selected unit, and the one
  versioned snapshot every view consumes. There is **no history**: undo and
  redo (PLAN.md section 4) were removed at the user's request, so the only
  ways back are `Restore baseline`, `Load pre-trained` and the parameter's
  own slider.
- `view/adapter.ts` is the **only** place model and renderer indices meet.
- `view/colormap.ts` owns both colour maps. `main.ts` builds one
  `Palette` per render and hands the same object to both panels.
- `view/network.ts`, `view/inputoutput.ts`, `view/paramspace.ts`,
  `view/paramloss.ts`, `view/inspector.ts` render a snapshot and own no
  mathematics. Which parameter the reader has hold of is **shell state**,
  not either parameter panel's: `view/paramspace.ts` owns the sliders and
  reports the gesture, `main.ts` holds the answer, and both panels get it
  back in their frames so they ink the same curve.
- `view/plotbox.ts` sizes both parameter plots, and is the only thing
  that decides how tall either draws: the two panels share a width by
  sharing a CSS grid, and share a height rule by sharing this.
- `view/layout.ts` is the workspace's geometry and has no DOM at all, the
  same split as `model/` against `view/`: what pushes what is arithmetic,
  and `view/workspace.ts` turns it into elements and gestures.

### Invariants that are easy to break

Three are cross-cutting and fail **silently**, so they stay here. The rest sit
beside the code they govern, in the `.claude/rules/` files listed above.

- **Two colour maps, one per family of quantity.** param (magenta/green) for
  weights and biases, output (red/blue) for the prediction — never one scale
  across both, and within a family a colour means one number. `outputLimit`
  (`view/colormap.ts`) is the only place the output limit is decided, and it
  is a function of the parameters and the dataset alone, never of the probe.
  `.claude/rules/colormaps.md` has the reasoning and the things not to put
  back.
- **Selection is amber (`--highlight`), and it is a glow, not an outline.**
  The selected node and every edge feeding it carry a CSS `drop-shadow`
  halo in that colour, and the tensor panel shades the same unit's slots
  with it. One colour for everything that *points at* something rather
  than measuring it — the loss panel's tangent is the third use — and it
  is clear of both colour maps, so it can sit beside a magenta weight or a
  red surface without being read as a value on either. This replaces the
  "selection is black, never the accent" rule, at the user's request: the
  ink ring and the rails along each edge are gone, and with them the
  inside-out trick that kept a selected node visible once the parameters
  were switched off — a glow asks nothing of the shape it is around.
  See `.claude/rules/panel-network.md`.
- **`state.ts` records an edit BEFORE it notifies subscribers.** The views
  build the predicted-vs-actual comparison from `lastEdit()` inside the
  subscription; assigning after `commit()` hands them the previous edit, and
  the comparison silently vanishes. `tests/state.test.ts` pins this.

## Design decisions that are load-bearing

These come from `PLAN.md` and are the ones most likely to be "fixed" back into bugs:

- **Edge indexing is destination-first.** Canonical model storage is `W` with shape
  `[out, in]`, matching PyTorch `Linear`. The current nnet-svg examples index edge values
  **source-first**. Centralize that translation in one adapter and test it with an
  asymmetric matrix.
- **No training *runs* in the browser, but one step at a time now does.** All training and
  checkpoint generation still happen offline in PyTorch, and there is still no arbitrary
  model import. What changed, at the user's request: "Parameters → loss" has a `STEP`
  button that takes **one** full-batch gradient-descent step on the training split, and a
  learning-rate control with three stops. That is an optimizer control, which PLAN.md
  section 4 and this file both used to forbid outright. The boundary that remains is the
  one worth keeping: no loop, no epoch counter, no "train until converged", no optimizer
  beyond plain gradient descent, and nothing that would make the browser a place where a
  checkpoint is produced. A step is a thing a reader does once and looks at, like an edit.
  See `.claude/rules/panel-paramloss.md`.
- **No backpropagation lesson.** Derivatives are computed analytically and presented as
  observable properties of the current model. No backward-flow animation and no chain-rule
  traversal — a separate tool covers that topic. The exception, added with `STEP` above, is
  that ∂L/∂θ is now *shown* (as the tangent on the loss sweeps) and *used* (by the step),
  which is still not a lesson in how it is computed: nothing animates the backward pass or
  walks a reader through it.
- **Every architecture/activation combination a control can reach must exist in the
  catalog** (4 datasets × 19 variants = 76 checkpoints). Use discrete sliders with labeled
  stops; a reachable combination without a checkpoint is a bug. An imperfect fit (linear
  XOR) is an intended teaching asset, not a failure.
- **Immutable baseline + editable working copy.** Changing dataset, architecture, or
  activation creates a fresh baseline and announces the reset; never silently resize
  matrices or reuse parameters across problems. Provenance is always displayed ("Random",
  "Pre-trained", "Modified from …") with seed or checkpoint ID. Randomize-all records the
  actual parameters, not just the seed.
- **Differentiate the mean loss; never average per-example gradient magnitudes.** Point
  loss is `ℓ = (ŷ − y)²` (regression) or BCE-from-logits (classification); dataset loss `L`
  is the arithmetic mean over the chosen split. Label which objective any gradient overlay
  uses.
- **Classification keeps logit and probability distinct**, uses a numerically stable
  BCE-from-logits, and defaults sensitivity to probability with logit available and labeled.
- **ReLU's kink**: disclose the convention (derivative 0 at z = 0) and that no unique
  derivative exists there. Mark non-finite states rather than clamping them away.
- **The ripple animation is never the source of truth** (the animation itself is removed
  for now; this still governs if it returns). Compute the new state immediately,
  animate the explanation separately, preserve before/after values. Distinguish
  structurally reachable nodes from nodes whose values actually changed — ReLU can block a
  change and contributions can cancel. Zipline's carrier oscillation, speed, and amplitude
  carry **no** quantitative meaning; deltas go in labels and documented color scales. New
  edits cancel obsolete animations; replacing a network destroys its controllers.
- **Don't overload one color scale** with activations, weights, contributions, and
  sensitivities at once — they are explicit display modes, each with numeric values, signs,
  legends, and a parameter table as non-color, non-SVG-picking alternatives.
- **Probe rules**: show point loss only where a target is actually defined. Never assign a
  label to an arbitrary point in a stochastic classification dataset.

## Verification expectations

`PLAN.md` §12 is the acceptance standard, and §8 requires exported **golden probes**
(inputs, all preactivations/activations, predictions, losses, input sensitivities, parameter
gradients) alongside each checkpoint. Browser forward passes and analytic derivatives are
checked against those PyTorch fixtures for every activation and task, with centered finite
differences as an independent check (scale-aware steps, away from ReLU kinks). Saved
gradients are validation fixtures only — the browser always recomputes after an edit.
