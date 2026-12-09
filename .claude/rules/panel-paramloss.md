---
paths:
  - frontend/src/view/paramloss.ts
  - frontend/src/view/plotbox.ts
  - frontend/src/model/curves.ts
  - frontend/tests/curves.test.ts
---

# The "Parameters → loss" panel, and the gradient step

This panel replaced "Prediction and loss" at the user's request. Read
`panel-paramspace.md` too: the two are twins and share their x axis, their
curve styling and the parameter that is in ink.

**It is the sweeps panel against the objective.** One curve per parameter
of the selected unit, the same parameters in the same order on the same
parameter-scale x axis, but each curve is what the **mean training loss**
would be if that one parameter were different and everything else held
(`lossCurves`, `model/curves.ts`). Every curve passes through the current
loss at its own current value, so the dot lands on the dotted current-loss
line wherever along the axis it sits — the same structural claim the output
sweeps make, and the quickest check that the panel is right. **Every
parameter is marked**, filled for the one in ink and hollow for the rest
(`valueDot`, `view/plotbox.ts`), so that line carries a mark per parameter
and the claim can be checked on all of them at once rather than one drag
at a time.

**The curves are slices, and the legend says so.** Each is `L(θ)` with
every *other* parameter held where it is, so editing any one of them moves
all the rest — the loss does not decompose into independent per-parameter
terms, and a unit's bias and weights all feed the same `z`. Measured on
the output unit of the tilted plane, moving its bias by 0.8 slid the `w₀`
slice's minimum from −0.30 to −0.80 and lifted its floor from 0 to 0.19
while the curvature stayed at 1.0192 to four places: the model is linear
in that unit's own parameters, so the parabola translates without changing
shape. On a hidden unit even that fails — the same experiment more than
doubled the curvature, because the model is not linear in those parameters
and ReLU switches samples in and out. A reader who does not know this
reads the panel as five independent 1-D problems, which is the
misconception the whole panel is best placed to correct, so the `?`
legend carries it: the curves cross at the current loss, that crossing
moves with every edit, and it is the same reason a large-η step does not
land where the tangent points.

**The probe plays no part in it.** This is the loss over a split, not the
loss at one point, which is exactly what makes it the surface a gradient
step descends. A probe drag must not change anything in this panel, and
`tests/view.dom.test.ts` pins that.

**One curve is in ink, and it is the sweeps panel's choice, not this
panel's.** The parameter being worked is reported by `view/paramspace.ts`
(whose sliders it is) to the shell, and handed to both panels in their
frames. Neither panel keeps its own idea of it: they ink the same parameter
from the same gesture, so one of them cannot be the one that knows. That
mark is **sticky** — see `panel-paramspace.md` — and this panel is most of
the reason why: STEP and the learning-rate radios live here, and pressing
one of them blurs the slider over there. A mark that let go on a blur would
clear the tangent at the very moment the reader asked what the step was
going to do.

**The tangent is amber (`--highlight`), and that is the point of it.**
It is the only line in either panel that is not a measurement: the curves
are the loss, the tangent is a *claim about* the loss, and at the dot it
lies along the curve, so in the same black it read as a thickening of the
curve rather than as something else. Amber is clear of both colour maps —
param's magenta/green and output's red/blue — so it cannot be mistaken for
a quantity on either scale. It is the same amber the network diagram
glows the selected unit in and the tensor panel shades its slots with: one
colour for everything that points at something rather than measuring it,
which is why the token is `--highlight` and not `--tangent`.

**The tangent is what this panel adds.** Through the dot, at the slope
`∂L/∂θ` read off `snapshot.train.gradient` — the gradient of the mean, never
an average of per-example gradient magnitudes (PLAN.md section 5), and the
*same number* `gradientStep` descends, so the tangent predicts the move the
button makes.

**It is drawn at one length, whatever the slope**: a fixed distance along
the segment itself, in plot units, so it rotates about the dot rather than
growing. The slope is converted into plot units once (`∂L/∂θ` is loss per
parameter unit, and the two axes are scaled by quite different amounts)
and the segment is laid out along that direction. Walking a fixed distance
along the *parameter* axis instead — the first version — stretched the
drawn line by `sqrt(1 + m²)`, so it grew and shrank as the parameter was
dragged and again whenever the fitted loss axis moved under it, which made
its length look like it meant something. It then had to be halved
repeatedly to stay in the frame, which made the length say even less. A
steep one now runs past the top or the foot and the SVG clips it; the dot
stays in the middle of what is drawn, so what is left showing is still
symmetric about the point the tangent is a statement about.

**The loss axis is linear and starts at zero, and there is no option.** A
straight line drawn on a log axis is not the derivative of anything: the
slope a reader measures off the plot has to be the slope the gradient
claims, and that is only true on a linear axis. Do not add a log toggle
without first deciding what happens to the tangent. The top is fitted to
the sweeps with 5% headroom, on the same ladder as every other fitted axis;
non-finite values are left out of the fit and dropped from the curves
rather than allowed to take the axis to infinity. **Zero is drawn a dot's
radius above the foot of the frame**, not on it: a checkpoint that fits its
own generator sits at a loss of 1e-33, which is zero as far as the axis is
concerned, and a dot centred on the bottom edge would have half of itself
clipped away just when the reader has found the minimum.

**STEP and the learning rate are always live**, including with nothing
selected and the plot empty, because a gradient step moves every parameter
in the network and has nothing to do with what happens to be selected.
η is `0.01 / 0.1 / 1`, a decade apart, and **nothing guards the largest**:
on most checkpoints it overshoots and climbs the far wall, which is the
thing a learning rate is for and what a reader who never sees it has not
met. Do not add a clamp, a line search or a "safe" ceiling.
`tests/state.test.ts` pins that a step is allowed to go uphill.

## Invariants that are easy to break

- **Both plots size themselves, and the SVG must stay out of flow.**
  `view/plotbox.ts` is the one place that decides: the x axis is a fixed
  300 units wide (it is the parameter scale), and the *height* of the
  `viewBox` is set from the shape of the box CSS gave the figure, so the
  drawing fills the room at a uniform scale instead of being stretched or
  clipped. `.param-plot` is `position: absolute; inset: 0` for a reason
  that is invisible until it is undone: an SVG with a `viewBox` has an
  intrinsic aspect ratio, so in flow its height is a function of the
  `viewBox` — which is a function of its height. The two chase each other,
  the plot grows past its panel and the panel scrolls. Out of flow it
  contributes no height, the grid row decides, and the drawing follows.
  The flex chain from the panel body through each view's mount div
  (`.param-host`) to the grid has to be unbroken, or the figure falls back
  to its 104px floor in a panel with room to spare. There is no
  `ResizeObserver` in jsdom, so in tests both plots keep
  `DEFAULT_PLOT_HEIGHT` — which is what every geometric assertion in
  `tests/view.dom.test.ts` is written against.
- **The loss sweeps are the most expensive thing in the app, by two orders
  of magnitude.** Every other curve is one forward pass per point; these
  are one pass over the whole training split per point per parameter.
  `DEFAULT_LOSS_SAMPLES` is 41 rather than the output sweeps' 121 for that
  reason alone — measured in Chrome, a drag on the widest unit of the
  deepest net costs 21 ms a step at 41 points and 27 ms at 61 — and
  `main.ts` caches them on the identity of the parameters and the selected
  unit, so a probe drag, a toggle or a learning-rate change does not pay
  for them. `splitLoss` exists (rather than `splitObjective`) so the sweep
  does not also run a backward pass it has no use for. If this panel ever
  feels slow, the fix with the most room in it is to cache each sample's
  activations up to the swept parameter's own layer, which do not change
  across a sweep; dropping sample count or resolution further would start
  to be visible.
- **A step is not an edit.** `gradientStep` clears `lastEdit()`, because an
  edit is one parameter's before and after and a step has no such thing.
  Provenance counts steps and collapses them (`3 gradient steps`) without
  recording η, since η is a control on screen that can differ between
  steps: a provenance that named it would either lie about the earlier
  steps or grow a clause per rate.

## What went when this panel arrived

"Prediction and loss" held the only copy of several readouts, and the user
chose to delete them with it rather than rehome them: point loss `ℓ`,
`∂ŷ/∂x`, `∂p/∂x`, `probability p`, `class y`, the held-out mean loss, and
the predicted-vs-actual table (`Δθ`, `predicted Δℓ ≈ (∂ℓ/∂θ)Δθ`,
`actual Δℓ`). The last of those is the one with a story: it was the
explorer's stated central interaction, and the tangent here is the same
claim drawn instead of tabulated. The others are simply gone from the UI,
which is a known deviation from PLAN.md sections 3 and 4 — see README's
deviations list before "restoring" any of them.
