---
paths:
  - frontend/src/view/inspector.ts
---

# The inspector panels

Moved out of `CLAUDE.md` so it loads only with the files it governs.

The inspector is two panels: "Prediction and loss", which also carries the
predicted-vs-actual comparison after an edit, and "Neuron: …", which reads
top to bottom as the neuron computes: one table row per input term (`i=n`,
`wᵢ`, `aᵢ`, `wᵢ·aᵢ` — no bias row, since the bias is not a term of the sum),
then `Preactivation z = Σ wᵢ aᵢ + bias = …` and `Activation a = ReLU(z) = …`
written out with their values, and beside all of that — to the right while
the panel is wide enough, wrapping underneath when it is not — **a plot of
the activation function with that unit's own (z, a) marked on it**. Nothing
follows it. The slope `φ′(z)` stays among those lines because it is the only
place the ReLU convention is disclosed (PLAN.md section 4). Both panels'
numbers sit next to their labels rather than at the far edge: the readouts
are a two-column grid of `max-content` (the rows are `display: contents`)
and the contributions table is `width: auto`. The inspector row is a wrapping
flex row of content-width panels, not equal columns: the neuron panel needs
the room its plot takes and the prediction readouts do not.

Of the two, only the neuron panel is about a unit, so it is the only one
that empties: with nothing selected it is one line of text (`.panel-empty`)
and its **title drops back to "Neuron"**, because a panel still titled
"Neuron: layer 2, unit 0" over a blank body would name a unit that nothing
else on screen marks. "Prediction and loss" is about the whole network and
is always there.

The line under the panels is standing instructions only. It used to
announce each edit (`W[0][2][0]: -0.642 → -0.645`); an edit's before and
after are already in the slider's readout and in the predicted-vs-actual
comparison, so nothing below the fold changes as the explorer is used and
nothing down there can go stale. The plot is
square with one scale on both axes, so the identity and ReLU's on-arm are
both at 45° and what the frame shows is the function's own shape; the output
layer applies no nonlinearity, so its unit plots the identity. z and a come
from the trace, so moving the bias slider — or any weight of that unit —
slides the dot along the curve, which itself never moves. The axis range is
the smallest round number holding that z with 5% headroom, so the dot cannot
land on the frame and the range only steps when z really outgrows it.
`tests/view.dom.test.ts` asserts the dot is a point *of* the drawn curve.
