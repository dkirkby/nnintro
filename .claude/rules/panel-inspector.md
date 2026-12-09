---
paths:
  - frontend/src/view/inspector.ts
---

# The inspector panels

Moved out of `CLAUDE.md` so it loads only with the files it governs.

The inspector is one panel now, "Neuron: …". ("Prediction and loss" sat
beside it and is gone; `panel-paramloss.md` lists what went with it.) It
reads top to bottom as the neuron computes: one table row per input term (`i=n`,
`wᵢ`, `aᵢ`, `wᵢ·aᵢ` — no bias row, since the bias is not a term of the sum),
then `Preactivation z = Σ wᵢ aᵢ + bias = …` and `Activation a = ReLU(z) = …`
written out with their values, and beside all of that — to the right while
the panel is wide enough, wrapping underneath when it is not — **a plot of
the activation function with that unit's own (z, a) marked on it**. Nothing
follows it. The slope `φ′(z)` stays among those lines because it is the only
place the ReLU convention is disclosed (PLAN.md section 4). The numbers sit
next to their labels rather than at the far edge: the contributions table is
`width: auto`.

Its `?` legend is written by the view, not the shell, because it names the
selected unit and the function *that unit* applies — the output layer's
identity rather than the hidden layers' ReLU — and it says the kink
convention a second time, where a reader asking what the panel is for will
meet it. It is written in the empty state too: the `?` is on the title bar
and is there to be asked before anything is selected.

The panel is about a unit, so it empties with the selection: one line of
text (`.panel-empty`), and its **title drops back to "Neuron"**, because a
panel still titled "Neuron: layer 2, unit 0" over a blank body would name a
unit that nothing else on screen marks. **The `?` popup keeps the plain
name either way** — `createHelp` is told "Neuron" once and names the button
and the popup from it, so the help does not rename itself under the reader
every time they click a different node.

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
