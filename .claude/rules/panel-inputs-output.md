---
paths:
  - frontend/src/view/inputoutput.ts
  - frontend/src/model/thresholds.ts
  - frontend/src/model/surface.ts
  - frontend/tests/thresholds.test.ts
  - frontend/tests/surface.test.ts
---

# The "Inputs → output" panel

Moved out of `CLAUDE.md` so it loads only with the files it governs.

The "Inputs → output" panel is one figure on shared axes: the ŷ(x₁, x₂) map,
ŷ(x₁) below it holding x₂ at the probe, and ŷ(x₂) to its left holding x₁,
rotated so x₂ still runs upward and ŷ grows away from the map. One pair of
crosshairs crosses all three and each slice's curve meets it at the
prediction, so a misaligned axis shows up immediately; `tests/view.dom.test.ts`
pins the alignment. The map also draws its own two axes — thin dashed lines
where each input is zero, under the samples and the crosshairs — so a
position can be read without counting in from the edges.

**The map draws the first hidden layer's thresholds**, over those axes and
under the samples and the crosshairs: one dotted line per unit, where that
unit's own preactivation is zero — for ReLU exactly its kink, so a ReLU
surface's creases lie along them. `model/thresholds.ts` computes the
segments (pure geometry, clipped to the domain) and the panel only draws
them, like everything else it shows. Dotted, where the axes are dashed, so
the two cannot be confused; a unit whose line misses the domain, or that
has no line at all because both its input weights are zero, is left out
rather than drawn degenerate. The panel's own `Thresholds` box brings them
out — **off** when the panel opens, like the samples, because where the
units switch is a question about the parameters rather than the one the map
answers first — and is greyed **in place** for a network with no hidden
layer. Only the first hidden layer has lines: a later unit reads
activations rather than inputs, so its zero set is a folded curve rather
than a line, and the output's own zero is the prediction, which the map
already draws as a colour.

The panel's **`Slices` box** brings both slices out, and is **off** when
the panel opens: the map then has the whole figure, which is ŷ over both
inputs with nothing holding either of them fixed — the panel's first
reading, before "and along one line through the probe?" has been asked —
and it has the room, which is the other half of why that is the opening
state. The slices' own **grid tracks collapse** (`.io-grid.is-map-only`), rather than their elements merely
going invisible: a grid still sized for three plots would leave the map in
a corner of it. The tracks are set to 0 rather than removed, so every
`grid-area` still names the cell it did. The map, its two axis strips, the
thresholds, the samples and the crosshairs are untouched: this box is
about the slices and nothing else. Nothing is drawn into a hidden slice,
and nothing needs to be — a toggle is a render, so they fill the moment
they come back.

Training and held-out samples are drawn **alike**: the split is a number in
"Prediction and loss", not a glyph to decode. No checkpoint in this catalog
can show a gap the map would explain — the two regression generators are
noiseless, so their splits agree by construction, and the classifiers'
irreducible error is in the overlap of the classes rather than in which
split a point landed in. Do not reintroduce a dashed outline for the
held-out split without a dataset whose splits actually differ.

While the samples are visible a drag that lands inside a dot **snaps onto
that sample**: the probe becomes the sample rather than a free point beside
it, which is the only way to read a real target and a real point loss out
of this panel, and on a classifier the only way at all, since an arbitrary
point in a stochastic dataset has no label. The snapped dot is drawn larger
and last, so it is over the crosshairs rather than under them. Snapping is
gated on the samples actually being drawn: taking the probe onto something
invisible would silently change what the probe *is* — a sample probe has a
target where a free one may not — with nothing on screen to explain it.

A **free** probe is rounded onto a 0.01 grid before it leaves the panel
(`PROBE_STEPS_PER_UNIT`). A pixel of the map is about 1/150 of the domain,
so an unrounded drag reads `x₁ = 0.3466666666666667`: digits that say where
the pointer was, not where the probe is, and that make one probe hard to
tell from the next while the reader is comparing two of them. The rounding
is on the input value rather than on the pixel, so the step does not change
with the size the panel is drawn at, and the domain has the last word —
clamp after rounding, so a drag past the edge lands on the edge. It is this
panel's gesture and nothing else's: **samples are not on the grid**, since
snapping onto one takes the probe to the point as drawn, which is why the
network panel and the inspector still print three decimals for an input. A
grid coarse enough to round the samples visibly would move the probe off
the dot it had just snapped to.

It opens with no
samples drawn and the probe at `OPENING_PROBE` (`state.ts`), 0.5 in each
input, clamped into that input's domain: the panel is there to be probed
first, `Show samples` is an explicit opt-in, and the probe starts off the
axes it would otherwise hide, with no input term of the first layer's sums
zeroed.

## An invariant that is easy to break

- **The slices' value axis is the output scale, not their own range.** That
  is what makes a slice's height and its background two readings of one
  number, and its ticks are the only numbers the output scale has. Fitting
  the axis to the curve would read better in isolation and break the panel.
