---
paths:
  - frontend/src/view/network.ts
  - frontend/src/view/adapter.ts
  - frontend/tests/adapter.test.ts
---

# The network panel

Moved out of `CLAUDE.md` so it loads only with the files it governs.

The display modes now only switch what the **edges** show (weight or
contribution). Node fills never vary with the mode.

**The network panel has five switches of its own**, over the figure rather
than in the row at the top, because they are about this one panel — the
same pattern as the input panel's `Thresholds` box, and `buildToggles` in
`main.ts` builds both:
`Inputs`, `Internal` and `Output` each take the number off one family of
node — three boxes rather than one `Values`, because the numbers are read
for different reasons: the inputs and the output are the two ends of the
function, and the hidden activations are the working between them. The
number is always an activation, a bias being a colour and never a label, so
these are three cuts of one thing. `Parameters` takes away what
the colours stand for — every edge becomes the same medium grey line, every
node the same ink disc, and a zero weight is no longer dotted, because
faintness is a statement about a scale that is not being shown. What is
left is the shape of the network, which is what a reader meeting it for the
first time is actually looking at — so that is the state the panel
**opens** in: `Inputs`, `Output` and `Graph` checked, `Internal` and
`Parameters` not. The switches then build the figure up, colours before
numbers, and the reader who turned them on chose what each colour means
before meeting it. Do not restore "every box starts checked": the opening
figure would then be every number and every colour at once, which is the
thing these five switches exist to take apart. With the parameters off the
mode buttons have nothing to switch, so they are disabled in place
(`sync`'s `modesLive` is the parameters shown *on a graph that is drawn*). The selection needs nothing
special here any more: it is a glow *around* the node, so it reads on an
ink disc exactly as it reads on a coloured one. (It used to be an ink
ring, which says nothing on an ink disc, so the selected node was turned
inside out to keep it. Both are gone.) The numbers do still need
treatment: with the parameters off every node is a solid ink disc, so its
label is **knocked out** — the panel's colour, haloed in ink so the part
that overruns the disc still reads against the panel
(`.dn-node-label.is-plain`). Every label, the selected unit's included,
since its node is now an ink disc like the rest.

`Graph` goes one step further than `Parameters`: it takes the **diagram**
away and leaves the function. The edges and the hidden units close up into
one box spanning the gap from the right edge of the input column to the
left edge of the output node, tall enough to cover every node in the
figure — every node, not every hidden node, because a linear model is 2–1
and the catalog has four of those, so the input and output rows are
sometimes the only rows there are to measure. What is left is these
inputs, that output, and something in between, which is the picture every
*other* panel is already drawing; opening the box is what this panel adds.
The internal numbers go away with the units they labelled, their own box
left as the reader set it but greyed, because a number floating on a closed
box belongs to nothing on screen. `Parameters` and the mode buttons are
greyed with them, for the same reason.

The box is an **outline with a light fill**, not a block of ink: a mass
between the nodes would read as a thing drawn in the figure rather than as
a part of it left closed. "Inputs" and "Output" read up the inside of its
two vertical edges — the same rotated device as the bar's "target" label,
at twice that label's size, since this one names a side of the whole panel
rather than a row of a strip — so it says which way the function runs with
no number on it anywhere. They sit *well* inside those edges
(`BLOCK_LABEL_INSET`), not against them: a node's number is centred on a
disc the box reaches to, so it overruns the nearest edge by a few units,
and the output's, being the longest, is what the inset is set by. Two
things keep the nodes it reaches to usable: it is inserted **under
nnet-svg's `.dn-labels` group**, so the input and output numbers, which are
centred on discs the box overruns, stay legible on top of it; and
`.closed-network` takes **no pointer events**, so the output node is still
clickable through the half of it the box covers. The hidden columns are
removed by `data-layer-index`, which every item the renderer draws carries,
an ellipsis glyph as much as a node — so a layer wider than
`maxDisplayedNodes` would close up too. The geometry is measured from
`layoutDenseNetwork`'s own items (`closedBox`), never from the DOM, and the
network is laid out in `NETWORK_BOX` either way: closing it up must not move
anything that stays.

The diagram is **centred vertically in whatever height the panel has**, and
never taller than it: `height: auto` sizes it from the width, a
`max-height` caps it when the panel is short, and the SVG's own
`preserveAspectRatio` keeps the drawing centred inside that box. The
centring is `justify-content: safe center`, so a panel smaller than its
content still shows the top of it rather than clipping it out of reach
above the scroll.

The output node carries the prediction as its **number** — its fill is its
own bias, like every other unit's (see `colormaps.md`: the panel's colours
are all one family) — so **the output scale stands up beside it**, in a gutter down the right of the
frame, with the prediction marked by a triangle on its left and the probed
sample's target by one on its right, under a rotated "target" label. The
bar is the axis that number lives on — the same red/blue the map and the
slices are drawn on — so the two numbers the loss is made of are a pair of
marks on one scale rather than two printed numbers the reader has to
relate; it replaced a printed target for that reason. It is the panel's
only output-family colour, which is what keeps the split from the
parameter-coloured nodes legible. The
gutter is reserved whether or not the bar is drawn — the network is laid
out in `NETWORK_BOX`, 56 units narrower than the frame — because a frame
that grew when a sample was selected would resize the whole diagram at the
moment the reader was looking at one node of it.

It is drawn only when the samples are shown **and** the probe is on one of
them: both conditions the reader can see on screen. A free probe has a
target too on a generator with an analytic one, but marking it would put a
number on the bar with nothing on screen to say where it came from. A
classifier's target is a class label rather than a point on the logit axis
the bar spans, so its marker goes to the end of the scale its class wants,
exactly as the map draws that same sample (PLAN.md section 3); a prediction
that runs past the scale is pinned to the end it ran past, with the real
number in the marker's title and on the node's badge. The strip is drawn as
a stack of bands rather than as an SVG gradient, so each band is a
`color-mix` of the theme's own tokens and a theme change repaints it with
no re-render.

**Nothing selected is a state**, and the one the explorer opens in. A click
on a node or an edge selects that unit; a click anywhere else in the figure
clears it — the blank room the drawing is centred in, the closed box, the
output bar, and an input node, which owns no parameters and so selects none.
That is why the click and key listeners are on the panel's **container**
rather than on the SVG: the drawing is centred in whatever height the panel
has, so the margin above and below it is as much "outside the nodes" as the
room beside them, and a listener on the SVG would leave it dead. The
keyboard is deliberately not symmetrical: Enter or space clears nothing,
because only nodes and edges take focus, so a key press that reaches
anything else was not aimed at the figure.

## Invariants that are easy to break

- **An edge the scale cannot show still has to be visible and selectable.**
  Below 5% of the scale an edge is drawn as a dotted grey line (`.is-faint`,
  a CSS rule, which outranks the renderer's `stroke` presentation attribute),
  and every edge carries a wide transparent twin with the same `data-key` for
  clicking. The twins go between nnet-svg's `.dn-edges` and `.dn-items`
  groups, or they would swallow clicks meant for a node. An edge's width
  ramps from 2.2 to 7 user units over the scale; the floor is that high
  because the view box (680 units) is wider than the panel that renders it,
  so a 1-unit stroke lands under a pixel and reads as nothing at all.
- **Selection is an amber halo, drawn in a layer UNDER `.dn-edges`, with
  each edge's own corridor punched back out of it.** `.selection-glow`
  holds two sub-groups: `.glow-halo`, one wide amber line per selected
  edge and one disc under the selected node, blurred together; and
  `.glow-cutout`, a sharp opaque line per selected edge at exactly the
  edge's own width, in `--surface-2`.
  Both halves are load-bearing, and each fixes a different way the first
  attempts failed.
  **Under the edges**, because a CSS `drop-shadow` on the selected
  elements themselves paints at each element's own place in the stacking
  order: a selected edge's amber went over every edge drawn before it and
  over the margins of its own colour.
  **The corridor**, because being underneath is not enough —
  **nnet-svg draws every edge at `stroke-opacity: 0.25`**
  (`renderSvg.js`), so an edge is a window, not a lid. The halo came
  through it at three quarters strength and the selected edges read as
  solid amber bands with no weight colour left in them, which is what
  being underneath was supposed to prevent. Painting the panel's own
  colour back in first is a mask without the machinery. It must be
  `--surface-2`, the colour the diagram actually sits on, not `--surface`:
  with the lighter token the selected edges read a shade paler than their
  siblings. (`.dn-node-label`'s halo uses the same token for the same
  reason.) A node needs no corridor — its disc is opaque.
  The upshot is that an edge keeps its own colour *and* its own thickness
  at full strength, which was the point of the rails this replaced too,
  and a selection is still one node plus every incoming edge, never a
  lone edge.
  Three numbers hold it together. `GLOW_SPREAD` is 2.5 user units, a
  margin rather than a band: an edge at a tenth of the scale is a
  2.9-unit near-white line, and a halo much wider than that is what the
  reader sees instead of the edge. The group's opacity is 0.6 for the same
  reason — a 90%-of-scale edge shows its green core clearly through the
  rims, which is where an edge's colour is actually saying something,
  while a 6% edge goes mostly amber and loses nothing it had. And the
  blur is in **user units**, because a CSS filter on an SVG element
  resolves in that element's own coordinate system — the 680-unit box,
  not screen pixels — so the halo scales with the diagram.
  This replaced "selection is black, never the accent" at the user's
  request. Amber is `--highlight`, shared with the tensor panel's band and
  the loss panel's tangent: one colour for everything that points at
  something rather than measuring it, and clear of both colour maps.
