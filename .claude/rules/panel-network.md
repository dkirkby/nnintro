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

**The network panel has two switches of its own**, over the figure rather
than in the row at the top, because they are about this one panel — the
same pattern as the input panel's `Thresholds` box, and `buildToggles` in
`main.ts` builds both:
`Values` takes the number off every node, and `Parameters` takes away what
the colours stand for — every edge becomes the same medium grey line, every
node the same ink disc, and a zero weight is no longer dotted, because
faintness is a statement about a scale that is not being shown. What is
left is the shape of the network, which is what a reader meeting it for the
first time is actually looking at; the two switches then build it back up,
colours before numbers. With the parameters off the mode buttons have
nothing to switch, so they are disabled in place. The one thing that cannot
just be inked over is the selection: an ink ring on an ink disc says
nothing, so the selected node is turned inside out instead (`.is-plain.is-
selected` in `styles.css`) and keeps the panel's own colour inside the ring
it already has. Selection is still black, never the accent. The numbers
need the same treatment for the same reason: with the parameters off every
other node is a solid ink disc, so its label is **knocked out** — the
panel's colour, haloed in ink so the part that overruns the disc still
reads against the panel (`.dn-node-label.is-plain`). The selected node is
the one exception, being already inside out.

The diagram is **centred vertically in whatever height the panel has**, and
never taller than it: `height: auto` sizes it from the width, a
`max-height` caps it when the panel is short, and the SVG's own
`preserveAspectRatio` keeps the drawing centred inside that box. The
centring is `justify-content: safe center`, so a panel smaller than its
content still shows the top of it rather than clipping it out of reach
above the scroll.

The output node is the prediction — its fill and its badge — so **the
output scale stands up beside it**, in a gutter down the right of the
frame, with the prediction marked by a triangle on its left and the probed
sample's target by one on its right, under a rotated "target" label. The
bar is the axis that node's own fill came off, so the two numbers the loss
is made of are a pair of marks on one scale rather than two printed numbers
the reader has to relate; it replaced a printed target for that reason. The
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
- **Selection is black, never the accent.** The accent green is a parameter
  colour now. The selected unit's node takes a thin ink outline of its own;
  each edge feeding it keeps its own colour *and* its own thickness and is
  railed by two thin ink lines, one along each side, offset along the edge's
  normal in a group inserted before `.dn-edges`. So a selection is one node
  plus one rail pair per incoming edge, never a lone edge. One hairline does
  all of it — the ring round the node is the same width as the rails beside
  its edges — because what marks the unit is the ink, and a heavy ring only
  eats into the fill it is pointing at.
