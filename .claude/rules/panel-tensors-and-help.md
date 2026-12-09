---
paths:
  - frontend/src/view/tensors.ts
  - frontend/src/view/help.ts
---

# "Parameter Tensors", and the `?` help popups

Moved out of `CLAUDE.md` so it loads only with the files it governs.

"Parameter Tensors" (`view/tensors.ts`) is the parameters by shape rather
than by value: one group per parameter layer, left to right, each the bias
vector drawn above its weight matrix, with one light dot per slot and no
numbers. A **column** of a group is one destination unit — its bias and
every weight feeding it — so the selected unit shades as a single vertical
band across both rectangles, which is the same thing the network panel's
selection means — and **in the same amber** (`--highlight`), shaded rather
than glowing, because these are rectangles in a grid of rectangles and a
glow would bleed into the neighbouring slots. Two panels saying one thing
say it in one colour; the band was a grey wash before the network panel's
selection became a glow. Rows of a weight matrix are the sources. (The columns run
this way round because the bias strip sits above the matrix and has to line
up with it.) Each rectangle carries an SVG `<title>`, so hovering **anywhere inside it**
names it: "2×4 weights connecting the input layer to hidden layer 1". The
title is the group's first child and `.tensor-frame` sets
`pointer-events: all`, because the frame is unfilled and an unfilled shape
is not hit-tested — without that the tooltip answers only over the slots,
and the gaps between them, which are most of the rectangle, say nothing.
Every group shares the same two bands, so they are named once in a rotated
gutter down the left — "bias" above, "weight" below — rather than by a pair
of labels repeated per layer.

Each of the four plot panels keeps its explanation in a popup behind a `?`
in its heading rather than printed underneath it (`view/help.ts`). The popup
is a child of `document.body` and is placed **beside** its panel — right if
there is room, else left, else below — so it never covers the thing it
explains. `createHelp` *moves* the legend element into the popup instead of
copying its text, so whatever writes that text (`main.ts` for two panels,
`paramspace.ts` for its own) keeps the popup current; `main.ts` therefore
holds those elements by reference, since they are no longer reachable
through `#app`.
