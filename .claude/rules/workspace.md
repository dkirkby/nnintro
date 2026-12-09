---
paths:
  - frontend/src/view/workspace.ts
  - frontend/src/view/layout.ts
  - frontend/tests/workspace.dom.test.ts
  - frontend/tests/layout.test.ts
---

# The panels: a canvas the reader arranges

Moved out of `CLAUDE.md` so it loads only with the files it governs.

**The panels are a canvas the reader arranges**, not a fixed grid
(`view/workspace.ts`, with the geometry in `view/layout.ts`). Each panel is
a card on twelve columns and rows of 16 pixels: drag it by its title bar,
resize it from the corner, fold it down to the bar alone with the chevron —
or with a click on its title, which is the part of the bar a reader aims at
anyway. The title is also the handle, so the two are told apart by whether
the gesture moved the panel: a press that went nowhere folds, a drag does
not. That decision is made on the pointer gesture itself (`moved` in
`view/workspace.ts`) rather than in a `click` listener, because the
pointerdown is cancelled to keep a drag from selecting the title's text and
a cancelled pointerdown may take the compatibility click with it. The
chevron is a span the stylesheet *scales*, not a larger glyph: a transform
takes no part in layout, so the arrow can be read without the button's
capsule growing and shoving the title along.
The point is a figure that can be built up a piece at a time — five views of
one computation all at once is a wall, and a reader who has just met the
network diagram can keep the rest minimised until they are wanted. The
arrangement is the reader's, so it is kept in `localStorage` and
`Reset layout` puts it back.

Two rules do the arranging, and both are pure functions in `view/layout.ts`:
**nothing overlaps** (a panel dropped on another pushes it down, and
whatever that lands on in turn) and **nothing floats** (every panel then
rises until it meets the one above it, so dragging a panel out of the middle
closes the hole). Compaction is vertical only: the column is the reader's
decision and the row is a consequence of it. Which way a displaced panel
goes is decided by its **centre** against the dragged panel's — a panel
dragged *onto* another pushes it down, a panel dragged *past* one lets that
one come up into the room left behind. Without that second case nothing
could ever be reordered downward, because the dragged panel would simply be
floated back where it came from. The arrow keys move a panel too, and
vertically they step past the neighbour rather than by a row, for the same
reason.

**A panel's name lives in a `span.panel-title-text`, not in the `h2`
itself**, and `setTitle` writes to the span. The heading is where other
things are hung: `view/help.ts` appends the `?` button to it. Writing
`textContent` on the heading took that button away with the old name — so
the neuron panel, the one panel whose title is rewritten on every render,
was the one panel that silently had no help at all. Anything else added to
a title bar later inherits the same protection.

Three things about that module are easy to undo by accident. Compaction
places panels **in row order**, with the dragged one winning only its own
row: placing it first instead means a panel resized at the bottom of the
canvas jumps to the top. Heights are **fitted to content once**, after the
first render, because a default height is a guess about a window nobody has
seen and these plots scale with their width; the measurement has to happen
with the panel transitions suppressed, or a box halfway through a 120ms
width transition is measured at the width it is passing through. And a
stored layout is **refused whole** unless it names exactly the panels this
build has, so adding a panel costs every reader their arrangement once —
which is the cheapest honest answer for something that is a convenience.

Panels are **shell-owned**, like the help popups and for the same reason:
a checkpoint switch rebuilds the views, and a panel that went with them
would take the reader's arrangement with it. The inspector therefore
renders into two bodies the shell owns rather than building its own
sections, and hands out the neuron panel's title (which names the selected
unit) instead of printing a heading inside it.
