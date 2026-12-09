---
paths:
  - frontend/src/view/paramspace.ts
  - frontend/src/view/plotbox.ts
  - frontend/src/model/curves.ts
  - frontend/tests/curves.test.ts
---

# The "Parameters → output" panel

Moved out of `CLAUDE.md` so it loads only with the files it governs.

"Parameters → output" superimposes one curve per parameter **of the selected
unit** — its bias and the weights feeding it, nothing else: the output as
that parameter alone is swept across the parameter scale, everything else
held. Each has one slider under the plot, in the same order.

**One curve at a time is in ink**, and it is the one whose slider is under
the hand: that curve alone is black, carries a **filled** dot at its
current value and is named there (`b`, `w₀`, …); the rest are grey context
with no name. Every curve is marked at its own current value, though —
**hollow and grey for the ones not in ink**, the same size as the filled
one (`valueDot`, `view/plotbox.ts`), because where the model actually sits
on a curve is the first thing that curve is drawn to answer and it is as
true of the siblings as of the one being worked. The fill says which
parameter has the reader's hand on it; the mark itself says where. They
all land on the dotted level line, at the same x as their own sliders, so
that line reads as a row of current values. The question being asked is always about one parameter, the one being
moved; the others are there to say what else belongs to this unit and to
show that they move too. Every curve passes through the current output at
its own current value, so **the dot lands on the horizontal output line**
whichever curve is held and wherever along the axis it sits — the quickest
check that the panel is right, and what `tests/view.dom.test.ts` asserts,
one curve at a time. "Under the hand" is a pointer **press** or keyboard
focus, tracked separately: Safari does not focus a range input when it is
clicked, so focus alone would never light anything up there, and a keyboard
user never presses a pointer at all.

**Letting go does not put the plot back to all grey.** The mark is sticky:
`refresh()` reports a parameter being picked up and *never reports a
release*, so the curve stays in ink until another parameter is picked up.
Everything a reader does next blurs the slider — reading the number, moving
to the loss panel, pressing STEP, changing η — and a plot that went grey on
each of those would answer the question and then rub it out. What drops it
is the shell, in `main.ts`'s `onSelect`: a different unit's parameters are
not the ones the reader had hold of, and the curves they named are gone.
All grey is therefore the *opening* state, not a resting state returned to.

The parameter colour bar is that panel's x axis, its background is the
output scale stood up (so a curve's height and the colour behind it are the
same number), and the plot, the bar and every slider share one grid column
so all of them are the same axis. **`.param-editor` and `.loss-editor` are
one rule in `styles.css`** — three columns, a gutter either side of the
axis — so the two panels' plots are the same width at the same panel width
and a reader can read straight down from a curve to its loss. Nothing may
be put between the plot and the panel's edge: the per-parameter readouts
were a fourth column there, which made the right margin twice the left and
this panel's plot narrower than its twin's. They are a single wrapping line
under the sliders now (`.param-values`), each one named (`b = 0.287`),
which costs no width. The rows are placed by hand
(`row.name.style.gridRow`): the figure and the bar are pinned to the middle
column, which leaves empty cells beside them for auto-placement to drop a
row name into, halfway up the plot. Those sliders are now the only way
to edit a parameter: the inspector's parameter table and its per-parameter
restore button are **removed**, so values beyond the ends of that axis are
unreachable until something replaces them.

**That panel is the network's output bar opened out**, and is meant to be
read as one: the same output scale up its back, a triangle on the left at
the prediction under a rotated "output", and — with the samples shown and
the probe on one of them, the same two conditions the bar itself uses — a
triangle on the right at that sample's target under a rotated "target".
Both marks are named, where the bar names only its target, because here
there are two of them on one scale and a lone word would leave the other
mark to be guessed; the words rather than `ŷ`/`z`, which the plot already
prints with the value. The gap between the two levels is what the loss is
made of; the width the bar does not have is spent on how the output moves
as each parameter of the unit is swept. Both levels are the **same dotted
hairline**: they are two readings on one scale and the gap is the thing to
be seen, so a difference in line style would draw a distinction where none
is meant, and what says which is which is the named triangle each of them
runs into. (The prediction's was short-dashed and the target's dotted;
that is what was changed, so do not reintroduce it.) A classifier's target
goes to the end of the axis its class wants and a regression target off
this fitted axis is pinned to the end it ran past, with the real number in the marker's
tooltip — the same rule as the bar's `barY`. The marks are **HTML beside
the plot, positioned out of flow** (`.param-marker`, `.param-target-label`),
not more SVG inside it: the plot's own units are its x axis, which is
shared with the colour bar and the sliders, so anything drawn in them
would have to come out of that axis.

**With no unit selected the panel is a single line of text** (`.panel-empty`)
naming the panel where a unit is picked. Every mark in here is about one
unit — the curves, the dots, the sliders — so a plot of the prediction
alone would be a different panel wearing this one's frame; and the sliders
go with it, because live controls for parameters nothing on screen names are
worse than none. `rowsFor([])` is what drops them, so the four listeners on
each slider go too.

## Invariants that are easy to break

- **The panel must not replace its own contents on a render.** `show()`
  puts up the grid or the empty line *only if it is not already there*,
  because `replaceChildren` detaches what it replaces even when that is the
  same element — and an `<input type="range">` taken out of the document
  mid-gesture loses the pointer the browser had captured for it. Every edit
  renders, so the unconditional version ran on every step of every drag:
  the thumb moved one step and then stopped following the pointer, and a
  press that landed off the thumb tracked only while the pointer stayed
  over the slider. Native range inputs already do the right thing — a drag
  continues until the button comes up, wherever the pointer goes — so
  nothing here reimplements dragging; the only requirement is to leave the
  element alone. For the same reason the rows are rebuilt only when the
  selected unit's parameters change, and a slider's value is not written
  back while that slider is the one being worked.
- **The parameters-to-output axis is fitted to the selected unit's sweeps,
  with 5% headroom.** It is the one axis in the app that is *not* a fixed
  scale, because a dead ReLU's sweeps move the output by almost nothing and
  a shared axis would flatten them to a line. The headroom exists for the
  case where the current output is itself the extreme of every sweep —
  common when the unit is off — which would otherwise draw the output line
  along the frame. `view/colormap.ts`'s `niceLimit` snaps its result back to
  12 significant digits because that number is printed as a tick. The
  neuron panel's activation plot is fitted the same way, for the same
  reason: its dot has to stay inside the frame as an edit moves it. The
  target marked beside that plot is the one thing on it that this axis is
  *not* fitted to — nothing guarantees a sample's target is within the
  sweeps — so it is pinned to the end it ran past rather than allowed to
  move the axis, which would make the sweeps shrink whenever a distant
  sample was probed.
