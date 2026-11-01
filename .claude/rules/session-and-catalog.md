---
paths:
  - frontend/src/main.ts
  - frontend/src/view/selector.ts
  - frontend/src/model/catalog.ts
  - frontend/tests/catalog.dom.test.ts
---

# The shell/session split, and the catalog controls

Moved out of `CLAUDE.md` so it loads only with the files it governs.

`main.ts` is in two halves, and the split is what makes a reset honest. The
**shell** is built once: the panels, the four `?` popups, the catalog
controls and the display controls. A **session** is built per checkpoint: the
explorer and the five views that read its snapshot. Changing dataset, depth,
width or activation destroys the session and mounts a new one, so parameters
cannot be carried across a change of problem or of shape (PLAN.md section 4)
— the object that held them is gone. Display preferences (the edge mode, the
sample toggle) belong to the reader, so they live in the shell and survive a
switch. So does the reader's *place* in the figure, which is not the same
thing as state the new asset disagrees with: the probe is carried over when
the dataset is unchanged, and the selected unit when the shape is unchanged
(which is exactly the activation-only switch). Both exist so that "change
one thing and look at the same place" works across a switch, and neither
carries a parameter. The new session is mounted only once its checkpoint has arrived, so a
slow fetch leaves the current figure up rather than blanking it. A discrete
slider fires an event for every stop it crosses, so several loads can be in
flight at once: `main.ts` keeps a request token and mounts only the last one
asked for. Nothing is disabled while a load runs — disabling a slider
mid-drag would break the gesture — so supersession, not a busy flag, is what
keeps two switches from fighting.

`view/selector.ts` is the catalog control. Depth and width are **discrete
sliders with labeled stops** (PLAN.md section 3), because the quantities are
ordered; dataset and activation are named rather than ordered, so they are
button groups. A slider's value is a stop *index*, never the quantity, so the
stops need be neither consecutive nor evenly spaced. Deepening gives the new
layer the width of the last one that already existed (2-4-1 becomes 2-4-4-1),
and the width control for a layer that does not exist is **disabled in
place** rather than hidden: the depth slider sits directly above that row,
and a row that reflowed on every depth change would move a control out from
under the pointer that had just used it. A disabled control shows the width
its layer *would* get, so it is a preview of the next stop up rather than a
blank or a stale number, and none of its stops is struck through — the
catalog has those widths, there is just no layer to apply them to yet.
(It was hidden until the layout churn made the case for keeping the row
fixed; do not revert that without solving the reflow.) Every stop is checked against the published catalog before it is
offered: `createCatalogIndex` (`model/catalog.ts`) enumerates the manifest,
unavailable buttons are disabled, unavailable slider stops are struck
through, and one dragged onto anyway snaps back and says why. A depth-0 entry
keys without an activation, so the activation the control still remembers
cannot make the linear model unreachable.
