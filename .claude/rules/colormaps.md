---
paths:
  - frontend/src/view/colormap.ts
  - frontend/src/view/*.ts
  - frontend/tests/colormap.test.ts
---

# The two colour maps, and what a classifier changes

Moved out of `CLAUDE.md` so it loads only with the files it governs.

## Invariants that are easy to break

- **Two colour maps, one per family of quantity.** `view/colormap.ts` owns
  them: **param** (magenta/green) for weights and biases — every edge, and
  every unit, filled by its bias while its number stays
  the activation; **output** (red/blue) for the prediction — the surface, the
  slice backgrounds, the samples, the scale in the network panel's gutter and
  the background of the parameters-to-output plot. A single map across every quantity made each
  panel look like the others and invited comparisons between unrelated
  numbers, so do not re-merge them. The inputs had a third map and no longer
  do: their axes carry their numbers, so input nodes are left unfilled and
  the two axes are plain label strips. Do not add it back without a use.
  **Every colour in the network panel that stands for a number is a
  parameter colour**, the output node included: it is a unit, so it wears its bias like the rest. Its fill
  was the prediction once, which made the last node of the diagram the one
  place where a colour was not a parameter — the `Parameters` box governed a
  colour that was not one, and a reader had to be told that the final node's
  magenta meant something else entirely. ŷ is the number printed on that
  node, and the scale in the gutter beside it; that gutter is the only
  output-family colour in the panel, which is what keeps the split legible.
  Do not put the prediction back on the node.
  The third colour in that panel, the selection's amber glow
  (`--highlight`), is deliberately on **neither** map: it points at a unit
  rather than reporting a number, so it must not be mistakable for one.
  That is the whole reason the hue was chosen — clear of magenta/green and
  of red/blue — and it is why the same amber does the same job in the
  tensor panel's band and on the loss panel's tangent. Anything else that
  marks rather than measures belongs on it too; anything that *is* a
  number does not.
  Within a family a colour means one number: the surface under the probe,
  the slice backgrounds and the gutter scale are the same red/blue at the
  same ŷ. Each limit is a function of the parameters and
  the dataset alone, never of the probe, or dragging the probe would recolour
  the panel under it. The **output** limit is narrower than that, and
  `outputLimit` (`view/colormap.ts`) is the only place it is decided: for a
  regression it is `dataset.targetRange`, the range of the targets and
  nothing else, so it does not move when the parameters do and the colour
  under the probe means the same number either side of an edit. That range
  is the **generator's**, declared in `datasets.py` and published with every
  checkpoint, not the drawn samples': both generators top out at |y| = 1 by
  construction — the tilted plane's coefficients were chosen for it (see
  README's deviations) — but 400 uniform draws do not land on the corner
  where the plane peaks, so a scale fitted to the sample would end at 0.91
  instead of 1 and would move with the sampling seed. The pipeline is the
  only thing that can know the range (it has the formula *and* can search
  the domain), which is why this is an asset field rather than a browser
  computation. Where a generator declares no range, the limit falls back to
  `snugLimit(dataset.samples.y)`, the drawn targets being the only range
  there is; `snugLimit` rather than `niceLimit` because a limit that cannot
  shift underfoot does not need a round ladder to hold it still, and the
  ladder would spend most of the scale — the tilted plane's targets used to
  reach 1.07, which the ladder rounded to 1.5, leaving even its most
  extreme sample at 71% of its colour and nothing on that map ever fully
  red or blue. The consequence is deliberate — a prediction outside the
  targets' range saturates, and `Randomize all` paints the whole map at one
  end of the scale, which is the honest reading of a model nowhere near its
  data. Do not put `surface.extent` back into it. A classifier has no such
  range (0 and 1 are class labels, not logits, and the surface is a logit),
  so there the limit *is* the surface's extent and its samples are drawn at
  the ends of that scale rather than at values on it. Zero is the neutral surface colour: do not reintroduce a
  brightness floor to make small values visible, because it moves zero off
  neutral. Edge widths carry that floor instead.

**A classifier's output is a logit, and the panels say so.** Two of the four
datasets are classifiers, so this is not a hypothetical: the logit is what
the parameters produce and what every plot draws (PLAN.md section 3), so
the sweeps panels name their axis `z` rather than `ŷ` and print `z = …`.
**The numeric readouts that said the rest of it in words are gone**:
`logit z`, `probability p`, `class y` and the `∂p/∂x` / `∂z/∂x` pair lived
in "Prediction and loss", which the user replaced with "Parameters → loss",
and sigmoid is now applied nowhere for display. That is a deviation from
PLAN.md section 3, recorded in README; if a probability readout comes back,
that section is the contract it has to meet.

The output colour scale stays the diverging one centred on zero, which is exactly right here: z = 0 is p = 0.5, so the
neutral band in the map *is* the decision boundary. The one thing that
cannot stay on the logit axis is the target — 0 and 1 are class labels, not
logits — so a classifier's targets are left out of the scale's limit and a
sample is drawn at the end of the scale its class wants. A sample over a
neutral background is then one the model is unsure about. An explicit dashed
p = 0.5 contour (PLAN.md section 4) is still unimplemented; the neutral band
stands in for it.
