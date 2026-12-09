/**
 * Parameters → output: the selected unit's parameters' effect on the
 * prediction, at once.
 *
 * One line per parameter of the selected unit — its bias and every weight
 * feeding it, and nothing else — each the output as that parameter alone is
 * swept across the parameter scale with everything else (the other
 * parameters and the probe) held.
 *
 * One of them at a time is in ink: the parameter whose slider the reader
 * has hold of, named at a dot where it actually sits. Since every curve
 * passes through the current output at its own current value, that dot is
 * always on the horizontal output line, wherever along the axis it sits.
 * The curve's slope under the dot is ∂ŷ/∂θ, and a bend is a ReLU switching
 * on or off. The rest of the unit's parameters stay as grey context: they
 * say what else belongs to this unit, and they all move when the one in
 * ink is edited, since each is drawn with the others held.
 *
 * The parameter colour scale is the x axis, and under it one slider per
 * parameter on that same axis — the bias first, then the weights in the
 * order their edges appear from top to bottom in the network diagram. The
 * plot, the colour bar and every slider share one grid column, so a dot's x
 * position and its slider's thumb are the same place.
 *
 * The background is the output scale standing up, as in the slices, so a
 * curve's height and the colour behind it are two readings of the same
 * prediction.
 *
 * Which makes this panel the network's output bar opened out: the same
 * scale, the same two marks on it — a triangle on the left at the
 * prediction, one on the right at the probed sample's target, each under
 * its own rotated name, and each with its level carried across the plot as
 * the same dotted hairline — with the width that bar does not have spent
 * on how the output moves as each of the unit's parameters is swept. The marks
 * are HTML beside the plot rather than more SVG inside it, because the
 * plot's own x axis is shared with the colour bar and the sliders below it
 * (one grid column, see `.param-editor`): anything drawn in the SVG's own
 * units would have to come out of that axis. They are positioned out of
 * flow, so the column is exactly as wide as it was.
 */

import type { ParameterCurve } from "../model/curves.js";
import {
  describeParameter,
  describeUnit,
  parameterSymbol,
  type ParameterRef,
} from "../model/types.js";
import type { Snapshot } from "../state.js";
import { gradientBar, type ColorScale } from "./colormap.js";
import { format } from "./network.js";
import {
  DEFAULT_PLOT_HEIGHT,
  observePlotBox,
  PLOT_WIDTH,
  valueDot,
} from "./plotbox.js";

const SVG = "http://www.w3.org/2000/svg";
const PLOT = { width: PLOT_WIDTH };
/**
 * How far a level's rotated name may be pulled back from an end of the
 * axis, as a fraction of the plot's height.
 *
 * A word is about this much of a plot this shape, and one centred on the
 * very top or bottom row would hang past the scale it names — which is not
 * a rare case, since a classifier's target is always at one end. The
 * marker it belongs to is never moved, so the label stays beside a mark
 * that is at the true level.
 */
const LABEL_HALF = 0.16;

export interface ParamSpaceView {
  render(snapshot: Snapshot, frame: ParamSpaceFrame): void;
  destroy(): void;
}

export interface ParamSpaceFrame {
  /** The selected unit's parameters, bias first: one curve each. */
  curves: ParameterCurve[];
  /** The parameter scale: the x axis, and the colour bar under it. */
  paramScale: ColorScale;
  /** The output scale, painted up the background. */
  outputScale: ColorScale;
  /** Half-height of the output axis, covering every curve. */
  outputLimit: number;
  /**
   * Whether the samples are on screen. The target is marked only when they
   * are *and* the probe is on one of them — both conditions the reader can
   * see — exactly as the network panel's output bar does it.
   */
  showSamples: boolean;
  /**
   * The parameter being worked, as the shell holds it: the one curve drawn
   * in ink, with a dot and its name. Null is the resting state.
   */
  active: ParameterRef | null;
}

export interface ParamSpaceOptions {
  container: HTMLElement;
  /**
   * Where this panel's explanation is written. Owned by the caller, not
   * created here: it lives in the panel's `?` popup, which outlives any one
   * checkpoint's view (see `view/help.ts`).
   */
  legend: HTMLElement;
  /**
   * What the vertical axis is: `ŷ` for a regression, `z` for a classifier,
   * whose output is a logit rather than a prediction of the target.
   */
  outputName: string;
  onEdit: (ref: ParameterRef, value: number) => void;
  /**
   * Which parameter the reader has hold of, as it changes.
   *
   * The sliders live here but the answer is not this panel's alone: the
   * loss panel inks the same parameter from the same gesture. So the
   * shell owns it — this reports, and the value comes back in the frame —
   * rather than each panel keeping its own idea of what is being worked.
   */
  onActive: (ref: ParameterRef | null) => void;
}

/** One parameter's row of controls, reused across renders while it lasts. */
interface SliderRow {
  ref: ParameterRef;
  /** `describeParameter(ref)`, which is how a row is named everywhere. */
  key: string;
  name: HTMLElement;
  slider: HTMLInputElement;
  readout: HTMLElement;
}

export function createParamSpaceView(options: ParamSpaceOptions): ParamSpaceView {
  const { container, legend, outputName, onEdit, onActive } = options;

  // One grid, so the plot, the colour bar and every slider span the same
  // column: the axis is shared, not merely similar.
  const grid = document.createElement("div");
  grid.className = "param-editor";
  // The panel's body, this div and the grid are one flex chain, so the
  // figure can take the height the rows below it leave (see styles.css).
  container.classList.add("param-host");

  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("class", "param-plot");
  svg.setAttribute("role", "img");

  /** How tall to draw, in plot units: the shape of the box CSS gave us. */
  let height = DEFAULT_PLOT_HEIGHT;
  /** The last thing drawn, so a change of box can be redrawn at once. */
  let last: { snapshot: Snapshot; frame: ParamSpaceFrame } | null = null;

  // The plot and the two marks that flank it. The marks are positioned
  // against this wrapper and overhang it, so the plot keeps the whole grid
  // column and the axis stays shared with the bar and the sliders.
  const figure = document.createElement("div");
  figure.className = "param-figure";
  const unobserve = observePlotBox(figure, (next) => {
    if (next === height) return;
    height = next;
    if (last) render(last.snapshot, last.frame);
  });
  const predictionMark = marker("is-prediction");
  const targetMark = marker("is-target");
  // Each triangle says what its level is, as the output bar's "target"
  // does: two marks on one scale need telling apart, and the name beside
  // the left one is what makes the right one read as the other of a pair.
  // The word, not the symbol: it pairs with "target" on the other side,
  // and the symbol with its value is already printed inside the plot.
  const outputLabel = levelLabel("is-output", "output");
  const targetLabel = levelLabel("is-target", "target");
  targetLabel.hidden = true;
  figure.append(svg, predictionMark, targetMark, outputLabel, targetLabel);

  /**
   * Every parameter's value, on one line under the sliders.
   *
   * Not a column beside them: a column there sits between the plot and
   * the panel's edge, which made the right margin twice the left and the
   * plot narrower than the loss panel's. Down here it costs no width.
   */
  const values = document.createElement("div");
  values.className = "param-values";

  const bar = document.createElement("div");
  bar.className = "param-axis";
  bar.setAttribute("role", "img");
  const low = document.createElement("span");
  const high = document.createElement("span");
  const name = document.createElement("span");
  name.className = "param-axis-name";
  bar.append(low, name, high);

  /**
   * What the panel is while nothing is selected.
   *
   * Every mark in here is about one unit -- the curves, the dots, the
   * sliders -- so with no unit there is nothing to draw and a plot of the
   * prediction alone would be a different panel wearing this one's frame.
   * The line says where the selection is made, since the panel it names is
   * the only way to fill this one.
   */
  const empty = document.createElement("p");
  empty.className = "panel-empty";
  empty.textContent =
    "No unit selected. Click a node, or any edge into it, in the Network " +
    "panel: this panel then sweeps that unit's parameters, one curve each.";

  container.replaceChildren(empty);

  /**
   * Rebuilt only when the selected unit's parameters change, so dragging a
   * thumb never replaces the element under the pointer.
   */
  let rows: SliderRow[] = [];

  /**
   * Which slider the pointer is holding, and which one has the keyboard,
   * as `describeParameter` keys. The parameter being worked is the first
   * of the two that is set, and it is **reported, not kept**: the shell
   * holds it and hands it back in the frame, because the loss panel inks
   * the same parameter from the same gesture.
   *
   * Two sources because neither alone covers both input methods. A pointer
   * press is not the same thing as focus — Safari does not focus a range
   * input when it is clicked, so focus alone would never light up there —
   * and a keyboard user never presses a pointer at all, so the press alone
   * would leave the arrow keys moving an unnamed grey line.
   */
  let held: string | null = null;
  let focused: string | null = null;
  /** What was last reported, so a gesture that changes nothing is silent. */
  let reported: string | null = null;

  /**
   * Report the parameter being worked — and **never report letting go**.
   *
   * Releasing a slider, or clicking STEP or a learning-rate radio, blurs
   * it; the reader is still working that parameter and both plots should
   * still say which one it is. So the mark is sticky: it moves when
   * another parameter is picked up and is dropped only by the shell, when
   * the selected unit changes and these parameters no longer exist.
   */
  function refresh(): void {
    const next = held ?? focused;
    if (next === null || next === reported) return;
    reported = next;
    onActive(rows.find((row) => row.key === next)?.ref ?? null);
  }

  /** The row an event came from, so one listener serves every slider. */
  function rowOf(target: EventTarget | null): SliderRow | undefined {
    return rows.find((candidate) => candidate.slider === target);
  }

  function onInput(event: Event): void {
    const row = rowOf(event.currentTarget);
    if (!row) return;
    const next = Number(row.slider.value);
    if (Number.isFinite(next)) onEdit(row.ref, next);
  }

  /**
   * A press picks the parameter up and holds it until the button comes up
   * anywhere, which is where the browser's own drag ends too: the release
   * is listened for on the document because it is allowed to happen far
   * outside the slider.
   */
  function onPointerDown(event: Event): void {
    const row = rowOf(event.currentTarget);
    if (!row) return;
    held = row.key;
    document.addEventListener("pointerup", onPointerUp, { once: true });
    document.addEventListener("pointercancel", onPointerUp, { once: true });
    refresh();
  }

  function onPointerUp(): void {
    held = null;
    refresh();
  }

  function onFocus(event: Event): void {
    focused = rowOf(event.currentTarget)?.key ?? null;
    refresh();
  }

  function onBlur(event: Event): void {
    const row = rowOf(event.currentTarget);
    if (row && focused === row.key) focused = null;
    refresh();
  }

  const LISTENERS: [string, (event: Event) => void][] = [
    ["input", onInput],
    ["pointerdown", onPointerDown],
    ["focus", onFocus],
    ["blur", onBlur],
  ];

  function rowsFor(refs: ParameterRef[]): SliderRow[] {
    const wanted = refs.map(describeParameter).join("|");
    if (rows.map((row) => row.key).join("|") === wanted) return rows;
    // A different unit's parameters: whatever was being worked is gone,
    // so the next press on any of these rows is news again.
    held = null;
    focused = null;
    reported = null;
    for (const row of rows) {
      for (const [type, handler] of LISTENERS) {
        row.slider.removeEventListener(type, handler);
      }
    }
    rows = refs.map((ref) => {
      const key = describeParameter(ref);
      const label = document.createElement("span");
      label.className = "param-row-name";
      label.textContent = parameterSymbol(ref);
      label.title = key;

      const slider = document.createElement("input");
      slider.type = "range";
      slider.className = "param-slider";
      slider.dataset.param = key;
      for (const [type, handler] of LISTENERS) {
        slider.addEventListener(type, handler);
      }

      const readout = document.createElement("span");
      readout.className = "param-row-value";

      return { ref, key, name: label, slider, readout };
    });
    // Placed by hand, row by row. The figure and the bar are pinned to
    // the middle column, which leaves empty cells beside them that
    // auto-placed names and sliders drop into -- a row name floating
    // halfway up the plot is what that looks like.
    rows.forEach((row, index) => {
      const line = String(3 + index);
      row.name.style.gridRow = line;
      row.slider.style.gridRow = line;
    });
    values.style.gridRow = String(3 + rows.length);
    grid.replaceChildren(
      figure,
      bar,
      ...rows.flatMap((row) => [row.name, row.slider]),
      values,
    );
    values.replaceChildren(...rows.map((row) => row.readout));
    return rows;
  }

  function render(snapshot: Snapshot, frame: ParamSpaceFrame): void {
    last = { snapshot, frame };
    svg.setAttribute("viewBox", `0 0 ${PLOT.width} ${height}`);
    const { curves, paramScale: scale, outputScale, outputLimit, showSamples } = frame;
    const active = frame.active === null ? null : describeParameter(frame.active);
    const selection = snapshot.selection;

    if (selection === null) {
      // The sliders go with the unit they edited: leaving them behind
      // would leave live controls for parameters nothing on screen names.
      rowsFor([]);
      show(empty);
      legend.textContent =
        "One curve per parameter of the selected unit, and one slider each " +
        "— so this panel is empty until a unit is selected. Click a node, " +
        "or any edge into it, in the Network panel.";
      return;
    }
    show(grid);

    // The background is the output scale over the axis this plot actually
    // spans, which is taller than that scale's own limit; values past it
    // saturate, exactly as they do on a node.
    svg.style.backgroundImage = gradientBar(outputScale, -outputLimit, outputLimit, "to top");

    const toX = (value: number) => ((value + scale.limit) / (2 * scale.limit)) * PLOT.width;
    const toY = (value: number) =>
      height / 2 - (Math.max(-1, Math.min(1, value / outputLimit)) * height) / 2;

    const marks: SVGElement[] = [];
    const zero = toX(0);
    marks.push(line(zero, 0, zero, height, "param-zero"));

    // The current output: every dot sits on it, which is the panel's one
    // structural claim and the quickest way to see a bug here. A hairline,
    // because the triangle beside it is what points the level out; the
    // line only has to join the dots to it.
    const level = toY(snapshot.trace.output);
    marks.push(line(0, level, PLOT.width, level, "output-level"));

    /**
     * The probed sample's target, where there is one to mark.
     *
     * Only with the samples shown and the probe on one of them: a free
     * probe has a target on a generator with an analytic one, but marking
     * it would put a level on the plot with nothing on screen to say where
     * it came from. A classifier's target is a class label rather than a
     * value on the logit axis, so it goes to the end of the axis its class
     * wants — the same thing the map and the output bar do with it — and a
     * regression target that is off this fitted axis is pinned to the end
     * it ran past, with the real number in the marker's own tooltip.
     */
    const marked =
      showSamples && snapshot.probe.kind === "sample" && snapshot.target !== null
        ? snapshot.target
        : null;
    const isClassifier = snapshot.probability !== null;
    const targetLevel =
      marked === null
        ? null
        : toY(isClassifier ? (marked > 0.5 ? outputLimit : -outputLimit) : marked);
    if (targetLevel !== null) {
      marks.push(line(0, targetLevel, PLOT.width, targetLevel, "target-level"));
    }

    /**
     * The one curve the reader is working, if any.
     *
     * Only that one is in ink, and only that one carries a dot and its
     * name: with every curve named at once the plot was a thicket of
     * symbols around the output line, and the question being asked is
     * always about a single parameter — the one whose slider is under the
     * hand. The others stay as grey context, which is what says they
     * belong to the same unit and move when this one does.
     */
    const current = curves.find((curve) => describeParameter(curve.ref) === active) ?? null;

    const draw = (curve: ParameterCurve, isCurrent: boolean): void => {
      const points = curve.values
        .map((value, index) => `${toX(value).toFixed(2)},${toY(curve.outputs[index]).toFixed(2)}`)
        .join(" ");
      const polyline = document.createElementNS(SVG, "polyline");
      polyline.setAttribute("points", points);
      polyline.setAttribute("class", isCurrent ? "param-curve is-current" : "param-curve");
      polyline.setAttribute("data-param", describeParameter(curve.ref));
      const title = document.createElementNS(SVG, "title");
      title.textContent = `${describeParameter(curve.ref)} swept`;
      polyline.append(title);
      marks.push(polyline);
    };

    // The grey ones first and the one in ink over them, so the curve being
    // read is never crossed out by its own siblings.
    for (const curve of curves) {
      if (curve !== current) draw(curve, false);
    }
    // Each idle parameter marked at its own current value, hollow. Every
    // curve passes through the current output there, so these all land on
    // the dotted output line and it reads as a row of current values, at
    // the same x as each parameter's slider below it.
    for (const curve of curves) {
      if (curve !== current) {
        marks.push(
          valueDot(
            toX(curve.current),
            toY(curve.output),
            describeParameter(curve.ref),
            false,
          ),
        );
      }
    }
    if (current) {
      draw(current, true);
      marks.push(
        valueDot(
          toX(current.current),
          toY(current.output),
          describeParameter(current.ref),
          true,
        ),
      );
    }
    // The output line can sit anywhere, including hard against an edge, so
    // the symbols take the roomier side of it and the ŷ label the other.
    const roomAbove = level > height / 2;
    // Clear of the two value ticks, which own the left edge of the top and
    // bottom rows: a symbol for a parameter sitting at the end of the axis
    // would otherwise be drawn straight through one.
    const symbolY = clamp(roomAbove ? level - 7 : level + 14, 20, height - 14);
    const labelY = clamp(roomAbove ? level + 14 : level - 6, 10, height - 4);

    if (current) {
      // Beside the dot, which is on the output line, so the symbol sits at
      // its own parameter's value along the axis — pulled in from the ends,
      // where a parameter at the limit would otherwise be half cut off.
      const symbol = document.createElementNS(SVG, "text");
      symbol.setAttribute("x", clamp(toX(current.current), 9, PLOT.width - 9).toFixed(2));
      symbol.setAttribute("y", symbolY.toFixed(2));
      symbol.setAttribute("text-anchor", "middle");
      symbol.setAttribute("class", "param-symbol");
      symbol.setAttribute("data-param", describeParameter(current.ref));
      symbol.textContent = parameterSymbol(current.ref);
      marks.push(symbol);
    }

    for (const value of [outputLimit, -outputLimit]) {
      const tick = document.createElementNS(SVG, "text");
      tick.setAttribute("x", "3");
      tick.setAttribute("y", String(toY(value) + (value > 0 ? 9 : -3)));
      tick.setAttribute("class", "slice-tick");
      tick.textContent = value > 0 ? `+${value}` : String(value);
      marks.push(tick);
    }
    // Opposite the symbols, so a parameter sitting near the end of the axis
    // cannot collide with this.
    const label = document.createElementNS(SVG, "text");
    label.setAttribute("x", String(PLOT.width - 3));
    label.setAttribute("y", labelY.toFixed(2));
    label.setAttribute("text-anchor", "end");
    label.setAttribute("class", "slice-tick");
    label.textContent = `${outputName} = ${format(snapshot.trace.output)}`;
    marks.push(label);

    svg.replaceChildren(...marks);
    svg.setAttribute(
      "aria-label",
      `${curves.length} parameters of ${describeUnit(selection)} swept ` +
        `one at a time; every curve passes through ${outputName} = ` +
        `${format(snapshot.trace.output)} at its current value.` +
        (current === null
          ? ""
          : ` ${parameterSymbol(current.ref)} is the one being edited, ` +
            `now ${format(current.current)}.`) +
        (marked === null
          ? ""
          : ` The probed sample's target is ${format(marked)}` +
            `${isClassifier ? ", marked at the end of the axis" : ""}.`),
    );

    // The two marks beside the plot, each on its own level. Percentages of
    // the plot's height, so they follow it as the panel is resized without
    // anything being measured.
    place(predictionMark, level, height);
    // Pulled back from the ends, like the target's: the word is longer
    // than the triangle it names, and the triangle is not moved.
    place(outputLabel, clampLabel(level, height), height);
    predictionMark.title = `${outputName} = ${format(snapshot.trace.output)}`;
    targetMark.hidden = targetLevel === null;
    targetLabel.hidden = targetLevel === null;
    if (targetLevel !== null && marked !== null) {
      place(targetMark, targetLevel, height);
      // Pulled back from the ends, where the word would otherwise hang
      // past the axis it names; its marker stays where it belongs.
      place(targetLabel, clampLabel(targetLevel, height), height);
      targetMark.title = isClassifier
        ? `target class ${format(marked)}`
        : `target ${format(marked)}`;
    }

    bar.style.backgroundImage = gradientBar(scale, -scale.limit, scale.limit, "to right");
    bar.setAttribute("aria-label", `parameter value, from −${scale.limit} to ${scale.limit}`);
    low.textContent = `−${scale.limit}`;
    high.textContent = `+${scale.limit}`;
    name.textContent = "parameter value";

    for (const row of rowsFor(curves.map((curve) => curve.ref))) {
      const curve = curves.find((candidate) => describeParameter(candidate.ref) === row.key);
      row.slider.min = String(-scale.limit);
      row.slider.max = String(scale.limit);
      row.slider.step = String(scale.limit / 500);
      row.slider.setAttribute("aria-label", `value of ${row.key}`);
      if (!curve) continue;
      // Not into the slider being worked: writing the value back
      // mid-gesture fights the thumb, and the value came from there in the
      // first place. `held` as well as the focus test, since a pointer
      // press is not focus everywhere (see above).
      if (held !== row.key && document.activeElement !== row.slider) {
        row.slider.value = String(curve.current);
      }
      // Named, since the readouts are a line of their own now rather than
      // a cell beside the slider they belong to.
      row.readout.textContent = `${parameterSymbol(row.ref)} = ${format(curve.current)}`;
    }

    legend.textContent =
      `Each line is one parameter of ${describeUnit(selection)} — its ` +
      `bias b and the weights wᵢ feeding it — swept across the scale above, ` +
      `everything else held. Take hold of a slider and its own curve goes ` +
      `black and is named at its dot, so the line you are moving along is ` +
      `the only one being claimed; the grey curves move too, since each is ` +
      `drawn with the others held. Select another node or edge to change ` +
      `units. This is the network panel's output bar opened out: the ` +
      `triangle on the left, and the level it points at, are ${outputName} ` +
      `now` +
      (marked === null
        ? `, and with the samples shown, probing one marks its target on ` +
          `the right as well.`
        : `, the triangle on the right is the probed sample's target, and ` +
          `the gap between the two levels is what the loss is made of.`);
  }

  return {
    render,
    destroy() {
      document.removeEventListener("pointerup", onPointerUp);
      document.removeEventListener("pointercancel", onPointerUp);
      for (const row of rows) {
        for (const [type, handler] of LISTENERS) {
          row.slider.removeEventListener(type, handler);
        }
      }
      rows = [];
      last = null;
      unobserve();
      container.replaceChildren();
    },
  };

  /**
   * Put one of the panel's two faces up, and **only if it is not already
   * there**.
   *
   * `replaceChildren` detaches what it replaces even when that is the same
   * element, and an `<input type="range">` taken out of the document in
   * mid-gesture loses the pointer the browser had captured for it: the
   * thumb then stopped following the pointer after the first step, and a
   * press that landed off the thumb tracked only while the pointer stayed
   * over the slider. Every edit renders, so this ran on every step of every
   * drag. Do not go back to replacing unconditionally.
   */
  function show(face: HTMLElement): void {
    if (face.parentNode !== container) container.replaceChildren(face);
  }
}

function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value));
}

/**
 * A level's name, rotated beside its triangle and kept clear of the ends.
 *
 * `vertical-rl` rather than a rotation, so the box it takes is the narrow
 * one and the column it hangs into is not widened by it (see styles.css).
 */
function levelLabel(className: string, text: string): HTMLElement {
  const node = document.createElement("span");
  node.className = `param-level-label ${className}`;
  node.textContent = text;
  return node;
}

/** Where a level's label may sit: its own level, held off either end. */
function clampLabel(y: number, height: number): number {
  return clamp(y, LABEL_HALF * height, (1 - LABEL_HALF) * height);
}

/** One of the triangles flanking the plot: ink, and a tooltip of its own. */
function marker(className: string): HTMLElement {
  const node = document.createElement("span");
  node.className = `param-marker ${className}`;
  node.setAttribute("aria-hidden", "true");
  return node;
}

/** Put a mark at a level of the plot, in the plot's own units. */
function place(node: HTMLElement, y: number, height: number): void {
  node.style.top = `${((y / height) * 100).toFixed(3)}%`;
}

function line(x1: number, y1: number, x2: number, y2: number, className: string): SVGElement {
  const node = document.createElementNS(SVG, "line");
  node.setAttribute("x1", x1.toFixed(2));
  node.setAttribute("y1", y1.toFixed(2));
  node.setAttribute("x2", x2.toFixed(2));
  node.setAttribute("y2", y2.toFixed(2));
  node.setAttribute("class", className);
  return node;
}
