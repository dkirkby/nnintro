/**
 * Parameters → loss: the objective the training is actually about, cut
 * along each axis of the selected unit.
 *
 * One line per parameter of that unit, as in "Parameters → output" and
 * read the same way — the x axis is the parameter scale, the curve is what
 * the **mean training loss** would be if that one parameter were different
 * and everything else held. The probe plays no part here: this is the loss
 * over a split, not the loss at one point, which is what makes it the
 * surface a gradient step descends.
 *
 * One curve at a time is in ink, and it is the same one the sweeps panel
 * inks: the parameter whose slider is under the hand, reported by that
 * panel and held by the shell. That curve gets a dot at its current value,
 * its name, and — the thing this panel adds — a short **tangent** through
 * the dot whose slope is ∂L/∂θ. The tangent is the gradient made visible:
 * it is the same number the STEP button descends, so a reader can see
 * which way the step will go and roughly how far before taking it.
 *
 * The axis is **linear and starts at zero**, with no option to make it
 * logarithmic. The tangent is the whole point of the panel, and a straight
 * line drawn on a log axis is no longer the derivative of anything: the
 * slope a reader measures off the plot has to be the slope the gradient
 * claims. Zero at the bottom because a loss is a distance from zero and
 * "how much is left" is a reading worth having.
 *
 * STEP takes one full-batch gradient-descent step on the training split at
 * the chosen η, moving every parameter of the network, not just the
 * selected unit's. The sweeps and the whole figure move with it.
 */

import type { LossCurve } from "../model/curves.js";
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
  DOT_RADIUS,
  observePlotBox,
  PLOT_WIDTH,
  valueDot,
} from "./plotbox.js";

const SVG = "http://www.w3.org/2000/svg";
const PLOT = { width: PLOT_WIDTH };

/**
 * How far above the frame's foot a loss of zero is drawn, in plot units.
 *
 * The axis starts at zero and a well-fitted model sits *at* zero, so the
 * dot would be drawn centred on the bottom edge and half of it clipped
 * away. The floor is lifted by a dot's radius and its outline instead, so
 * the zero line is still the zero line and the dot on it is whole.
 */
const ZERO_FLOOR = DOT_RADIUS + 1.5;

/**
 * Half the tangent's drawn length, in plot units -- along the segment
 * itself, not along either axis.
 *
 * Long enough to read a slope off and short enough to stay a local claim:
 * a tangent drawn right across the plot would look like a second curve,
 * and the approximation it stands for is only good near the dot. The plot
 * scales uniformly (see view/plotbox.ts), so a fixed length here is a
 * fixed length on screen, the same for every parameter, every slope and
 * every axis the sweeps happen to fit.
 */
const TANGENT_HALF = 21;

export interface ParamLossView {
  render(snapshot: Snapshot, frame: ParamLossFrame): void;
  destroy(): void;
}

export interface ParamLossFrame {
  /** The selected unit's parameters, bias first; empty with no selection. */
  curves: LossCurve[];
  /** The parameter scale: the x axis, and the colour bar under it. */
  paramScale: ColorScale;
  /**
   * The parameter being worked, as the sweeps panel reports it: the one
   * curve in ink, and the only one with a tangent.
   */
  active: ParameterRef | null;
  /** ∂L/∂θ for that parameter, from the gradient of the mean train loss. */
  slope: number | null;
  /** The learning rate now chosen, which must be one of `rates`. */
  eta: number;
}

export interface ParamLossOptions {
  container: HTMLElement;
  /** Written by this view, displayed in the panel's `?` popup. */
  legend: HTMLElement;
  /** The three stops of the learning-rate control, smallest first. */
  rates: number[];
  onStep: (eta: number) => void;
  onLearningRate: (eta: number) => void;
}

export function createParamLossView(options: ParamLossOptions): ParamLossView {
  const { container, legend, rates, onStep, onLearningRate } = options;

  const wrap = document.createElement("div");
  wrap.className = "loss-editor";
  // The panel's body, this div and the grid are one flex chain, so the
  // figure can take the height the rows below it leave (see styles.css).
  container.classList.add("param-host");

  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("class", "param-plot loss-plot");
  svg.setAttribute("role", "img");

  /** How tall to draw, in plot units: the shape of the box CSS gave us. */
  let height = DEFAULT_PLOT_HEIGHT;
  /** The last thing drawn, so a change of box can be redrawn at once. */
  let last: { snapshot: Snapshot; frame: ParamLossFrame } | null = null;

  const bar = document.createElement("div");
  bar.className = "param-axis";
  bar.setAttribute("role", "img");
  const low = document.createElement("span");
  const high = document.createElement("span");
  const axisName = document.createElement("span");
  axisName.className = "param-axis-name";
  axisName.textContent = "parameter value";
  bar.append(low, axisName, high);

  /**
   * What the plot is while nothing is selected.
   *
   * Every curve here is one parameter of one unit, so with no unit there
   * is nothing to cut the loss surface along. The controls below stay: a
   * gradient step is about the whole network and has nothing to do with
   * what happens to be selected.
   */
  const empty = document.createElement("p");
  empty.className = "panel-empty";
  empty.textContent =
    "No unit selected. Click a node, or any edge into it, in the Network " +
    "panel: this panel then cuts the training loss along that unit's " +
    "parameters. STEP works either way.";

  const figure = document.createElement("div");
  figure.className = "loss-figure";
  const unobserve = observePlotBox(figure, (next) => {
    if (next === height) return;
    height = next;
    if (last) render(last.snapshot, last.frame);
  });

  // The controls, which are about the whole network and are therefore
  // always live: a step moves every parameter, selected or not.
  const controls = document.createElement("div");
  controls.className = "loss-controls";
  // Row 3, under the figure and the colour bar: the grid places by hand,
  // since the two above it are pinned to the middle column.
  controls.style.gridRow = "3";

  const step = document.createElement("button");
  step.type = "button";
  step.className = "step-button";
  step.textContent = "STEP";
  step.title = "One gradient-descent step on the training split";

  const rateGroup = document.createElement("div");
  rateGroup.className = "rate-group";
  rateGroup.setAttribute("role", "radiogroup");
  rateGroup.setAttribute("aria-label", "Learning rate");
  const rateLabel = document.createElement("span");
  rateLabel.className = "rate-label";
  rateLabel.textContent = "Learning rate η";
  rateGroup.append(rateLabel);

  // Smallest to largest, named by size rather than by number: the number
  // is on the control as its own label, and "small, medium, large" is the
  // comparison a reader is actually making between the three.
  const NAMES = ["small", "medium", "large"];
  const radios = rates.map((rate, index) => {
    const label = document.createElement("label");
    label.className = "rate-stop";
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "learning-rate";
    input.value = String(rate);
    input.addEventListener("change", () => {
      if (input.checked) onLearningRate(rate);
    });
    const text = document.createElement("span");
    text.textContent = `${NAMES[index] ?? String(index)} (${rate})`;
    label.append(input, text);
    rateGroup.append(label);
    return { rate, input };
  });

  controls.append(step, rateGroup);
  // The bar is a row of the grid, not a child of the figure: the plot
  // fills the figure out of flow (see styles.css), so anything else in
  // there would be drawn underneath it.
  bar.style.gridRow = "2";
  wrap.append(figure, bar, controls);
  container.replaceChildren(wrap);

  let eta = rates[0];
  step.addEventListener("click", onStepClick);
  function onStepClick(): void {
    onStep(eta);
  }

  function render(snapshot: Snapshot, frame: ParamLossFrame): void {
    last = { snapshot, frame };
    svg.setAttribute("viewBox", `0 0 ${PLOT.width} ${height}`);
    const { curves, paramScale: scale } = frame;
    eta = frame.eta;
    for (const radio of radios) radio.input.checked = radio.rate === frame.eta;

    const selection = snapshot.selection;
    if (selection === null || curves.length === 0) {
      if (empty.parentNode !== figure) figure.replaceChildren(empty);
      // No plot, so no axis for one: the colour bar IS the plot's x axis.
      bar.hidden = true;
      legend.textContent =
        "The training loss as one parameter of the selected unit is swept, " +
        "one curve each — so this panel's plot is empty until a unit is " +
        "selected. STEP takes one gradient-descent step on the whole " +
        "network at the chosen learning rate, selection or no selection.";
      stepLabel(snapshot);
      return;
    }
    if (svg.parentNode !== figure) figure.replaceChildren(svg);
    bar.hidden = false;

    const active = frame.active === null ? null : describeParameter(frame.active);
    const current = curves.find((curve) => describeParameter(curve.ref) === active) ?? null;

    // Fitted to the sweeps with 5% headroom, like the sweeps panel's own
    // axis and for the same reason: a well-fitted model's loss moves by
    // very little, and a fixed scale would flatten every bowl to a line.
    // Non-finite values are left out of the fit rather than allowed to
    // take the axis to infinity; they are dropped from the curves too.
    const limit = niceTop(curves);

    const toX = (value: number) => ((value + scale.limit) / (2 * scale.limit)) * PLOT.width;
    // Zero sits a dot's radius above the foot of the frame, so a model
    // that fits exactly still has a whole dot on the line.
    const floor = height - ZERO_FLOOR;
    const toY = (value: number) => floor - Math.max(0, Math.min(1, value / limit)) * floor;

    const marks: SVGElement[] = [];
    const zero = toX(0);
    marks.push(line(zero, 0, zero, height, "param-zero"));

    // The loss as it stands. Every curve passes through it at its own
    // current value, so each dot would land on this line — the same
    // structural claim the sweeps panel makes, and the same dotted
    // hairline, because it is the same kind of statement.
    const level = Number.isFinite(curves[0].loss) ? toY(curves[0].loss) : null;
    if (level !== null) marks.push(line(0, level, PLOT.width, level, "loss-level"));

    const draw = (curve: LossCurve, isCurrent: boolean): void => {
      const points = curve.values
        .map((value, index) => [value, curve.losses[index]] as const)
        .filter(([, loss]) => Number.isFinite(loss))
        .map(([value, loss]) => `${toX(value).toFixed(2)},${toY(loss).toFixed(2)}`)
        .join(" ");
      if (!points) return;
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
    for (const curve of curves) if (curve !== current) draw(curve, false);
    // Each idle parameter marked at its own current value, hollow. Every
    // curve passes through the current loss there, so these all land on
    // the dotted level line and it reads as a row of current values, at
    // the same x as each parameter's slider in the sweeps panel.
    for (const curve of curves) {
      if (curve !== current && Number.isFinite(curve.loss)) {
        marks.push(valueDot(toX(curve.current), toY(curve.loss), describeParameter(curve.ref), false));
      }
    }
    if (current) draw(current, true);

    // The tangent, under the dot that anchors it: ∂L/∂θ drawn at the one
    // place it is a true statement about the curve. ∂L/∂θ is in loss per
    // parameter unit; what is drawn is in plot units, and the two axes
    // are scaled by quite different amounts, so the slope is converted
    // once here rather than by mapping two data points through toX/toY.
    // The y term is negative because the axis points up and y points down.
    if (current && frame.slope !== null && Number.isFinite(frame.slope) && level !== null) {
      const perParameter = PLOT.width / (2 * scale.limit);
      const perLoss = floor / limit;
      const segment = tangent(
        toX(current.current),
        toY(current.loss),
        (-frame.slope * perLoss) / perParameter,
      );
      if (segment) {
        marks.push(line(segment.x0, segment.y0, segment.x1, segment.y1, "loss-tangent"));
      }
    }

    if (current && Number.isFinite(current.loss)) {
      marks.push(valueDot(toX(current.current), toY(current.loss), describeParameter(current.ref), true));

      // Above the dot where there is room under it, below where there is
      // not: the loss line can sit hard against either edge of the frame.
      const roomAbove = toY(current.loss) > height / 2;
      const symbol = document.createElementNS(SVG, "text");
      symbol.setAttribute("x", clamp(toX(current.current), 9, PLOT.width - 9).toFixed(2));
      symbol.setAttribute(
        "y",
        clamp(roomAbove ? toY(current.loss) - 7 : toY(current.loss) + 14, 20, height - 4)
          .toFixed(2),
      );
      symbol.setAttribute("text-anchor", "middle");
      symbol.setAttribute("class", "param-symbol");
      symbol.setAttribute("data-param", describeParameter(current.ref));
      symbol.textContent = parameterSymbol(current.ref);
      marks.push(symbol);
    }

    // The axis: zero at the foot and the fitted top, both printed, because
    // this scale is fitted to the sweeps and moves when they do.
    const top = document.createElementNS(SVG, "text");
    top.setAttribute("x", "3");
    top.setAttribute("y", "9");
    top.setAttribute("class", "slice-tick");
    top.textContent = String(limit);
    marks.push(top);
    const foot = document.createElementNS(SVG, "text");
    foot.setAttribute("x", "3");
    foot.setAttribute("y", String(height - 3));
    foot.setAttribute("class", "slice-tick");
    foot.textContent = "0";
    marks.push(foot);

    const label = document.createElementNS(SVG, "text");
    label.setAttribute("x", String(PLOT.width - 3));
    label.setAttribute("y", level !== null && level < height / 2 ? String(height - 7) : "11");
    label.setAttribute("text-anchor", "end");
    label.setAttribute("class", "slice-tick");
    label.textContent = `L = ${format(curves[0].loss)}`;
    marks.push(label);

    svg.replaceChildren(...marks);
    svg.setAttribute(
      "aria-label",
      `Training loss as each of ${describeUnit(selection)}'s parameters is ` +
        `swept, one at a time; L is ${format(curves[0].loss)} now.` +
        (current === null || frame.slope === null
          ? ""
          : ` ${parameterSymbol(current.ref)} is the one being edited, with ` +
            `∂L/∂${parameterSymbol(current.ref)} = ${format(frame.slope)}.`),
    );

    bar.style.backgroundImage = gradientBar(scale, -scale.limit, scale.limit, "to right");
    bar.setAttribute("aria-label", `parameter value, from −${scale.limit} to ${scale.limit}`);
    low.textContent = `−${scale.limit}`;
    high.textContent = `+${scale.limit}`;

    stepLabel(snapshot);
    legend.textContent =
      `The mean training loss L as each parameter of ${describeUnit(selection)} ` +
      `is swept across the scale below, everything else held — the same x ` +
      `axis as the sweeps panel, and the same one curve in ink: the ` +
      `parameter whose slider you have hold of. Through its dot is the ` +
      `tangent, whose slope is ∂L/∂θ. ` +
      (current === null || frame.slope === null
        ? `Take hold of a slider to see it. `
        : `It reads ${format(frame.slope)} now. `) +
      `STEP moves every parameter in the network one gradient-descent step ` +
      `down that slope, θ ← θ − η ∂L/∂θ, at the η chosen beside it. ` +
      `Every curve is a slice taken with the others held where they are, ` +
      `so editing any one of them moves all the rest: they cross at the ` +
      `current loss, and that crossing goes wherever an edit puts it. ` +
      `It is also why a step does not land where the tangent points once η ` +
      `is large — the tangent is the slope of this slice, and the step ` +
      `moves every parameter in the network at once. The ` +
      `probe is not in any of this: this is the loss over the training ` +
      `split, not at one point.`;
  }

  /** What the button is about to do, on the button itself. */
  function stepLabel(snapshot: Snapshot): void {
    const loss = snapshot.train.meanLoss;
    step.setAttribute(
      "aria-label",
      `Take one gradient-descent step at learning rate ${eta}. ` +
        `Training loss is ${format(loss)}.`,
    );
  }

  return {
    render,
    destroy() {
      step.removeEventListener("click", onStepClick);
      last = null;
      unobserve();
      container.replaceChildren();
    },
  };
}

/**
 * The top of the loss axis: the biggest finite value on any curve, rounded
 * up the same ladder every other fitted axis in the app uses.
 *
 * Imported rather than reimplemented would be cleaner, but `niceLimit` is
 * symmetric about zero and this axis is not: it starts at zero, so what is
 * wanted is the same ladder applied to a one-sided range.
 */
function niceTop(curves: LossCurve[]): number {
  let largest = 0;
  for (const curve of curves) {
    for (const loss of curve.losses) {
      if (Number.isFinite(loss) && loss > largest) largest = loss;
    }
    if (Number.isFinite(curve.loss) && curve.loss > largest) largest = curve.loss;
  }
  // The 5% headroom keeps the dot off the frame where the current loss is
  // itself the highest point of every sweep.
  largest *= 1.05;
  if (!(largest > 0)) return 1;
  const decade = 10 ** Math.floor(Math.log10(largest));
  for (const stepUp of [1, 1.5, 2, 3, 5, 7.5]) {
    if (stepUp * decade >= largest * (1 - 1e-12)) return round(stepUp * decade);
  }
  return round(10 * decade);
}

/** Back to the few significant digits a ladder stop actually has. */
function round(value: number): number {
  return Number(value.toPrecision(12));
}

/**
 * A tangent segment of fixed length through (x, y), all in plot units,
 * at the given gradient in those same units.
 *
 * **The length is the same whatever the gradient**: the segment rotates
 * about the dot rather than growing out of the frame, which is what makes
 * it read as one mark that turns with the slope. Walking a fixed distance
 * along the parameter axis instead -- which is what this used to do --
 * stretched the drawn line by sqrt(1 + m²), so the tangent grew and shrank
 * as a parameter was dragged, and again whenever the fitted loss axis
 * moved under it. It had to be halved repeatedly to keep it in the frame,
 * which only made its length say less.
 *
 * A steep one can now run past the top or the foot of the frame, where the
 * SVG clips it. That is the honest picture: the dot stays in the middle of
 * what is drawn, so the part still showing is still symmetric about the
 * point the tangent is a statement about.
 */
function tangent(
  x: number,
  y: number,
  gradient: number,
): { x0: number; y0: number; x1: number; y1: number } | null {
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(gradient)) return null;
  // The unit vector along the segment, times the half-length we want.
  const run = TANGENT_HALF / Math.hypot(1, gradient);
  const rise = gradient * run;
  return { x0: x - run, y0: y - rise, x1: x + run, y1: y + rise };
}

function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value));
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
