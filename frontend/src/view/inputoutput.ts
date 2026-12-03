/**
 * Inputs → output: the map from the two inputs to the prediction, drawn three
 * ways that share their axes.
 *
 * The square in the corner is ŷ(x₁, x₂). Below it, sharing its x₁ axis, is
 * ŷ(x₁) with x₂ held where the probe is; to its left, sharing its x₂ axis, is
 * ŷ(x₂) with x₁ held, rotated so that x₂ still runs upward and ŷ grows away
 * from the map. The crosshairs are one pair of lines that crosses all three:
 * where they meet is the probe, and each slice meets its own curve there.
 *
 * The map carries its own two axes as thin dashed lines through the origin,
 * so a position on it can be read without counting from the edges.
 *
 * Over them, and switchable, are the **thresholds**: one dotted line per
 * unit of the first hidden layer, where that unit's preactivation is zero.
 * They are the parameters drawn in input space — a ReLU surface's creases
 * lie along them — and `model/thresholds.ts` computes them.
 *
 * While the samples are visible a drag that lands inside a dot **snaps to
 * that sample**, and the probe becomes the sample rather than a free point
 * next to it: that is how a reader gets a real target and a real point loss
 * out of this panel, and on a classifier it is the only way, since an
 * arbitrary point in a stochastic dataset has no label (PLAN.md section 3).
 * The snapped dot is drawn larger and over the crosshairs.
 *
 * A **free** probe is rounded onto a 0.01 grid, so a dragged crosshair reads
 * as two short numbers rather than as the pixel it happened to land on. The grid is this panel's gesture and nothing else's: a sample
 * sits wherever it was drawn, which is why every panel that prints an input
 * still prints three decimals.
 *
 * The slice backgrounds are the output scale, so a slice's height and its
 * background are two readings of the same number. The inputs have no colour
 * of their own: their axes carry their numbers.
 *
 * Canvas for the dense surface, SVG above it for everything pickable.
 */

import type { Slice, Surface } from "../model/surface.js";
import type { ThresholdLine } from "../model/thresholds.js";
import type { DatasetSpec } from "../model/types.js";
import type { Probe, Snapshot } from "../state.js";
import { gradientBar, type ColorScale, type Palette } from "./colormap.js";

const SVG = "http://www.w3.org/2000/svg";
/** The map is MAP×MAP user units and each slice MAP×SLICE, so the grid's
 *  1 : 4 column and row ratios scale both without distorting either. */
const MAP = 300;
const SLICE = 75;
/** A sample's drawn radius, and so the distance within which a drag snaps. */
const SAMPLE_RADIUS = 3.2;
/**
 * The snapped sample's radius. Bigger than the others and drawn over the
 * crosshairs, so the dot the probe is actually sitting on is the one thing
 * in the map that is not underneath them.
 */
const SNAPPED_RADIUS = 5.4;
/**
 * The grid a free probe is rounded onto, written as steps per unit: 100 is a
 * step of 0.01. A pixel of the map is about 1/150 of its domain, so an
 * unrounded drag gives inputs like 0.3466666666666667 — digits that are an
 * artefact of where the pointer landed and that make one probe hard to tell
 * from the next. The rounding is applied to the input *value*, not to the
 * pixel, so the step is the same whatever size the panel is drawn at.
 * Samples are not on this grid: snapping onto one takes the probe to the
 * point itself (see `snapTarget`), which is why every panel that prints an
 * input still prints three decimals.
 */
const PROBE_STEPS_PER_UNIT = 100;

export interface InputOutputView {
  render(snapshot: Snapshot, frame: InputOutputFrame): void;
  destroy(): void;
}

/** Everything the panel needs that it is not allowed to compute itself. */
export interface InputOutputFrame {
  surface: Surface;
  /** One slice per input, in axis order. */
  slices: Slice[];
  /**
   * Whether the two slices are drawn at all. With them off the map keeps
   * the whole figure, and what is left is ŷ over both inputs with nothing
   * holding one of them fixed -- the panel's own first reading, before the
   * question "and along one line through it?" has been asked.
   */
  showSlices: boolean;
  palette: Palette;
  showSamples: boolean;
  /** Where each first-hidden-layer unit switches; empty if there is none. */
  thresholds: ThresholdLine[];
  showThresholds: boolean;
}

export interface InputOutputOptions {
  container: HTMLElement;
  dataset: DatasetSpec;
  onProbe: (probe: Probe) => void;
}

export function createInputOutputView(options: InputOutputOptions): InputOutputView {
  const { container, dataset, onProbe } = options;
  // A classifier's target is a class label, not a value on the axis the
  // surface spans: 0 and 1 are not logits. So a sample is drawn at the end
  // of the scale its class wants, and the useful reading becomes how
  // saturated its own background is — a sample over the neutral band is one
  // the model is unsure about, and the neutral band is where the logit is
  // zero, i.e. the p = 0.5 decision boundary.
  const isClassifier = dataset.task === "classification";
  // What the three plots actually draw. For a regression that is the
  // target's own name; for a classifier it is the logit, which is NOT the
  // target -- saying "class" here would claim the surface takes the values
  // 0 and 1.
  const quantity = isClassifier ? "the logit" : dataset.targetName;
  if (dataset.domain.length !== 2) {
    throw new Error(`this panel draws 2 inputs, not ${dataset.domain.length}`);
  }
  const [[x1lo, x1hi], [x2lo, x2hi]] = dataset.domain;

  const canvas = document.createElement("canvas");
  canvas.width = MAP;
  canvas.height = MAP;
  canvas.className = "io-canvas";
  const context = canvas.getContext("2d");

  const mapSvg = element("svg", "io-marks", `0 0 ${MAP} ${MAP}`);
  mapSvg.setAttribute("role", "img");

  const map = document.createElement("div");
  map.className = "io-map";
  map.append(canvas, mapSvg);

  const xAxis = axisStrip("x", dataset.inputNames[0] ?? "x₁", x1lo, x1hi);
  const yAxis = axisStrip("y", dataset.inputNames[1] ?? "x₂", x2lo, x2hi);
  const below = slicePanel("x1");
  const left = slicePanel("x2");

  const grid = document.createElement("div");
  grid.className = "io-grid";
  grid.append(left.element, yAxis, map, xAxis, below.element);
  container.replaceChildren(grid);

  /**
   * Whether the samples are on screen, kept from the last render because
   * `pick` needs it and a pointer event carries no frame.
   */
  let samplesVisible = false;

  const toPixelX = (x: number) => ((x - x1lo) / (x1hi - x1lo)) * MAP;
  const toPixelY = (y: number) => MAP - ((y - x2lo) / (x2hi - x2lo)) * MAP;
  const fromPixelX = (px: number) => x1lo + (px / MAP) * (x1hi - x1lo);
  const fromPixelY = (py: number) => x2lo + ((MAP - py) / MAP) * (x2hi - x2lo);

  /**
   * The sample the pointer is on, if any: the nearest one whose drawn dot
   * the pointer is inside.
   *
   * Only while the samples are actually visible. Snapping onto something
   * the reader cannot see would silently change what the probe *is* — a
   * sample probe has a target and a point loss, a free probe on a
   * classifier has neither — with nothing on screen to explain it.
   */
  function snapTarget(px: number, py: number): number | null {
    if (!samplesVisible) return null;
    let found: number | null = null;
    let nearest = Infinity;
    for (let n = 0; n < dataset.samples.x.length; n += 1) {
      const sample = dataset.samples.x[n];
      const distance = Math.hypot(toPixelX(sample[0]) - px, toPixelY(sample[1]) - py);
      if (distance <= SAMPLE_RADIUS && distance < nearest) {
        nearest = distance;
        found = n;
      }
    }
    return found;
  }

  function pick(event: PointerEvent): void {
    const rect = mapSvg.getBoundingClientRect();
    const px = ((event.clientX - rect.left) / rect.width) * MAP;
    const py = ((event.clientY - rect.top) / rect.height) * MAP;
    // A dot under the pointer wins: the probe lands exactly on that sample
    // rather than near it, which is what makes its own target and its own
    // point loss the ones on screen.
    const snapped = snapTarget(px, py);
    if (snapped !== null) {
      onProbe({ kind: "sample", index: snapped });
      return;
    }
    onProbe({
      kind: "free",
      x: [
        clamp(onGrid(fromPixelX(px)), x1lo, x1hi),
        clamp(onGrid(fromPixelY(py)), x2lo, x2hi),
      ],
    });
  }

  function onPointerDown(event: PointerEvent): void {
    mapSvg.setPointerCapture(event.pointerId);
    pick(event);
  }
  function onPointerMove(event: PointerEvent): void {
    if (!mapSvg.hasPointerCapture(event.pointerId)) return;
    pick(event);
  }
  mapSvg.addEventListener("pointerdown", onPointerDown);
  mapSvg.addEventListener("pointermove", onPointerMove);

  function drawSurface(surface: Surface, scale: ColorScale): void {
    if (!context) return;
    const cell = MAP / surface.resolution;
    let index = 0;
    for (let row = 0; row < surface.resolution; row += 1) {
      for (let column = 0; column < surface.resolution; column += 1) {
        context.fillStyle = scale.paint(surface.values[index]);
        index += 1;
        // The extra pixel hides the seams between neighbouring cells.
        context.fillRect(column * cell, row * cell, cell + 1, cell + 1);
      }
    }
  }

  function render(snapshot: Snapshot, frame: InputOutputFrame): void {
    const {
      surface,
      slices,
      showSlices,
      palette,
      showSamples,
      thresholds,
      showThresholds,
    } = frame;
    samplesVisible = showSamples;
    // The slices' own grid tracks collapse with them (styles.css), so the
    // map takes the whole figure rather than leaving a gap where they were.
    grid.classList.toggle("is-map-only", !showSlices);
    drawSurface(surface, palette.output);

    const px = toPixelX(snapshot.x[0]);
    const py = toPixelY(snapshot.x[1]);

    const marks: SVGElement[] = [];
    // The two input axes, where each input is zero. Thin and dashed, under
    // everything else: they are a reference for reading a position off the
    // map, not a quantity, and a domain that excludes zero simply has none.
    if (x1lo < 0 && 0 < x1hi) {
      const zero = toPixelX(0);
      marks.push(line(zero, 0, zero, MAP, "map-axis"));
    }
    if (x2lo < 0 && 0 < x2hi) {
      const zero = toPixelY(0);
      marks.push(line(0, zero, MAP, zero, "map-axis"));
    }
    // Each first-hidden-layer unit's threshold: the line where its own
    // preactivation is zero, which for ReLU is its kink. Over the axes,
    // because these are the model rather than a reference, and under the
    // samples and the crosshairs, which are what the reader is pointing
    // with. Named rather than labeled: up to eight lines across 300 units
    // is already a lot, and a printed index on each would be a thicket.
    if (showThresholds) {
      for (const { unit, from, to } of thresholds) {
        const mark = line(
          toPixelX(from[0]),
          toPixelY(from[1]),
          toPixelX(to[0]),
          toPixelY(to[1]),
          "map-threshold",
        );
        const title = document.createElementNS(SVG, "title");
        title.textContent =
          `hidden unit ${unit}: preactivation zero along this line`;
        mark.append(title);
        marks.push(mark);
      }
    }
    /** The sample the probe is sitting on, if it is sitting on one. */
    const probed = snapshot.probe.kind === "sample" ? snapshot.probe.index : null;
    let snapped: SVGElement | null = null;
    if (showSamples) {
      for (let n = 0; n < dataset.samples.y.length; n += 1) {
        const mark = sampleMark(n, palette, n === probed);
        if (n === probed) snapped = mark;
        else marks.push(mark);
      }
    }
    marks.push(...crosshair(0, py, MAP, py), ...crosshair(px, 0, px, MAP));
    // Last, so the dot the probe is on is over the crosshairs rather than
    // under them: it is the one thing in the map the crosshairs must not
    // hide, since it is what they are pointing at.
    if (snapped) marks.push(snapped);
    mapSvg.replaceChildren(...marks);
    mapSvg.setAttribute(
      "aria-label",
      `${quantity} over both inputs. Probe at ` +
        `${snapshot.x[0].toFixed(2)}, ${snapshot.x[1].toFixed(2)}, where ` +
        `${quantity} is ${snapshot.trace.output.toFixed(3)}.` +
        (probed === null
          ? ""
          : ` On sample ${probed}, whose target is ${dataset.samples.y[probed]}.`),
    );

    // Nothing to draw into a track that is not there. The next render
    // after they come back fills them, since a toggle is a render.
    if (!showSlices) return;

    below.draw({
      slice: slices[0],
      scale: palette.output,
      along: px,
      output: snapshot.trace.output,
      label:
        `${quantity} against ${dataset.inputNames[0]} with ` +
        `${dataset.inputNames[1]} held at ${snapshot.x[1].toFixed(3)}.`,
    });
    left.draw({
      slice: slices[1],
      scale: palette.output,
      along: py,
      output: snapshot.trace.output,
      label:
        `${quantity} against ${dataset.inputNames[1]} with ` +
        `${dataset.inputNames[0]} held at ${snapshot.x[0].toFixed(3)}.`,
    });
  }

  /** One sample's dot: its target's colour, enlarged if the probe is on it. */
  function sampleMark(n: number, palette: Palette, isProbe: boolean): SVGElement {
    const y = dataset.samples.y[n];
    const mark = document.createElementNS(SVG, "circle");
    mark.setAttribute("cx", toPixelX(dataset.samples.x[n][0]).toFixed(2));
    mark.setAttribute("cy", toPixelY(dataset.samples.x[n][1]).toFixed(2));
    mark.setAttribute("r", String(isProbe ? SNAPPED_RADIUS : SAMPLE_RADIUS));
    // The target on the same scale as the surface behind it, so a dot
    // that disappears into its background is one the model already fits.
    mark.setAttribute(
      "fill",
      palette.output.css(
        isClassifier ? (y > 0.5 ? palette.output.limit : -palette.output.limit) : y,
      ),
    );
    // Training and held-out samples are drawn alike. The split is a
    // number in "Prediction and loss", not a glyph to decode: no
    // checkpoint here can show a gap the map would explain, since the
    // regression targets are noiseless and the classifiers' overlap is
    // in the targets rather than in the split.
    mark.setAttribute("class", isProbe ? "sample is-probe" : "sample");
    return mark;
  }

  return {
    render,
    destroy() {
      mapSvg.removeEventListener("pointerdown", onPointerDown);
      mapSvg.removeEventListener("pointermove", onPointerMove);
      container.replaceChildren();
    },
  };
}

/**
 * One input value rounded onto the probe grid. Multiply then divide, never
 * `Math.round(value / step) * step`: scaling an integer back down by a
 * division lands on the nearest double to the decimal the reader is shown
 * (0.35), where multiplying by 0.01 lands a little past it
 * (0.35000000000000003), which a readout with enough digits would print.
 */
function onGrid(value: number): number {
  return Math.round(value * PROBE_STEPS_PER_UNIT) / PROBE_STEPS_PER_UNIT;
}

/**
 * The domain has the last word: rounding happens first and the clamp after
 * it, so a drag past the edge lands exactly on the edge rather than one
 * step inside it or, on a domain whose bound is not itself on the grid, one
 * step outside.
 */
function clamp(value: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, value));
}

interface SliceDraw {
  slice: Slice;
  scale: ColorScale;
  /** Where the probe sits along the shared axis, in that plot's units. */
  along: number;
  output: number;
  label: string;
}

/**
 * One slice plot. `axis` names the input that varies, which also fixes the
 * orientation: "x1" lies under the map and shares its horizontal axis, "x2"
 * sits to its left, rotated a quarter turn so x₂ still runs upward and ŷ
 * grows leftward, away from the map.
 */
function slicePanel(axis: "x1" | "x2"): {
  element: HTMLElement;
  draw(draw: SliceDraw): void;
} {
  const horizontal = axis === "x1";
  const width = horizontal ? MAP : SLICE;
  const height = horizontal ? SLICE : MAP;

  const gradient = document.createElement("div");
  gradient.className = "slice-gradient";
  const svg = element("svg", "slice-marks", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");

  const element_ = document.createElement("div");
  element_.className = `io-slice io-slice-${axis}`;
  element_.append(gradient, svg);

  return {
    element: element_,
    draw({ slice, scale, along, output, label }) {
      // The value axis runs across the SLICE-deep side of the plot: down the
      // page under the map, leftwards beside it.
      const toValue = (value: number) =>
        SLICE / 2 - (Math.max(-1, Math.min(1, value / scale.limit)) * SLICE) / 2;
      const [lo, hi] = [slice.inputs[0], slice.inputs[slice.inputs.length - 1]];
      const toInput = (input: number) =>
        horizontal
          ? ((input - lo) / (hi - lo)) * MAP
          : MAP - ((input - lo) / (hi - lo)) * MAP;
      const at = (input: number, value: number): [number, number] =>
        horizontal ? [toInput(input), toValue(value)] : [toValue(value), toInput(input)];

      gradient.style.backgroundImage = gradientBar(
        scale,
        -scale.limit,
        scale.limit,
        horizontal ? "to top" : "to left",
      );

      const marks: SVGElement[] = [];
      const zero = toValue(0);
      marks.push(
        horizontal
          ? line(0, zero, MAP, zero, "slice-zero")
          : line(zero, 0, zero, MAP, "slice-zero"),
      );

      const points = slice.inputs
        .map((input, index) => {
          const [x, y] = at(input, slice.values[index]);
          return `${x.toFixed(2)},${y.toFixed(2)}`;
        })
        .join(" ");
      // A casing under the curve, so it stays legible at either end of the
      // gradient without being drawn in a colour that would mean a value.
      for (const className of ["slice-curve-casing", "slice-curve"]) {
        const curve = document.createElementNS(SVG, "polyline");
        curve.setAttribute("points", points);
        curve.setAttribute("class", className);
        marks.push(curve);
      }

      // The crosshair continues through the slice, and the curve meets it at
      // the prediction.
      marks.push(
        ...(horizontal
          ? crosshair(along, 0, along, SLICE)
          : crosshair(0, along, SLICE, along)),
      );
      const [cx, cy] = horizontal ? [along, toValue(output)] : [toValue(output), along];
      const dot = document.createElementNS(SVG, "circle");
      dot.setAttribute("cx", cx.toFixed(2));
      dot.setAttribute("cy", cy.toFixed(2));
      dot.setAttribute("r", "3.5");
      dot.setAttribute("class", "slice-point");
      marks.push(dot);

      // The output scale's only numbers. The narrow plot gets zero alone;
      // three labels across SLICE units would collide.
      const ticks: number[] = horizontal ? [scale.limit, 0, -scale.limit] : [0];
      for (const value of ticks) {
        const tick = document.createElementNS(SVG, "text");
        const [tx, ty] = horizontal
          ? [3, toValue(value) + (value > 0 ? 8 : -3)]
          : [toValue(value) + 3, height - 3];
        tick.setAttribute("x", String(tx));
        tick.setAttribute("y", String(ty));
        tick.setAttribute("class", "slice-tick");
        tick.textContent = value > 0 ? `+${value}` : String(value);
        marks.push(tick);
      }

      svg.replaceChildren(...marks);
      svg.setAttribute("aria-label", label);
    },
  };
}

/**
 * One axis: its name and its two ends. The inputs carry no colour of their
 * own — these axes are where their values are read — so this is a label
 * strip, not a bar.
 */
function axisStrip(orientation: "x" | "y", name: string, lo: number, hi: number): HTMLElement {
  const strip = document.createElement("div");
  strip.className = `axis-strip axis-strip-${orientation}`;
  for (const text of [String(lo), name, String(hi)]) {
    const span = document.createElement("span");
    span.textContent = text;
    strip.append(span);
  }
  return strip;
}

/** A line plus the casing that keeps it legible over a saturated surface. */
function crosshair(x1: number, y1: number, x2: number, y2: number): SVGElement[] {
  return [
    line(x1, y1, x2, y2, "crosshair-casing"),
    line(x1, y1, x2, y2, "crosshair"),
  ];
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

function element(tag: string, className: string, viewBox: string): SVGElement {
  const node = document.createElementNS(SVG, tag);
  node.setAttribute("class", className);
  node.setAttribute("viewBox", viewBox);
  return node;
}
