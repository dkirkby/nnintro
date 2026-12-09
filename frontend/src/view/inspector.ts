/**
 * The inspector: what the selected neuron computes, written out.
 *
 * The neuron panel carries a plot of the activation function itself with the
 * unit's own (z, a) marked on it, so the arithmetic above it (z = Σ wᵢ aᵢ + b)
 * and the nonlinearity after it are one picture. Editing any of the unit's
 * parameters moves the dot along that curve.
 *
 * It used to be two panels: "Prediction and loss" sat beside this one with
 * the probe's readouts and a predicted-vs-actual table after each edit.
 * That panel is now "Parameters → loss" (`view/paramloss.ts`), which makes
 * the same claim as a picture — the tangent through the dot *is* ∂L/∂θ —
 * so the table went with the readouts.
 *
 * Every number appears as a number. Colour and SVG picking are a second
 * channel, never the only one (PLAN.md section 4).
 */

import { activationDerivative, applyActivation } from "../model/evaluate.js";
import type { Activation, Task, UnitRef } from "../model/types.js";
import type { Snapshot } from "../state.js";
import { niceLimit } from "./colormap.js";
import { format } from "./network.js";

const SVG = "http://www.w3.org/2000/svg";
/** Square: both axes carry one scale, so a 45° line really is the identity. */
const PHI = { size: 150, pad: 12 };
/** Odd, so z = 0 is sampled exactly and ReLU's kink is a corner. */
const PHI_SAMPLES = 81;

export interface InspectorOptions {
  /** Where the neuron's arithmetic goes: a panel body the shell owns. */
  neuron: HTMLElement;
  /** Written by this view, displayed in the panel's `?` popup. */
  legend: HTMLElement;
  /**
   * The neuron panel's name changes with the selection, and the name is in
   * the panel's own title bar rather than inside its body, so the inspector
   * hands it out rather than printing it.
   */
  setNeuronTitle: (title: string) => void;
  activation: Activation;
  task: Task;
  targetName: string;
  inputNames: string[];
}

export interface Inspector {
  render(snapshot: Snapshot): void;
  destroy(): void;
}

/**
 * The activation function, with this unit's own (z, a) on it.
 *
 * Both axes span the same range on the same scale, so the identity runs at
 * 45° and so does ReLU's on-arm: the shape in the frame is the function's,
 * not the frame's. That range is the smallest round number that holds this
 * unit's z with a little headroom, so the dot can never sit on the frame or
 * outside it, and the axis only moves a ladder stop when z really outgrows
 * it rather than rescaling under every drag.
 *
 * z and a come straight from the trace, so an edit to the bias — or to any
 * weight feeding this unit — slides the dot along the curve on the next
 * render. The curve itself is the activation function and does not move.
 */
function activationPlot(name: Activation, z: number, a: number): SVGElement {
  const limit = niceLimit([z * 1.05, a * 1.05, 1]);
  const span = PHI.size - 2 * PHI.pad;
  const toX = (value: number) => PHI.pad + ((value + limit) / (2 * limit)) * span;
  const toY = (value: number) => PHI.size - PHI.pad - ((value + limit) / (2 * limit)) * span;

  const marks: SVGElement[] = [];
  marks.push(line(PHI.pad, toY(0), PHI.size - PHI.pad, toY(0), "phi-axis"));
  marks.push(line(toX(0), PHI.pad, toX(0), PHI.size - PHI.pad, "phi-axis"));

  const points: string[] = [];
  for (let i = 0; i < PHI_SAMPLES; i += 1) {
    const value = -limit + (2 * limit * i) / (PHI_SAMPLES - 1);
    points.push(`${toX(value).toFixed(2)},${toY(applyActivation(name, value)).toFixed(2)}`);
  }
  const curve = document.createElementNS(SVG, "polyline");
  curve.setAttribute("points", points.join(" "));
  curve.setAttribute("class", "phi-curve");
  marks.push(curve);

  // Down to the z axis and across to the a axis, so the dot is readable as a
  // pair of values and not only as a position.
  marks.push(line(toX(z), toY(a), toX(z), toY(0), "phi-guide"));
  marks.push(line(toX(z), toY(a), toX(0), toY(a), "phi-guide"));

  const dot = document.createElementNS(SVG, "circle");
  dot.setAttribute("cx", toX(z).toFixed(2));
  dot.setAttribute("cy", toY(a).toFixed(2));
  dot.setAttribute("r", "3.5");
  dot.setAttribute("class", "phi-dot");
  marks.push(dot);

  marks.push(tick("z", PHI.size - PHI.pad, toY(0) - 4, "end"));
  marks.push(tick("a", toX(0) + 4, PHI.pad - 3, "start"));
  // One pair of numbers for both axes, since they share a scale.
  marks.push(tick(`−${limit}`, PHI.pad, PHI.size - 2, "start"));
  marks.push(tick(`+${limit}`, PHI.size - PHI.pad, PHI.size - 2, "end"));

  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", `0 0 ${PHI.size} ${PHI.size}`);
  svg.setAttribute("class", "phi-plot");
  svg.setAttribute("role", "img");
  svg.setAttribute(
    "aria-label",
    `${name} from −${limit} to ${limit}; this unit sits at z = ${format(z)}, ` +
      `a = ${format(a)}.`,
  );
  svg.dataset.activation = name;
  svg.replaceChildren(...marks);
  return svg;
}

export function createInspector(options: InspectorOptions): Inspector {
  const { activation } = options;

  function neuronSection(snapshot: Snapshot, selected: UnitRef): HTMLElement {
    const section = document.createElement("div");
    section.className = "panel-content";
    const layer = selected.layer;
    const unit = selected.out;
    const z = snapshot.trace.pre[layer + 1][unit];
    const a = snapshot.trace.act[layer + 1][unit];
    const inputs = snapshot.trace.act[layer];
    const weights = snapshot.parameters[layer].W[unit];
    const isOutput = layer === snapshot.parameters.length - 1;
    // The output layer applies no nonlinearity, which is the identity: the
    // plot says so by being a straight 45° line through the origin.
    const phi: Activation = isOutput ? "identity" : activation;

    options.setNeuronTitle(`Neuron: layer ${layer + 1}, unit ${unit}`);

    // The arithmetic on the left, the activation plot on the right when the
    // panel is wide enough for both; it wraps underneath when it is not.
    const layout = document.createElement("div");
    layout.className = "neuron-body";
    const math = document.createElement("div");
    math.className = "neuron-math";

    const table = document.createElement("table");
    table.className = "contributions";
    table.innerHTML =
      "<thead><tr><th>term</th><th>wᵢ</th><th>aᵢ</th><th>wᵢ·aᵢ</th></tr></thead>";
    const body = document.createElement("tbody");
    // One row per input only: the bias is not a term of the sum over i, and
    // the line under the table is where it enters.
    weights.forEach((w, i) => {
      const tr = document.createElement("tr");
      tr.innerHTML =
        `<td>i=${i}</td><td>${format(w)}</td>` +
        `<td>${format(inputs[i])}</td><td>${format(w * inputs[i])}</td>`;
      body.append(tr);
    });
    table.append(body);
    math.append(table);

    // What the table adds up to, and what the nonlinearity then does with
    // it: the two steps the plot below draws, written out.
    math.append(
      formula("Preactivation z = Σ wᵢ aᵢ + bias = ", z),
      formula(`Activation a = ${activationName(phi)}(z) = `, a),
    );
    if (isOutput) {
      math.append(note("the output layer applies no nonlinearity"));
    } else {
      // The slope stays because this is the only place the ReLU convention
      // is disclosed: PLAN.md section 4 requires saying that no derivative
      // exists at the kink, and a dead unit is worth naming where it shows.
      const slope = activationDerivative(activation, z);
      math.append(formula("Slope φ′(z) = ", slope));
      if (activation === "relu" && z === 0) {
        math.append(
          note("exactly at the ReLU kink: no derivative exists here, and 0 is a convention"),
        );
      } else if (activation === "relu" && z < 0) {
        math.append(note("this unit is off, so it blocks changes from upstream"));
      }
    }

    layout.append(math, activationPlot(phi, z, a));
    section.append(layout);

    // The panel reads top to bottom as the unit computes, and the legend
    // says what each step is for rather than repeating the numbers beside
    // it -- they are on screen already.
    options.legend.textContent =
      `What layer ${layer + 1} unit ${unit} computes, in the order it ` +
      `happens. One row of the table per input term wᵢ·aᵢ; those summed ` +
      `with the unit's bias give the preactivation z; the activation ` +
      `a = ${activationName(phi)}(z) follows from it. The bias has no row ` +
      `of its own because it is not a term of the sum over i — it enters ` +
      `on the line underneath. ` +
      `Beside that is ${activationName(phi)} itself, with this unit's own ` +
      `(z, a) marked on it. Both axes carry one scale, so the identity ` +
      `and ReLU's on-arm really are at 45° and the shape in the frame is ` +
      `the function's own. The curve never moves: editing any parameter ` +
      `of this unit slides the dot along it. ` +
      (isOutput
        ? `This is the output layer, which applies no nonlinearity, so ` +
          `its function is the identity and a is z.`
        : `φ′(z) is the slope there, which is what a change arriving from ` +
          `upstream gets multiplied by — zero on ReLU's off-arm, where ` +
          `the unit blocks it entirely. ` +
          (activation === "relu"
            ? `At exactly z = 0 ReLU has no derivative at all; the 0 ` +
              `reported there is a convention, and the panel says so when ` +
              `it lands on it.`
            : ``));
    return section;
  }

  return {
    render(snapshot) {
      // The neuron panel is about one unit, so it empties with the
      // selection -- title included, since "Neuron: layer 2, unit 0" over
      // a blank panel would name a unit nothing else on screen marks.
      const selection = snapshot.selection;
      if (selection === null) {
        options.setNeuronTitle("Neuron");
        options.legend.textContent =
          "One unit's arithmetic, written out term by term, with the " +
          "activation function plotted beside it — so this panel is empty " +
          "until a unit is selected in the Network panel.";
        const message = document.createElement("p");
        message.className = "panel-empty";
        message.textContent =
          "No unit selected. Click a node, or any edge into it, in the " +
          "Network panel: its arithmetic is written out here, term by term.";
        options.neuron.replaceChildren(message);
        return;
      }
      options.neuron.replaceChildren(neuronSection(snapshot, selection));
    },

    destroy() {
      options.neuron.replaceChildren();
    },
  };
}

/** One line of the neuron's arithmetic: the expression, then its value. */
function formula(text: string, value: number): HTMLElement {
  const element = document.createElement("p");
  element.className = "formula";
  element.append(text);
  const number = document.createElement("span");
  number.className = "formula-value";
  number.textContent = format(value);
  element.append(number);
  return element;
}

/** A caveat under a line of arithmetic, in the hints' own quieter voice. */
function note(text: string): HTMLElement {
  const element = document.createElement("p");
  element.className = "formula-note";
  element.textContent = text;
  return element;
}

/** The activation's name as it is written in the mathematics. */
function activationName(name: Activation): string {
  return name === "relu" ? "ReLU" : name;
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

function tick(text: string, x: number, y: number, anchor: string): SVGElement {
  const node = document.createElementNS(SVG, "text");
  node.setAttribute("x", x.toFixed(2));
  node.setAttribute("y", y.toFixed(2));
  node.setAttribute("text-anchor", anchor);
  node.setAttribute("class", "slice-tick");
  node.textContent = text;
  return node;
}
