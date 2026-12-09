/**
 * The network panel: an nnet-svg rendering plus the overlays the explorer
 * owns (bias badges, selection, and the ripple layer).
 *
 * All index translation goes through `./adapter.js`. This module owns the
 * DOM and nothing mathematical: it reads a snapshot and draws it.
 */

import { createDenseNetworkSvg, layoutDenseNetwork } from "nnet-svg";
import type {
  DenseNetworkLayout,
  EdgeRef,
  LayoutNodeItem,
  NodeRef,
} from "nnet-svg";

import type { Snapshot } from "../state.js";
import { sameUnit, type UnitRef } from "../model/types.js";
import { createColorScale, niceLimit, type ColorScale, type Palette } from "./colormap.js";
import {
  edgeContribution,
  edgeKey,
  edgeUnit,
  edgeWeight,
  nodeBias,
  nodeKey,
  nodeParameter,
  nodeUnit,
} from "./adapter.js";

/**
 * What the edges show. Node fills do not vary with it: a node is filled by
 * the one parameter it owns, its bias, on the param map (see
 * `./colormap.ts`) -- the output unit as much as a hidden one, since it is
 * a unit like any other and its bias is a parameter like any other. The
 * number on a node is always its activation, so a unit shows its bias as
 * colour and its activation as text. An input owns no parameter and is
 * left unfilled.
 */
export type DisplayMode = "weights" | "contributions";

export const DISPLAY_MODES: { id: DisplayMode; label: string; legend: string }[] = [
  {
    id: "weights",
    label: "Weights",
    legend: "Edge colour and width: weight w.",
  },
  {
    id: "contributions",
    label: "Contributions",
    legend: "Edge colour and width: the contribution w·a for this input.",
  },
];

/**
 * An edge with no parameter to show: one weight looks like another, so
 * they are all this wide. Mid-way up the ramp below, because the point of
 * the plain diagram is that nothing on it is carrying a number.
 */
const PLAIN_EDGE_WIDTH = 3.6;

/**
 * How far the selection's halo reaches past what it is around, in user
 * units, and how far it is then blurred (`.selection-glow` in styles.css
 * does the blurring).
 *
 * A margin, not a band. It is drawn *under* the edges and the nodes, so
 * only the part reaching past them is ever seen -- but an edge at a tenth
 * of the scale is a 2.9-unit near-white line, and a halo much wider than
 * that is what the reader sees instead of the edge. Two and a half units
 * leaves the strong edges, the ones whose colour is actually saying
 * something, clearly themselves.
 */
const GLOW_SPREAD = 2.5;

/** The half of the legend that does not change with the mode. */
export const NODE_LEGEND =
  "Node fill is a unit's bias, the output unit's included — one map, the " +
  "parameter one, for every colour in the diagram; an input owns no " +
  "parameter and is unfilled. Node text is always the activation, so ŷ is " +
  "the number on the output node rather than its colour. " +
  "A dotted grey edge is too small for the scale to show. The boxes above " +
  "put parts of the figure away. Inputs, Internal and Output each take the " +
  "number off one family of nodes. With Parameters off the " +
  "diagram is the shape of the network and nothing else, every edge the " +
  "same grey and every node the same ink, which is what the edge and node " +
  "colours are read against. With Graph off the edges and the hidden units " +
  "close up into one box between the inputs and the output, so what is " +
  "left is the network as a function of its inputs; the internal numbers " +
  "go away with the units they belonged to. With the samples " +
  "shown and the probe on one of them, the output scale stands up in the " +
  "gutter on the right — the same red/blue scale the map and the slices " +
  "use — marked with the prediction on its left and that sample's target " +
  "on its right, so the two numbers the loss is made of are read off one " +
  "axis. On a classifier the target is a class label rather than a logit, " +
  "so its marker sits at the end of the scale its class wants, exactly as " +
  "a sample is drawn on the map.";

export interface NetworkViewOptions {
  container: HTMLElement;
  layerSizes: number[];
  /**
   * The unit the click landed on: a node's own unit, or the unit an edge
   * feeds. **Null clears the selection**, and a click that lands on
   * anything else in the figure sends null — the panel's own background,
   * the closed box, the output bar, and an input node, which owns no
   * parameters and so selects none.
   */
  onSelect: (unit: UnitRef | null) => void;
  /** Scoped per instance so several explorers can share a page. */
  idPrefix: string;
}

/**
 * Everything the panel needs that is not the snapshot: the scales, built
 * once per render by the caller, and the reader's own display preferences,
 * which live in the shell so that a checkpoint switch does not reset them.
 */
export interface NetworkFrame {
  mode: DisplayMode;
  palette: Palette;
  /**
   * Whether the samples are drawn in the input map. The output bar is
   * gated on it as well as on the probe being a sample: see `outputBar`.
   */
  showSamples: boolean;
  /**
   * Which nodes carry their number. The number is always an activation --
   * a bias is a colour, never a label -- so these are three cuts of one
   * thing: the inputs, the hidden units, and the prediction. Three boxes
   * rather than one because they are read for different reasons: the
   * inputs and the output are the function's two ends, and the hidden
   * activations are the working between them.
   */
  showInputs: boolean;
  showInternal: boolean;
  showOutput: boolean;
  /**
   * Whether the network itself is drawn. With it off the edges and the
   * hidden units close up into one box spanning the gap between the input
   * column and the output node, and the internal numbers go with the units
   * they labelled -- a number floating on a closed box belongs to nothing
   * the reader can see. What is left is the network as a function: these
   * inputs, that output, and something in between.
   */
  showGraph: boolean;
  /**
   * Whether the parameters are shown at all: edge colour and width, and
   * the bias a hidden node is filled with. With them off the diagram is
   * the network's shape and nothing else — plain grey edges, ink nodes —
   * which is what a reader meeting it for the first time is looking at.
   */
  showParameters: boolean;
}

export interface NetworkView {
  render(snapshot: Snapshot, frame: NetworkFrame): void;
  svg(): SVGSVGElement;
  destroy(): void;
}

/**
 * The frame, and the part of it the network is laid out in.
 *
 * The network gets everything but a gutter down the right, which holds the
 * output bar. The gutter is reserved whether or not the bar is drawn: a
 * frame that grew when a sample was selected would resize the whole diagram
 * at the moment the reader was looking at one node of it.
 */
const VIEW_BOX = { width: 680, height: 380 };
const BAR_GUTTER = 56;
const NETWORK_BOX = { width: VIEW_BOX.width - BAR_GUTTER, height: VIEW_BOX.height };
const SVG = "http://www.w3.org/2000/svg";

/**
 * Below this fraction of the scale an edge's colour is indistinguishable
 * from the panel, so it is drawn as a dotted grey line instead of a colour
 * nobody can see. A zero weight is the common case and still has to be
 * visible, and selectable.
 */
const FAINT_FRACTION = 0.05;

/**
 * Thin at nothing, thick at the limit. The floor is generous because the
 * view box is wider than the panel that renders it, so a stroke of 1 unit
 * lands under a pixel: a small weight has to be a readable band, not a
 * hairline in a colour that is already pale.
 */
function strokeWidth(value: number, limit: number): number {
  return 2.2 + 4.8 * Math.min(1, Math.abs(value) / limit);
}

/**
 * The output bar, in the frame's own units: the colour strip itself, then
 * how far a marker reaches past it, then where the rotated label sits.
 *
 * Its middle is the frame's middle, which is also the output node's own
 * row, so the zero of the scale is level with the node whose number it
 * reads. The strip is drawn as a stack of bands rather than as an SVG
 * gradient, because each band can then be a `color-mix` of the theme's own
 * tokens -- the same colour the surface and the slices get -- and a theme
 * change repaints it with no re-render.
 */
const BAR = {
  x: NETWORK_BOX.width + 12,
  width: 12,
  top: 40,
  height: 300,
  bands: 32,
};
const MARKER = 9;
/** Half the height of a marker's base: a slim triangle, not an arrowhead. */
const MARKER_HALF = 5;
const BAR_LABEL_X = BAR.x + BAR.width + MARKER + 9;
/**
 * Half the rotated label's own length, which is how far it may be pulled
 * back from an end of the bar.
 *
 * A word centred on the very top or bottom row would hang half its length
 * past the scale it names, into the corner of the panel — and that is not
 * the rare case: a classifier's target is always at one end or the other.
 */
const BAR_LABEL_HALF = 20;

/**
 * The closed box: how far its own labels sit in from its two vertical
 * edges.
 *
 * "Inputs" reads up the inside of the left edge and "Output" up the inside
 * of the right one, so the box says which way the function runs without a
 * number on it anywhere. Well inside, not against the edge: the node
 * numbers are centred on discs the box reaches to, so each of them
 * overruns the edge nearest it by a few units -- most visibly the output's,
 * which is the longest. The inset clears that overrun *and* half the
 * label's own height, which is what a rotated word occupies across the box.
 */
const BLOCK_LABEL_INSET = 30;

export function createNetworkView(options: NetworkViewOptions): NetworkView {
  const { container, layerSizes, onSelect, idPrefix } = options;
  // Pure geometry, no DOM: the selection outline and the click targets are
  // drawn from the same layout the renderer uses.
  const layout = layoutDenseNetwork({ layers: layerSizes, viewBox: NETWORK_BOX });
  let root: SVGSVGElement | null = null;

  const lastLayer = layerSizes.length - 1;
  /** Where the closed box sits when the graph is put away. */
  const block = closedBox(layout, lastLayer);

  function render(snapshot: Snapshot, frame: NetworkFrame): void {
    const {
      mode,
      palette,
      showSamples,
      showInputs,
      showInternal,
      showOutput,
      showGraph,
      showParameters,
    } = frame;
    const { parameters, trace, selection } = snapshot;
    /**
     * One unit is selected: its node, and every edge feeding that node.
     * Nothing matches while the selection is empty, so the diagram draws
     * with no ring and no rails.
     */
    const isSelectedUnit = (unit: UnitRef | null) =>
      unit !== null && sameUnit(unit, selection);
    // Contributions are still a parameter-family quantity -- an edge is an
    // edge -- but they need their own limit, since w·a is not w.
    const contributionScale = createColorScale(
      niceLimit(
        parameters.flatMap((layer, l) => layer.W.flatMap((row) => row.map((w, i) => w * trace.act[l][i]))),
      ),
      "param",
    );

    /**
     * Whether this node shows its number. The hidden units lose theirs
     * with the graph, since the box that replaces them is not a place to
     * put an activation.
     */
    const showsValue = (layerIndex: number): boolean =>
      layerIndex === 0
        ? showInputs
        : layerIndex === lastLayer
          ? showOutput
          : showGraph && showInternal;

    /**
     * What a node owns, which is not what it displays: its bias.
     *
     * The output unit included. Its fill used to be the prediction, on the
     * output map, which made the last node the one place in the diagram
     * where a colour was not a parameter -- so `Parameters` governed a
     * colour that was not one, and the reader had to know that the final
     * node's magenta meant something else entirely. ŷ is on that node
     * already, as its number, and on the scale in the gutter beside it;
     * what was missing was the output unit's own bias, a parameter the
     * explorer lets you edit like any other.
     */
    function nodeFill(node: NodeRef): string {
      // With the parameters off, a node is a node: the diagram is the
      // shape of the network and nothing on it stands for a number.
      if (!showParameters) return "var(--ink)";
      // An input owns nothing the network chose: its value is a coordinate,
      // and the plot axes carry those. It is left unfilled.
      if (node.layerIndex === 0) return "var(--surface)";
      const bias = nodeBias(parameters, node);
      return bias === null ? "var(--surface)" : palette.param.css(bias);
    }

    const svg = createDenseNetworkSvg({
      layers: layerSizes,
      viewBox: NETWORK_BOX,
      idPrefix,
      classPrefix: "dn",
      title: "Dense neural network",
      desc: showGraph
        ? `A ${layerSizes.join("-")} network. Select a node, or any edge into ` +
          "it, to work on that unit: its bias and every weight feeding it."
        : `A ${layerSizes.join("-")} network drawn closed: its inputs and its ` +
          "output, with one box in place of the edges and the hidden units.",
      // Always the activation: the bias is the colour, not the number.
      nodeValue: (node: NodeRef) => trace.act[node.layerIndex]?.[node.nodeIndex],
      edgeValue: (edge: EdgeRef) =>
        mode === "contributions"
          ? edgeContribution(parameters, trace.act, edge)
          : edgeWeight(parameters, edge),
      nodeAttrs: (node) => {
        const ref = nodeParameter(node);
        const selected = isSelectedUnit(nodeUnit(node));
        return {
          fill: nodeFill(node),
          // `is-plain` is what knocks the numbers out once every node is
          // the same ink: see styles.css.
          class: [selected ? "is-selected" : "", showParameters ? "" : "is-plain"]
            .filter(Boolean)
            .join(" "),
          "data-key": nodeKey(node),
          tabindex: ref ? "0" : null,
          role: ref ? "button" : null,
          "aria-label": ref
            ? `layer ${node.layerIndex} unit ${node.nodeIndex}, activation ` +
              `${format(node.value)}, bias ${format(nodeBias(parameters, node))}`
            : `input ${node.nodeIndex}, ${format(node.value)}`,
        };
      },
      edgeAttrs: (edge) => {
        const selected = isSelectedUnit(edgeUnit(edge));
        const scale = mode === "contributions" ? contributionScale : palette.param;
        const value = edge.value ?? 0;
        // Faintness is a statement about the parameter scale, so there is
        // nothing faint about an edge drawn without one.
        const faint =
          showParameters && Math.abs(value) < FAINT_FRACTION * scale.limit;
        return {
          // A faint edge's colour is overridden in CSS by `.is-faint`, which
          // a presentation attribute cannot outrank.
          stroke: showParameters ? scale.css(value) : "var(--ink-dim)",
          "stroke-width": showParameters
            ? strokeWidth(value, scale.limit).toFixed(2)
            : PLAIN_EDGE_WIDTH.toFixed(2),
          class: [selected ? "is-selected" : "", faint ? "is-faint" : ""]
            .filter(Boolean)
            .join(" "),
          "data-key": edgeKey(edge),
          tabindex: "0",
          role: "button",
          "aria-label":
            `weight from layer ${edge.sourceLayerIndex} unit ${edge.sourceNodeIndex} ` +
            `to unit ${edge.targetNodeIndex}, ${format(edge.value)}`,
        };
      },
      // A visible badge, not a tooltip: biases are part of the computation
      // and hiding them behind a hover makes them look optional. The reader
      // can still put the numbers away, which is a different thing from
      // their never having been offered.
      nodeLabel: (node) =>
        !showsValue(node.layerIndex) || node.value === undefined
          ? null
          : format(node.value),
      // With the parameters off every node is a solid ink disc, and the
      // ordinary label — ink, haloed in the panel's colour — is unreadable
      // on one. `is-plain` knocks it out instead (see styles.css). The
      // selected node is no exception: the glow is around it, not in it,
      // so it is the same ink disc as its neighbours.
      nodeLabelAttrs: () => ({
        class: showParameters ? "dn-node-label" : "dn-node-label is-plain",
      }),
      edgeTitle: (edge) =>
        `${mode === "contributions" ? "contribution" : "weight"} ${format(edge.value)}`,
      nodeTitle: (node) =>
        node.layerIndex === 0
          ? `input ${format(node.value)}`
          : `activation ${format(node.value)}, bias ${format(nodeBias(parameters, node))}`,
    });

    // The network was laid out in `NETWORK_BOX`; the frame it is drawn in
    // is wider by the bar's gutter, which nothing is laid out in.
    svg.setAttribute(
      "viewBox",
      `0 0 ${VIEW_BOX.width} ${VIEW_BOX.height}`,
    );

    if (showGraph) {
      decorate(
        svg,
        snapshot,
        mode,
        mode === "contributions" ? contributionScale : palette.param,
        showParameters,
      );
    } else {
      closeUp(svg);
    }
    outputBar(svg, snapshot, palette.output, showSamples);

    container.replaceChildren(svg);
    root = svg;
  }

  /**
   * Two layers the renderer does not provide: the selection's halo, under
   * everything it is a halo for, and a wide transparent line over each
   * edge so a hairline is still clickable. The targets go between the
   * edges and the nodes, or they would swallow clicks meant for a node.
   *
   * **The halo has to be its own layer under `.dn-edges`.** As a CSS
   * filter on the selected elements themselves it was painted at each
   * one's own place in the stacking order, so a selected edge's amber
   * washed over every edge drawn before it and over its own colour's
   * margins — and an edge's colour is a weight, which is the one thing it
   * has to keep saying. Drawn underneath, the halo is only ever seen
   * where it reaches past what it is around.
   */
  function decorate(
    svg: SVGSVGElement,
    snapshot: Snapshot,
    mode: DisplayMode,
    scale: ColorScale,
    showParameters: boolean,
  ): void {
    const edges = svg.querySelector(".dn-edges");
    if (!edges) return;
    const { selection, parameters, trace } = snapshot;

    const glow = document.createElementNS(SVG, "g");
    glow.setAttribute("class", "selection-glow");
    glow.setAttribute("aria-hidden", "true");
    // The halo, which is blurred, and the corridor punched back out of it
    // for each edge to be drawn in, which is not. See `cutouts` below.
    const halo = document.createElementNS(SVG, "g");
    halo.setAttribute("class", "glow-halo");
    const cutouts = document.createElementNS(SVG, "g");
    cutouts.setAttribute("class", "glow-cutout");
    glow.append(halo, cutouts);

    const targets = document.createElementNS(SVG, "g");
    targets.setAttribute("class", "edge-targets");
    targets.setAttribute("aria-hidden", "true");

    for (const edge of layout.edges) {
      const value =
        mode === "contributions"
          ? edgeContribution(parameters, trace.act, edge)
          : edgeWeight(parameters, edge);

      if (sameUnit(edgeUnit(edge), selection)) {
        // The edge's own width plus the spread, so the halo is a margin
        // either side of it however thick the weight made it.
        const drawn = showParameters
          ? strokeWidth(value ?? 0, scale.limit)
          : PLAIN_EDGE_WIDTH;
        const band = document.createElementNS(SVG, "line");
        setLine(band, edge);
        band.setAttribute("stroke-width", (drawn + 2 * GLOW_SPREAD).toFixed(2));
        halo.append(band);
        // And the corridor the edge itself will be drawn in, filled with
        // the panel's own colour. nnet-svg draws every edge at
        // `stroke-opacity: 0.25`, so an edge is a window: the halo under
        // it came through at three quarters strength and the selected
        // edges read as amber bands with no weight colour left in them.
        // Painting the panel back in first is what a mask would do, for
        // a fraction of the machinery, and leaves the edge looking
        // exactly as it does anywhere else.
        const corridor = document.createElementNS(SVG, "line");
        setLine(corridor, edge);
        corridor.setAttribute("stroke-width", drawn.toFixed(2));
        cutouts.append(corridor);
      }

      const target = document.createElementNS(SVG, "line");
      setLine(target, edge);
      target.setAttribute("class", "edge-target");
      target.setAttribute("data-key", edgeKey(edge));
      const title = document.createElementNS(SVG, "title");
      title.textContent =
        `${mode === "contributions" ? "contribution" : "weight"} ${format(value)}`;
      target.append(title);
      targets.append(target);
    }

    // The selected node's own halo, in the same layer: under the edges
    // too, so an edge arriving at the node is drawn over it rather than
    // through a wash of amber. It needs no corridor punched out of it --
    // a node's disc is opaque, unlike an edge.
    for (const item of layout.items) {
      if (item.kind !== "node" || !sameUnit(nodeUnit(item), selection)) continue;
      const ring = document.createElementNS(SVG, "circle");
      ring.setAttribute("cx", item.x.toFixed(2));
      ring.setAttribute("cy", item.y.toFixed(2));
      ring.setAttribute(
        "r",
        (layout.nodeRadius + layout.nodeStrokeWidth / 2 + GLOW_SPREAD).toFixed(2),
      );
      halo.append(ring);
    }

    svg.insertBefore(glow, edges);
    edges.after(targets);
  }

  /**
   * The network closed up: one box in place of the edges and the hidden
   * units, from the right edge of the input column to the left edge of the
   * output node.
   *
   * The two switches above this one take things off the diagram; this one
   * takes the diagram away and leaves the function -- these inputs, that
   * output, and something in between -- which is the picture every panel
   * but this one is already drawing. So it is also the honest form of the
   * question the explorer asks: what the box does to a number is what the
   * other panels are showing, and opening it is what this panel adds.
   *
   * An outline with a light fill rather than a solid block, because a mass
   * of ink between the nodes would read as a thing in the figure rather
   * than as a part of it left closed; "Inputs" and "Output" read up the
   * inside of its two vertical edges, so it says which way the function
   * runs with no number on it anywhere.
   *
   * It is drawn under the renderer's label layer, so the input and output
   * numbers stay legible where the box overruns their discs, and it takes
   * no pointer events (styles.css): the output node is still clickable
   * through the half of it the box covers.
   */
  function closeUp(svg: SVGSVGElement): void {
    svg.querySelector(".dn-edges")?.remove();
    // Every item the renderer draws carries its layer index -- an ellipsis
    // glyph as much as a node -- so this empties the hidden columns
    // whatever they happen to be made of.
    for (const item of Array.from(
      svg.querySelectorAll<SVGElement>(".dn-items > [data-layer-index]"),
    )) {
      const layer = Number(item.getAttribute("data-layer-index"));
      if (layer > 0 && layer < lastLayer) item.remove();
    }

    const group = document.createElementNS(SVG, "g");
    group.setAttribute("class", "closed-network");
    group.setAttribute("role", "img");
    group.setAttribute(
      "aria-label",
      `the network closed: ${layerSizes.join("-")}, with one box in place of ` +
        "the edges and the hidden units",
    );
    const rect = document.createElementNS(SVG, "rect");
    rect.setAttribute("x", block.x.toFixed(2));
    rect.setAttribute("y", block.y.toFixed(2));
    rect.setAttribute("width", block.width.toFixed(2));
    rect.setAttribute("height", block.height.toFixed(2));
    rect.setAttribute("class", "network-block");
    const middle = block.y + block.height / 2;
    group.append(
      rect,
      rotatedLabel(
        "Inputs",
        block.x + BLOCK_LABEL_INSET,
        middle,
        "network-block-label",
      ),
      rotatedLabel(
        "Output",
        block.x + block.width - BLOCK_LABEL_INSET,
        middle,
        "network-block-label",
      ),
    );

    const labels = svg.querySelector(".dn-labels");
    if (labels) svg.insertBefore(group, labels);
    else svg.append(group);
  }

  /**
   * The output scale stood up in the right-hand gutter, with the prediction
   * marked on its left and the probed sample's target on its right.
   *
   * The output node already carries the prediction, as its number, and the
   * bar is the axis that number lives on -- the same red/blue scale the
   * map and the slices are drawn on -- so the two numbers the loss is made
   * of are a pair of marks on one scale rather than two printed numbers
   * the reader has to relate. Which is also why the bar is this panel's
   * and not the inputs panel's: the comparison belongs where the
   * prediction is produced. It is the only output-family colour in the
   * panel, and that is the point of it: the nodes and edges are the
   * parameters, the gutter is the output, and nothing is both.
   *
   * Drawn only when the samples are visible AND the probe is on one of
   * them, which is both of the conditions the reader can see. A target
   * exists for a free probe too on a generator with an analytic one, but
   * marking it would put a number on the bar with nothing on screen to say
   * where it came from; a sample's target is a dot the reader put the probe
   * on. Samples hidden is the same argument from the other side: the dot
   * the mark refers to would not be drawn.
   *
   * A classifier's target is a class label rather than a point on the logit
   * axis the bar spans, so its marker goes to the end of the scale its class
   * wants -- exactly the convention the map uses for the same sample
   * (`view/inputoutput.ts`), and the reason the limit itself is computed
   * without the targets (PLAN.md section 3).
   */
  function outputBar(
    svg: SVGSVGElement,
    snapshot: Snapshot,
    scale: ColorScale,
    showSamples: boolean,
  ): void {
    const { target, probe, probability, trace } = snapshot;
    if (!showSamples || probe.kind !== "sample" || target === null) return;
    const output = trace.act[lastLayer][0];
    const isClassifier = probability !== null;
    // The class label is not on this axis; the end of the scale its class
    // wants is where the map draws the same sample.
    const targetMark = isClassifier
      ? (target > 0.5 ? scale.limit : -scale.limit)
      : target;

    const group = document.createElementNS(SVG, "g");
    group.setAttribute("class", "output-bar");
    group.setAttribute("role", "img");
    group.setAttribute(
      "aria-label",
      `output scale from −${scale.limit} to ${scale.limit}: ` +
        `prediction ${format(output)}, ` +
        (isClassifier
          ? `target class ${format(target)}, marked at the end of the scale`
          : `target ${format(target)}`),
    );

    // Bottom to top, so the band a value lands in is the colour the value
    // itself gets: the same orientation as the slices, where the output
    // grows upward.
    const band = BAR.height / BAR.bands;
    for (let index = 0; index < BAR.bands; index += 1) {
      const centre = scale.limit * (1 - (2 * (index + 0.5)) / BAR.bands);
      const rect = document.createElementNS(SVG, "rect");
      rect.setAttribute("x", String(BAR.x));
      rect.setAttribute("y", (BAR.top + index * band).toFixed(2));
      rect.setAttribute("width", String(BAR.width));
      // A hair of overlap, or the seams between bands show as pale lines.
      rect.setAttribute("height", (band + 0.5).toFixed(2));
      rect.setAttribute("fill", scale.css(centre));
      rect.setAttribute("class", "output-bar-band");
      group.append(rect);
    }
    // A frame, because the bands either side of zero are the panel's own
    // colour: without it the bar would look broken in the middle.
    const frame = document.createElementNS(SVG, "rect");
    frame.setAttribute("x", String(BAR.x));
    frame.setAttribute("y", String(BAR.top));
    frame.setAttribute("width", String(BAR.width));
    frame.setAttribute("height", String(BAR.height));
    frame.setAttribute("class", "output-bar-frame");
    group.append(frame);

    group.append(
      marker(barY(output, scale), "left", `prediction ${format(output)}`),
      marker(
        barY(targetMark, scale),
        "right",
        isClassifier ? `target class ${format(target)}` : `target ${format(target)}`,
      ),
    );
    // Rotated, like the tensor panel's row labels: a horizontal "target"
    // would need a gutter wider than the bar it labels.
    group.append(
      rotatedLabel("target", BAR_LABEL_X, labelRow(barY(targetMark, scale))),
    );
    svg.append(group);
  }

  /** The label's row: its marker's, kept far enough in to fit beside it. */
  function labelRow(y: number): number {
    return Math.min(
      BAR.top + BAR.height - BAR_LABEL_HALF,
      Math.max(BAR.top + BAR_LABEL_HALF, y),
    );
  }

  /** One marker: a triangle whose tip touches the bar at its own row. */
  function marker(y: number, side: "left" | "right", title: string): SVGElement {
    const tip = side === "left" ? BAR.x : BAR.x + BAR.width;
    const base = side === "left" ? tip - MARKER : tip + MARKER;
    const node = document.createElementNS(SVG, "polygon");
    node.setAttribute(
      "points",
      `${base.toFixed(2)},${(y - MARKER_HALF).toFixed(2)} ` +
        `${base.toFixed(2)},${(y + MARKER_HALF).toFixed(2)} ` +
        `${tip.toFixed(2)},${y.toFixed(2)}`,
    );
    node.setAttribute("class", `output-marker is-${side}`);
    const caption = document.createElementNS(SVG, "title");
    caption.textContent = title;
    node.append(caption);
    return node;
  }

  /**
   * Where a value sits on the bar, pinned to its ends beyond the scale.
   *
   * The scale is the dataset's own targets and a prediction is free to
   * leave them — `Randomize all` leaves them all at once — so a marker
   * can only be honest about which end a value ran past. The value itself
   * stays in the marker's title and on the node's badge.
   */
  function barY(value: number, scale: ColorScale): number {
    const fraction = (scale.limit - value) / (2 * scale.limit);
    return BAR.top + BAR.height * Math.min(1, Math.max(0, fraction));
  }

  /**
   * `undefined` for a click that missed everything, as distinct from `null`
   * for an input node, which is a hit on something that owns no parameters.
   *
   * The two part company only on the keyboard: a click on either clears the
   * selection, while a key press on something that is not a node or an edge
   * is not aimed at the figure at all and is left alone.
   */
  function unitFromTarget(target: EventTarget | null): UnitRef | null | undefined {
    if (!(target instanceof Element)) return undefined;
    const key = target.closest("[data-key]")?.getAttribute("data-key");
    if (!key) return undefined;
    const [kind, a, b, c] = key.split(":");
    if (kind === "e") {
      // The unit the edge feeds, not the edge: clicking one weight selects
      // the whole of the destination neuron's z = Σ wᵢaᵢ + b.
      return edgeUnit({ sourceLayerIndex: Number(a), targetNodeIndex: Number(c) });
    }
    return nodeUnit({ layerIndex: Number(a), nodeIndex: Number(b) });
  }

  /**
   * A click anywhere in the figure. On a node or an edge it selects that
   * unit; anywhere else -- the panel's own background, the closed box, the
   * output bar, an input node -- it clears the selection. That is why the
   * listener is on the container rather than on the SVG: the drawing is
   * centred in whatever height the panel has, and the blank room above and
   * below it is as much "outside the nodes" as the blank room beside them.
   */
  function handleActivate(event: Event): void {
    onSelect(unitFromTarget(event.target) ?? null);
  }

  /**
   * Enter or space on a focused node or edge. Unlike a click this does not
   * clear: the only things that take focus here are the nodes and the
   * edges, so a key press that reaches anything else was not aimed at the
   * figure.
   */
  function handleKey(event: KeyboardEvent): void {
    if (event.key !== "Enter" && event.key !== " ") return;
    const unit = unitFromTarget(event.target);
    if (unit === undefined) return;
    event.preventDefault();
    onSelect(unit);
  }

  container.addEventListener("click", handleActivate);
  container.addEventListener("keydown", handleKey);

  return {
    render,
    svg: () => {
      if (!root) throw new Error("render() before using the svg");
      return root;
    },
    destroy() {
      container.removeEventListener("click", handleActivate);
      container.removeEventListener("keydown", handleKey);
      container.replaceChildren();
      root = null;
    },
  };
}

export function format(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  if (!Number.isFinite(value)) return Number.isNaN(value) ? "NaN" : value > 0 ? "+∞" : "−∞";
  if (value === 0) return "0";
  const magnitude = Math.abs(value);
  if (magnitude >= 1e4 || magnitude < 1e-3) return value.toExponential(2);
  return value.toFixed(magnitude >= 100 ? 1 : 3);
}

/**
 * Text turned on its side, centred on the row it labels.
 *
 * The same device as the tensor panel's row labels, for the same reason: a
 * horizontal word here would need a gutter wider than the thing it names.
 */
function rotatedLabel(
  text: string,
  x: number,
  y: number,
  className = "output-bar-label",
): SVGElement {
  const node = document.createElementNS(SVG, "text");
  node.setAttribute("x", x.toFixed(2));
  node.setAttribute("y", y.toFixed(2));
  node.setAttribute("text-anchor", "middle");
  node.setAttribute("transform", `rotate(-90 ${x.toFixed(2)} ${y.toFixed(2)})`);
  node.setAttribute("class", className);
  node.textContent = text;
  return node;
}

interface Segment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

function setLine(line: SVGElement, edge: Segment): void {
  line.setAttribute("x1", edge.x1.toFixed(2));
  line.setAttribute("y1", edge.y1.toFixed(2));
  line.setAttribute("x2", edge.x2.toFixed(2));
  line.setAttribute("y2", edge.y2.toFixed(2));
}

interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Where the closed box goes, measured off the same layout the renderer
 * draws from: across the gap between the input column and the output node,
 * and tall enough to cover every node in the diagram.
 *
 * Every node, not every hidden node: a linear model is 2-1 and has no
 * hidden layer at all -- the catalog has four of those -- so the only rows
 * there are to measure are the ones the box does not stand in for. Half
 * the node stroke as well as the radius, or the box would stop just inside
 * the outline of the discs it reaches to.
 */
function closedBox(layout: DenseNetworkLayout, lastLayer: number): Box {
  const nodes = layout.items.filter(
    (item): item is LayoutNodeItem => item.kind === "node",
  );
  const reach = layout.nodeRadius + layout.nodeStrokeWidth / 2;
  const column = (layer: number) =>
    nodes.filter((node) => node.layerIndex === layer).map((node) => node.x);
  const left = Math.max(...column(0)) + reach;
  const right = Math.min(...column(lastLayer)) - reach;
  const rows = nodes.map((node) => node.y);
  const top = Math.min(...rows) - reach;
  return {
    x: left,
    y: top,
    width: right - left,
    height: Math.max(...rows) + reach - top,
  };
}
