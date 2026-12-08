/**
 * Explorer state: an immutable baseline, an editable working copy, and one
 * versioned evaluation snapshot that every view consumes.
 *
 * Two rules hold this together:
 *  - The snapshot is recomputed synchronously on every change. Animation
 *    reads it; animation never produces it.
 *  - An edit never clears the selection. Students edit the thing they have
 *    selected and then look at it, so losing the selection on edit would
 *    break the core interaction (a Stage 0 exit condition).
 *
 * The selection is a *unit*, not a single parameter: a neuron and
 * everything feeding it is the smallest thing worth looking at, since a
 * lone weight is not a quantity the network computes anything with. It can
 * also be **empty**, and starts that way — the explorer opens on the
 * network as a whole, and the panels that are about one unit stay empty
 * until the reader picks one. Clicking anything in the network diagram
 * that is not a node or an edge empties it again.
 */

import {
  forward,
  hiddenActivation,
  inputSensitivity,
  pointGradient,
  pointLoss,
  probabilitySensitivity,
  sigmoid,
  splitObjective,
  type SplitObjective,
  type Trace,
} from "./model/evaluate.js";
import { randomParameters } from "./model/random.js";
import {
  cloneParameters,
  describeParameter,
  readParameter,
  sameParameter,
  writeParameter,
  sameUnit,
  type Activation,
  type Checkpoint,
  type LayerParameters,
  type ParameterRef,
  type UnitRef,
} from "./model/types.js";

/**
 * Where the probe opens, in each input, clamped into that input's own
 * domain. Not the centre: the map draws its axes through the origin, and a
 * probe sitting on them would hide them and zero out every input term of
 * the first layer's sums.
 */
export const OPENING_PROBE = 0.5;

/**
 * The generators' targets at an arbitrary point, mirrored from
 * `src/nnintro/datasets.py`.
 *
 * This is a genuine duplication of the pipeline's formulas, and it exists
 * because a freely dragged probe is not a sample: nothing in the asset can
 * tell the browser what the target is at a point the pipeline never
 * sampled. Keyed by dataset id, and checked at construction against the
 * asset's own `hasAnalyticTarget`, so adding a dataset to the catalog
 * without adding it here fails immediately and loudly instead of silently
 * dropping the target and the point loss from every free probe.
 *
 * A stochastic classification dataset has no entry on purpose: there is no
 * label at an arbitrary point and the explorer must not invent one
 * (PLAN.md section 3).
 */
const ANALYTIC_TARGETS: Record<string, (x: number[]) => number> = {
  "tilted-plane": (x) => 0.5 * x[0] - 0.3 * x[1] + 0.2,
  "curved-surface": (x) => Math.sin(Math.PI * x[0]) * Math.cos(Math.PI * x[1]),
};

export type Provenance =
  | { kind: "pretrained"; checkpointId: string }
  | { kind: "random"; seed: number }
  | { kind: "modified"; from: Provenance; edits: number }
  /**
   * Gradient steps taken in the browser.
   *
   * Counted but not labeled with the learning rate: η is a control on
   * screen and can change between steps, so a provenance that recorded it
   * would either lie about the earlier ones or grow a clause per rate. The
   * honest bounded summary is how many steps were taken from what.
   */
  | { kind: "stepped"; from: Provenance; steps: number };

export function describeProvenance(provenance: Provenance): string {
  switch (provenance.kind) {
    case "pretrained":
      return `Pre-trained (${provenance.checkpointId})`;
    case "random":
      return `Random (seed ${provenance.seed})`;
    case "modified": {
      const edits = provenance.edits === 1 ? "1 edit" : `${provenance.edits} edits`;
      return `Modified from ${describeProvenance(provenance.from)} — ${edits}`;
    }
    case "stepped": {
      const steps =
        provenance.steps === 1 ? "1 gradient step" : `${provenance.steps} gradient steps`;
      return `${describeProvenance(provenance.from)} — ${steps}`;
    }
  }
}

/** A probe is either a dataset sample (which has a target) or a free point. */
export type Probe =
  | { kind: "sample"; index: number }
  | { kind: "free"; x: number[] };

export interface Snapshot {
  /** Increments on every change; stale async work compares against it. */
  version: number;
  parameters: LayerParameters[];
  provenance: Provenance;
  /**
   * The selected unit: its bias and every weight feeding it. Null when
   * nothing is selected, which is where the explorer opens; the panels
   * that are about one unit clear themselves on it.
   */
  selection: UnitRef | null;
  probe: Probe;
  x: number[];
  trace: Trace;
  /** d(output)/dx. For a classifier this is the logit sensitivity. */
  inputSensitivity: number[];
  /** Present only for a classifier, and labeled as such in the UI. */
  probability: number | null;
  probabilitySensitivity: number[] | null;
  /** Null when the probe has no defined target; never invented. */
  target: number | null;
  pointLoss: number | null;
  pointGradient: LayerParameters[] | null;
  train: SplitObjective;
  test: SplitObjective;
}

/** What one edit did, retained so the UI can show actual deltas. */
export interface EditRecord {
  ref: ParameterRef;
  before: number;
  after: number;
  /** The snapshot from immediately before the edit, frozen for comparison. */
  previous: Snapshot;
}

export interface Explorer {
  readonly checkpoint: Checkpoint;
  snapshot(): Snapshot;
  lastEdit(): EditRecord | null;
  subscribe(listener: (snapshot: Snapshot) => void): () => void;

  /** Null clears the selection, which is a state like any other. */
  selectUnit(unit: UnitRef | null): void;
  setProbe(probe: Probe): void;
  setParameter(ref: ParameterRef, value: number): void;
  /** One step of gradient descent on the training split, at this η. */
  gradientStep(eta: number): void;

  loadPretrained(): void;
  randomize(seed?: number): void;
  restoreParameter(ref: ParameterRef): void;
  restoreBaseline(): void;
}

/** A set of parameters and where it came from: the baseline is one of these. */
interface ParameterState {
  parameters: LayerParameters[];
  provenance: Provenance;
}

export function createExplorer(checkpoint: Checkpoint): Explorer {
  const activation: Activation = hiddenActivation(checkpoint.architecture);
  const { dataset } = checkpoint;
  const analytic = ANALYTIC_TARGETS[dataset.id] ?? null;
  if (dataset.hasAnalyticTarget && analytic === null) {
    throw new Error(
      `${dataset.id} declares an analytic target but the browser has no ` +
        `formula for it: add one to ANALYTIC_TARGETS, or a free probe will ` +
        `silently lose its target and its point loss`,
    );
  }

  let baseline: ParameterState = {
    parameters: cloneParameters(checkpoint.parameters),
    provenance: { kind: "pretrained", checkpointId: checkpoint.checkpointId },
  };
  let parameters = cloneParameters(baseline.parameters);
  let provenance: Provenance = baseline.provenance;
  // Nothing, so the explorer opens on the network as a whole rather than
  // on one neuron of it: the first thing a reader meeting the diagram
  // looks at is its shape, and the unit panels fill in when they pick a
  // unit. It used to open on the output unit, for the parameters nearest
  // the prediction; that made the panels about a choice nobody had made.
  let selection: UnitRef | null = null;
  // The input space opens with no samples drawn, so the probe starts off the
  // origin and off sample 0: away from the axes it draws, with both inputs
  // non-zero, so every term of the first neuron's sum is a real number. The
  // first thing to do with that panel is move this.
  let probe: Probe = {
    kind: "free",
    x: dataset.domain.map(([lo, hi]) => Math.min(hi, Math.max(lo, OPENING_PROBE))),
  };
  let version = 0;
  let edit: EditRecord | null = null;

  const listeners = new Set<(snapshot: Snapshot) => void>();
  let current = evaluate();

  function probePoint(): { x: number[]; target: number | null } {
    if (probe.kind === "sample") {
      return {
        x: dataset.samples.x[probe.index],
        target: dataset.samples.y[probe.index],
      };
    }
    // A free probe gets a target only where the generator defines one at
    // every point. A stochastic classification dataset does not, and an
    // arbitrary point is not silently given a label.
    const target = analytic === null ? null : analytic(probe.x);
    return { x: probe.x, target };
  }

  function evaluate(): Snapshot {
    const { x, target } = probePoint();
    const trace = forward(parameters, activation, x);
    const sensitivity = inputSensitivity(parameters, activation, trace);
    const isClassifier = dataset.task === "classification";
    return {
      version,
      parameters,
      provenance,
      selection,
      probe,
      x,
      trace,
      inputSensitivity: sensitivity,
      probability: isClassifier ? sigmoid(trace.output) : null,
      probabilitySensitivity: isClassifier
        ? probabilitySensitivity(trace.output, sensitivity)
        : null,
      target,
      pointLoss:
        target === null ? null : pointLoss(trace.output, target, dataset.task),
      pointGradient:
        target === null
          ? null
          : pointGradient(parameters, activation, trace, target, dataset.task),
      train: splitObjective(parameters, activation, dataset.task, dataset.samples, "train"),
      test: splitObjective(parameters, activation, dataset.task, dataset.samples, "test"),
    };
  }

  function commit(): void {
    version += 1;
    current = evaluate();
    for (const listener of listeners) listener(current);
  }

  /** Replace the working parameters. */
  function replace(next: LayerParameters[], nextProvenance: Provenance): void {
    parameters = next;
    provenance = nextProvenance;
    // Selection deliberately survives: see the module comment.
    commit();
  }

  function markModified(): Provenance {
    return provenance.kind === "modified"
      ? { ...provenance, edits: provenance.edits + 1 }
      : { kind: "modified", from: provenance, edits: 1 };
  }

  function markStepped(): Provenance {
    return provenance.kind === "stepped"
      ? { ...provenance, steps: provenance.steps + 1 }
      : { kind: "stepped", from: provenance, steps: 1 };
  }

  return {
    checkpoint,
    snapshot: () => current,
    lastEdit: () => edit,
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },

    selectUnit(unit) {
      if (sameUnit(unit, selection)) return;
      selection = unit;
      edit = null;
      commit();
    },

    setProbe(next) {
      probe = next;
      edit = null;
      commit();
    },

    setParameter(ref, value) {
      if (!Number.isFinite(value)) {
        throw new RangeError(
          `${describeParameter(ref)} must be finite, got ${value}`,
        );
      }
      const before = readParameter(parameters, ref);
      if (before === value) return;
      // Recorded BEFORE commit: `replace` notifies subscribers, and they
      // read `lastEdit()` to build the ripple and the predicted-vs-actual
      // comparison. Assigning after would hand them the previous edit.
      edit = { ref, before, after: value, previous: current };
      replace(writeParameter(parameters, ref, value), markModified());
    },

    /**
     * One step of full-batch gradient descent on the training split.
     *
     * θ ← θ − η ∂L/∂θ, every parameter at once, where L is the **mean**
     * training loss and the gradient is the gradient of that mean —
     * `snapshot.train.gradient`, already computed for this state, never an
     * average of per-example gradient magnitudes (PLAN.md section 5). The
     * same number the sweeps panel draws its tangent from, so the tangent
     * predicts the step the button takes.
     *
     * Nothing guards η: a step large enough to overshoot the minimum and
     * climb the far wall is the thing a learning rate is for, and a reader
     * who never sees it has not met the parameter.
     */
    gradientStep(eta) {
      if (!Number.isFinite(eta)) {
        throw new RangeError(`learning rate must be finite, got ${eta}`);
      }
      const gradient = current.train.gradient;
      const next = parameters.map((layer, index) => ({
        W: layer.W.map((row, out) =>
          row.map((value, input) => value - eta * gradient[index].W[out][input]),
        ),
        b: layer.b.map((value, out) => value - eta * gradient[index].b[out]),
      }));
      // Not an edit: a step moves every parameter, so there is no single
      // before-and-after for anything downstream to compare.
      edit = null;
      replace(next, markStepped());
    },

    loadPretrained() {
      baseline = {
        parameters: cloneParameters(checkpoint.parameters),
        provenance: { kind: "pretrained", checkpointId: checkpoint.checkpointId },
      };
      edit = null;
      replace(cloneParameters(baseline.parameters), baseline.provenance);
    },

    randomize(seed = Math.floor(Math.random() * 1e9)) {
      // The actual parameters are recorded, not just the seed.
      baseline = {
        parameters: randomParameters(
          checkpoint.architecture.layerSizes,
          activation,
          seed,
        ),
        provenance: { kind: "random", seed },
      };
      edit = null;
      replace(cloneParameters(baseline.parameters), baseline.provenance);
    },

    restoreParameter(ref) {
      const value = readParameter(baseline.parameters, ref);
      const before = readParameter(parameters, ref);
      if (before === value) return;
      // Recorded BEFORE commit: `replace` notifies subscribers, and they
      // read `lastEdit()` to build the ripple and the predicted-vs-actual
      // comparison. Assigning after would hand them the previous edit.
      edit = { ref, before, after: value, previous: current };
      replace(writeParameter(parameters, ref, value), markModified());
    },

    restoreBaseline() {
      edit = null;
      replace(cloneParameters(baseline.parameters), baseline.provenance);
    },
  };
}

export { sameParameter, sameUnit };
