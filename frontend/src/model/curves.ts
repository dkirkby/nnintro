/**
 * What the output, or the loss, would be if one parameter were different.
 *
 * For each parameter in turn, every other parameter and the input are held
 * exactly where they are and that one is swept across the parameter scale.
 * Superimposed, the curves are the network's sensitivity to each of its
 * parameters at this input, read off directly rather than inferred from a
 * gradient: the slope at the current value *is* ∂ŷ/∂θ, and a ReLU kink is
 * the bend where that unit switches on or off.
 *
 * Every curve passes through the current output at the current value, which
 * is why the dots all land on one horizontal line.
 *
 * The caller names the parameters to sweep — the selected unit's, in the
 * order the panel lists them (`unitParameters`) — rather than all of them:
 * a thicket of every weight in the network invited comparisons between
 * parameters that have nothing to do with each other.
 */

import { forward, splitLoss } from "./evaluate.js";
import type {
  Activation,
  DatasetSamples,
  LayerParameters,
  ParameterRef,
  Split,
  Task,
} from "./types.js";

export interface ParameterCurve {
  ref: ParameterRef;
  /** The swept values, from −limit up to +limit. */
  values: number[];
  /** The output at each swept value, with everything else held. */
  outputs: number[];
  /** Where this parameter is now … */
  current: number;
  /** … and the output there, which is the same for every curve. */
  output: number;
}

export interface LossCurve {
  ref: ParameterRef;
  /** The swept values, from −limit up to +limit. */
  values: number[];
  /** The split's mean loss at each swept value, with everything else held. */
  losses: number[];
  /** Where this parameter is now … */
  current: number;
  /** … and the mean loss there, which is the same for every curve. */
  loss: number;
}

export const DEFAULT_CURVE_SAMPLES = 121;

/**
 * How many values each loss curve is sampled at.
 *
 * A third of what the output sweeps use, because each value costs a pass
 * over the whole training split rather than one forward pass: the output
 * curves are 121 single evaluations and these are 41 × a few hundred.
 * This is the one quantity on screen expensive enough to be felt — at 61
 * points a drag on the widest unit of the deepest net cost 27 ms a step,
 * and at 41 it costs 20, which is the difference between a slider that
 * stutters and one that does not. What is given up is nothing a reader
 * can see: the shape is a broad bowl with at most a ReLU crease in it,
 * and 41 points draw that at any width this plot is ever given.
 */
export const DEFAULT_LOSS_SAMPLES = 41;

/** Every parameter, in a stable order: each layer's weights, then its biases. */
export function parameterRefs(parameters: LayerParameters[]): ParameterRef[] {
  const refs: ParameterRef[] = [];
  parameters.forEach((layer, index) => {
    layer.W.forEach((row, out) => {
      row.forEach((_, input) => refs.push({ kind: "weight", layer: index, out, in: input }));
    });
    layer.b.forEach((_, out) => refs.push({ kind: "bias", layer: index, out }));
  });
  return refs;
}

export function parameterCurves(
  parameters: LayerParameters[],
  activation: Activation,
  x: number[],
  limit: number,
  refs: ParameterRef[],
  samples: number = DEFAULT_CURVE_SAMPLES,
): ParameterCurve[] {
  // One working copy, mutated and put back: the caller's parameters are the
  // explorer's own state and must come out of this untouched.
  const working = parameters.map((layer) => ({
    W: layer.W.map((row) => row.slice()),
    b: layer.b.slice(),
  }));

  return refs.map((ref) => {
    const current = read(working, ref);
    const values: number[] = [];
    const outputs: number[] = [];
    for (let i = 0; i < samples; i += 1) {
      const value = -limit + ((2 * limit) / (samples - 1)) * i;
      write(working, ref, value);
      values.push(value);
      outputs.push(forward(working, activation, x).output);
    }
    write(working, ref, current);
    return { ref, values, outputs, current, output: forward(working, activation, x).output };
  });
}

/**
 * What the split's mean loss would be if one parameter were different.
 *
 * The same sweep as `parameterCurves`, measuring the objective instead of
 * the output: for each parameter in turn, every other parameter is held and
 * that one is swept across the parameter scale, with the whole split
 * re-evaluated at each step. Superimposed, the curves are the loss surface
 * cut along each of this unit's axes — the bowl the gradient points down,
 * read off directly rather than inferred.
 *
 * Every curve passes through the current loss at its own current value, so
 * the dots land on one horizontal line, exactly as in the output sweeps.
 * The probe plays no part: this is the objective over a split, not the loss
 * at one point.
 */
export function lossCurves(
  parameters: LayerParameters[],
  activation: Activation,
  task: Task,
  samples: DatasetSamples,
  split: Split,
  limit: number,
  refs: ParameterRef[],
  resolution: number = DEFAULT_LOSS_SAMPLES,
): LossCurve[] {
  // One working copy, mutated and put back: the caller's parameters are the
  // explorer's own state and must come out of this untouched.
  const working = parameters.map((layer) => ({
    W: layer.W.map((row) => row.slice()),
    b: layer.b.slice(),
  }));
  const loss = splitLoss(working, activation, task, samples, split);

  return refs.map((ref) => {
    const current = read(working, ref);
    const values: number[] = [];
    const losses: number[] = [];
    for (let i = 0; i < resolution; i += 1) {
      const value = -limit + ((2 * limit) / (resolution - 1)) * i;
      write(working, ref, value);
      values.push(value);
      losses.push(splitLoss(working, activation, task, samples, split));
    }
    write(working, ref, current);
    return { ref, values, losses, current, loss };
  });
}

function read(parameters: LayerParameters[], ref: ParameterRef): number {
  return ref.kind === "weight"
    ? parameters[ref.layer].W[ref.out][ref.in]
    : parameters[ref.layer].b[ref.out];
}

/** In place, on the private working copy only: the shared contract elsewhere
 *  is that a parameter set is never mutated (`model/types.ts`). */
function write(parameters: LayerParameters[], ref: ParameterRef, value: number): void {
  if (ref.kind === "weight") parameters[ref.layer].W[ref.out][ref.in] = value;
  else parameters[ref.layer].b[ref.out] = value;
}
