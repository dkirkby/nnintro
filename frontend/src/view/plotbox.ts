/**
 * How the two parameter plots are sized, which is one decision for both.
 *
 * "Parameters → output" and "Parameters → loss" are read against each
 * other: the same parameters, the same x axis, the same curve in ink. So
 * they are the same width in panels of the same width (one shared grid, see
 * `.param-editor, .loss-editor` in styles.css) and they take their height
 * the same way, from here.
 *
 * The x axis stays a fixed 300 units wide whatever the panel does, because
 * that is the parameter scale and everything drawn in it is in those units.
 * What changes is **how many units tall the box is**: the plot is told the
 * shape of the box CSS put it in, and sets its `viewBox` to match, so the
 * drawing fills the room exactly at a uniform scale. The alternative —
 * `preserveAspectRatio="none"` — would stretch the dots into ellipses and
 * the labels with them.
 */

/** The width of both plots' own coordinate system, in their own units. */
export const PLOT_WIDTH = 300;

/**
 * The height to draw at before anything has been measured.
 *
 * Also the height in a test: jsdom lays nothing out, so every box is 0×0
 * and this is what the plots use there. It is the shape they had when
 * their geometry was written down.
 */
export const DEFAULT_PLOT_HEIGHT = 140;

/**
 * How short and how tall a plot is allowed to be, in its own units.
 *
 * The floor stops a wide, short panel from shrinking the frame to a strip
 * with the ticks on top of each other; the ceiling stops a narrow, tall one
 * from stretching it into a column where the text is a tenth of the height.
 * Outside this range the box is filled anyway, with the drawing centred in
 * it, which is the ordinary `meet` behaviour.
 */
const MIN_PLOT_HEIGHT = 80;
const MAX_PLOT_HEIGHT = 260;

/**
 * The height to draw at, in plot units, for a box of this pixel size.
 *
 * Nothing measured yet — a box of zero, which is what jsdom reports and
 * what a panel folded to its title bar reports — keeps the default rather
 * than collapsing the drawing to nothing.
 */
export function plotHeightFor(width: number, height: number): number {
  if (!(width > 0) || !(height > 0)) return DEFAULT_PLOT_HEIGHT;
  const wanted = (PLOT_WIDTH * height) / width;
  return Math.round(Math.max(MIN_PLOT_HEIGHT, Math.min(MAX_PLOT_HEIGHT, wanted)));
}

/**
 * Watch a plot's box and say when the height it should draw at changes.
 *
 * Returns the teardown. Where there is no `ResizeObserver` — jsdom — this
 * does nothing at all and the plot keeps the default height, which is what
 * every test's arithmetic is written against.
 *
 * The callback is only called on a *change*, and redrawing cannot change
 * the box (the element's size comes from CSS; only the `viewBox` inside it
 * moves), so this cannot feed itself.
 */
export function observePlotBox(
  figure: HTMLElement,
  onHeight: (height: number) => void,
): () => void {
  if (typeof ResizeObserver === "undefined") return () => {};
  const observer = new ResizeObserver(() => {
    onHeight(plotHeightFor(figure.clientWidth, figure.clientHeight));
  });
  observer.observe(figure);
  return () => observer.disconnect();
}
