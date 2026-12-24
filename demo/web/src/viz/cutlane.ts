// Where each sentence of a text sits on one horizontal lane: blocks as wide as
// their tokens, a narrow gap between two sentences and a wider one where a
// paragraph (or anything stronger) ends. Pure and tested by
// test/vizcutlane.test.ts; both chunking figures (`run cuts`, `run solve`)
// draw from it, so the two pictures line up.

/** The placed lane. `x[i]` and `w[i]` place sentence i; `gap[i]` is the middle
 *  of the gap after sentence i (after the last one, its right edge);
 *  `scale` is user units per token. */
export interface Lane {
  x: number[];
  w: number[];
  gap: number[];
  scale: number;
}

/** The narrowest a sentence is drawn, in user units. */
export const MIN_BLOCK = 4;
/** The gap inside a paragraph and the gap where a paragraph ends. */
export const GAP = 3;
export const WIDE_GAP = 9;

/** Lays out `tokens` across exactly `width` units. `wide[i]` says the gap after
 *  sentence i is a paragraph break or stronger. Widths are proportional to
 *  tokens once the gaps are taken out, never under MIN_BLOCK. */
export function lane(tokens: number[], wide: boolean[], width: number): Lane {
  const n = tokens.length;
  const x: number[] = [];
  const w: number[] = [];
  const gap: number[] = [];
  if (n === 0) return { x, w, gap, scale: 0 };
  // Gaps are shrunk together when a very narrow lane cannot hold them.
  let gaps = 0;
  for (let i = 0; i < n - 1; i++) gaps += wide[i] ? WIDE_GAP : GAP;
  const room = Math.max(width - n * MIN_BLOCK, 0);
  const squeeze = gaps > room / 2 && gaps > 0 ? room / 2 / gaps : 1;
  const sizes: number[] = [];
  for (let i = 0; i < n - 1; i++) sizes.push((wide[i] ? WIDE_GAP : GAP) * squeeze);
  const free = width - gaps * squeeze;
  // Proportional widths with a floor: sentences under the floor are pinned to
  // it and the rest share what is left, repeated until nothing new is pinned.
  const pinned = tokens.map(() => false);
  let scale = 0;
  for (let round = 0; round <= n; round++) {
    let left = free;
    let sum = 0;
    for (let i = 0; i < n; i++) {
      if (pinned[i]) left -= MIN_BLOCK;
      else sum += Math.max(tokens[i], 0);
    }
    scale = sum > 0 ? left / sum : 0;
    let changed = false;
    for (let i = 0; i < n; i++) {
      if (!pinned[i] && Math.max(tokens[i], 0) * scale < MIN_BLOCK) {
        pinned[i] = true;
        changed = true;
      }
    }
    if (!changed) break;
  }
  let at = 0;
  for (let i = 0; i < n; i++) {
    const width_i = pinned[i] ? MIN_BLOCK : Math.max(tokens[i], 0) * scale;
    x.push(at);
    w.push(width_i);
    at += width_i;
    if (i < n - 1) {
      gap.push(at + sizes[i] / 2);
      at += sizes[i];
    } else {
      gap.push(at);
    }
  }
  // Rounding: the last block ends exactly at `width`.
  const last = n - 1;
  w[last] = Math.max(width - x[last], 0);
  gap[last] = width;
  return { x, w, gap, scale };
}

/** The x of a point `tokens` tokens into the text, counted the way the blocks
 *  are drawn: whole sentences are walked block by block (so the gaps are
 *  skipped over), and the rest falls inside the next sentence. Past the end
 *  it keeps going at the lane's scale. */
export function tokensToX(lane: Lane, tokens: number): number {
  const n = lane.x.length;
  if (n === 0 || tokens <= 0) return 0;
  let left = tokens;
  for (let i = 0; i < n; i++) {
    const own = lane.scale > 0 ? lane.w[i] / lane.scale : 0;
    if (left <= own) return lane.x[i] + left * lane.scale;
    left -= own;
  }
  return lane.x[n - 1] + lane.w[n - 1] + left * lane.scale;
}
