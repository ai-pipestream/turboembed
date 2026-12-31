// Where the numbers of a crowded map go. Each number stands beside its
// own dot, clear of the other dots and of the numbers already placed.
// learn/atlaswalk.ts draws them.

export type Spot = readonly [number, number];

/** How far a number is from its dot: close, or a little further where it is crowded. */
const REACH = [17, 23, 30];
const TURNS = 24;
/** Room beyond this is as good as any. */
const ENOUGH = 9;

/** How far the point `[x, y]` is from a box of `[w, h]` around `[u, v]`; 0 inside it. */
const off = ([x, y]: Spot, [u, v]: Spot, [w, h]: Spot): number => Math.hypot(Math.max(0, Math.abs(x - u) - w / 2), Math.max(0, Math.abs(y - v) - h / 2));

/** The gap between two boxes, negative where they overlap. */
const gap = (a: Spot, [aw, ah]: Spot, b: Spot, [bw, bh]: Spot): number => Math.max(Math.abs(a[0] - b[0]) - (aw + bw) / 2, Math.abs(a[1] - b[1]) - (ah + bh) / 2);

/**
 * The middle of each dot's label, as seen from the dot. `at` are the dots,
 * `sizes` the width and height of each label, `radius` the size of a dot,
 * and no label leaves the `field`. The most crowded dots choose first.
 */
export function labelSpots(at: readonly Spot[], sizes: readonly Spot[], radius: number, field: Spot): Spot[] {
  const crowd = at.map((a, i) => at.reduce((sum, b, k) => (k === i ? sum : sum + 1 / (4 + Math.hypot(a[0] - b[0], a[1] - b[1]))), 0));
  const placed = new Map<number, Spot>();
  for (const i of at.map((_, k) => k).sort((a, b) => crowd[b] - crowd[a] || a - b)) {
    let [best, most]: [Spot, number] = [[0, -REACH[0]], -Infinity];
    for (const [far, reach] of REACH.entries()) {
      for (let t = 0; t < TURNS; t++) {
        // The first try is straight up, the next ones go round from there.
        const turn = (2 * Math.PI * t) / TURNS;
        const spot: Spot = [Math.sin(turn) * reach, -Math.cos(turn) * reach];
        const middle: Spot = [at[i][0] + spot[0], at[i][1] + spot[1]];
        if ([0, 1].some((k) => middle[k] - sizes[i][k] / 2 < 1 || middle[k] + sizes[i][k] / 2 > field[k] - 1)) continue;
        const dots = at.map((dot, k) => (k === i ? ENOUGH : off(dot, middle, sizes[i]) - radius));
        const labels = [...placed].map(([k, label]) => gap(middle, sizes[i], label, sizes[k]));
        const room = Math.min(ENOUGH, ...dots, ...labels) - 3 * far;
        if (room > most + 1e-9) [best, most] = [spot, room];
      }
    }
    placed.set(i, [at[i][0] + best[0], at[i][1] + best[1]]);
  }
  return at.map((dot, i) => [placed.get(i)![0] - dot[0], placed.get(i)![1] - dot[1]]);
}

/** The dot nearest to a point, or null when none is within `reach`. */
export function nearest(at: readonly Spot[], [x, y]: Spot, reach: number): number | null {
  let [best, least]: [number | null, number] = [null, reach];
  at.forEach(([u, v], i) => {
    const d = Math.hypot(x - u, y - v);
    if (d <= least) [best, least] = [i, d];
  });
  return best;
}
