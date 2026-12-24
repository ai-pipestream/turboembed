// Where each dot's tag stands, so that no tag covers another tag,
// another dot or a name that is already there. The dots never move: only a tag's place beside its dot
// is chosen. Nothing here touches a page, so it is tested under Node,
// and it is cheap enough to run at every draw of a moving globe.

/** A dot as drawn: its centre and radius, and the size of its tag (a width of 0 for a dot with no tag). */
export interface Tagged {
  x: number;
  y: number;
  r: number;
  w: number;
  h: number;
}

/** Where a tag's centre stands, from its dot's centre, and whether it is further out than a tag usually is. */
export interface TagPlace {
  dx: number;
  dy: number;
  far: boolean;
}

/** The room between a dot and its tag, and how much further each step out goes. */
export const GAP = 3;
const OUT = 7;
const STEPS = 3;
/** The sides, in the order they are tried: above (the usual place), right, left, below, then the corners. */
const SIDES: [number, number][] = [
  [0, -1],
  [1, 0],
  [-1, 0],
  [0, 1],
  [0.8, -0.8],
  [-0.8, -0.8],
  [0.8, 0.8],
  [-0.8, 0.8],
];

/** The tag's centre on side `side`, `step` steps out from its dot. */
function at(d: Tagged, side: [number, number], step: number): { dx: number; dy: number } {
  const e = step * OUT;
  return { dx: side[0] * (d.r + GAP + d.w / 2 + e), dy: side[1] * (d.r + GAP + d.h / 2 + e) };
}

/** The usual place of a tag: centred above its dot. */
export function usual(d: Tagged): TagPlace {
  return { ...at(d, SIDES[0], 0), far: false };
}

/** A rectangle of the drawing, from its left top corner to its right bottom one. */
export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

const overlaps = (a: Box, b: Box): boolean => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;

/** Whether a box comes within `pad` of a circle. */
function covers(b: Box, x: number, y: number, r: number): boolean {
  const cx = Math.min(Math.max(x, b.x0), b.x1);
  const cy = Math.min(Math.max(y, b.y0), b.y1);
  return (cx - x) ** 2 + (cy - y) ** 2 < r * r;
}

/**
 * One place per dot's tag, in the dots' order: the first place, in a
 * fixed order of sides and then of steps out, whose tag overlaps no
 * tag placed before it, covers no other dot, stands nearer its own dot
 * than any other (a dot at the same place aside), and stays inside
 * `bounds` when that is given. A tag keeps off the boxes in `taken`, such
 * as the names of the pins, as it keeps off another tag. Where no place is
 * clear, the one crowding the fewest marks is taken, the earlier on a tie.
 * A dot with no tag gets null. The same dots always give the same places.
 */
export function placeTags(dots: Tagged[], bounds?: Box, taken: Box[] = []): (TagPlace | null)[] {
  const placed: Box[] = [...taken];
  return dots.map((d, i) => {
    if (d.w <= 0) return null;
    let best: { place: TagPlace; box: Box; crowd: number } | null = null;
    for (let step = 0; step < STEPS; step++) {
      for (const side of SIDES) {
        const { dx, dy } = at(d, side, step);
        const box = { x0: d.x + dx - d.w / 2, y0: d.y + dy - d.h / 2, x1: d.x + dx + d.w / 2, y1: d.y + dy + d.h / 2 };
        let crowd = 0;
        for (const p of placed) if (overlaps(box, p)) crowd++;
        // A tag covers no other dot, and stands nearer its own than any other, so it is clear whose it is.
        const own = Math.hypot(dx, dy);
        for (let j = 0; j < dots.length; j++) {
          if (j === i) continue;
          const o = dots[j];
          if (covers(box, o.x, o.y, o.r + 1)) crowd++;
          else if (Math.hypot(d.x + dx - o.x, d.y + dy - o.y) < own && Math.hypot(o.x - d.x, o.y - d.y) > 1) crowd += 0.75;
        }
        if (bounds && (box.x0 < bounds.x0 || box.y0 < bounds.y0 || box.x1 > bounds.x1 || box.y1 > bounds.y1)) crowd += 0.5;
        if (!best || crowd < best.crowd) best = { place: { dx, dy, far: step > 0 }, box, crowd };
        if (crowd === 0) break;
      }
      if (best && best.crowd === 0) break;
    }
    placed.push(best!.box);
    return best!.place;
  });
}
