// `turbo figure centroid-circle`: the two-dimensional toy behind the
// centroids lesson. Points of length 1 sit on a circle, one at each
// `angle` of the block, and the reader drags them round it. Their
// average is drawn inside the circle with its length, and a dashed
// spoke carries it back out to the circle, where it is the centroid.
// The numbers are in a table under the picture. It makes no call.

import { el } from "../../dom.js";
import { angleAt, around, average, opposite, pairCosine, shortWay, together, wrap, type Average } from "../../viz/circle.js";
import { smooth, spring } from "../../viz/scene.js";
import { n, s } from "../../viz/svg.js";
import type { Figure, Settings } from "../contract.js";
import { move, type Move } from "../tween.js";

/** The drawing's own units: the same square and radius as the globe, so the two read as one family. */
const SIZE = 420;
const C = SIZE / 2;
const R = 160;
/** The points the figure opens with when the block names none. */
const DEFAULT = [20, 50, 95, 140];
const MOST = 8;
/** Below this length the average is drawn with no spoke and no centroid. */
const SHORT = 0.02;
const GLIDE_MS = 600;
/** How wide a character of a 14px bold label is, near enough to keep labels apart. */
const CHAR = 7.9;
const DIAMOND = "M 0 -9 L 8 0 L 0 9 L -8 0 Z";

/** Each figure's gradient needs an id of its own: a page may hold the figure twice. */
let made = 0;

/** The block's angles in degrees, or the default four; a value that is not a finite number is refused by name. */
export function anglesOf(settings: Settings): number[] {
  const given = settings.all("angle");
  if (!given.length) return [...DEFAULT];
  return given.map((v) => {
    const d = v.trim() === "" ? Number.NaN : Number(v);
    if (!Number.isFinite(d)) throw new Error(`angle "${v}" is not a number of degrees`);
    return wrap(d);
  });
}

/** Where an angle of the circle, at `reach` radii from the centre, is in the drawing. */
const at = (degrees: number, reach = 1): { x: number; y: number } => ({
  x: C + R * reach * Math.cos((degrees * Math.PI) / 180),
  y: C - R * reach * Math.sin((degrees * Math.PI) / 180),
});

const whole = (degrees: number): number => Math.round(wrap(degrees)) % 360;

/** A number to three decimals, with no minus sign on a value that rounds to zero. */
const fixed = (v: number): string => {
  const t = v.toFixed(3);
  return t === "-0.000" ? "0.000" : t;
};

/** A place a label may stand: its anchor point and how it is anchored. */
interface Spot {
  dx: number;
  dy: number;
  anchor: "start" | "middle" | "end";
}
interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** The box a label of `width` takes at `x`, `y` from `spot`. */
function boxOf(x: number, y: number, width: number, spot: Spot): Box {
  const left = x + spot.dx - (spot.anchor === "start" ? 0 : spot.anchor === "end" ? width : width / 2);
  return { x0: left, y0: y + spot.dy - 12, x1: left + width, y1: y + spot.dy + 3 };
}

const overlaps = (a: Box, b: Box): boolean => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;

/** A centred spot moved sideways, as far as it must be, to keep its label inside the drawing. */
function inside(x: number, width: number, spot: Spot): Spot {
  if (spot.anchor !== "middle") return spot;
  const left = x + spot.dx - width / 2;
  const shift = left < 4 ? 4 - left : left + width > SIZE - 4 ? SIZE - 4 - (left + width) : 0;
  return { ...spot, dx: spot.dx + shift };
}

/**
 * The spot for a label beside a mark at `x`, `y` that crowds the fewest
 * of `marks` and stays inside the drawing. `away` is a direction the
 * label leans from (the handles, as seen from the mark); `held` is kept
 * unless another spot is clearly better, so a label does not flicker
 * while a point is dragged. Returns the spot's place in `spots` and the
 * spot as it is to be drawn.
 */
function place(x: number, y: number, width: number, spots: Spot[], marks: Box[], away: { x: number; y: number }, held: number): [number, Spot] {
  let [best, least] = [0, Infinity];
  const fitted = spots.map((spot) => inside(x, width, spot));
  fitted.forEach((spot, i) => {
    const b = boxOf(x, y, width, spot);
    let crowd = i === held ? -0.4 : 0;
    for (const m of marks) if (overlaps(b, m)) crowd += 2;
    if (b.x0 < 2 || b.x1 > SIZE - 2 || b.y0 < 2 || b.y1 > SIZE - 2) crowd += 5;
    const [cx, cy] = [(b.x0 + b.x1) / 2 - x, (b.y0 + b.y1) / 2 - y];
    const len = Math.hypot(cx, cy) || 1;
    crowd += 0.5 * ((cx * away.x + cy * away.y) / len);
    // Earlier spots in the list read better, by a little.
    crowd += i * 0.05;
    if (crowd < least) [best, least] = [i, crowd];
  });
  return [best, fitted[best]];
}

/** Beside a diamond: right, left, below, above. */
const BESIDE: Spot[] = [
  { dx: 14, dy: 5, anchor: "start" },
  { dx: -14, dy: 5, anchor: "end" },
  { dx: 0, dy: 26, anchor: "middle" },
  { dx: 0, dy: -15, anchor: "middle" },
];

interface Handle {
  g: SVGGElement;
  ray: SVGLineElement;
  link: SVGLineElement;
}

/** What the sentence over the figure says of these points and their average. */
export function reading(angles: number[], avg: Average): string {
  if (angles.length === 1) return "One point is its own average: length 1.";
  const length = avg.length.toFixed(3);
  if (avg.length < SHORT || avg.angle === null) {
    return `The points cancel: their average has length ${length}, too short to have a direction. The library refuses to normalize an average of length 0.`;
  }
  const cos = (pairCosine(angles) ?? 1).toFixed(3);
  return `The average of ${angles.length} points has length ${length}. The points' cosines to each other average ${cos}. Normalized to length 1, the average is the centroid, at ${whole(avg.angle)} degrees.`;
}

export const circle: Figure = (box, settings) => {
  const own = anglesOf(settings);
  let angles = [...own];
  const id = `turbo-circle-light-${++made}`;

  // The disc: lit from the upper left, a faint rim, ticks every 30 degrees, a dot at its centre.
  const defs = s("defs", {}, s("radialGradient", { id, cx: "34%", cy: "30%", r: "78%" }, s("stop", { offset: "0%", "stop-color": "var(--page)" }), s("stop", { offset: "100%", "stop-color": "var(--panel)" })));
  const ticks = s("g", { class: "ticks" });
  for (let d = 0; d < 360; d += 30) {
    const [a, b] = [at(d, (R - 8) / R), at(d, (R - 2) / R)];
    ticks.append(s("line", { x1: n(a.x), y1: n(a.y), x2: n(b.x), y2: n(b.y) }));
  }
  // The four axes are named outside the rim: angle 0 is at 3 o'clock and angles grow counter-clockwise.
  const axes = s("g", { class: "axes", "aria-hidden": "true" });
  const axisBoxes: Box[] = [];
  for (const d of [0, 90, 180, 270]) {
    const p = at(d, (R + 18) / R);
    const anchor = d === 0 ? "start" : d === 180 ? "end" : "middle";
    const [dx, dy] = [0, d === 90 ? 0 : d === 270 ? 9 : 4];
    axes.append(s("text", { x: n(p.x + dx), y: n(p.y + dy), "text-anchor": anchor }, `${d}\u00b0`));
    const w = 7 * String(d).length + 6;
    const left = anchor === "start" ? p.x + dx : anchor === "end" ? p.x + dx - w : p.x - w / 2;
    axisBoxes.push({ x0: left, y0: p.y + dy - 10, x1: left + w, y1: p.y + dy + 2 });
  }
  const disc = s("circle", { class: "disc", cx: C, cy: C, r: R, fill: `url(#${id})` });
  const rim = s("circle", { class: "rim", cx: C, cy: C, r: R });
  const spoke = s("line", { class: "spoke", x1: C, y1: C });
  const rays = s("g", { class: "rays" });
  const links = s("g", { class: "links" });
  const centre = s("circle", { class: "centre", cx: C, cy: C, r: 2.5 });
  const centroidName = s("text", { class: "name" }, "centroid");
  const centroid = s("g", { class: "centroid", tabindex: 0, role: "img" }, s("path", { class: "mark", d: DIAMOND }), centroidName);
  const averageName = s("text", { class: "name" });
  const mean = s("g", { class: "average", tabindex: 0, role: "img" }, s("path", { class: "mark", d: DIAMOND }), averageName);
  const handles = s("g", { class: "handles" });
  const svg = s("svg", { viewBox: `0 0 ${SIZE} ${SIZE}`, role: "group", "aria-label": "Points on a circle, their average and the centroid" }, defs, disc, ticks, rim, axes, spoke, rays, links, centre, centroid, mean, handles);

  const says = el("p", { class: "turbo-says", "aria-live": "off" });
  const button = (text: string): HTMLButtonElement => el("button", { type: "button", text });
  const [close, round, apart, add, remove, back] = ["Close together", "All the way round", "Opposite", "Add a point", "Remove a point", "The lesson's own"].map(button);
  const body = el("tbody");
  const table = el("table", { class: "turbo-matrix turbo-circle-table" }, el("caption", { text: "Each point, their average and the centroid: angles in degrees" }), el("thead", {}, el("tr", {}, ["", "angle", "x", "y", "length"].map((h) => el("th", { scope: "col", text: h })))), body);
  box.append(
    el(
      "div",
      { class: "turbo-circle-figure" },
      el("div", { class: "turbo-stage" }, says, el("div", { class: "turbo-circle" }, svg as unknown as Node), el("div", { class: "turbo-controls turbo-circle-buttons" }, close, round, apart, add, remove, back)),
      el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The points and their average, as numbers" }, table),
    ),
  );

  const nodes: Handle[] = [];
  const sides = { average: 0, centroid: 0 };
  let glide: Move | null = null;
  /** The share each handle has grown to: a point that is added grows in. */
  const grown: number[] = [];

  const set = (e: Element, name: string, value: string): void => {
    if (e.getAttribute(name) !== value) e.setAttribute(name, value);
  };

  const handleNode = (i: number): Handle => {
    if (nodes[i]) return nodes[i];
    const g = s(
      "g",
      { class: "handle", role: "slider", tabindex: 0, "aria-label": `Point ${i + 1}`, "aria-valuemin": 0, "aria-valuemax": 359 },
      s("circle", { class: "hit", r: 18 }),
      s("circle", { class: "halo", r: 14 }),
      s("circle", { class: "mark", r: 9 }),
      s("circle", { class: "shine", r: 2.8, cx: -2.8, cy: -3.1 }),
    );
    const node = { g, ray: s("line", { x1: C, y1: C }), link: s("line", {}) };
    listen(g, i);
    nodes[i] = node;
    rays.append(node.ray);
    links.append(node.link);
    handles.append(g);
    return node;
  };

  /** Draws the picture, the sentence and the table for the points as they are now. */
  const render = (): void => {
    const avg = average(angles);
    const lone = angles.length === 1;
    const direction = !lone && avg.length >= SHORT && avg.angle !== null;
    const a = { x: C + R * avg.x, y: C - R * avg.y };
    const marks: Box[] = [...axisBoxes];
    angles.forEach((d, i) => {
      const node = handleNode(i);
      const p = at(d);
      const k = grown[i] ?? 1;
      set(node.g, "transform", `translate(${n(p.x)} ${n(p.y)}) scale(${n(k)})`);
      set(node.g, "aria-valuenow", String(whole(d)));
      set(node.g, "aria-valuetext", `${whole(d)} degrees`);
      set(node.ray, "x2", n(p.x));
      set(node.ray, "y2", n(p.y));
      set(node.link, "x1", n(p.x));
      set(node.link, "y1", n(p.y));
      set(node.link, "x2", n(a.x));
      set(node.link, "y2", n(a.y));
      node.link.style.display = lone ? "none" : "";
      marks.push({ x0: p.x - 11, y0: p.y - 11, x1: p.x + 11, y1: p.y + 11 });
    });
    for (const node of nodes.splice(angles.length)) {
      node.g.remove();
      node.ray.remove();
      node.link.remove();
    }
    grown.length = angles.length;

    // The spoke and the centroid, when the average has a direction.
    spoke.style.display = centroid.style.display = direction ? "" : "none";
    if (direction) {
      const c = at(avg.angle!);
      set(spoke, "x2", n(c.x));
      set(spoke, "y2", n(c.y));
      set(centroid, "transform", `translate(${n(c.x)} ${n(c.y)})`);
      set(centroid, "aria-label", `Centroid: the average normalized to length 1, at ${whole(avg.angle!)} degrees`);
      marks.push({ x0: c.x - 9, y0: c.y - 10, x1: c.x + 9, y1: c.y + 10 });
      // The centroid's name stands outside the circle, beside it near the sides, beyond it elsewhere.
      const out = { x: (c.x - C) / R, y: (c.y - C) / R };
      const spots: Spot[] = [
        { dx: out.x * 22, dy: out.y * 22 + 5, anchor: out.x > 0.35 ? "start" : out.x < -0.35 ? "end" : "middle" },
        { dx: 0, dy: -16, anchor: "middle" },
        { dx: 0, dy: 26, anchor: "middle" },
      ];
      const [side, spot] = place(c.x, c.y, 8 * CHAR, spots, marks, { x: -out.x, y: -out.y }, sides.centroid);
      sides.centroid = side;
      set(centroidName, "x", n(spot.dx));
      set(centroidName, "y", n(spot.dy));
      set(centroidName, "text-anchor", spot.anchor);
      marks.push(boxOf(c.x, c.y, 8 * CHAR, spot));
    }

    // The average: a diamond inside the circle, hidden under the handle when there is one point.
    const label = direction || lone ? `average, length ${avg.length.toFixed(3)}` : `average, length ${avg.length.toFixed(3)}: no direction`;
    if (averageName.textContent !== label) averageName.textContent = label;
    set(mean, "transform", `translate(${n(a.x)} ${n(a.y)})`);
    set(mean, "aria-label", direction ? `Average: length ${avg.length.toFixed(3)}, at ${whole(avg.angle!)} degrees` : `Average: length ${avg.length.toFixed(3)}, no direction`);
    mean.classList.toggle("under", lone);
    marks.push({ x0: C - 4, y0: C - 4, x1: C + 4, y1: C + 4 });
    // The label leans away from the handles: from the average, they lie on the far side of the centre's view.
    const lean = avg.length > 1e-9 ? { x: avg.x / avg.length, y: -avg.y / avg.length } : { x: 0, y: -1 };
    const [side, spot] = place(a.x, a.y, label.length * CHAR, BESIDE, marks, lean, sides.average);
    sides.average = side;
    set(averageName, "x", n(spot.dx));
    set(averageName, "y", n(spot.dy));
    set(averageName, "text-anchor", spot.anchor);

    says.textContent = reading(angles, avg);
    numbers(avg, direction);
    controls();
  };

  /** The table: a row per point, the average, and the centroid or that there is none. */
  const numbers = (avg: Average, direction: boolean): void => {
    const row = (name: string, cells: string[]): HTMLTableRowElement => el("tr", {}, el("th", { scope: "row", text: name }), cells.map((c) => el("td", { class: "cell", text: c })));
    const rows = angles.map((d, i) => row(`Point ${i + 1}`, [`${whole(d)}\u00b0`, fixed(Math.cos((d * Math.PI) / 180)), fixed(Math.sin((d * Math.PI) / 180)), "1.000"]));
    rows.push(row("average", ["", fixed(avg.x), fixed(avg.y), fixed(avg.length)]));
    if (direction) {
      const c = avg.angle!;
      rows.push(row("centroid", [`${whole(c)}\u00b0`, fixed(Math.cos((c * Math.PI) / 180)), fixed(Math.sin((c * Math.PI) / 180)), "1.000"]));
    } else {
      rows.push(el("tr", {}, el("th", { scope: "row", text: "centroid" }), el("td", { colspan: "4", class: "turbo-under", text: angles.length === 1 ? "the point itself" : "none: no direction" })));
    }
    body.replaceChildren(...rows);
  };

  const controls = (): void => {
    add.disabled = angles.length >= MOST;
    remove.disabled = angles.length <= 1;
    back.hidden = angles.length === own.length && angles.every((d, i) => whole(d) === whole(own[i]));
  };

  /** Moves the points to `to` along the circle, the short way round; a reader who asked for less motion sees them jump. */
  const glideTo = (to: number[]): void => {
    glide?.stop();
    const from = angles.slice(0, to.length);
    const turns = to.map((d, i) => (i < from.length ? shortWay(from[i], d) : 0));
    const starts = to.map((d, i) => (i < from.length ? from[i] : d));
    const fresh = to.map((_, i) => i >= angles.length);
    const ms = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : GLIDE_MS;
    glide = move(
      ms,
      (t) => {
        const e = smooth(t);
        angles = starts.map((d, i) => wrap(d + turns[i] * e));
        to.forEach((_, i) => (grown[i] = fresh[i] ? Math.max(0, spring(t)) : 1));
        render();
      },
      () => svg.isConnected,
      () => {
        angles = [...to];
        glide = null;
        render();
      },
    );
  };

  /** Dragging and keys on one handle. */
  function listen(g: SVGGElement, i: number): void {
    let held: number | null = null;
    const follow = (e: PointerEvent): void => {
      const r = svg.getBoundingClientRect();
      if (!r.width) return;
      const x = ((e.clientX - r.left) / r.width) * SIZE - C;
      const y = C - ((e.clientY - r.top) / r.height) * SIZE;
      angles[i] = whole(angleAt(x, y));
      render();
    };
    g.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      glide?.stop();
      glide = null;
      angles = angles.map(whole);
      grown.fill(1);
      held = e.pointerId;
      g.setPointerCapture(e.pointerId);
      g.classList.add("held");
      g.focus({ preventScroll: true });
      follow(e);
    });
    g.addEventListener("pointermove", (e) => {
      if (held === e.pointerId) follow(e);
    });
    const release = (e: PointerEvent): void => {
      if (held !== e.pointerId) return;
      held = null;
      g.classList.remove("held");
    };
    g.addEventListener("pointerup", release);
    g.addEventListener("pointercancel", release);
    g.addEventListener("keydown", (e) => {
      const by = e.shiftKey ? 1 : 5;
      const steps: Record<string, (d: number) => number> = {
        ArrowRight: (d) => d + by,
        ArrowUp: (d) => d + by,
        ArrowLeft: (d) => d - by,
        ArrowDown: (d) => d - by,
        Home: () => 0,
        End: () => 180,
      };
      const step = steps[e.key];
      if (!step || i >= angles.length) return;
      e.preventDefault();
      glide?.stop();
      glide = null;
      angles = angles.map(whole);
      grown.fill(1);
      angles[i] = whole(step(angles[i]));
      render();
    });
  }

  close.addEventListener("click", () => glideTo(together(angles.length)));
  round.addEventListener("click", () => glideTo(around(angles.length)));
  apart.addEventListener("click", () => glideTo(opposite(angles.length)));
  add.addEventListener("click", () => {
    if (angles.length < MOST) glideTo([...angles.map(whole), 90]);
  });
  remove.addEventListener("click", () => {
    if (angles.length <= 1) return;
    glide?.stop();
    glide = null;
    angles = angles.slice(0, -1).map(whole);
    grown.fill(1);
    render();
  });
  back.addEventListener("click", () => glideTo([...own]));
  render();
};
