// The globe the centroid figures draw on. A canvas holds the ball: its
// territories, its shading and a grid that shows it turning. An SVG over
// it holds every mark a reader can point at: a dot for a sentence, a pin
// for a centroid, the lines between them. A figure hands the globe a
// scene (viz/scene.ts) and the globe moves to it; the reader turns it by
// dragging, or with the arrow keys once it has the focus.
//
// The grid means nothing: no direction of a model is north.

import { el } from "../dom.js";
import { EMPTY, HUES, mix, smooth, type Dot, type Link, type Pin, type Ring, type Scene, type Stage, type Wash } from "../viz/scene.js";
import { add3, cross, dot3, facing, qmul, qslerp, rotate, scale3, slerp, turn, unit3, type Quat, type Vec3 } from "../viz/sphere.js";
import { n, s } from "../viz/svg.js";
import { placeTags, type Box, type Tagged } from "../viz/tags.js";
import { pointIn } from "./pointing.js";
import { move, type Move } from "./tween.js";

/** The drawing's own units: a square, the ball in its middle. */
const SIZE = 420;
const C = SIZE / 2;
const R = 160;
/** The side of the territories' picture, in its own pixels: it is drawn small and smoothed up. */
const WASH = 240;

export interface Globe {
  root: HTMLElement;
  /** Moves the globe to `scene` over `ms`; at once when `ms` is 0. */
  show(scene: Scene, ms: number): void;
  /** Calls `tell` with the dot or pin the reader points at or has focused, and with null when they leave it. */
  onPoint(tell: (id: string | null) => void): void;
  /** Marks a dot or a pin out from elsewhere on the page, such as its row in a table; null marks none. */
  point(id: string | null): void;
  /** Lines drawn over the scene's own until they are replaced: what the reader is pointing at, say. */
  overlay(links: Link[]): void;
}

type Rgb = [number, number, number];

/** A colour written as `#rgb` or `#rrggbb`, as numbers; mid grey for anything else. */
export function rgbOf(text: string): Rgb {
  const t = text.trim();
  const long = /^#([0-9a-f]{6})$/i.exec(t);
  if (long) return [0, 2, 4].map((i) => parseInt(long[1].slice(i, i + 2), 16)) as Rgb;
  const short = /^#([0-9a-f]{3})$/i.exec(t);
  if (short) return [0, 1, 2].map((i) => parseInt(short[1][i] + short[1][i], 16)) as Rgb;
  return [128, 128, 128];
}

/** The colour of place `hue` in the palette, as the stylesheet names it; -1 is a mark with no label. */
export function hueName(hue: number): string {
  return hue < 0 ? "var(--hue-none)" : `var(--hue-${hue % HUES})`;
}

function tint(hue: number, turning?: { was: number; share: number }): string {
  return turning ? `color-mix(in oklab, ${hueName(turning.was)}, ${hueName(hue)} ${Math.round(turning.share * 100)}%)` : hueName(hue);
}

/** How far from its middle a dot or a pin answers the pointer, in the drawing's units. */
export const HIT = 15;

/** A mark the pointer may be on: its id, where its middle is drawn, and how far from it it answers. */
export interface Spot {
  id: string;
  x: number;
  y: number;
  r: number;
}

/**
 * The mark the pointer at `x`, `y` reads: of the marks it is within
 * reach of, the one whose middle is nearest, so a mark drawn over its
 * neighbour never takes the pointer off that neighbour's own middle.
 * Of two equally near, the later in `spots` (drawn on top) wins. Null
 * when it is within reach of none.
 */
export function nearestSpot(x: number, y: number, spots: Spot[]): string | null {
  let [best, least] = [null as string | null, Infinity];
  for (const m of spots) {
    const d = Math.hypot(m.x - x, m.y - y);
    if (d <= m.r && d <= least) [best, least] = [m.id, d];
  }
  return best;
}

interface DotNode {
  g: SVGGElement;
  /** Where its middle was last drawn. */
  x: number;
  y: number;
  halo: SVGCircleElement;
  mark: SVGCircleElement;
  shine: SVGCircleElement;
  tag: SVGTextElement;
  /** A hairline from a tag that had to stand further out to its dot. */
  lead: SVGLineElement;
}

/** The size of a dot's tag, as the stylesheet draws it (12px bold figures). */
const TAG_W = 7.4;
const TAG_H = 11;
/** How far a tag's baseline is below the middle of its box. */
const TAG_BASE = 3.5;
interface PinNode {
  g: SVGGElement;
  x: number;
  y: number;
  spoke: SVGLineElement;
  mark: SVGPathElement;
  name: SVGTextElement;
  /** Where the name stands: 0 right, 1 left, 2 above, 3 below. */
  side: number;
}

/** Where a pin's name may stand, as the offset of its anchor and how it is anchored. */
const SIDES: { x: number; y: number; anchor: string }[] = [
  { x: 13, y: 5, anchor: "start" },
  { x: -13, y: 5, anchor: "end" },
  { x: 0, y: -14, anchor: "middle" },
  { x: 0, y: 24, anchor: "middle" },
];
/** The width of a letter of a pin's name, as the stylesheet draws it (14px bold), a little over. */
const NAME_W = 8.2;

/** The box a pin's name of `width` fills when it stands on `side` of a pin at `x`, `y`. */
function nameBox(x: number, y: number, side: { x: number; y: number; anchor: string }, width: number): Box {
  const left = x + side.x - (side.anchor === "start" ? 0 : side.anchor === "end" ? width : width / 2);
  return { x0: left, y0: y + side.y - 12, x1: left + width, y1: y + side.y + 4 };
}

/**
 * The side of a pin at `x`, `y` where its name of `width` crowds the
 * fewest of `marks`, each a point with a radius. The side it has now
 * (`held`) is kept unless another is clearly emptier, so a name does not
 * jump about while the globe turns; with nothing to choose between
 * them, the name stands away from the middle of the picture.
 */
export function clearest(x: number, y: number, width: number, marks: { x: number; y: number; r: number }[], held: number, middle: number): number {
  let [best, least] = [held, Infinity];
  SIDES.forEach((side, i) => {
    const [cx, cy] = [x + side.x + (side.anchor === "start" ? width / 2 : side.anchor === "end" ? -width / 2 : 0), y + side.y - 5];
    let crowd = i === held ? -0.6 : 0;
    for (const m of marks) if (Math.abs(m.x - cx) < width / 2 + m.r + 2 && Math.abs(m.y - cy) < 9 + m.r) crowd += 1;
    // Toward the middle of the picture is where the other marks are.
    if ((i === 0 && x < middle - 20) || (i === 1 && x > middle + 20) || (i === 2 && y > middle + 20) || (i === 3 && y < middle - 20)) crowd += 0.3;
    // Beside a pin reads better than above or below it.
    if (i > 1) crowd += 0.2;
    if (crowd < least) [best, least] = [i, crowd];
  });
  return best;
}
interface LinkNode {
  front: SVGPathElement;
  back: SVGPathElement;
}
interface RingNode {
  g: SVGGElement;
  front: SVGPathElement;
  back: SVGPathElement;
  label: SVGTextElement;
}

/**
 * Where on a circle its label stands, as turns from the point nearest
 * the reader: a little to the left of it, since a figure turns its
 * nearest mark to the front and draws its line to the top through that
 * point, else the first of the other places clear of the dots.
 */
const RING_LABEL = [-0.42, 0.42, -0.8, 0.8, 0];

/**
 * The circle of every place with cosine `cosine` to `at` (length 1), as
 * points of length 1, and the direction `toward` the reader (length 1)
 * sets where it starts: point 0 is the circle's place nearest to it.
 */
export function ringPoints(at: Vec3, cosine: number, toward: Vec3, turns: number[]): Vec3[] {
  const c = Math.min(1, Math.max(-1, cosine));
  const sin = Math.sqrt(1 - c * c);
  // Across the circle toward the reader; any side when the reader looks straight along `at`.
  let w = add3(toward, scale3(at, -dot3(toward, at)));
  if (Math.hypot(w[0], w[1], w[2]) < 1e-6) w = cross(at, Math.abs(at[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]);
  w = unit3(w);
  const w2 = cross(at, w);
  return turns.map((t) => add3(scale3(at, c), add3(scale3(w, sin * Math.cos(t)), scale3(w2, sin * Math.sin(t)))));
}

/** A globe named `label` for a screen reader. `reduced`: the reader asked for no motion, so nothing eases. */
export function globe(label: string, reduced: boolean): Globe {
  const canvas = el("canvas", { "aria-hidden": "true" });
  // The circles of one cosine lie on the surface, under every mark.
  const rings = s("g", { class: "rings", "aria-hidden": "true" });
  const links = s("g", { class: "links" });
  const spokes = s("g", { class: "spokes" });
  const origin = s("circle", { cx: C, cy: C, r: 2.5, class: "origin" });
  const pins = s("g", { class: "pins" });
  const dots = s("g", { class: "dots" });
  // The names of the pins are drawn last, over every dot.
  const names = s("g", { class: "names", "aria-hidden": "true" });
  const svg = s("svg", { viewBox: `0 0 ${SIZE} ${SIZE}`, class: "turbo-globe-marks", role: "group", "aria-label": `${label}: its marks` }, rings, links, spokes, origin, pins, dots, names);
  const root = el("div", { class: "turbo-globe", tabindex: "0", role: "group", "aria-label": `${label}. Drag it, or press the arrow keys, to turn it.` }, canvas, svg as unknown as Node);
  const wash = document.createElement("canvas");
  wash.width = wash.height = WASH;

  let stage: Stage = EMPTY;
  let view: Quat = facing([0, 0, 1], [0, 1, 0]);
  let under: Move | null = null;
  let held = false;
  let pointed: string | null = null;
  let over: Link[] = [];
  let tell: (id: string | null) => void = () => {};
  const dotNodes = new Map<string, DotNode>();
  const pinNodes = new Map<string, PinNode>();
  const linkNodes = new Map<string, LinkNode>();
  const ringNodes = new Map<string, RingNode>();

  let palette: { hues: Rgb[]; none: Rgb; ink: Rgb; panel: Rgb; line: Rgb; dark: boolean } | null = null;
  const colours = (): NonNullable<typeof palette> => {
    if (palette) return palette;
    const css = getComputedStyle(root);
    const read = (name: string): Rgb => rgbOf(css.getPropertyValue(name));
    const page = read("--page");
    const made = {
      hues: Array.from({ length: HUES }, (_, i) => read(`--hue-${i}`)),
      none: read("--hue-none"),
      ink: read("--ink"),
      panel: read("--panel"),
      line: read("--line"),
      dark: page[0] + page[1] + page[2] < 384,
    };
    // Off the page the stylesheet's colours are not there to read yet, so nothing is kept.
    if (root.isConnected) palette = made;
    return made;
  };

  /** Where a point of the globe is on the page, and whether it is on the near side. */
  const project = (p: Vec3): { x: number; y: number; z: number } => {
    const v = rotate(view, p);
    return { x: C + R * v[0], y: C - R * v[1], z: v[2] };
  };

  const point = (id: string | null): void => {
    pointed = id;
    for (const [key, node] of dotNodes) node.g.classList.toggle("lit", key === id);
    for (const [key, node] of pinNodes) node.g.classList.toggle("lit", key === id);
    svg.classList.toggle("dim", id !== null);
  };

  /** Turns the globe so `at` faces the reader, when it is on the far side. */
  const bring = (at: Vec3): void => {
    if (rotate(view, at)[2] >= 0.15) return;
    under?.stop();
    const [from, to] = [view, facing(at, rotate([-view[0], -view[1], -view[2], view[3]], [0, 1, 0]))];
    under = move(reduced ? 0 : 450, (t) => {
      view = qslerp(from, to, smooth(t));
      render();
    }, () => root.isConnected);
  };

  const on = (id: string): void => {
    point(id);
    tell(id);
  };
  const off = (id: string): void => {
    if (pointed !== id) return;
    point(null);
    tell(null);
  };
  const listen = (g: SVGGElement, id: string, at: () => Vec3 | undefined): void => {
    g.addEventListener("focus", () => {
      const p = at();
      if (p) bring(p);
      on(id);
    });
    g.addEventListener("blur", () => off(id));
  };

  const dotNode = (d: Dot): DotNode => {
    let node = dotNodes.get(d.id);
    if (node) return node;
    const halo = s("circle", { class: "halo" });
    const mark = s("circle", { class: "mark" });
    const shine = s("circle", { class: "shine" });
    const tag = s("text", { class: "tag", "text-anchor": "middle" });
    const lead = s("line", { class: "tag-lead" });
    // Only the hit circle answers the pointer, and the globe picks among the circles under it (`nearestSpot`).
    for (const part of [halo, mark, shine, lead, tag]) part.setAttribute("pointer-events", "none");
    const g = s("g", { class: "dot", tabindex: 0, role: "img" }, s("circle", { class: "hit", r: HIT }), halo, mark, shine, lead, tag);
    listen(g, d.id, () => stage.dots.find((x) => x.id === d.id)?.at);
    node = { g, x: NaN, y: NaN, halo, mark, shine, tag, lead };
    dotNodes.set(d.id, node);
    dots.append(g);
    if (pointed === d.id) g.classList.add("lit");
    return node;
  };

  const pinNode = (p: Pin): PinNode => {
    let node = pinNodes.get(p.id);
    if (node) return node;
    const spoke = s("line", { class: "spoke", x1: C, y1: C });
    const mark = s("path", { class: "mark", d: "M 0 -9 L 8 0 L 0 9 L -8 0 Z" });
    const name = s("text", { class: "name" });
    mark.setAttribute("pointer-events", "none");
    const g = s("g", { class: "pin", tabindex: 0, role: "img" }, s("circle", { class: "hit", r: HIT }), mark);
    listen(g, p.id, () => stage.pins.find((x) => x.id === p.id)?.at);
    node = { g, x: NaN, y: NaN, spoke, mark, name, side: -1 };
    pinNodes.set(p.id, node);
    spokes.append(spoke);
    pins.append(g);
    names.append(name);
    return node;
  };

  const linkNode = (l: Link): LinkNode => {
    let node = linkNodes.get(l.id);
    if (node) return node;
    node = { front: s("path", { class: "link" }), back: s("path", { class: "link far" }) };
    linkNodes.set(l.id, node);
    links.append(node.back, node.front);
    return node;
  };

  const ringNode = (r: Ring): RingNode => {
    let node = ringNodes.get(r.id);
    if (node) return node;
    const back = s("path", { class: "ring far" });
    const front = s("path", { class: "ring" });
    const label = s("text", { class: "ring-label", "text-anchor": "middle", "dominant-baseline": "central" });
    const g = s("g", { class: "ring-of" }, back, front, label);
    node = { g, front, back, label };
    ringNodes.set(r.id, node);
    rings.append(g);
    return node;
  };

  /** Each circle of one cosine: its near part solid, its far part faint and dashed, and its label where the dots leave room. */
  const circles = (crowd: { x: number; y: number; r: number }[]): void => {
    const list = stage.rings ?? [];
    const reader = rotate([-view[0], -view[1], -view[2], view[3]], [0, 0, 1]);
    const steps = 96;
    const turns = Array.from({ length: steps + 1 }, (_, i) => (i / steps) * Math.PI * 2);
    for (const r of list) {
      const node = ringNode(r);
      node.g.style.opacity = n(r.opacity);
      node.g.classList.toggle("zero", Math.abs(r.cosine) < 1e-9);
      const out = ["", ""];
      let last = -1;
      for (const p of ringPoints(r.at, r.cosine, reader, turns).map(project)) {
        const side = p.z >= 0 ? 0 : 1;
        out[side] += `${side === last ? "L" : "M"} ${n(p.x)} ${n(p.y)} `;
        if (last >= 0 && side !== last) out[last] += `L ${n(p.x)} ${n(p.y)} `;
        last = side;
      }
      set(node.front, "d", out[0]);
      set(node.back, "d", out[1]);
      if (node.label.textContent !== r.label) node.label.textContent = r.label;
      const width = 7 * r.label.length;
      const spots = ringPoints(r.at, r.cosine, reader, RING_LABEL).map(project);
      const spot = spots.find((q) => q.z >= 0.05 && crowd.every((m) => Math.abs(m.x - q.x) > width / 2 + m.r + 3 || Math.abs(m.y - q.y) > 7 + m.r + 2)) ?? spots[0];
      set(node.label, "x", n(spot.x));
      set(node.label, "y", n(spot.y));
      node.label.style.opacity = r.label && spot.z >= 0 ? "" : "0";
    }
    sweep(ringNodes, list, (node) => node.g.remove());
  };

  /** Drops the nodes of what is no longer on the stage. */
  const sweep = <T>(nodes: Map<string, T>, kept: { id: string }[], drop: (node: T) => void): void => {
    if (nodes.size === kept.length) return;
    const ids = new Set(kept.map((k) => k.id));
    for (const [id, node] of nodes) {
      if (ids.has(id)) continue;
      drop(node);
      nodes.delete(id);
      if (pointed === id) {
        point(null);
        tell(null);
      }
    }
  };

  const set = (e: Element, name: string, value: string): void => {
    if (e.getAttribute(name) !== value) e.setAttribute(name, value);
  };

  const marks = (): void => {
    let spoked = 0;
    const crowd: { x: number; y: number; r: number }[] = [];
    // Each tag's place is chosen once every dot and every name is where it is drawn: no tag covers another, another dot or a name.
    const tagged: Tagged[] = [];
    const tagNodes: DotNode[] = [];
    const named: Box[] = [];
    for (const d of stage.dots) {
      const node = dotNode(d);
      const v = rotate(view, d.at);
      const k = 1 + d.lift;
      const near = v[2] >= 0;
      const size = d.size * (0.82 + 0.18 * Math.max(0, v[2]));
      const colour = tint(d.hue, stage.turning.get(d.id));
      [node.x, node.y] = [C + R * v[0] * k, C - R * v[1] * k];
      set(node.g, "transform", `translate(${n(node.x)} ${n(node.y)})`);
      set(node.g, "aria-label", d.reads);
      node.g.style.opacity = n(d.opacity * (near ? 1 : 0.3));
      node.g.classList.toggle("hollow", d.fill <= 0.5);
      if (near && d.opacity > 0.2) crowd.push({ x: C + R * v[0] * k, y: C - R * v[1] * k, r: size });
      set(node.mark, "r", n(size));
      node.mark.style.fill = colour;
      node.mark.style.fillOpacity = n(d.fill);
      node.mark.style.stroke = d.fill > 0.5 ? "" : colour;
      // A point of light on a filled dot: a bead, not a flat disc.
      set(node.shine, "r", n(size * 0.3));
      set(node.shine, "cx", n(-size * 0.3));
      set(node.shine, "cy", n(-size * 0.34));
      node.shine.style.opacity = n(0.5 * d.fill);
      set(node.halo, "r", n(size + 3 + 7 * d.halo));
      node.halo.style.stroke = colour;
      node.halo.style.opacity = n(d.halo * 0.7);
      const tag = near ? d.tag : "";
      if (node.tag.textContent !== tag) node.tag.textContent = tag;
      if (near) {
        tagged.push({ x: C + R * v[0] * k, y: C - R * v[1] * k, r: size, w: tag ? TAG_W * tag.length + 2 : 0, h: TAG_H });
        tagNodes.push(node);
      } else set(node.lead, "visibility", "hidden");
    }
    for (const p of stage.pins) {
      const node = pinNode(p);
      const v = rotate(view, p.at);
      const near = v[2] >= 0;
      const [x, y] = [C + R * v[0] * p.reach, C - R * v[1] * p.reach];
      const colour = tint(p.hue, stage.turning.get(p.id));
      [node.x, node.y] = [x, y];
      set(node.g, "transform", `translate(${n(x)} ${n(y)})`);
      set(node.g, "aria-label", p.reads);
      node.g.style.opacity = n(p.opacity * (near ? 1 : 0.35));
      node.mark.style.fill = colour;
      if (node.name.textContent !== p.label) node.name.textContent = p.label;
      // The name stands on the side of its pin with the fewest dots under it.
      const width = NAME_W * p.label.length;
      node.side = clearest(x, y, width, crowd, node.side, C);
      const side = SIDES[node.side];
      if (near && p.opacity > 0.2) named.push(nameBox(x, y, side, width));
      set(node.name, "x", n(x + side.x));
      set(node.name, "y", n(y + side.y));
      set(node.name, "text-anchor", side.anchor);
      node.name.style.opacity = n(p.opacity * (near ? 1 : 0.35));
      set(node.spoke, "x2", n(C + R * v[0]));
      set(node.spoke, "y2", n(C - R * v[1]));
      node.spoke.style.stroke = colour;
      node.spoke.style.opacity = n(p.spoke * p.opacity * (near ? 1 : 0.4));
      spoked = Math.max(spoked, p.spoke * p.opacity);
    }
    // The circles' labels keep off the tags as well as the dots.
    const tagsAt: { x: number; y: number; r: number }[] = [];
    placeTags(tagged, { x0: 0, y0: 0, x1: SIZE, y1: SIZE }, named).forEach((place, i) => {
      const [node, d] = [tagNodes[i], tagged[i]];
      if (!place) return set(node.lead, "visibility", "hidden");
      if (d.w > 0) tagsAt.push({ x: d.x + place.dx, y: d.y + place.dy, r: d.w / 2 });
      set(node.tag, "x", n(place.dx));
      set(node.tag, "y", n(place.dy + TAG_BASE));
      if (!place.far) return set(node.lead, "visibility", "hidden");
      // From the dot's edge to the edge of the tag's box, along the line between their centres.
      const len = Math.hypot(place.dx, place.dy) || 1;
      const [ux, uy] = [place.dx / len, place.dy / len];
      const reach = Math.min(Math.abs(ux) > 1e-9 ? d.w / 2 / Math.abs(ux) : Infinity, Math.abs(uy) > 1e-9 ? d.h / 2 / Math.abs(uy) : Infinity);
      set(node.lead, "visibility", "visible");
      set(node.lead, "x1", n(ux * (d.r + 1)));
      set(node.lead, "y1", n(uy * (d.r + 1)));
      set(node.lead, "x2", n(place.dx - ux * (reach + 1)));
      set(node.lead, "y2", n(place.dy - uy * (reach + 1)));
    });
    origin.style.opacity = n(spoked);
    circles([...crowd, ...tagsAt]);
    const dotAt = new Map(stage.dots.map((d) => [d.id, d]));
    const pinAt = new Map(stage.pins.map((p) => [p.id, p]));
    const lines = over.length ? [...stage.links, ...over] : stage.links;
    for (const l of lines) {
      const node = linkNode(l);
      const [d, p] = [dotAt.get(l.dot), pinAt.get(l.pin)];
      if (!d || !p) {
        set(node.front, "d", "");
        set(node.back, "d", "");
        continue;
      }
      const colour = tint(l.hue);
      node.front.style.stroke = node.back.style.stroke = colour;
      node.front.style.opacity = n(l.opacity);
      node.back.style.opacity = n(l.opacity * 0.3);
      if (l.kind === "chord") {
        const a = project(scale3(d.at, 1 + d.lift));
        const full = project(scale3(p.at, p.reach));
        const b = { x: a.x + (full.x - a.x) * l.drawn, y: a.y + (full.y - a.y) * l.drawn };
        set(node.front, "d", `M ${n(a.x)} ${n(a.y)} L ${n(b.x)} ${n(b.y)}`);
        set(node.back, "d", "");
      } else {
        const [near, far] = arc(d.at, p.at, l.drawn);
        set(node.front, "d", near);
        set(node.back, "d", far);
      }
    }
    sweep(dotNodes, stage.dots, (node) => node.g.remove());
    sweep(pinNodes, stage.pins, (node) => (node.g.remove(), node.spoke.remove(), node.name.remove()));
    sweep(linkNodes, lines, (node) => (node.front.remove(), node.back.remove()));
  };

  /** The shortest way over the surface from `a` to the share `drawn` of the way to `b`: the near side's path, and the far side's. */
  const arc = (a: Vec3, b: Vec3, drawn: number): [string, string] => {
    const out = ["", ""];
    let last = -1;
    const steps = 28;
    for (let i = 0; i <= steps; i++) {
      const p = project(slerp(a, b, (drawn * i) / steps));
      const side = p.z >= 0 ? 0 : 1;
      out[side] += `${side === last ? "L" : "M"} ${n(p.x)} ${n(p.y)} `;
      // A path that changes side ends where the other begins.
      if (last >= 0 && side !== last) out[last] += `L ${n(p.x)} ${n(p.y)} `;
      last = side;
    }
    return [out[0], out[1]];
  };

  /** The territories as a small picture: each place takes each site's colour in its share. */
  const territories = (w: Wash, c: NonNullable<typeof palette>): void => {
    const ctx = wash.getContext("2d");
    if (!ctx) return;
    const image = ctx.createImageData(WASH, WASH);
    const sites = w.sites.map((site) => ({ at: rotate(view, site.at), rgb: site.hue < 0 ? c.none : c.hues[site.hue % HUES] }));
    const cos = new Array<number>(sites.length);
    const alpha = 255 * w.opacity;
    // The colour has run out `reach` radians from each site, with a soft front.
    const [reach, front] = [w.spread * 3.6, 0.42];
    const pool = w.pool ?? 0;
    for (let j = 0; j < WASH; j++) {
      const y = 1 - ((j + 0.5) / WASH) * 2;
      for (let i = 0; i < WASH; i++) {
        const x = ((i + 0.5) / WASH) * 2 - 1;
        const r2 = x * x + y * y;
        if (r2 > 1) continue;
        const z = Math.sqrt(1 - r2);
        let [top, second] = [-2, -2];
        for (let k = 0; k < sites.length; k++) {
          const at = sites[k].at;
          const v = x * at[0] + y * at[1] + z * at[2];
          cos[k] = v;
          if (v > top) [top, second] = [v, top];
          else if (v > second) second = v;
        }
        let [r, g, b, sum] = [0, 0, 0, 0];
        for (let k = 0; k < sites.length; k++) {
          const share = Math.exp(w.sharp * (cos[k] - top));
          sum += share;
          r += share * sites[k].rgb[0];
          g += share * sites[k].rgb[1];
          b += share * sites[k].rgb[2];
        }
        // The border itself, where two sites are equally near, is a pale seam: no setting moves it. Pools have no border.
        const seam = sites.length > 1 && !pool ? Math.max(0, 1 - (top - second) / 0.014) : 0;
        const pale = c.dark ? 30 : 255;
        const at = (j * WASH + i) * 4;
        image.data[at] = (r / sum) * (1 - seam * 0.6) + pale * seam * 0.6;
        image.data[at + 1] = (g / sum) * (1 - seam * 0.6) + pale * seam * 0.6;
        image.data[at + 2] = (b / sum) * (1 - seam * 0.6) + pale * seam * 0.6;
        const far = Math.acos(Math.min(1, top));
        const lit = pool ? Math.exp(-(far * far) / (pool * pool)) : 1;
        image.data[at + 3] = lit * (w.spread >= 1 ? alpha : alpha * Math.min(1, Math.max(0, (reach - far) / front)));
      }
    }
    ctx.putImageData(image, 0, 0);
  };

  const ball = (): void => {
    const ctx = canvas.getContext("2d");
    if (!ctx || !canvas.width) return;
    const c = colours();
    const rgba = (rgb: Rgb, a: number): string => `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${a})`;
    const unit = canvas.width / SIZE;
    ctx.setTransform(unit, 0, 0, unit, 0, 0);
    ctx.clearRect(0, 0, SIZE, SIZE);
    // The shadow the ball stands on.
    ctx.save();
    ctx.translate(C, C + R + 18);
    ctx.scale(1, 0.1);
    const shade = ctx.createRadialGradient(0, 0, 0, 0, 0, R * 0.95);
    shade.addColorStop(0, `rgba(0, 0, 0, ${c.dark ? 0.5 : 0.22})`);
    shade.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = shade;
    ctx.beginPath();
    ctx.arc(0, 0, R * 0.95, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    // A thin glow round the ball.
    const glow = ctx.createRadialGradient(C, C, R - 2, C, C, R + 16);
    glow.addColorStop(0, rgba(c.hues[4], c.dark ? 0.32 : 0.3));
    glow.addColorStop(1, rgba(c.hues[4], 0));
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(C, C, R + 16, 0, Math.PI * 2);
    ctx.fill();
    ctx.save();
    ctx.beginPath();
    ctx.arc(C, C, R, 0, Math.PI * 2);
    ctx.clip();
    const sky = 0.08;
    ctx.fillStyle = rgba([0, 1, 2].map((i) => Math.round(c.panel[i] * (1 - sky) + c.hues[4][i] * sky)) as Rgb, 1);
    ctx.fillRect(C - R, C - R, 2 * R, 2 * R);
    if (stage.wash.opacity > 0.004 && stage.wash.sites.length) {
      territories(stage.wash, c);
      ctx.globalAlpha = c.dark ? 0.62 : 0.5;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(wash, C - R, C - R, 2 * R, 2 * R);
      ctx.globalAlpha = 1;
    }
    // The grid: lines every 30 degrees, on the near side.
    ctx.strokeStyle = rgba(c.ink, c.dark ? 0.13 : 0.1);
    ctx.lineWidth = 0.7;
    ctx.beginPath();
    const line = (at: (t: number) => Vec3): void => {
      let down = false;
      for (let i = 0; i <= 72; i++) {
        const p = project(at((i / 72) * Math.PI * 2));
        if (p.z < 0) down = false;
        else if (down) ctx.lineTo(p.x, p.y);
        else {
          ctx.moveTo(p.x, p.y);
          down = true;
        }
      }
    };
    for (let lat = -60; lat <= 60; lat += 30) {
      const [h, w] = [Math.sin((lat * Math.PI) / 180), Math.cos((lat * Math.PI) / 180)];
      line((t) => [w * Math.cos(t), h, w * Math.sin(t)]);
    }
    for (let lon = 0; lon < 180; lon += 30) {
      const [cx, sx] = [Math.cos((lon * Math.PI) / 180), Math.sin((lon * Math.PI) / 180)];
      line((t) => [Math.cos(t) * cx, Math.sin(t), Math.cos(t) * sx]);
    }
    ctx.stroke();
    // Light from the upper left, and a darker edge: a ball, not a disc.
    const light = ctx.createRadialGradient(C - R * 0.42, C - R * 0.46, R * 0.04, C - R * 0.1, C - R * 0.1, R * 1.12);
    light.addColorStop(0, `rgba(255, 255, 255, ${c.dark ? 0.26 : 0.7})`);
    light.addColorStop(0.32, `rgba(255, 255, 255, ${c.dark ? 0.05 : 0.14})`);
    light.addColorStop(0.72, "rgba(0, 0, 0, 0)");
    light.addColorStop(1, `rgba(0, 0, 0, ${c.dark ? 0.5 : 0.2})`);
    ctx.fillStyle = light;
    ctx.fillRect(C - R, C - R, 2 * R, 2 * R);
    ctx.restore();
    ctx.strokeStyle = rgba(c.ink, c.dark ? 0.35 : 0.28);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(C, C, R, 0, Math.PI * 2);
    ctx.stroke();
  };

  const render = (): void => {
    ball();
    marks();
  };

  // The first fit is the globe arriving on the page: it is drawn again even at the same size, now with the page's colours.
  let fitted = false;
  const fit = (): void => {
    const side = Math.round(root.clientWidth * Math.min(2, devicePixelRatio || 1));
    if (!side || (fitted && canvas.width === side)) return;
    fitted = true;
    canvas.width = canvas.height = side;
    render();
  };
  new ResizeObserver(fit).observe(root);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    palette = null;
    render();
  });

  // Turning by hand: the surface follows the pointer.
  let drag: { id: number; x: number; y: number } | null = null;
  const spin = (dx: number, dy: number): void => {
    view = qmul(turn([0, 1, 0], dx), qmul(turn([1, 0, 0], dy), view));
    held = true;
    render();
  };
  root.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY };
    root.setPointerCapture(e.pointerId);
    root.classList.add("held");
  });
  root.addEventListener("pointermove", (e) => {
    if (!drag || drag.id !== e.pointerId) return;
    const per = Math.PI / Math.max(120, root.clientWidth * (R / SIZE) * 2);
    spin((e.clientX - drag.x) * per, (e.clientY - drag.y) * per);
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY };
  });
  const release = (e: PointerEvent): void => {
    if (drag?.id !== e.pointerId) return;
    drag = null;
    root.classList.remove("held");
  };
  // Pointing: the mark whose middle is nearest the pointer, of those it is on. Pins are drawn under the dots, so a dot wins a tie.
  let hovered: string | null = null;
  const hover = (next: string | null): void => {
    if (next === hovered) return;
    const was = hovered;
    hovered = next;
    if (next !== null) on(next);
    else if (was !== null) off(was);
  };
  const markAt = (e: MouseEvent): string | null => {
    const m = svg.getScreenCTM();
    if (!m) return null;
    const at = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    const spots: Spot[] = [];
    for (const [id, node] of [...pinNodes, ...dotNodes]) if (Number.isFinite(node.x)) spots.push({ id, x: node.x, y: node.y, r: HIT });
    return nearestSpot(at.x, at.y, spots);
  };
  // A press gives its mark the focus, which reads it (`listen`), so a finger's tap needs nothing more.
  // Left to itself the browser takes the mark drawn on top there, which may not be the nearest.
  pointIn(svg, (e) => drag || hover(markAt(e)), () => hover(null), null);
  root.addEventListener("mousedown", (e) => {
    const id = markAt(e);
    const mark = id === null ? undefined : (dotNodes.get(id) ?? pinNodes.get(id));
    if (!mark) return;
    e.preventDefault();
    mark.g.focus({ preventScroll: true });
  });
  root.addEventListener("pointerup", release);
  root.addEventListener("pointercancel", release);
  root.addEventListener("keydown", (e) => {
    if (e.target !== root) return;
    const by = Math.PI / 12;
    const turns: Record<string, [number, number]> = { ArrowLeft: [-by, 0], ArrowRight: [by, 0], ArrowUp: [0, -by], ArrowDown: [0, by] };
    const t = turns[e.key];
    if (!t) return;
    e.preventDefault();
    spin(t[0], t[1]);
  });

  return {
    root,
    show(scene, ms) {
      under?.stop();
      const [from, fromView, toView] = [stage, view, facing(scene.face, scene.up)];
      held = false;
      under = move(reduced ? 0 : ms, (t) => {
        stage = mix(from, scene, t);
        if (!held) view = qslerp(fromView, toView, smooth(t));
        render();
      }, () => root.isConnected);
    },
    onPoint(to) {
      tell = to;
    },
    point,
    overlay(links) {
      over = links;
      render();
    },
  };
}
