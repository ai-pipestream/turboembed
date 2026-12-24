// What a globe shows at one frame of a figure, as plain numbers, and
// the picture part of the way from one frame to the next. A figure
// writes its frames as scenes; the globe draws whatever scene it is
// given and moves from the last one by `mix`. Nothing here touches a
// page, so the frames and the motion between them are tested under Node.

import { slerp, type Vec3 } from "./sphere.js";

/** How many colours a figure's palette holds: `--hue-0` on, in the lessons' stylesheet. */
export const HUES = 6;

/** A share of a move as two times in [0, 1]: when the part starts and when it has arrived. */
export type Window = [number, number];

/** One sentence: a dot on the globe's surface. */
export interface Dot {
  id: string;
  /** Where on the globe, a direction of length 1. */
  at: Vec3;
  /** The colour, as a place in the figure's palette; -1 for a dot with no label. */
  hue: number;
  /** The dot's radius, in the globe's drawing units. */
  size: number;
  /** 1 for a filled dot, 0 for a hollow one. */
  fill: number;
  /** 0 to 1: a ring round the dot that marks it out. */
  halo: number;
  opacity: number;
  /** How far above the surface, in globe radii: a dot about to land starts above. */
  lift: number;
  /** A short name drawn beside the dot, or "". */
  tag: string;
  /** How the dot reads to a screen reader and in the line under the globe. */
  reads: string;
  /** Whether a new dot drops onto the globe from above; else it grows in place. */
  drops?: boolean;
  /** The part of the move in which this dot changes; the whole of it when left out. */
  when?: Window;
}

/** A centroid: a marker with a name. */
export interface Pin {
  id: string;
  at: Vec3;
  /** How far from the globe's centre: an average's own length, or 1 once it is scaled to the surface. */
  reach: number;
  hue: number;
  opacity: number;
  /** 0 to 1: the line from the globe's centre through the pin to the surface. */
  spoke: number;
  label: string;
  reads: string;
  /** Where a new pin first shows before it moves to `reach`: an average inside the globe, on its way out. */
  from?: number;
  when?: Window;
}

/** A line from a dot to a pin. */
export interface Link {
  id: string;
  dot: string;
  pin: string;
  hue: number;
  opacity: number;
  /** How much of the line is drawn, from the dot: 0 to 1. */
  drawn: number;
  /** `chord`: straight through the globe. `arc`: the shortest way over its surface. */
  kind: "chord" | "arc";
  when?: Window;
}

/**
 * A circle on the globe: every place with one cosine to `at`. A circle
 * of cosine 0 is the widest, the globe's equator about `at`.
 */
export interface Ring {
  id: string;
  /** The circle's centre on the surface, a direction of length 1. */
  at: Vec3;
  /** The cosine to `at` every place on the circle has, in (-1, 1). */
  cosine: number;
  opacity: number;
  /** A short name drawn on the circle, or "". */
  label: string;
  when?: Window;
}

/** The globe's surface coloured by which site each place is nearest. */
export interface Wash {
  sites: { at: Vec3; hue: number }[];
  /** How hard the borders are: a place takes each site's colour in the share softmax(sharp x cosine) gives it. */
  sharp: number;
  opacity: number;
  /** 0 to 1: how far the colour has run out from each site. At 1 it covers the globe. */
  spread: number;
  /**
   * When set, each site colours only the ground near it, fading out
   * over about this many radians, and no border is drawn: a pool of
   * light under the site, which claims no territory.
   */
  pool?: number;
  /** The part of a move in which the sites travel; the whole of it when unset. */
  when?: Window;
}

/** One frame of a figure. */
export interface Scene {
  /** The direction turned to face the reader, and the one kept toward the top. */
  face: Vec3;
  up: Vec3;
  dots: Dot[];
  pins: Pin[];
  links: Link[];
  /** Lines shown only while the globe moves into this frame: drawn, then gone. */
  flash: Link[];
  wash: Wash;
  /** Circles of one cosine round a place; a scene without them has none. */
  rings?: Ring[];
  /** What this frame shows, in a sentence or two. */
  says: string;
}

/** What is on the globe at one instant. */
export interface Stage {
  dots: Dot[];
  pins: Pin[];
  links: Link[];
  wash: Wash;
  rings?: Ring[];
  /** For a dot or a pin whose colour is changing: the colour it leaves, and how far the change has come. */
  turning: Map<string, { was: number; share: number }>;
}

export const EMPTY: Stage = { dots: [], pins: [], links: [], wash: { sites: [], sharp: 1, opacity: 0, spread: 0 }, turning: new Map() };

/** A scene as a stage: what the globe shows once it has arrived. */
export function arrived(scene: Scene): Stage {
  return { dots: scene.dots, pins: scene.pins, links: scene.links, wash: scene.wash, ...(scene.rings ? { rings: scene.rings } : {}), turning: new Map() };
}

const clamp = (t: number): number => Math.min(1, Math.max(0, t));
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

/** Slow, fast, slow. */
export function smooth(t: number): number {
  const c = clamp(t);
  return c < 0.5 ? 4 * c * c * c : 1 - (-2 * c + 2) ** 3 / 2;
}

/** Fast, then slow. */
export function settle(t: number): number {
  return 1 - (1 - clamp(t)) ** 3;
}

/** Past the end and back: a dot that grows in place overshoots its size a little. */
export function spring(t: number): number {
  const c = clamp(t);
  const k = 1.70158;
  return 1 + (k + 1) * (c - 1) ** 3 + k * (c - 1) ** 2;
}

/** A fall with one small bounce: a dot dropping onto the globe. */
export function bounce(t: number): number {
  const c = clamp(t);
  if (c < 0.72) return (c / 0.72) ** 2;
  const u = (c - 0.72) / 0.28;
  return 1 - 0.12 * 4 * u * (1 - u);
}

/** The share `t` of a move, as the part `when` sees it. */
export function within(t: number, when?: Window): number {
  if (!when) return clamp(t);
  const [from, to] = when;
  return to > from ? clamp((t - from) / (to - from)) : t >= to ? 1 : 0;
}

/** How high above the surface a dropping dot starts, in globe radii. */
export const DROP = 0.5;

function mixDot(a: Dot | undefined, b: Dot | undefined, t: number, turning: Stage["turning"], was: Stage["turning"]): Dot | null {
  if (a && !b) {
    // Leaving: it fades where it is.
    const o = a.opacity * (1 - settle(t));
    return o > 0.001 ? { ...a, opacity: o, halo: a.halo * (1 - t) } : null;
  }
  if (!b) return null;
  const u = within(t, b.when);
  if (!a) {
    // Arriving: a drop from above, or growing in place.
    if (u <= 0) return null;
    if (b.drops) return { ...b, lift: b.lift + DROP * (1 - bounce(u)), opacity: b.opacity * settle(u * 3), halo: Math.max(b.halo, Math.sin(Math.PI * clamp((u - 0.6) / 0.4))) };
    return { ...b, size: b.size * spring(u), opacity: b.opacity * settle(u * 2) };
  }
  const e = smooth(u);
  hue(a.id, a.hue, b.hue, u, turning, was);
  return { ...b, at: slerp(a.at, b.at, e), size: lerp(a.size, b.size, e), fill: lerp(a.fill, b.fill, e), halo: lerp(a.halo, b.halo, e), opacity: lerp(a.opacity, b.opacity, e), lift: lerp(a.lift, b.lift, e) };
}

/** Notes a colour on its way from `from` to `to`, carrying on a change already under way. */
function hue(id: string, from: number, to: number, share: number, turning: Stage["turning"], was: Stage["turning"]): void {
  if (from !== to && share < 1) turning.set(id, { was: from, share: smooth(share) });
  else if (from === to && was.has(id)) {
    // The move before this one was cut short part of the way to this colour.
    const before = was.get(id)!;
    const now = before.share + (1 - before.share) * smooth(share);
    if (now < 1) turning.set(id, { was: before.was, share: now });
  }
}

function mixPin(a: Pin | undefined, b: Pin | undefined, t: number, turning: Stage["turning"], was: Stage["turning"]): Pin | null {
  if (a && !b) {
    const o = a.opacity * (1 - settle(t));
    return o > 0.001 ? { ...a, opacity: o, spoke: a.spoke * (1 - t) } : null;
  }
  if (!b) return null;
  const u = within(t, b.when);
  if (!a) {
    if (u <= 0) return null;
    // A new pin shows first, then moves: where an average is, then out to the surface.
    const moving = b.from !== undefined && b.from !== b.reach;
    const out = moving ? smooth((u - 0.45) / 0.55) : 1;
    return { ...b, reach: lerp(b.from ?? b.reach, b.reach, out), opacity: b.opacity * settle(u / (moving ? 0.35 : 1)), spoke: moving ? Math.max(b.spoke, 1 - out) : b.spoke * settle(u) };
  }
  const e = smooth(u);
  hue(a.id, a.hue, b.hue, u, turning, was);
  return { ...b, at: slerp(a.at, b.at, e), reach: lerp(a.reach, b.reach, e), opacity: lerp(a.opacity, b.opacity, e), spoke: lerp(a.spoke, b.spoke, e) };
}

function mixLink(a: Link | undefined, b: Link | undefined, t: number): Link | null {
  if (a && !b) {
    const o = a.opacity * (1 - settle(t * 1.6));
    return o > 0.001 ? { ...a, opacity: o } : null;
  }
  if (!b) return null;
  const u = within(t, b.when);
  if (!a) return u > 0 ? { ...b, drawn: b.drawn * settle(u) } : null;
  return { ...b, opacity: lerp(a.opacity, b.opacity, smooth(u)), drawn: lerp(a.drawn, b.drawn, smooth(u)) };
}

function mixRing(a: Ring | undefined, b: Ring | undefined, t: number): Ring | null {
  if (a && !b) {
    const o = a.opacity * (1 - settle(t));
    return o > 0.001 ? { ...a, opacity: o } : null;
  }
  if (!b) return null;
  const u = within(t, b.when);
  if (!a) return u > 0 ? { ...b, opacity: b.opacity * settle(u) } : null;
  const e = smooth(u);
  return { ...b, at: slerp(a.at, b.at, e), cosine: lerp(a.cosine, b.cosine, e), opacity: lerp(a.opacity, b.opacity, e) };
}

/** A line of `flash` at the share `t` of the move: drawn in the first part, faded by the end. */
function flashed(link: Link, t: number): Link | null {
  const u = within(t, link.when);
  if (u <= 0 || u >= 1) return null;
  return { ...link, drawn: link.drawn * settle(u / 0.45), opacity: link.opacity * (1 - smooth((u - 0.55) / 0.4)) };
}

function mixWash(a: Wash, b: Wash, t: number): Wash {
  const e = smooth(t);
  // Colour arriving runs out from each site until the territories meet; colour leaving runs back.
  if (a.sites.length !== b.sites.length || !a.opacity) return { ...b, opacity: b.opacity * Math.min(1, e * 4), spread: b.spread * e };
  if (!b.opacity) return { ...a, opacity: a.opacity * Math.min(1, (1 - e) * 4), spread: a.spread * (1 - e) };
  const u = smooth(within(t, b.when));
  return {
    ...b,
    sites: b.sites.map((s, i) => ({ at: slerp(a.sites[i].at, s.at, u), hue: s.hue })),
    sharp: lerp(a.sharp, b.sharp, e),
    opacity: lerp(a.opacity, b.opacity, e),
    spread: lerp(a.spread, b.spread, e),
    ...(a.pool !== undefined && b.pool !== undefined ? { pool: lerp(a.pool, b.pool, e) } : {}),
  };
}

function byId<T extends { id: string }>(a: T[], b: T[], each: (a: T | undefined, b: T | undefined) => T | null): T[] {
  const out: T[] = [];
  const before = new Map(a.map((x) => [x.id, x]));
  // What is leaving is drawn first, under what stays and what arrives.
  const after = new Set(b.map((x) => x.id));
  for (const x of a) {
    if (after.has(x.id)) continue;
    const m = each(x, undefined);
    if (m) out.push(m);
  }
  for (const x of b) {
    const m = each(before.get(x.id), x);
    if (m) out.push(m);
  }
  return out;
}

/**
 * The stage the share `t` of the way from `from` to the scene `to`.
 * At 0 it is `from`, at 1 it is `to` alone: what left is gone, and so
 * are the lines of `to.flash`, which are seen only on the way.
 */
export function mix(from: Stage, to: Scene, t: number): Stage {
  if (t >= 1) return arrived(to);
  const turning: Stage["turning"] = new Map();
  const links = byId(from.links, to.links, (a, b) => mixLink(a, b, t));
  for (const f of to.flash) {
    const m = flashed(f, t);
    if (m) links.push(m);
  }
  // Circles are mixed only where a frame has them, so a figure without them is drawn as it always was.
  const rings = from.rings || to.rings ? byId(from.rings ?? [], to.rings ?? [], (a, b) => mixRing(a, b, t)) : undefined;
  return {
    dots: byId(from.dots, to.dots, (a, b) => mixDot(a, b, t, turning, from.turning)),
    pins: byId(from.pins, to.pins, (a, b) => mixPin(a, b, t, turning, from.turning)),
    links,
    wash: mixWash(from.wash, to.wash, t),
    ...(rings ? { rings } : {}),
    turning,
  };
}

/** `count` windows one after another with an overlap, for things that arrive in turn within one move. */
export function inTurn(count: number, from = 0, to = 1): Window[] {
  if (count < 1) return [];
  const each = (to - from) / (1 + (count - 1) * 0.5);
  return Array.from({ length: count }, (_, i) => [from + i * each * 0.5, from + i * each * 0.5 + each] as Window);
}
