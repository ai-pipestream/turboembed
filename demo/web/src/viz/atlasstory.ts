// What `run atlas` tells: the chunks of a text as dots, read in order
// section by section, the closest match that each new section has with
// anything before it, and then every section as one dot. The places come
// from the server's projection and the scores from the vectors
// themselves. learn/atlaswalk.ts draws it.

import { cosineAt } from "./matrix.js";
import { count, quoted, say, type Sentence } from "./sentence.js";

export interface Dot {
  start: number;
  end: number;
  x: number;
  y: number;
}

export interface AtlasDoc {
  text: string;
  chunks: readonly Dot[];
  /** The cosine of every pair of chunks, as the server sends them. */
  upper: number[];
  /** The next level, when it has pairs of its own. */
  sections: { dots: readonly Dot[]; upper: number[] } | null;
}

/** Above this many sections the figure tells the walk in one frame. */
const SECTIONS = 6;

export interface WalkFrame {
  says: Sentence;
  /** The section the frame is about, or null for all of them. */
  section: number | null;
  /** How many chunks the line has reached. */
  reached: number;
  pair: readonly [number, number] | null;
  gathered: boolean;
}

/** The first words of a chunk under its headings. */
export function begins(text: string, dot: Dot, room = 26): string {
  const lines = text.slice(dot.start, dot.end).split("\n").map((l) => l.trim()).filter(Boolean);
  const line = lines.find((l) => !l.startsWith("#")) ?? lines[0] ?? "";
  if (line.length <= room) return line;
  const cut = line.slice(0, room + 1);
  return `${cut.slice(0, Math.max(1, cut.lastIndexOf(" ")))}…`;
}

/** The heading a section starts with, or its number. */
export function heading(doc: AtlasDoc, s: number): string {
  const dot = doc.sections!.dots[s];
  const first = doc.text.slice(dot.start, dot.end).split("\n")[0].trim();
  let at = 0;
  while (first[at] === "#") at++;
  return at && first.slice(at).trim() ? quoted(first.slice(at).trim()) : `section ${s + 1}`;
}

/** The chunks of each section in reading order, or none when the sections don't hold them all. */
export function sectionsOf(doc: AtlasDoc): number[][] {
  if (!doc.sections) return [];
  const groups = doc.sections.dots.map((s) => doc.chunks.flatMap((c, i) => (c.start >= s.start && c.end <= s.end ? [i] : [])));
  const all = groups.flat();
  return groups.length > 1 && groups.every((g) => g.length) && all.length === doc.chunks.length && all.every((c, i) => c === i) ? groups : [];
}

/** The best pair of `of` with one of `among`, or null when there is none. */
function best(upper: number[], n: number, of: readonly number[], among: readonly number[]): { pair: [number, number]; cosine: number } | null {
  let top: { pair: [number, number]; cosine: number } | null = null;
  for (const a of of) {
    for (const b of among) {
      if (a === b) continue;
      const cosine = cosineAt(upper, n, a, b);
      if (!top || cosine > top.cosine) top = { pair: [a, b], cosine };
    }
  }
  return top;
}

const all = (n: number): number[] => Array.from({ length: n }, (_, i) => i);

/** The chunk closest to chunk `i`. */
export const closest = (doc: AtlasDoc, i: number): { at: number; cosine: number } => {
  const top = best(doc.upper, doc.chunks.length, [i], all(doc.chunks.length))!;
  return { at: top.pair[1], cosine: top.cosine };
};

const range = (g: readonly number[]): string => (g.length === 1 ? `chunk ${g[0] + 1}` : `chunks ${g[0] + 1} to ${g.at(-1)! + 1}`);

export function walkStory(doc: AtlasDoc): WalkFrame[] {
  const n = doc.chunks.length;
  const groups = sectionsOf(doc);
  const frames: WalkFrame[] = [
    { says: say`${count(n, "chunk")}, and a vector for each. A vector is a long list of numbers, so the map keeps the two directions in which these differ most.`, section: null, reached: 0, pair: null, gathered: false },
  ];
  if (!groups.length || groups.length > SECTIONS) {
    const far = all(n).flatMap((i) => {
      const top = best(doc.upper, n, [i], all(Math.max(0, i - 1)));
      return top ? [top] : [];
    }).sort((a, b) => b.cosine - a.cosine)[0];
    frames.push({
      says: far
        ? say`The line joins the chunks in the order you read them. The closest two that don't follow one another are ${far.pair[1] + 1} and ${far.pair[0] + 1}, with ${far.cosine.toFixed(3)}.`
        : say`The line joins the chunks in the order you read them.`,
      section: null, reached: n, pair: far?.pair ?? null, gathered: false,
    });
  } else {
    let high = -Infinity;
    groups.forEach((g, s) => {
      const reached = g.at(-1)! + 1;
      if (s === 0) return frames.push({ says: say`We start with ${heading(doc, s)}, ${range(g)}. The line follows the order in which you read.`, section: s, reached, pair: null, gathered: false });
      const top = best(doc.upper, n, g, all(g[0]))!;
      const back = s > 1 && top.cosine > high;
      high = Math.max(high, top.cosine);
      frames.push({
        says: say`${s === groups.length - 1 ? "Last comes" : "Then"} ${heading(doc, s)}, ${range(g)}. The best match with anything before is ${top.pair[0] + 1} with ${top.pair[1] + 1}, at ${top.cosine.toFixed(3)}.${back ? " That's the highest yet. Have we been here before?" : ""}`,
        section: s, reached, pair: top.pair, gathered: false,
      });
    });
    const m = groups.length;
    const top = best(doc.sections!.upper, m, all(m), all(m))!;
    const [a, b] = [...top.pair].sort((x, y) => x - y);
    frames.push({ says: say`Now take each section as one chunk. ${n} dots become ${m}. The closest two are ${heading(doc, a)} and ${heading(doc, b)}, at ${top.cosine.toFixed(3)}.`, section: null, reached: n, pair: null, gathered: true });
  }
  return frames;
}

export const dotReads = (doc: AtlasDoc, i: number): Sentence => {
  const near = closest(doc, i);
  return say`Chunk ${i + 1}, ${quoted(begins(doc.text, doc.chunks[i], 40))} Its closest is chunk ${near.at + 1}, at ${near.cosine.toFixed(3)}.`;
};

export const dotRows = (doc: AtlasDoc): string[][] =>
  doc.chunks.map((c, i) => {
    const near = closest(doc, i);
    return [String(i + 1), begins(doc.text, c, 22), String(near.at + 1), near.cosine.toFixed(3)];
  });
