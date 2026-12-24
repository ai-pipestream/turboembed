// The tape of `run roundtrip`: a document graph's bytes as one strip
// cut into its parts, a lens of sixteen bytes, the bytes that came back
// and their comparison with the bytes that were sent. Everything here is
// data, from the bytes and the server's answer, with no DOM: the parts
// and their sizes come from the page's one reader of a graph
// (graphwire.ts), and learn/tape.ts draws what this gives.

import { walkGraph, type Part } from "../graphwire.js";
import { group } from "./streamstory.js";

/** A run of bytes: where it starts and how many. */
export interface Range {
  at: number;
  len: number;
}

/** The kind of a part, which gives its hue: header parts grey, the text pink, the views sky, the layers blue and orange in turn. */
export type Kind = "head" | "source" | "views" | "layer";

/** One row of the table and one stretch of the strip: a part before the layers, the count of the layers, or a layer's record. */
export interface Segment extends Range {
  /** The part's name as the table has it: `magic`, `format version`, ..., or the layer id. */
  name: string;
  kind: Kind;
  /** The palette's hue: `soft`, `3`, `4`, `0` or `1`. */
  hue: string;
  /** The short name drawn inside the part or over it; "" for none. */
  label: string;
  /** For a layer: its header (everything before the body) and its body, how many annotations, and the bytes of the annotations alone. */
  layer?: { header: Range; body: Range; items: number; itemBytes: number };
}

/** One stop of the strip's walk: a part before the layers, or a layer's header or body. */
export interface Piece extends Range {
  segment: number;
  part: "whole" | "header" | "body";
  /** How a sentence names it: `the source bytes`, `the body of turbo:boundaries`. */
  name: string;
}

/** A graph as the strip draws it. */
export interface Tape {
  total: number;
  segments: Segment[];
  pieces: Piece[];
  /** The four bytes before the layers' records that count them. */
  layerCount: Range;
  /** The text's own bytes, without their length. */
  textBytes: number;
  views: number;
  layers: number;
  /** The graph's parts as graphwire.ts reads them. */
  walk: Part;
}

const sub = (p: Part, name: string): Part | undefined => p.parts?.find((c) => c.name === name);

/** A layer id as the strip writes it: without `turbo:` and without what stands in `<...>`. */
export function shortName(id: string): string {
  const bare = id.replace(/<.*>$/, "");
  return bare.slice(bare.lastIndexOf(":") + 1);
}

/** A little-endian u32 of `bytes` at `at`, or -1 past the end. */
function u32(bytes: Uint8Array, at: number): number {
  if (at < 0 || at + 4 > bytes.length) return -1;
  return (bytes[at] | (bytes[at + 1] << 8) | (bytes[at + 2] << 16)) + bytes[at + 3] * 0x1000000;
}

/** The parts of `bytes`, a whole graph; throws graphwire's WireError for bytes that are none. */
export function tapeOf(bytes: Uint8Array): Tape {
  const walk = walkGraph(bytes);
  const segments: Segment[] = [];
  const head = (name: string, kind: Kind, hue: string, label: string): void => {
    const p = sub(walk, name);
    if (p) segments.push({ name, kind, hue, label, at: p.at, len: p.len });
  };
  const version = sub(walk, "format version")?.value ?? "";
  head("magic", "head", "soft", "TGRF");
  head("format version", "head", "soft", `version ${version}`);
  head("source bytes", "source", "3", "text");
  head("source text", "source", "3", "");
  head("source alignment", "source", "3", "");
  head("views", "views", "4", "views");
  const layersPart = sub(walk, "layers");
  const records = layersPart?.parts ?? [];
  // The layers' part opens with four bytes that count its records. They are a part of their own, so
  // that the table's rows add up to the whole graph and every byte of the strip can be walked to.
  if (layersPart) segments.push({ name: "layer count", kind: "layer", hue: "soft", label: "", at: layersPart.at, len: 4 });
  records.forEach((r, i) => {
    const body = sub(r, "body");
    const id = sub(r, "layer")?.value ?? r.name;
    const bodyAt = body?.at ?? r.at + r.len;
    // A body that is there is a tag, a length, then the items.
    const itemBytes = body && body.len > 1 ? Math.max(0, u32(bytes, body.at + 1)) : 0;
    segments.push({
      name: id,
      kind: "layer",
      hue: i % 2 ? "1" : "0",
      label: shortName(id),
      at: r.at,
      len: r.len,
      layer: { header: { at: r.at, len: bodyAt - r.at }, body: { at: bodyAt, len: body?.len ?? 0 }, items: Number(sub(r, "items")?.value ?? 0), itemBytes },
    });
  });
  const pieces: Piece[] = [];
  segments.forEach((s, k) => {
    if (!s.layer) return void pieces.push({ segment: k, part: "whole", at: s.at, len: s.len, name: `the ${s.name}` });
    pieces.push({ segment: k, part: "header", ...s.layer.header, name: `the header of ${s.name}` });
    if (s.layer.body.len) pieces.push({ segment: k, part: "body", ...s.layer.body, name: `the body of ${s.name}` });
  });
  const source = sub(walk, "source bytes");
  return {
    total: bytes.length,
    segments,
    pieces,
    layerCount: { at: layersPart?.at ?? bytes.length, len: layersPart ? 4 : 0 },
    textBytes: source ? source.len - 4 : 0,
    views: sub(walk, "views")?.parts?.length ?? 0,
    layers: records.length,
    walk,
  };
}

/** A share of the whole, one decimal, with `%`. */
export function share(len: number, total: number): string {
  return `${total ? ((100 * len) / total).toFixed(1) : "0.0"}%`;
}

/** The heads of the table of parts. */
export const TABLE_HEAD = ["part", "starts at", "bytes", "share", "annotation bytes"];

/** The table's rows, one per segment: its name, where it starts, its bytes, its share of the whole, and a layer's item bytes. */
export function tableRows(t: Tape): string[][] {
  return t.segments.map((s) => [s.name, String(s.at), group(s.len), share(s.len, t.total), s.layer ? group(s.layer.itemBytes) : ""]);
}

const capital = (s: string): string => s.charAt(0).toUpperCase() + s.slice(1);

/** What the reading line says for a piece of the strip. */
export function pieceReads(t: Tape, p: Piece): string {
  return `${capital(p.name)}: bytes ${p.at} to ${p.at + p.len}, ${group(p.len)} bytes, ${share(p.len, t.total)} of the graph.`;
}

/** What the reading line says for a row of the table: a part, or a layer's whole record. */
export function segmentReads(t: Tape, k: number): string {
  const s = t.segments[k];
  const name = s.layer ? `The layer ${s.name}` : capital(`the ${s.name}`);
  return `${name}: bytes ${s.at} to ${s.at + s.len}, ${group(s.len)} bytes, ${share(s.len, t.total)} of the graph.`;
}

/** What the reading line says when nothing is pointed at. */
export const IDLE = "Point at a part of the strip to see its first bytes.";

/** How far from a part, in CSS pixels, a finger's press still takes it: a finger is wider than the small parts. */
export const REACH = 16;

/**
 * The piece a press at `x` takes on a strip `width` wide: the piece
 * under it, or else the nearest within `reach` pixels; null when none
 * is that near.
 */
export function pieceNear(t: Tape, width: number, x: number, reach = REACH): number | null {
  let best: number | null = null;
  let far = Infinity;
  t.pieces.forEach((p, i) => {
    const a = t.total ? (p.at / t.total) * width : 0;
    const b = t.total ? ((p.at + p.len) / t.total) * width : 0;
    const d = x < a ? a - x : x > b ? x - b : 0;
    if (d < far) {
      far = d;
      best = i;
    }
  });
  return far <= reach ? best : null;
}

/** Where byte `at` is, as a sentence names it: `the source bytes`, `the body of turbo:tokens`; "" past the end. */
export function whereIs(t: Tape, at: number): string {
  const p = t.pieces.find((q) => at >= q.at && at < q.at + q.len);
  return p ? p.name : "";
}

// ---------------------------------------------------------------- the lens

/** How many bytes the lens enlarges. */
export const LENS = 16;

/** One cell of the lens: a byte in hexadecimal, and its character when it is printable ASCII (a space as `␠`). */
export interface Cell {
  at: number;
  hex: string;
  ch: string;
}

/** A bracket under the cells: the cells from `from` to `to` (of the lens, end not in it) and what they are. */
export interface Bracket {
  from: number;
  to: number;
  label: string;
}

export interface Lens {
  from: number;
  to: number;
  cells: Cell[];
  brackets: Bracket[];
  caption: string;
}

/** A byte's character for the lens: printable ASCII as itself, a space as `␠`, any other as nothing. */
export function charOf(b: number): string {
  if (b === 0x20) return "\u2420";
  return b > 0x20 && b < 0x7f ? String.fromCharCode(b) : "";
}

/** A labelled stretch of bytes, finer than a part: a length, a count, a tag, a name, the text. */
interface Fine extends Range {
  label: string;
  /** For the text: whether a bracket that starts where it starts says the text begins. */
  text?: boolean;
}

/** The bytes of `p` cut into what each run of them is, appended to `out`. */
function fineOf(bytes: Uint8Array, p: Part, out: Fine[]): void {
  const kids = p.parts ?? [];
  if (kids.length) {
    let at = p.at;
    const gap = (to: number): void => {
      if (to <= at) return;
      const len = to - at;
      const label = len === 4 && u32(bytes, at) === kids.length ? `a count of ${kids.length}` : len === 1 ? "a tag" : p.name;
      out.push({ at, len, label });
    };
    for (const c of kids) {
      gap(c.at);
      fineOf(bytes, c, out);
      at = c.at + c.len;
    }
    gap(p.at + p.len);
    return;
  }
  const isText = p.name === "source bytes" || p.name === "source text" || p.name === "text";
  const content = (at: number, len: number): void => {
    if (len <= 0) return;
    const label = isText ? "the text" : p.name === "layer" ? (p.value ?? "the layer's name") : p.name === "body" ? "annotations" : p.name;
    out.push({ at, len, label, text: isText });
  };
  if (p.name === "magic") return void out.push({ at: p.at, len: p.len, label: "magic" });
  if (p.name === "format version") return void out.push({ at: p.at, len: p.len, label: `version ${p.value ?? ""}` });
  if (p.len >= 4 && u32(bytes, p.at) === p.len - 4) {
    out.push({ at: p.at, len: 4, label: `a length of ${p.len - 4}` });
    return content(p.at + 4, p.len - 4);
  }
  if (p.len >= 5 && bytes[p.at] === 1 && u32(bytes, p.at + 1) === p.len - 5) {
    out.push({ at: p.at, len: 1, label: "a tag" }, { at: p.at + 1, len: 4, label: `a length of ${p.len - 5}` });
    return content(p.at + 5, p.len - 5);
  }
  const value = p.value && p.value.length <= 12 ? ` ${p.value}` : "";
  out.push({ at: p.at, len: p.len, label: `${p.name}${value}` });
}

/** The first byte the lens shows to enlarge from `at`: never so late that it runs past the end. */
export function lensStart(total: number, at: number): number {
  return Math.max(0, Math.min(at, total - LENS));
}

/** The sixteen bytes of `bytes` from `at` (moved back to fit), what they are by `t`'s parts, and a caption. */
export function lensAt(bytes: Uint8Array, t: Tape, at: number, caption?: string): Lens {
  const from = lensStart(bytes.length, at);
  const to = Math.min(bytes.length, from + LENS);
  const cells: Cell[] = [];
  for (let i = from; i < to; i++) cells.push({ at: i, hex: bytes[i].toString(16).padStart(2, "0"), ch: charOf(bytes[i]) });
  const fine: Fine[] = [];
  fineOf(bytes, t.walk, fine);
  const brackets: Bracket[] = [];
  for (const f of fine) {
    const a = Math.max(from, f.at);
    const b = Math.min(to, f.at + f.len);
    if (a >= b) continue;
    const label = f.text && a === f.at ? "the text begins" : f.label;
    brackets.push({ from: a - from, to: b - from, label });
  }
  return { from, to, cells, brackets, caption: caption ?? `Bytes ${from} to ${to} of ${group(bytes.length)}, enlarged.` };
}

/** The lens on piece `p`: its first sixteen bytes, and a caption that names it. */
export function lensOnPiece(bytes: Uint8Array, t: Tape, p: Piece): Lens {
  const from = lensStart(bytes.length, p.at);
  return lensAt(bytes, t, p.at, `Bytes ${from} to ${Math.min(bytes.length, from + LENS)}: ${p.name}.`);
}

/** The lens on segment `k`, a row of the table: its first sixteen bytes, and a caption that names it. */
export function lensOnSegment(bytes: Uint8Array, t: Tape, k: number): Lens {
  const sg = t.segments[k];
  const from = lensStart(bytes.length, sg.at);
  return lensAt(bytes, t, sg.at, `Bytes ${from} to ${Math.min(bytes.length, from + LENS)}: the ${sg.layer ? `layer ${sg.name}` : sg.name}.`);
}

/** The lens on a changed byte: the eight bytes before it and the eight from it. */
export function lensOnChange(bytes: Uint8Array, t: Tape, change: number): Lens {
  const from = lensStart(bytes.length, change - LENS / 2);
  const to = Math.min(bytes.length, from + LENS);
  return lensAt(bytes, t, from, `Bytes ${from} to ${to} of ${group(bytes.length)}, enlarged: byte ${change} is outlined.`);
}

/** What the outlined cell says over and under it: `was 73 s` and `now 72 r`. */
export function changeWords(before: number, after: number): [string, string] {
  const one = (b: number): string => [b.toString(16).padStart(2, "0"), charOf(b)].filter(Boolean).join(" ");
  return [`was ${one(before)}`, `now ${one(after)}`];
}

// ---------------------------------------------------------------- the change and the comparison

/** `bytes` with the lowest bit of byte `at` flipped, as the block sends them; a copy. */
export function flipped(bytes: Uint8Array, at: number): Uint8Array {
  const out = bytes.slice();
  out[at] ^= 1;
  return out;
}

/** The line "Show the call" adds under the request when Change byte names a byte: which bit of which byte is flipped, and what the byte becomes. */
export function flipSays(change: number, was: number): string {
  const [before, after] = changeWords(was, was ^ 1).map((w) => w.slice(4));
  return `Before it sends the graph, the block flips the lowest bit of byte ${change}: ${before} becomes ${after}.`;
}

/** What the block says, and sends nothing, when Change byte is not a byte of the graph. */
export function changeRefusal(total: number): string {
  return `Change byte must be a whole number from 0 to ${total - 1}.`;
}

/** The position Change byte names, or null when the box is empty; throws `changeRefusal` for one that is no byte of a graph of `total` bytes. */
export function changeOf(given: string | undefined, total: number): number | null {
  const text = (given ?? "").trim();
  if (!text) return null;
  if (!/^\d+$/.test(text) || Number(text) > total - 1) throw new Error(changeRefusal(total));
  return Number(text);
}

/** Two runs of bytes compared one by one: how many were compared, and the first that differs, or null. */
export interface Comparison {
  total: number;
  compared: number;
  differs: number | null;
}

/** `back` compared with `sent` one byte at a time; the comparison stops at the first byte that differs, or where one ends. */
export function compare(sent: Uint8Array, back: Uint8Array): Comparison {
  const n = Math.min(sent.length, back.length);
  for (let i = 0; i < n; i++) if (sent[i] !== back[i]) return { total: sent.length, compared: i + 1, differs: i };
  if (sent.length !== back.length) return { total: sent.length, compared: Math.min(sent.length, n + 1), differs: n };
  return { total: sent.length, compared: n, differs: null };
}

/** The counter under the strips. */
export function countLine(c: Comparison, compared = c.compared): string {
  return `${group(compared)} of ${group(c.total)} bytes compared`;
}

/** The words the comparison ends on. */
export function verdict(c: Comparison): string {
  return c.differs === null ? "the same, byte for byte" : `byte ${c.differs} differs`;
}

/** The line under an accepted change: how the bytes that came back differ from the graph the first block saved. */
export function savedLine(saved: Uint8Array, back: Uint8Array): string {
  const at: number[] = [];
  const n = Math.max(saved.length, back.length);
  for (let i = 0; i < n; i++) if (saved[i] !== back[i]) at.push(i);
  if (!at.length) return "Every byte is the same as in the graph the first block saved.";
  if (at.length === 1) return `1 byte differs from the graph the first block saved: byte ${at[0]}.`;
  return `${group(at.length)} bytes differ from the graph the first block saved, the first of them byte ${at[0]}.`;
}

/** The server's message without its code: `TURBO_E_INVALID_ARGUMENT: ` and the like go. */
export function messageOf(raw: string): string {
  return raw.replace(/^TURBO_E_[A-Z_]+: /, "");
}

/** The last part of a server's message, after its last `: `. */
export function lastPart(message: string): string {
  const i = message.lastIndexOf(": ");
  return i < 0 ? message : message.slice(i + 2);
}

// ---------------------------------------------------------------- the frames

export type FrameId = "bytes" | "head" | "source" | "views" | "layers" | "largest" | "sent" | "back" | "same";

/** One whole picture of the tape and the sentence that says what it shows. */
export interface Frame {
  id: FrameId;
  says: string;
  /** The pieces it lights (indices of `Tape.pieces`); none lights all alike. */
  lit: number[];
  /** Where the lens starts when nothing is pointed at. */
  lens: number;
  /** Whether the pin at the changed byte, and the lens on it, are shown. */
  change: boolean;
  /** Whether the strip that came back is drawn, or the refusal in its place. */
  back: boolean;
  /** Whether the comparison is drawn. */
  compared: boolean;
}

/** How a run ended: what was changed, and what the server answered. */
export interface Outcome {
  /** The byte whose lowest bit was flipped, or null. */
  change: number | null;
  /** The server's refusal, without its code, or null when it took the graph. */
  refused: string | null;
  /** The bytes that came back, when it took them. */
  back: Uint8Array | null;
}

/** Everything the tape draws for one run. */
export interface Story {
  /** The graph the first block saved, and its parts. */
  saved: Uint8Array;
  tape: Tape;
  /** The bytes the block sent: the saved graph, with the change. */
  sent: Uint8Array;
  outcome: Outcome;
  /** The parts of the bytes that came back, or null. */
  backTape: Tape | null;
  comparison: Comparison | null;
  /** The line under an accepted change, or "". */
  savedLine: string;
  frames: Frame[];
}

/** The views sentence: one view, or the text and its normalized copies. */
export function viewsSays(n: number): string {
  if (n === 1) return "Then the views: 1, the text as sent.";
  const copies = n - 1;
  return `Then the ${n} views: the text as sent and ${copies} normalized ${copies === 1 ? "copy" : "copies"} of it.`;
}

/** The frames of one run, from the saved graph and how the run ended. */
export function story(saved: Uint8Array, outcome: Outcome): Story {
  const tape = tapeOf(saved);
  const sent = outcome.change === null ? saved : flipped(saved, outcome.change);
  let backTape: Tape | null = null;
  if (outcome.back) {
    try {
      backTape = tapeOf(outcome.back);
    } catch {
      backTape = null;
    }
  }
  const comparison = outcome.back && !outcome.refused ? compare(sent, outcome.back) : null;
  const of = (pred: (p: Piece) => boolean): number[] => tape.pieces.flatMap((p, i) => (pred(p) ? [i] : []));
  const kind = (k: Kind) => of((p) => tape.segments[p.segment].kind === k);
  const largest = tape.segments.reduce<number>((best, s, k) => (s.layer && (best < 0 || s.len > tape.segments[best].len) ? k : best), -1);
  const big = largest >= 0 ? tape.segments[largest] : null;
  const at = (name: string): number => tape.segments.find((s) => s.name === name)?.at ?? 0;
  const total = group(saved.length);
  const frame = (id: FrameId, says: string, lit: number[], lens: number, more: Partial<Frame> = {}): Frame => ({ id, says, lit, lens, change: false, back: false, compared: false, ...more });
  const frames: Frame[] = [
    frame("bytes", `The graph as bytes: ${total} of them, drawn to scale.`, [], 0),
    frame("head", `It starts with the letters TGRF and the version of the format, ${sub(tape.walk, "format version")?.value ?? ""}.`, kind("head"), 0),
    frame("source", `Then the text as it was sent, ${group(tape.textBytes)} bytes. A graph always carries its text.`, kind("source"), at("source bytes")),
    frame("views", viewsSays(tape.views), kind("views"), at("views")),
    frame("layers", `The other ${group(saved.length - tape.layerCount.at)} bytes are the ${tape.layers} layers. Each has a header that says who wrote it, and a body with its annotations, drawn darker.`, kind("layer"), tape.layerCount.at),
  ];
  if (big?.layer) {
    const items = big.layer.items;
    frames.push(frame("largest", `The largest is ${big.name}: ${group(big.len)} bytes for ${group(items)} ${items === 1 ? "annotation" : "annotations"}.`, of((p) => p.segment === largest), big.at));
  }
  const changed = outcome.change !== null;
  const rest = changed ? lensStart(saved.length, (outcome.change ?? 0) - LENS / 2) : 0;
  const sentSays = changed ? `The block flipped one bit of byte ${outcome.change}, in ${whereIs(tape, outcome.change ?? 0)}, and sent all ${total} bytes.` : `The block sent all ${total} bytes to the server.`;
  frames.push(frame("sent", sentSays, [], rest, { change: changed }));
  if (outcome.refused !== null) {
    frames.push(frame("back", `The server refused the graph and sent nothing back: ${lastPart(outcome.refused)}.`, [], rest, { change: changed, back: true }));
  } else {
    frames.push(frame("back", `The server read them, built the document again and wrote it out: ${group(outcome.back?.length ?? 0)} bytes came back.`, [], rest, { change: changed, back: true }));
    const same = comparison?.differs === null ? "Compared one by one, every byte is the same as the byte that was sent." : `Compared one by one, byte ${comparison?.differs} differs from the byte that was sent.`;
    frames.push(frame("same", changed && comparison?.differs === null ? `${same} Your change is still in them.` : same, [], rest, { change: changed, back: true, compared: true }));
  }
  return {
    saved,
    tape,
    sent,
    outcome,
    backTape,
    comparison,
    savedLine: changed && outcome.back && !outcome.refused ? savedLine(saved, outcome.back) : "",
    frames,
  };
}

/** The block's status line once the call is over. */
export function statusOf(s: Story): string {
  if (s.outcome.refused !== null) return "The server refused the graph.";
  const c = s.comparison;
  const tail = c && c.differs === null ? "every byte is the same." : `byte ${c?.differs} differs.`;
  return `${group(s.sent.length)} bytes sent, ${group(s.outcome.back?.length ?? 0)} came back: ${tail}`;
}
