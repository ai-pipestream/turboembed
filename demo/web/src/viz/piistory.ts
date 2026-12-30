// What `run pii` says and plays: the pieces of PII that the server found
// in a text, how it knows each of them, the points that every kind adds to
// the text's score, and, when the text is to be masked, what became of
// them. The frames are data; learn/piitext.ts draws them. Offsets count
// UTF-16 units.

import { checksIn, type Kind as Checked } from "./checkdigits.js";
import { checkOf, named, one, some, words } from "./piinames.js";
import { count, listed, plain, quoted, say, type Sentence } from "./sentence.js";

export interface Span {
  start: number;
  end: number;
}

/** How the server knows a piece: by its format alone, by a label before it, by a checksum, or by both. */
export type Tier = "format" | "labelled" | "checksum" | "labelled-checksum";

export interface Found extends Span {
  /** The kind, by the name the server has for it. */
  kind: string;
  tier: Tier;
  /** The words of the text that name it, for one with a label. */
  label?: Span;
}

export type Severity = "low" | "medium" | "high" | "critical";
export type Level = "none" | Severity;

/** What one kind adds to the score. */
export interface KindRisk {
  kind: string;
  severity: Severity;
  mentions: number;
  /** The pieces of this kind, each counted by how sure the server is of it. */
  weighted: number;
  points: number;
}

export interface Risk {
  score: number;
  level: Level;
  kinds: KindRisk[];
}

/** What a text's PII may be replaced with, by the names of the block's `mask` setting. */
export const MASKS = ["off", "stars", "last-four", "placeholders"] as const;
export type Mask = (typeof MASKS)[number];

/** One place of the text that was rewritten. */
export interface Edit extends Span {
  now: string;
  /** The pieces it covers, by their place in `found`. */
  found: number[];
}

/** The text as the server sent it back, and what the server finds in that. */
export interface Masked {
  mask: Exclude<Mask, "off">;
  text: string;
  edits: Edit[];
  risk: Risk;
}

export interface PiiDoc {
  text: string;
  found: Found[];
  risk: Risk;
  masked?: Masked;
}

/** What one point of a kind's count weighs, by how much harm the kind can do. */
export const WEIGHTS: Record<Severity, number> = { low: 0.5, medium: 2, high: 5, critical: 10 };
/** The lowest score of each level above "low". */
export const LEVELS: readonly (readonly [Level, number])[] = [["medium", 3], ["high", 6], ["critical", 9]];

/** How the server knows a piece, in the words of a table. */
export function knownBy({ tier, kind }: Found): string {
  if (tier === "format") return "format only";
  if (tier === "labelled") return "label";
  return (tier === "labelled-checksum" ? "label and " : "") + checkOf(kind).replace(/^(a|two) /, "");
}


/** The rows under the text: one for each kind, in the order the text has them. */
export interface Row {
  kind: string;
  /** The pieces of this kind, by their place in `found`. */
  found: number[];
  risk: KindRisk;
}

export function rowsOf(doc: PiiDoc): Row[] {
  return [...new Set(doc.found.map((f) => f.kind))].map((kind) => {
    const risk = doc.risk.kinds.find((k) => k.kind === kind);
    if (!risk) throw new Error(`the answer's score says nothing of ${kind}`);
    return { kind, found: doc.found.flatMap((f, i) => (f.kind === kind ? [i] : [])), risk };
  });
}

/** A number of points, or a score, as the page writes it. */
export const points = (n: number): string => (n === 0 ? "0" : n.toFixed(2));

/**
 * What a frame shows: the text alone, what was found, only what is known
 * in one way, the score, the text with its PII replaced, and the score of
 * that new text.
 */
export type Stage = "text" | "found" | "checksum" | "labelled" | "format" | "score" | "masked" | "again";

export interface Frame {
  stage: Stage;
  says: Sentence;
  /** The pieces that the frame lights, by their place in `found`; all of them when it is left out. */
  lit?: number[];
  /** A number that looks like an identifier and is none, because its check digit doesn't fit. */
  wrong?: Span;
}

const cut = (text: string, s: Span): string => text.slice(s.start, s.end).replace(/\s+/g, " ");

/** `a phone number, two card numbers and an IBAN`, of the pieces `which`. */
function kinds(doc: PiiDoc, which: readonly number[]): string {
  const all = [...new Set(which.map((i) => doc.found[i].kind))];
  return listed(all.map((kind) => some(kind, which.filter((i) => doc.found[i].kind === kind).length)));
}

/** The same with "the": `the card number and the IBAN`. */
function theKinds(doc: PiiDoc, which: readonly number[]): string {
  const all = [...new Set(which.map((i) => doc.found[i].kind))];
  return listed(all.map((kind) => `the ${named(kind, which.filter((i) => doc.found[i].kind === kind).length)}`));
}

/** The most kinds that a sentence names one by one. */
const MOST_NAMED = 7;

const pieces = (n: number): string => (n === 1 ? "one piece of PII" : `${words(n)} pieces of PII`);
const upper = (sentence: string): string => sentence.charAt(0).toUpperCase() + sentence.slice(1);

/** `its check digit is right`, `its check digits don't fit`. Which digit of a wrong number is the wrong one, nobody can tell. */
function itsCheck(kind: string, right: boolean): string {
  const many = checkOf(kind).startsWith("two");
  return `its ${checkOf(kind).replace(/^(a|two) /, "")} ${right ? (many ? "are right" : "is right") : many ? "don't fit" : "doesn't fit"}`;
}

/** What is said of the pieces `which`, whose check digits are right. */
function checksOf(doc: PiiDoc, which: readonly number[]): string {
  const checks = which.map((i) => checkOf(doc.found[i].kind));
  let own = checks[0];
  if (checks.length > 1) {
    if (checks.includes("a checksum")) own = "checksums";
    else if (checks.every((check) => check === "a check letter")) own = "check letters";
    else if (checks.every((check) => /digits?$/.test(check))) own = "check digits";
    else own = "check characters";
  }

  return `${upper(theKinds(doc, which))} ${which.length === 1 ? "has" : "have"} ${own}, and ${own.startsWith("a ") ? "it is" : "they are"} right.`;
}
const CHECKED: readonly string[] = ["card", "iban", "es-dni"] satisfies Checked[];

/** The frames of a text whose PII is found and scored. */
function finding(doc: PiiDoc): Frame[] {
  const { text, found, risk } = doc;
  const size = [...text].length;
  const opening: Frame = { stage: "text", says: [`The text has ${count(size, "character")}. The server reads it with a set of rules, and no model is needed.`] };
  const numbers = found.flatMap((f) => (CHECKED.includes(f.kind) ? [{ kind: f.kind as Checked, start: f.start, end: f.end }] : []));
  // A number that only looks right, and is not a part of something else that was found.
  const wrong = checksIn(text, numbers).find((c) => !c.passes && !found.some((f) => c.start < f.end && f.start < c.end));
  const refused = wrong ? `${quoted(wrong.written)} looks like ${some(wrong.kind, 1)} too, but ${itsCheck(wrong.kind, false)}, so the server leaves it alone.` : "";
  if (!found.length) return [opening, { stage: "found", says: [`The rules find nothing in it, so the score is 0.${refused ? ` ${refused.replace(" too,", ",")}` : ""}`], wrong }];

  const by = (...tiers: Tier[]): number[] => found.flatMap((f, i) => (tiers.includes(f.tier) ? [i] : []));
  const rows = rowsOf(doc).sort((a, b) => b.risk.points - a.risk.points);
  const list = rows.length > MOST_NAMED ? ` of ${words(rows.length)} kinds` : `: ${kinds(doc, found.map((_, i) => i))}`;
  // A number can have the form of two kinds, and then it counts as both.
  const same = (f: Span): number => found.findIndex((e) => e.start === f.start && e.end === f.end);
  const again = found.find((f, i) => same(f) !== i);
  const twice = again ? ` ${quoted(cut(text, again))} counts twice, as ${some(found[same(again)].kind, 1)} and as ${some(again.kind, 1)}.` : "";
  const frames: Frame[] = [opening, { stage: "found", says: [`The rules find ${pieces(found.length)}${list}.${twice}`] }];
  const checked = by("checksum", "labelled-checksum");
  if (checked.length) frames.push({ stage: "checksum", lit: checked, wrong, says: [`${checksOf(doc, checked)}${refused ? ` ${refused}` : ""}`] });
  else if (wrong) frames.push({ stage: "checksum", lit: [], wrong, says: [refused.replace(" too,", ",")] });
  const labelled = by("labelled");
  if (labelled.length) {
    const f = found[labelled[0]];
    const label = f.label ? `The label ${quoted(cut(text, f.label))}` : "A label";
    const more = labelled.length > 1 ? ` ${upper(theKinds(doc, labelled))} are known by their labels.` : "";
    frames.push({ stage: "labelled", lit: labelled, says: [`${quoted(cut(text, f))} alone could be anything. ${label} says what it is, and the server reports ${some(f.kind, 1)}.${more}`] });
  }
  const shaped = by("format");
  if (shaped.length) frames.push({ stage: "format", lit: shaped, says: [`The server knows ${theKinds(doc, shaped)} by ${shaped.length === 1 ? "its" : "their"} format alone.`] });
  const [most, least] = [rows[0], rows[rows.length - 1]].map((row) => ({ name: `the ${named(row.kind, row.found.length)}`, adds: points(row.risk.points) }));
  const range = rows.length === 2 ? `: ${least.adds} for ${least.name} and ${most.adds} for ${most.name}` : `, from ${least.adds} for ${least.name} to ${most.adds} for ${most.name}`;
  const adds = most.adds === least.adds ? `Each kind adds ${most.adds} points` : `Each kind adds points${range}`;
  const each = rows.length === 1 ? `${upper(most.name)} ${rows[0].found.length === 1 ? "adds" : "add"} ${most.adds} points. The score is` : `${adds}. Together they make a score of`;
  frames.push({ stage: "score", says: [`${each} ${points(risk.score)}, ${levelSays(risk)}.`] });
  return frames;
}

/** What a score's level means: where it starts. */
function levelSays({ level }: Risk): string {
  const from = LEVELS.find(([name]) => name === level);
  return from ? `and ${from[1]} or more is ${level}` : `and less than ${LEVELS[0][1]} is low`;
}

const RULE: Record<Masked["mask"], string> = {
  stars: "Stars cover the letters and digits of the PII. Spaces stay, and so do characters such as + and @.",
  "last-four": "Stars cover the letters and digits of the PII, but the last four digits of a card number stay.",
  placeholders: "Each piece of PII becomes a placeholder: its kind and a number.",
};

/** Why a placeholder stands in the new text more than once. */
function repeated(doc: PiiDoc, { edits }: Masked): string {
  const first = edits.find((e) => edits.filter(({ now }) => now === e.now).length > 1);
  if (!first) return "";
  const n = edits.filter(({ now }) => now === first.now).length;
  if (edits.some((e) => e.now === first.now && e.found.length > 1)) return ` ${first.now} stands in ${words(n)} places.`;
  return ` ${first.now} stands in ${words(n)} places, because the same ${one(doc.found[first.found[0]].kind)} was in ${n === 2 ? "both" : "each of them"}.`;
}

/** Why no digit of a card number is left although the mask leaves four: where something else overlaps it, the server replaces both at once. */
function covered(doc: PiiDoc, { edits }: Masked): string {
  const both = edits.find((e) => e.found.length > 1 && e.found.some((i) => doc.found[i].kind === "card") && !/\d/.test(e.now));
  return both ? ` Here ${theKinds(doc, both.found)} overlap, so every digit in them becomes a star.` : "";
}

/** The frames of a text whose PII is replaced. */
function masking(doc: PiiDoc, masked: Masked): Frame[] {
  const { found, risk } = doc;
  if (!found.length) return [{ stage: "found", says: ["The server finds nothing in the text, so it changes nothing."] }];
  const overlap = masked.edits.some((e) => e.found.length > 1);
  const rule = overlap && masked.mask === "placeholders" ? "Overlapping pieces share one placeholder." : RULE[masked.mask];
  const bytes = masked.mask !== "placeholders" && masked.edits.some((e) => [...e.now].length > [...doc.text.slice(e.start, e.end)].length) ? " Each masked byte gets a star, so one letter can take several." : "";
  const again = masked.risk.kinds.length ? `It still finds ${listed(masked.risk.kinds.map((k) => some(k.kind, k.mentions)))}, and the score is ${points(masked.risk.score)}.` : "It finds nothing, and the score is 0.";
  return [
    { stage: "score", says: [`The server finds ${pieces(found.length)} in the text. The score is ${points(risk.score)}.`] },
    { stage: "masked", says: [`${rule}${bytes}${masked.mask === "placeholders" ? repeated(doc, masked) : masked.mask === "last-four" ? covered(doc, masked) : ""}`] },
    { stage: "again", says: [`Now the server reads the new text. ${again}`] },
  ];
}

export const story = (doc: PiiDoc): Frame[] => (doc.masked ? masking(doc, doc.masked) : finding(doc));

/** What the reading line says of the piece `at`. */
export function foundReads(doc: PiiDoc, at: number): Sentence {
  const f = doc.found[at];
  const what = say`${quoted(cut(doc.text, f))} is ${some(f.kind, 1)}.`;
  const label = f.label ? `the label ${quoted(cut(doc.text, f.label))}` : "a label";
  const how: Record<Tier, string> = {
    format: "The server knows it by its format alone.",
    labelled: `The server knows it by ${label}.`,
    checksum: `${upper(itsCheck(f.kind, true))}.`,
    "labelled-checksum": `${upper(itsCheck(f.kind, true))}, and ${label} is there too.`,
  };
  const edit = doc.masked?.edits.find((e) => e.found.includes(at));
  if (edit && edit.found.length > 1) {
    return say`In ${quoted(cut(doc.text, edit))}, ${theKinds(doc, edit.found)} overlap. The server replaces them together with ${quoted(edit.now)}.`;
  }
  return say`${what} ${how[f.tier]}${edit ? ` It becomes ${quoted(edit.now.replace(/\s+/g, " "))}.` : ""}`;
}

/** What the reading line says of a kind: how its points come about, and what became of them in a new text. */
export function rowReads({ masked }: PiiDoc, { kind, found, risk }: Row): Sentence {
  const counted = Number(risk.weighted.toFixed(2));
  const weight = WEIGHTS[risk.severity];
  const left = masked?.risk.kinds.find((k) => k.kind === kind);
  const now = !masked ? "" : left ? ` In the new text it still has ${points(left.points)}.` : " The new text has none.";
  return [`${upper(one(kind))}: ${found.length === 1 ? `one is found, which counts ${counted}` : `${words(found.length)} are found, which count ${counted} together`}. The severity is ${risk.severity}, which weighs ${weight}. ${weight} × log₂(1 + ${counted}) = ${points(risk.points)} points.${now}`];
}

/** What the reading line says of a score: where each level starts, or the scores of both texts. */
export function scoreReads({ risk, masked }: PiiDoc): Sentence {
  const which = ({ score, level }: Risk): string => `${points(score)}${score === 0 ? "" : `, which is ${level}`}`;
  if (masked) return [`The text scores ${which(risk)}. The new text scores ${which(masked.risk)}.`];
  return [`The score is ${which(risk)}. A score is ${listed(LEVELS.map(([name, from]) => `${name} from ${from}`))}.`];
}

/** The text in stretches: what was found, and what is between. `now` is what a stretch is in the new text. */
export interface Stretch extends Span {
  text: string;
  /** The pieces that the stretch covers; none for the text between. */
  found: number[];
  now: string;
}

/** Cuts a text at its findings, or at its edits when it was rewritten. */
export function stretches(doc: PiiDoc): Stretch[] {
  const places: Edit[] = doc.masked ? doc.masked.edits : doc.found.map((f, i) => ({ start: f.start, end: f.end, now: doc.text.slice(f.start, f.end), found: [i] }));
  const out: Stretch[] = [];
  let from = 0;
  const between = (end: number): void => {
    if (end > from) out.push({ start: from, end, text: doc.text.slice(from, end), found: [], now: doc.text.slice(from, end) });
  };
  for (const p of [...places].sort((a, b) => a.start - b.start)) {
    // Two findings can cross. The first has its place, and the second goes on from there.
    const start = Math.max(p.start, from);
    if (p.end <= start) {
      if (out.length) out[out.length - 1].found.push(...p.found);
      continue;
    }
    between(start);
    out.push({ start, end: p.end, text: doc.text.slice(start, p.end), found: [...p.found], now: doc.masked ? p.now : doc.text.slice(start, p.end) });
    from = p.end;
  }
  between(doc.text.length);
  return out;
}

export const HEADINGS = ["found", "kind", "known by", "severity", "counts", "points"] as const;
export const MASK_HEADINGS = ["found", "kind", "becomes", "points"] as const;

/** The table's row for a kind. */
export const cells = (doc: PiiDoc, { kind, found, risk }: Row): string[] => [
  found.map((i) => cut(doc.text, doc.found[i])).join(", "),
  kind,
  [...new Set(found.map((i) => knownBy(doc.found[i])))].join(", "),
  `${risk.severity}, ${WEIGHTS[risk.severity]}`,
  String(Number(risk.weighted.toFixed(2))),
  points(risk.points),
];

/** The table's row for one rewritten place. */
export function maskCells(doc: PiiDoc, edit: Edit): string[] {
  const kinds = [...new Set(edit.found.map((i) => doc.found[i].kind))];
  // Several pieces of one kind have their points together, so each of their rows says for how many.
  const adds = kinds.flatMap((kind) => {
    const n = doc.found.filter((f) => f.kind === kind).length;
    const its = doc.risk.kinds.find((k) => k.kind === kind);
    return its ? [`${points(its.points)}${n > 1 ? ` for ${n === 2 ? "both" : `all ${words(n)}`}` : ""}`] : [];
  });
  return [cut(doc.text, edit), listed(kinds), edit.now.replace(/\s+/g, " "), listed(adds)];
}

/** The last row of that table: the score before and after. */
export const maskFoot = ({ risk }: PiiDoc, after: Risk): string[] => [risk.level === after.level ? risk.level : `${risk.level}, then ${after.level}`, `${points(risk.score)}, then ${points(after.score)}`];

/** What a reader can point at: a piece of PII, or a row: a kind with all of its pieces, or the score after the last kind. */
export type Focus = { piece: number } | { row: number };

/**
 * Where `key` takes the reader from `from`: Left and Right walk the
 * `pieces` of the text, Up and Down the `rows` under it. Null lets go;
 * undefined is a key that the picture does not take.
 */
export function keyFrom(pieces: number, rows: number, from: Focus | null, key: string): Focus | null | undefined {
  if (key === "Escape") return from === null ? undefined : null;
  if (!pieces) return undefined;
  const [piece, row] = from === null ? [-1, -1] : "piece" in from ? [from.piece, -1] : [-1, from.row];
  const to: Record<string, Focus> = {
    ArrowRight: { piece: Math.min(pieces - 1, piece + 1) },
    ArrowLeft: { piece: Math.max(0, piece - 1) },
    ArrowDown: { row: Math.min(rows - 1, row + 1) },
    ArrowUp: { row: Math.max(0, row - 1) },
    Home: { piece: 0 },
    End: { piece: pieces - 1 },
  };
  return to[key];
}

/** Everything that the figure says of a text, for the room that its line keeps. */
export const readings = (doc: PiiDoc): Sentence[] => [...doc.found.map((_, i) => foundReads(doc, i)), ...rowsOf(doc).map((row) => rowReads(doc, row)), scoreReads(doc)].sort((a, b) => plain(b).length - plain(a).length);
