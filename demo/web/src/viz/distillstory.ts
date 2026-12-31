// What `run distill` tells after the training: how near every line is to
// the first, for the teacher, which reads the pieces of a line in their
// order, and for the table, which has one vector for a piece wherever it
// stands. learn/bagview.ts draws the pieces.

import { fixed, orderOf, placesOf, shareOf, type RankFrame, type RankRow } from "./rankrow.js";
import { listed, quoted, say, type Sentence } from "./sentence.js";

export interface DistillDoc {
  texts: readonly string[];
  /** The pieces the tokenizer of both models cuts each line into. */
  pieces: readonly (readonly string[])[];
  /** The cosine of each line after the first to the first. */
  teacher: readonly number[];
  table: readonly number[];
  widths: readonly [number, number];
}

const f3 = (v: number): string => fixed(v, 3);

/** The pieces of a line in an order that its own order cannot change. */
export const bag = (pieces: readonly string[]): string[] => [...pieces].sort();

/** The lines after the first that have the first one's pieces, in whatever order: their indices among all lines. */
export const twins = (doc: DistillDoc): number[] => doc.pieces.flatMap((p, i) => (i > 0 && bag(p).join("\n") === bag(doc.pieces[0]).join("\n") && doc.texts[i] !== doc.texts[0] ? [i] : []));

/** How many of a line's pieces the first line has too. */
export function common(doc: DistillDoc, i: number): boolean[] {
  const left = [...doc.pieces[0]];
  return bag(doc.pieces[i]).map((p) => {
    const at = left.indexOf(p);
    if (at >= 0) left.splice(at, 1);
    return at >= 0;
  });
}

export function distillStory(doc: DistillDoc): RankFrame[] {
  const name = (i: number): string => quoted(doc.texts[i + 1]);
  const rows = (scores: readonly number[], hue: number): RankRow[] => orderOf(scores).map((i) => ({ key: i + 1, place: String(placesOf(scores)[i]), words: [{ text: doc.texts[i + 1] }], note: "", bar: [{ share: shareOf(scores[i], 1), hue }], score: f3(scores[i]), told: twins(doc).includes(i + 1) }));
  const [first] = orderOf(doc.teacher);
  const same = twins(doc);
  const moved = doc.table.map((v, i) => ({ i, by: v - doc.teacher[i] })).filter(({ i }) => !same.includes(i + 1)).sort((a, b) => Math.abs(b.by) - Math.abs(a.by))[0];
  const twin = same.length
    ? ` ${listed(same.map((i) => quoted(doc.texts[i])))} ${same.length === 1 ? "has" : "have"} the same pieces as the first line, so the average is the same and the cosine is ${f3(doc.table[same[0] - 1])}. Who did what is gone.`
    : " No other line has the same pieces as the first.";
  const change = moved ? ` ${name(moved.i)} ${moved.by >= 0 ? "comes closer" : "moves away"}, from ${f3(doc.teacher[moved.i])} to ${f3(doc.table[moved.i])}.` : "";
  return [
    { says: say`The teacher reads the pieces of a line in their order, and each piece can look at the others. For ${quoted(doc.texts[0])} it puts ${name(first)} closest, with ${f3(doc.teacher[first])}.`, rows: rows(doc.teacher, 0) },
    { says: say`The table looks up one vector for each piece and averages them. That's a bag: it has no first and no last.${twin}${change}`, rows: rows(doc.table, 1) },
  ];
}

export const distillReads = (doc: DistillDoc, i: number): Sentence =>
  i === 0 ? say`${quoted(doc.texts[0])} is the line the others are compared with.` : say`${quoted(doc.texts[i])}: ${f3(doc.teacher[i - 1])} for the teacher and ${f3(doc.table[i - 1])} for the table. ${common(doc, i).filter(Boolean).length} of its ${doc.pieces[i].length} pieces are in the first line.`;

export const distillRows = (doc: DistillDoc): { key: number; cells: string[] }[] => doc.teacher.map((v, i) => ({ key: i + 1, cells: [doc.texts[i + 1], f3(v), f3(doc.table[i])] }));
