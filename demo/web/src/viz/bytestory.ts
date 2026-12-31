// What `run clients` tells: a reply is one long row of bytes and a
// shape. The shape says where to cut it, and four bytes read in the
// right order are a number. learn/byteview.ts draws it.

import { count, quoted, say, type Sentence } from "./sentence.js";

const FLOAT = 4;

export interface BytesDoc {
  texts: readonly string[];
  /** The numbers in one row. */
  width: number;
  /** The reply's bytes as they came. */
  raw: Uint8Array;
}

const thousands = (n: number): string => n.toLocaleString("en-US");
const view = (doc: BytesDoc): DataView => new DataView(doc.raw.buffer, doc.raw.byteOffset, doc.raw.byteLength);

/** Number `i` of row `row`. */
export const numberAt = (doc: BytesDoc, row: number, i: number): number => view(doc).getFloat32((row * doc.width + i) * FLOAT, true);

/** The first four bytes of a row as they came, in hexadecimal. */
export const firstBytes = (doc: BytesDoc, row: number): string[] => [...doc.raw.subarray(row * doc.width * FLOAT, row * doc.width * FLOAT + FLOAT)].map((b) => b.toString(16).padStart(2, "0"));

/** The first number of a row for a program that takes its bytes in the wrong order. */
export const backwards = (doc: BytesDoc, row: number): number => view(doc).getFloat32(row * doc.width * FLOAT, false);

/** A number that may be tiny or huge, in a form that shows it. */
export const shown = (v: number): string => (!Number.isFinite(v) ? "not a number" : Math.abs(v) >= 1e-3 && Math.abs(v) < 1e6 ? v.toFixed(6) : v.toExponential(3));

export type ByteStage = "ask" | "reply" | "cut" | "read" | "wrong";

export function byteStory(doc: BytesDoc): { says: Sentence; stage: ByteStage }[] {
  const n = doc.texts.length;
  const row = doc.width * FLOAT;
  const bytes = firstBytes(doc, 0);
  return [
    { says: say`${count(n, "text")} went in. The request's shape is [${n}]: it counts texts, not letters.`, stage: "ask" },
    { says: say`${thousands(doc.raw.byteLength)} bytes came back, with the shape [${n}, ${doc.width}]. That's ${n} × ${doc.width} numbers of ${FLOAT} bytes each.`, stage: "reply" },
    { says: n === 1 ? say`One text, one row. All ${thousands(row)} bytes belong to it.` : say`So cut after every ${thousands(row)} bytes. Each row belongs to the text in the same place.`, stage: "cut" },
    { says: say`Now the first number. Its bytes are ${bytes.join(" ")}, the smallest part first. Read from the last to the first they are ${[...bytes].reverse().join(" ")}, and that's ${shown(numberAt(doc, 0, 0))}.`, stage: "read" },
    { says: say`Read them in the order they came and you get ${shown(backwards(doc, 0))}. If your client's first number looks like that, you know where to look.`, stage: "wrong" },
  ];
}

export const rowReads = (doc: BytesDoc, i: number): Sentence => {
  const row = doc.width * FLOAT;
  return say`Row ${i + 1}, for ${quoted(doc.texts[i])}: bytes ${thousands(i * row)} to ${thousands((i + 1) * row - 1)}.`;
};

const PLACES = ["first", "second", "third", "last"];

/** What one of the first four bytes is worth: the number again with that byte one higher, or one lower where it is full. */
export const byteReads = (doc: BytesDoc, k: number): Sentence => {
  const four = doc.raw.slice(0, FLOAT);
  const full = four[k] === 255;
  four[k] += full ? -1 : 1;
  const [now, then] = [shown(numberAt(doc, 0, 0)), shown(numberAt({ ...doc, raw: four }, 0, 0))];
  const step = full ? "lower" : "higher";
  return now === then
    ? say`The ${PLACES[k]} byte is ${firstBytes(doc, 0)[k]}. Make it one ${step} and you don't see it: ${then} again.`
    : say`The ${PLACES[k]} byte is ${firstBytes(doc, 0)[k]}. Make it one ${step} and ${now} becomes ${then}.`;
};

export const byteRows = (doc: BytesDoc): string[][] => doc.texts.map((text, i) => [text, `${thousands(i * doc.width * FLOAT)} to ${thousands((i + 1) * doc.width * FLOAT - 1)}`, shown(numberAt(doc, i, 0)), shown(numberAt(doc, i, doc.width - 1))]);
