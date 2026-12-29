// What `run quantize` tells: how one vector becomes int8 codes and bits.
// It follows one dimension: the range its values have in the
// calibration sentences, the step of that range its value is in, the
// code of that step, and the value the code stands for. Then it has the
// whole vector, the values outside their range, and the bits. Here are
// the numbers of every dimension, the frames, the table and every
// sentence; learn/quantview.ts draws them.

import { cosine } from "../vectors.js";
import { bitAt, stepOf, valueOf, type Ranges } from "./codes.js";
import { start } from "./recallstory.js";
import { grouped } from "./scorestory.js";
import { say, type Sentence } from "./sentence.js";

/** One vector in its three forms, and what its int8 codes were made with. */
export interface QuantDoc {
  /** The text the vector is of. */
  text: string;
  values: Float32Array;
  codes: ArrayLike<number>;
  bits: Uint8Array;
  ranges: Ranges;
  /** The vectors of the calibration sentences. */
  samples: readonly Float32Array[];
}

/** The steps a range is divided into, and the lowest and the highest int8 code. */
export const STEPS = 255;
export const LOWEST = -128;
export const HIGHEST = 127;

/** Everything about one dimension, from 0 on. */
export interface Dimension {
  at: number;
  value: number;
  low: number;
  high: number;
  /** How wide a step is, and which step the value is in, from 0 on: below 0 or past the last for a value outside. */
  step: number;
  index: number;
  code: number;
  back: number;
  off: number;
  bit: 0 | 1;
  side: "inside" | "above" | "below";
}

export function dimensionOf(doc: QuantDoc, at: number): Dimension {
  const [value, low, high, code] = [doc.values[at], doc.ranges.low[at], doc.ranges.high[at], doc.codes[at]];
  const step = stepOf(low, high);
  const back = valueOf(code, low, high);
  return {
    at,
    value,
    low,
    high,
    step,
    index: Math.floor(Math.fround(Math.fround(value - low) / step)),
    code,
    back,
    off: Math.abs(back - value),
    bit: bitAt(doc.bits, at),
    side: value > high ? "above" : value < low ? "below" : "inside",
  };
}

export const dimensions = (doc: QuantDoc): Dimension[] => Array.from({ length: doc.values.length }, (_, d) => dimensionOf(doc, d));

/** What a frame adds to the picture, in the order of the story. */
export const PARTS = ["vector", "range", "code", "back", "codes", "outside", "bits"] as const;
export type Part = (typeof PARTS)[number];

export interface QuantFrame {
  part: Part;
  /** The dimension the frame follows. */
  dim: number;
  says: Sentence;
}

/** A number of a vector as the figure writes it. */
export const f4 = (v: number): string => {
  const text = v.toFixed(4);
  return text === "-0.0000" ? "0.0000" : text;
};

/** The vector that the int8 codes stand for. */
export const readBack = (dims: readonly Dimension[]): Float64Array => Float64Array.from(dims, (d) => d.back);

/** Whether a range has one value in it. It has no steps then, and every code reads back as that value. */
export const single = (d: Dimension): boolean => d.low === d.high;

/** What the figure says of the range, the code and the value read back of the dimension it follows. */
function follows(d: Dimension, samples: number): { range: Sentence; code: Sentence; back: Sentence } {
  const take = `Take dimension ${d.at + 1}.`;
  const error = `The error is ${f4(d.off)}.`;
  if (single(d)) {
    const where = samples === 1 ? "In the one calibration sentence" : `In all ${grouped(samples)} calibration sentences`;
    return {
      range: say`${take} ${where} its value is ${f4(d.low)}, so its range has only that value.`,
      code: say`A range with one value has no steps, and ${f4(d.value)} gets the code ${d.code}.`,
      back: say`Read back, ${d.code} stands for that one value, ${f4(d.back)}. ${error}`,
    };
  }
  const steps = `The range is divided into ${STEPS} steps, numbered from ${LOWEST} up.`;
  const inside = d.side === "inside";
  return {
    range: say`${take} In the ${grouped(samples)} calibration sentences its lowest value is ${f4(d.low)} and its highest is ${f4(d.high)}. That is its range.`,
    code: inside ? say`${steps} ${f4(d.value)} is in step ${d.code}, and that number is its int8 code.` : say`${steps} ${f4(d.value)} is ${d.side} all of them, so its int8 code is ${d.code}.`,
    back: say`Read back, ${d.code} stands for ${inside ? "the middle of its step, " : ""}${f4(d.back)}. ${error}`,
  };
}

/** The frames. The one about values outside their range is left out when there is none. */
export function quantStory(doc: QuantDoc, dims: readonly Dimension[] = dimensions(doc)): QuantFrame[] {
  const n = dims.length;
  // The first value inside its range is followed, or the first of all when none is.
  const one = dims.find((d) => d.side === "inside" && !single(d) && d.index < STEPS) ?? dims[0];
  const told = follows(one, doc.samples.length);
  const out = dims.filter((d) => d.side !== "inside");
  const worst = out.reduce<Dimension | null>((a, b) => (a && a.off >= b.off ? a : b), null);
  const back = readBack(dims);
  const missing = doc.values.every((v) => v === 0) || back.every((v) => v === 0);
  const frames: QuantFrame[] = [
    { part: "vector", dim: one.at, says: say`This is the vector of “${start(doc.text)}”. It has ${n} numbers, and in float32 each of them takes 4 bytes.` },
    { part: "range", dim: one.at, says: told.range },
    { part: "code", dim: one.at, says: told.code },
    { part: "back", dim: one.at, says: told.back },
    { part: "codes", dim: one.at, says: missing ? say`The cosine is undefined because one or both vectors are zero.` : say`Every dimension has a range of its own. Read back, the ${n} codes give a vector whose cosine with the float32 vector is ${cosine(back, doc.values).toFixed(4)}.` },
  ];
  if (worst) {
    const name = `dimension ${worst.at + 1}`;
    const count = out.length === 1 ? `1 of the ${n} values is outside its range, in ${name}` : `${out.length} of the ${n} values are outside their range. The worst is ${name}`;
    const end = worst.side === "above" ? say`is above ${f4(worst.high)}, so it gets the highest code, ${HIGHEST}` : say`is below ${f4(worst.low)}, so it gets the lowest code, ${LOWEST}`;
    const how = single(worst) ? say`is ${worst.side} ${f4(worst.low)}, the one value of its range` : end;
    frames.push({ part: "outside", dim: worst.at, says: say`${count}: ${f4(worst.value)} ${how}, and reads back as ${f4(worst.back)}.` });
  }
  frames.push({ part: "bits", dim: one.at, says: say`Binary gives each number one bit: 1 when it is above zero, and 0 when it isn't. The ${n} bits take ${grouped(Math.ceil(n / 8))} bytes.` });
  return frames;
}

/** What the reading line says of a dimension. */
export function dimensionReads(d: Dimension): Sentence {
  const range = single(d) ? `its range has only ${f4(d.low)}` : `is ${d.side} its range, ${f4(d.low)} to ${f4(d.high)}`;
  return say`Dimension ${d.at + 1}: ${f4(d.value)}${single(d) ? ", and " : " "}${range}. Its code is ${d.code}, which reads back as ${f4(d.back)}. Its bit is ${d.bit}.`;
}

/** The headings of the table, and one row for each dimension. */
export const HEADINGS = ["dimension", "float32", "lowest", "highest", "int8", "reads back", "off by", "bit"];
export const quantRow = (d: Dimension): string[] => [String(d.at + 1), f4(d.value), f4(d.low), f4(d.high), String(d.code), f4(d.back), f4(d.off), String(d.bit)];

/** The caption of the table. */
export function tableSays(dims: readonly Dimension[]): string {
  const out = dims.filter((d) => d.side !== "inside").length;
  const marked = out === 0 ? "No value is outside its range." : out === 1 ? "The value marked ▲ or ▼ is outside its range." : `The ${out} values marked ▲ or ▼ are outside their range.`;
  return `Every dimension of the vector. ${marked}`;
}

/** The line over the figure. */
export function quantNote(doc: QuantDoc, model: string, where: string, book: string): string {
  const count = doc.samples.length;
  return `One vector of ${doc.values.length} dimensions from ${model}${where ? ` on ${where}` : ""}. The ranges for int8 come from ${count === 1 ? "one sentence" : `${grouped(count)} sentences`} of ${book}.${doc.values.every((v) => v === 0) ? " The model found nothing to read in the text, so its vector is all zeros." : ""}`;
}
