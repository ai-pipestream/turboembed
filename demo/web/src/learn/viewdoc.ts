// What the blocks about views and offsets read from one analysis: the
// text as it was sent, the normalized copy the words were read on, the
// edits between the two, and each word's place in both.

import { spanDecoder } from "../viz/units.js";
import { create } from "@bufbuild/protobuf";
import { AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../gen/turbo_analysis_pb.js";
import { OffsetMode } from "../gen/turbo_typed_annotations_pb.js";
import { decode, mapSpan, marks, type Mark, type Span, type View } from "../viz/views.js";
import { annotationsOf, finalOf, spanOf, typedOf } from "./analysis.js";
import type { Pick, Settings } from "./contract.js";

/** The step that finds the words: it needs no model. */
export const WORDS = "turbo-tokenize:uax29-untyped";

/** The normalizer a block runs when its lesson names none: invisible characters, compatibility forms, spaces. */
export const CLEAN = "turbo:normalize";

/**
 * A line of a block's box as the text it stands for: `\u{AD}` is the
 * character U+00AD, so a lesson can show a character nobody can see.
 * Anything else is taken as written.
 */
export function unescaped(line: string): string {
  return line.replace(/\\u\{([0-9a-fA-F]{1,6})\}/g, (whole, hex: string) => {
    const point = Number.parseInt(hex, 16);
    // A surrogate or a number past the last code point is no character: leave what was written.
    return point > 0x10ffff || (point >= 0xd800 && point <= 0xdfff) ? whole : String.fromCodePoint(point);
  });
}

/** The text a block's settings stand for: its `text` lines, joined by line breaks. */
export function textOf(settings: Settings): string {
  const lines = settings.all("text");
  if (!lines.length) throw new Error("there is no text: write a line or more in the box");
  return lines.map(unescaped).join("\n");
}

/** The normalizer that folds case, which the `fold` setting adds after the others. */
export const FOLD = "turbo:normalize:case-fold";

/**
 * The normalizers a block's settings ask for, in order: its `step`
 * lines, or the one normalization chain, and case folding last when `fold`
 * is `yes`.
 */
export function normalizersOf(settings: Settings): string[] {
  const given = settings.all("step");
  const fold = settings.one("fold") ?? "no";
  if (fold !== "yes" && fold !== "no") throw new Error(`fold is ${fold}, and it must be yes or no`);
  const out = given.length ? [...given] : [CLEAN];
  if (fold === "yes" && !out.includes(FOLD)) out.push(FOLD);
  return out;
}

/**
 * The reader's choice of whether capitals are folded. The page starts a
 * choice on its first option, so the lesson's own setting comes first.
 */
export function foldPick(settings: Settings): Pick {
  const options = [
    { value: "no", label: "Keep them" },
    { value: "yes", label: "Fold to lower case" },
  ];
  if (settings.one("fold") === "yes") options.reverse();
  return { kind: "choice", key: "fold", label: "Capital letters", options };
}

/** The reader's box of text. */
export function textPick(settings: Settings): Pick {
  return { kind: "lines", key: "text", label: "The text. \\u{AD} stands for the character U+00AD", values: settings.all("text"), whole: true };
}

/**
 * The request of `run views`: the normalizers, then the words, with the
 * typed answer asked for on the last view. Each normalizer makes one
 * view from the one before, so the last view's number is how many
 * normalizers ran.
 */
export function viewRequest(settings: Settings): AnalyzePipelineRequest {
  const normalizers = normalizersOf(settings);
  return create(AnalyzePipelineRequestSchema, {
    docId: "lesson",
    text: textOf(settings),
    steps: [...normalizers, WORDS],
    typedResult: { view: normalizers.length, offsets: OffsetMode.UTF8 },
  });
}

/** One word: its text in the view, and its bytes there and in the text as sent. */
export interface Word {
  text: string;
  /** Its bytes in the view the words were read on. */
  lower: Span;
  /** The same word in the text as sent: the lower span walked up through every view's edits. */
  upper: Span;
  /** What those bytes of the text as sent hold. */
  sent: string;
}

/** One view of the answer: what made it, and how long it is. */
export interface Step {
  view: number;
  instance: string;
  /** The step that made it, by the id the answer gives. */
  annotator: string;
  edits: number;
  bytes: number;
}

/** A text and its last view, as `run views` draws them. */
export interface ViewDoc {
  /** The text as it was sent. */
  source: string;
  /** The text of the view the words were read on. */
  text: string;
  /** The answer's mapping: every view with its edits. */
  views: View[];
  /** The number of the view the words were read on. */
  last: number;
  /** The views below the source, in the order they were made on the way to `last`. */
  steps: Step[];
  /** The two texts side by side: each place they differ, and the unchanged stretches between. */
  marks: Mark[];
  words: Word[];
}

/** The bytes `[start, end)` of a text's UTF-8 form, as text. */
export function cut(bytes: Uint8Array, s: Span): string {
  return spanDecoder.decode(bytes.subarray(s.start, s.end));
}

/** Reads the final event of an analysis that `viewRequest` asked for. */
export function viewDoc(event: AnalyzeProgressiveEvent): ViewDoc {
  const typed = typedOf(event);
  const mapping = typed.mapping?.payload;
  if (mapping?.case !== "inline") throw new Error("the answer has no mapping between its views");
  const views: View[] = mapping.value.views.map((v) => ({ view: v.view, parent: v.parent, instance: v.instance, len: v.textLen, edits: decode(v.edits) }));
  const last = typed.view;
  const [source, text] = [finalOf(event).sourceText, typed.rawText];
  const [sourceBytes, textBytes] = [new TextEncoder().encode(source), new TextEncoder().encode(text)];
  const find = (view: number): View => {
    const v = views.find((x) => x.view === view);
    if (!v) throw new Error(`the answer's mapping has no view ${view}`);
    return v;
  };
  if (find(0).len !== sourceBytes.length || find(last).len !== textBytes.length) throw new Error("the answer's mapping does not fit its texts");

  // The views from the source down to the last one, by following parents up and turning the list round.
  const made = typed.views;
  const steps: Step[] = [];
  for (let v = find(last); v.parent !== undefined; v = find(v.parent)) {
    steps.unshift({ view: v.view, instance: v.instance, annotator: made[v.view]?.annotator ?? "", edits: v.edits.length, bytes: v.len });
    if (steps.length > views.length) throw new Error("the views of the answer do not form a tree");
  }

  const words = annotationsOf(typed, "turbo:tokens").map((a): Word => {
    const lower = spanOf(a);
    const upper = mapSpan(views, last, 0, lower);
    return { text: cut(textBytes, lower), lower, upper, sent: cut(sourceBytes, upper) };
  });
  return { source, text, views, last, steps, marks: marks(views, 0, last), words };
}
