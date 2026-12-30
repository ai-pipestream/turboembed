// The frames of `run values`: a text read by five steps that each find
// one kind of value (numbers, amounts of money, quantities, dates,
// times) and one that finds the day to count from. Annotations
// that overlap make one mention; each mention has one kind, its mark
// and its row in the ledger. The story brings the kinds in one step at
// a time, in the order the lesson tells them. Frames, tables and the
// reading line are data here, with no page: tested under Node.

import type { TypedAnnotation, TypedDocumentResult } from "../gen/turbo_typed_annotations_pb.js";
import { spanDecoder } from "./units.js";

/** A number as the numbers step writes it. A flag that is false and a zero scale are left out, as the wire leaves them out. */
export interface NumberValue {
  case: "number";
  negative?: boolean;
  coefficient: string;
  scale?: number;
  multiplier: string;
  marker: string;
  notation: string;
  plainValue: string;
}

export interface MoneyValue {
  case: "money";
  currency: string;
  negative?: boolean;
  coefficient: string;
  scale?: number;
  plainAmount: string;
}

export interface QuantityValue {
  case: "quantity";
  unit: string;
  negative?: boolean;
  coefficient: string;
  scale?: number;
  plainValue: string;
  isPercent?: boolean;
}

export interface TemporalValue {
  case: "temporal";
  granularity: string;
  origin: string;
  iso: string;
  year?: number;
  period?: number;
  day?: number;
}

/** A date, a clock time or a duration of the times step. The 64-bit numbers are kept as their decimal text; an unset one is left out. */
export interface TimeValue {
  case: "time";
  kind: string;
  grain: string;
  modifier?: string;
  start?: string;
  end?: string;
  durationMs?: string;
  ambiguous?: boolean;
  /** Empty or left out when the value needs a date the text does not have. */
  timex?: string;
}

export type Value = NumberValue | MoneyValue | QuantityValue | TemporalValue | TimeValue;

/** One annotation of the five value layers, by its UTF-8 bytes in the text sent. */
export interface Annotation {
  start: number;
  end: number;
  value: Value;
}

/** The document date, and where it stands in the text. */
export interface DocDate {
  start: number;
  end: number;
  year: number;
  month: number;
  day: number;
  iso: string;
}

/** What `run values` draws from: the text sent, its annotations and its date. */
export interface ValueDoc {
  text: string;
  annotations: Annotation[];
  date: DocDate | null;
}

/** The kind of a mention, for its mark, its colour and its row. */
export type Kind = "number" | "money" | "quantity" | "date" | "time";

/** The kinds in the order the story brings them in, which is also the legend's. */
export const KINDS: readonly Kind[] = ["number", "money", "quantity", "date", "time"];

/** The kinds' names in the legend. */
export const KIND_NAMES: Record<Kind, string> = {
  number: "a number",
  money: "an amount of money",
  quantity: "a quantity",
  date: "a date",
  time: "a time",
};

/** The layer of each value, by its id. */
export const LAYER_OF: Record<Value["case"], string> = {
  number: "turbo:numbers",
  money: "turbo:money",
  quantity: "turbo:quantities",
  temporal: "turbo:temporal",
  time: "turbo:times",
};

/** The layers of the annotations, in the order the annotations table lists them. */
const LAYER_ORDER: readonly Value["case"][] = ["number", "money", "quantity", "temporal", "time"];

/** The layer of the document date. */
export const DATE_LAYER = "turbo:document-date";

const enc = new TextEncoder();
const plural = (k: number, one: string, many: string): string => `${k} ${k === 1 ? one : many}`;

/** The text of bytes `[start, end)` of `text`. */
export function written(text: string, s: { start: number; end: number }): string {
  return spanDecoder.decode(enc.encode(text).subarray(s.start, s.end));
}

/** A list in running text: `a`, `a and b`, `a, b and c`. */
export function listed(items: string[]): string {
  if (items.length < 2) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

const big = (v: bigint | undefined): string | undefined => (v === undefined ? undefined : v.toString());

/** One annotation as the wire has it, as the story keeps it; null for a value of another kind. */
function annotationOf(a: TypedAnnotation): Annotation | null {
  if (!a.spans.length) throw new Error("an annotation has no span");
  const at = { start: a.spans[0].start, end: a.spans[a.spans.length - 1].end };
  const v = a.value;
  const flag = (b: boolean): true | undefined => (b ? true : undefined);
  const scale = (k: number): number | undefined => (k ? k : undefined);
  switch (v.case) {
    case "number": {
      const x = v.value;
      return { ...at, value: { case: "number", negative: flag(x.negative), coefficient: x.coefficient, scale: scale(x.scale), multiplier: x.multiplier, marker: x.marker, notation: x.notation, plainValue: x.plainValue } };
    }
    case "money": {
      const x = v.value;
      return { ...at, value: { case: "money", currency: x.currency, negative: flag(x.negative), coefficient: x.coefficient, scale: scale(x.scale), plainAmount: x.plainAmount } };
    }
    case "quantity": {
      const x = v.value;
      return { ...at, value: { case: "quantity", unit: x.unit, negative: flag(x.negative), coefficient: x.coefficient, scale: scale(x.scale), plainValue: x.plainValue, isPercent: flag(x.isPercent) } };
    }
    case "temporal": {
      const x = v.value;
      return { ...at, value: { case: "temporal", granularity: x.granularity, origin: x.origin, iso: x.iso, year: x.year || undefined, period: x.period || undefined, day: x.day || undefined } };
    }
    case "time": {
      const x = v.value;
      return {
        ...at,
        value: { case: "time", kind: x.kind, grain: x.grain, modifier: x.modifier || undefined, start: big(x.start), end: big(x.end), durationMs: big(x.durationMs), ambiguous: flag(x.ambiguous), timex: x.timex || undefined },
      };
    }
    default:
      return null;
  }
}

/** The annotations of layer `id`: its default instance, or the first. A layer the answer lacks is read as empty, as the terminal program reads it. */
function layer(typed: TypedDocumentResult, id: string): TypedAnnotation[] {
  const all = typed.layers.filter((l) => l.id === id);
  const one = all.find((l) => l.instance === "") ?? all[0];
  return one ? one.annotations : [];
}

/** Reads the typed answer of the six steps, asked for on view 0 in UTF-8 bytes. */
export function valueDoc(typed: TypedDocumentResult): ValueDoc {
  const annotations: Annotation[] = [];
  for (const c of LAYER_ORDER) {
    const got = layer(typed, LAYER_OF[c])
      .map(annotationOf)
      .filter((r): r is Annotation => r !== null && r.value.case === c);
    annotations.push(...got.sort((a, b) => a.start - b.start || b.end - a.end));
  }
  const dated = layer(typed, DATE_LAYER).find((a) => a.value.case === "documentDate");
  let date: DocDate | null = null;
  if (dated && dated.value.case === "documentDate") {
    const d = dated.value.value;
    date = { start: dated.spans[0]?.start ?? 0, end: dated.spans[0]?.end ?? 0, year: d.year, month: d.month, day: d.day, iso: d.iso };
  }
  return { text: typed.rawText, annotations, date };
}

/** A value as text: `20000`, `20000 GBP`, `138 hr`, `1872-10-02`, `PT138H`, or `no value` for a time with none. */
export function valueText(v: Value): string {
  switch (v.case) {
    case "number":
      return v.plainValue;
    case "money":
      return `${v.plainAmount} ${v.currency}`;
    case "quantity":
      return `${v.plainValue} ${v.unit}`;
    case "temporal":
      return v.iso;
    case "time":
      return v.timex ? v.timex : "no value";
  }
}

/** The kind a value gives its mention: a day found by the times step is a date. */
function kindOfValue(v: Value): Kind {
  if (v.case === "temporal") return "date";
  if (v.case === "time") return v.kind === "date" || v.kind === "daterange" ? "date" : "time";
  return v.case;
}

/** A stretch of text that overlapping annotations share, numbered from 1 in text order. */
export interface Mention {
  n: number;
  start: number;
  end: number;
  written: string;
  kind: Kind;
  /** Its annotations, sorted by start and then by the longer first. */
  annotations: Annotation[];
}

/** Annotations sorted by start, the longer first where two start together; the order of the list stands for the rest. */
function sorted(annotations: Annotation[]): Annotation[] {
  return annotations
    .map((r, k) => ({ r, k }))
    .sort((a, b) => a.r.start - b.r.start || b.r.end - a.r.end || a.k - b.k)
    .map((x) => x.r);
}

/**
 * The mentions of a document: an annotation that starts before the end
 * of the mention so far joins it, else it opens the next. Two
 * annotations that only touch are two mentions.
 */
export function mentionsOf(doc: ValueDoc): Mention[] {
  const out: Mention[] = [];
  for (const r of sorted(doc.annotations)) {
    const last = out[out.length - 1];
    if (last && r.start < last.end) {
      last.end = Math.max(last.end, r.end);
      last.annotations.push(r);
    } else out.push({ n: out.length + 1, start: r.start, end: r.end, written: "", kind: "number", annotations: [r] });
  }
  for (const m of out) {
    m.written = written(doc.text, m);
    m.kind = kindOf(m.annotations);
  }
  return out;
}

/** A mention's kind: money, else quantity, else date, else time, else number. */
export function kindOf(annotations: Annotation[]): Kind {
  const has = (k: Kind): boolean => annotations.some((r) => r.value.case !== "number" && kindOfValue(r.value) === k);
  return (["money", "quantity", "date", "time"] as Kind[]).find(has) ?? "number";
}

/** The kinds the mentions hold, in the legend's order. */
export function kindsOf(mentions: Mention[]): Kind[] {
  return KINDS.filter((k) => mentions.some((m) => m.kind === k));
}

/** One row of the mentions table: a cell per layer, the values of its annotations in text order. */
export interface MentionRow {
  n: number;
  bytes: string;
  written: string;
  number: string;
  money: string;
  quantity: string;
  date: string;
  time: string;
}

const span = (s: { start: number; end: number }): string => `${s.start}..${s.end}`;

export function mentionRow(m: Mention): MentionRow {
  const cell = (c: Value["case"]): string =>
    m.annotations
      .filter((r) => r.value.case === c)
      .map((r) => valueText(r.value))
      .join(", ");
  return { n: m.n, bytes: span(m), written: m.written, number: cell("number"), money: cell("money"), quantity: cell("quantity"), date: cell("temporal"), time: cell("time") };
}

/**
 * What a ledger row shows after the arrow: the mention's value of its
 * own kind, then any other typed value after `and`. Numbers stand alone
 * only in a mention of kind number; a value said twice is said once.
 */
export function ledgerValue(m: Mention): string {
  const typed = m.annotations.filter((r) => r.value.case !== "number");
  const parts = typed.length ? [...typed.filter((r) => kindOfValue(r.value) === m.kind), ...KINDS.filter((k) => k !== m.kind).flatMap((k) => typed.filter((r) => kindOfValue(r.value) === k))] : m.annotations;
  return [...new Set(parts.map((r) => valueText(r.value)))].join(" and ");
}

/** One row of the annotations table. */
export interface AnnotationRow {
  layer: string;
  bytes: string;
  written: string;
  fields: string;
  /** The mention that holds it, by its index in the mentions; -1 when none does. */
  mention: number;
}

/** A value's fields as the annotations table lists them: set fields in proto order, a true flag by its name alone. */
export function fieldsOf(v: Value | (DocDate & { case: "documentDate" })): string {
  const out: string[] = [];
  const add = (name: string, value: string | number | undefined): void => {
    if (value !== undefined && value !== "" && value !== 0) out.push(`${name} ${value}`);
  };
  const flag = (name: string, on: boolean | undefined): void => {
    if (on) out.push(name);
  };
  switch (v.case) {
    case "number":
      flag("negative", v.negative);
      add("coefficient", v.coefficient);
      add("scale", v.scale);
      add("multiplier", v.multiplier);
      add("marker", v.marker);
      add("notation", v.notation);
      add("plain_value", v.plainValue);
      break;
    case "money":
      add("currency", v.currency);
      flag("negative", v.negative);
      add("coefficient", v.coefficient);
      add("scale", v.scale);
      add("plain_amount", v.plainAmount);
      break;
    case "quantity":
      add("unit", v.unit);
      flag("negative", v.negative);
      add("coefficient", v.coefficient);
      add("scale", v.scale);
      add("plain_value", v.plainValue);
      flag("is_percent", v.isPercent);
      break;
    case "temporal":
      add("granularity", v.granularity);
      add("origin", v.origin);
      add("iso", v.iso);
      add("year", v.year);
      add("period", v.period);
      add("day", v.day);
      break;
    case "documentDate":
      add("year", v.year);
      add("month", v.month);
      add("day", v.day);
      add("iso", v.iso);
      break;
    case "time":
      add("kind", v.kind);
      add("grain", v.grain);
      add("modifier", v.modifier);
      if (v.start !== undefined) out.push(`start ${v.start}`);
      if (v.end !== undefined) out.push(`end ${v.end}`);
      if (v.durationMs !== undefined) out.push(`duration_ms ${v.durationMs}`);
      flag("ambiguous", v.ambiguous);
      add("timex", v.timex);
      break;
  }
  return out.join(", ");
}

/** The annotations table: the layers in order, the document date after the dates, each layer in text order. */
export function annotationRows(doc: ValueDoc, mentions: Mention[]): AnnotationRow[] {
  const holder = (s: { start: number; end: number }): number => mentions.findIndex((m) => s.start >= m.start && s.end <= m.end);
  const row = (layerId: string, s: { start: number; end: number }, fields: string): AnnotationRow => ({ layer: layerId, bytes: span(s), written: written(doc.text, s), fields, mention: holder(s) });
  const out: AnnotationRow[] = [];
  for (const c of LAYER_ORDER) {
    for (const r of sorted(doc.annotations.filter((x) => x.value.case === c))) out.push(row(LAYER_OF[c], r, fieldsOf(r.value)));
    if (c === "temporal" && doc.date) out.push(row(DATE_LAYER, doc.date, fieldsOf({ ...doc.date, case: "documentDate" })));
  }
  return out;
}

/** The annotations of each layer, counted. */
export interface Counts {
  numbers: number;
  money: number;
  quantities: number;
  dates: number;
  times: number;
}

export function countsOf(doc: ValueDoc): Counts {
  const k = (c: Value["case"]): number => doc.annotations.filter((r) => r.value.case === c).length;
  return { numbers: k("number"), money: k("money"), quantities: k("quantity"), dates: k("temporal"), times: k("time") };
}

const bytesOf = (text: string): number => enc.encode(text).length;

/** The sentence about the text's date that ends the summary line. */
const dateSays = (doc: ValueDoc): string => (doc.date ? `The document date is ${doc.date.iso}.` : "No document date was selected.");

/** The block's note: `12 mentions in 414 bytes: 13 numbers, ... and 5 times. The document date is 1872-10-02.` */
export function summaryLine(doc: ValueDoc, mentions: Mention[]): string {
  const c = countsOf(doc);
  const parts = [plural(c.numbers, "number", "numbers"), plural(c.money, "amount of money", "amounts of money"), plural(c.quantities, "quantity", "quantities"), plural(c.dates, "date", "dates"), plural(c.times, "time", "times")];
  return `${plural(mentions.length, "mention", "mentions")} in ${plural(bytesOf(doc.text), "byte", "bytes")}: ${listed(parts)}. ${dateSays(doc)}`;
}

/** The caption over the mentions table. */
export function mentionsCaption(doc: ValueDoc, mentions: Mention[]): string {
  return `${plural(mentions.length, "mention", "mentions")} in ${plural(bytesOf(doc.text), "byte", "bytes")}.`;
}

/** The caption over the annotations table. */
export function annotationsCaption(doc: ValueDoc): string {
  const k = plural(doc.annotations.length, "annotation", "annotations");
  return doc.date ? `${k} and the document date.` : `${k}. No document date was selected.`;
}

/** What the reading line says while nothing is pointed at. */
export const IDLE = "Point at a mention, or focus the text and use the arrow keys, to see what each step found there.";

/** The reading line for a mention: where it is, and what each step found there. */
export function mentionReads(m: Mention): string {
  const of = (c: Value["case"]): string[] => m.annotations.filter((r) => r.value.case === c).map((r) => valueText(r.value));
  const group = (values: string[], one: string, many: string): string[] => (values.length ? [`${values.length === 1 ? one : many} ${listed(values)}`] : []);
  const times = m.annotations.flatMap((r) => (r.value.case === "time" ? [`${r.value.timex ? `the time ${r.value.timex}` : "a time with no value"}${r.value.ambiguous ? ", marked ambiguous" : ""}`] : []));
  const parts = [...group(of("number"), "the number", "the numbers"), ...group(of("money"), "the amount", "the amounts"), ...group(of("quantity"), "the quantity", "the quantities"), ...group(of("temporal"), "the date", "the dates"), ...times];
  return `"${m.written}" at bytes ${m.start} to ${m.end}: ${listed(parts)}.`;
}

/** The story's steps, by name. */
export type Step = "text" | "numbers" | "money" | "quantities" | "dates" | "times" | "all" | "none";

/** One picture of the ledger. */
export interface ValueFrame {
  step: Step;
  says: string;
  /** Whether every number's own span is underlined. */
  numbers: boolean;
  /** The kinds whose mentions have their mark and their row in the ledger. */
  arrived: Kind[];
  /** The kind that arrives in this frame, whose rows travel; null for none. */
  entering: Kind | null;
  /** The mentions this frame lights, by index. */
  lit: number[];
  /** Whether the document date is stamped on the notice. */
  stamp: boolean;
}

/**
 * Whether the move from frame `before` to frame `next` goes forward, so
 * that what arrives is drawn in: a later step of the story, in which no
 * kind leaves and the numbers' marks do not go. A step back, a jump
 * back, or no frame before, puts the frame in place at once.
 */
export function movesForward(before: ValueFrame | null, next: ValueFrame): boolean {
  if (!before || STEP_ORDER.indexOf(next.step) <= STEP_ORDER.indexOf(before.step)) return false;
  return next.arrived.length >= before.arrived.length && (next.numbers || !before.numbers);
}

/** The steps in the order the story tells them. */
const STEP_ORDER: readonly Step[] = ["none", "text", "numbers", "money", "quantities", "dates", "times", "all"];

/** The noun a times example takes: a moment, a day, a length of time, or a value. */
function timeNoun(kind: string): string {
  if (kind === "datetime" || kind === "time") return "the moment";
  if (kind === "date") return "the day";
  if (kind === "duration") return "the length of time";
  return "the value";
}

/** The frames of the ledger, from the text alone to every mention beside its value. */
export function story(doc: ValueDoc): ValueFrame[] {
  const mentions = mentionsOf(doc);
  if (!mentions.length) return [{ step: "none", says: "The server found no number, amount, quantity, date or time in this text.", numbers: false, arrived: [], entering: null, lit: [], stamp: false }];
  const of = <C extends Value["case"]>(c: C): (Annotation & { value: Extract<Value, { case: C }> })[] => sorted(doc.annotations.filter((r) => r.value.case === c)) as (Annotation & { value: Extract<Value, { case: C }> })[];
  const said = (r: Annotation): string => `"${written(doc.text, r)}" is ${valueText(r.value)}`;
  const kinds = (k: Kind): number => mentions.filter((m) => m.kind === k).length;
  const bytes = bytesOf(doc.text);

  const numbers = of("number");
  const plainish = numbers.find((r) => written(doc.text, r) !== r.value.plainValue);
  const numbersSays = numbers.length
    ? `The number step found ${plural(numbers.length, "number", "numbers")}. ${plainish ? `It looks for digits and removes the thousands separators: ${said(plainish)}.` : "It looks only at the digits."}`
    : "The number step found no number.";

  const money = of("money");
  const moneyCount = kinds("money");
  const moneySays = moneyCount
    ? `${moneyCount} of the mentions ${moneyCount === 1 ? "is an amount" : "are amounts"} of money. The money step reads the currency this way: ${said(money[0])}.`
    : "No amount of money was found.";

  const quantities = of("quantity");
  const quantityCount = kinds("quantity");
  const quantitySays = quantityCount
    ? `${quantityCount} ${quantityCount === 1 ? "is a quantity" : "are quantities"}, a number with a unit from the server's list: ${said(quantities.find((r) => written(doc.text, r) !== valueText(r.value)) ?? quantities[0])}.`
    : "No quantity was found.";

  let datesSays = "No full date was found to count from.";
  if (doc.date) {
    datesSays = `"${written(doc.text, doc.date)}" is the first full date, so it is the document date: ${doc.date.iso}.`;
    const relative = of("temporal").find((r) => r.value.origin === "RELATIVE");
    if (relative) datesSays += ` "${written(doc.text, relative)}" is counted from it: ${relative.value.iso}.`;
  }

  const times = of("time");
  let timesSays = "The time step found nothing.";
  if (times.length) {
    timesSays = `The time step made ${plural(times.length, "annotation", "annotations")}.`;
    const example = times.find((r) => (r.value.kind === "datetime" || r.value.kind === "time") && r.value.timex) ?? times.find((r) => r.value.timex);
    if (example) timesSays += ` "${written(doc.text, example)}" is ${timeNoun(example.value.kind)} ${example.value.timex}.`;
    const none = times.filter((r) => !r.value.timex).length;
    if (none) {
      const because = doc.date ? "" : ", with no document date to count from";
      const head = none === times.length ? (none === 1 ? "It has" : `All ${none} have`) : `${none} of them ${none === 1 ? "has" : "have"}`;
      timesSays += ` ${head} no value${because}.`;
    }
  }
  const timeLit = mentions.flatMap((m, k) => (m.annotations.some((r) => r.value.case === "time") ? [k] : []));

  const all = mentions.length === 1 ? "1 mention, beside its value. Point at it to read what each step found there." : `${mentions.length} mentions, each beside its value. Point at one to read what each step found there.`;
  const frame = (step: Step, says: string, arrived: Kind[], entering: Kind | null, more: Partial<ValueFrame> = {}): ValueFrame => ({ step, says, numbers: step !== "text", arrived, entering, lit: [], stamp: false, ...more });
  return [
    frame("text", `The text as it was sent: ${plural(bytes, "byte", "bytes")}. To a program these are letters and digits.`, [], null),
    frame("numbers", numbersSays, ["number"], "number"),
    frame("money", moneySays, ["number", "money"], "money"),
    frame("quantities", quantitySays, ["number", "money", "quantity"], "quantity"),
    frame("dates", datesSays, ["number", "money", "quantity", "date"], "date", { stamp: !!doc.date }),
    frame("times", timesSays, [...KINDS], "time", { stamp: !!doc.date, lit: timeLit }),
    frame("all", all, [...KINDS], null, { stamp: !!doc.date }),
  ];
}
