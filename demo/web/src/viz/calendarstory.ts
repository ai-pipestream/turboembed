// The story of `run filters`: an `AnalyzeQuery` answer as the filters a
// search engine applies, each with the chip a program would write for
// it, the table of them, and a calendar on which the days from "today"
// to the first day of a filter are counted month by month. Pure: no
// page, tested under Node (test/vizcalendarstory.test.ts).
//
// Days are whole numbers counted from 1970-01-01, on the proleptic
// Gregorian calendar, by integer arithmetic alone: no Date and no time
// zone. The server's temporal bounds are "local seconds" (the proto's
// comment above QueryTemporalFilterProto), so a day is the floor of a
// bound divided by 86400.

/** Seconds in a day. */
export const DAY = 86400;

/** The most month rows the calendar draws; a longer stretch shows its first and last six. */
export const MOST_ROWS = 13;
const ENDS = 6;

/** How far ahead of today the count is played; a later filter is shown and not counted. */
export const MOST_COUNTED = 370;

export const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
export const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

/** Division that rounds down, for numbers below zero too. */
const floorDiv = (a: number, b: number): number => Math.floor(a / b);
const mod = (a: number, b: number): number => ((a % b) + b) % b;

export const isLeap = (year: number): boolean => (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;

/** The days of month `month` (1 to 12) of `year`. */
export function daysIn(year: number, month: number): number {
  if (month === 2) return isLeap(year) ? 29 : 28;
  return [4, 6, 9, 11].includes(month) ? 30 : 31;
}

/** The day number of a date: 1970-01-01 is 0, 1872-10-02 is -35519. */
export function dayOf(year: number, month: number, day: number): number {
  // Years from 1 March, so that the leap day is the last of its year.
  const y = month <= 2 ? year - 1 : year;
  const era = floorDiv(y, 400);
  const yoe = y - era * 400;
  const doy = floorDiv(153 * (month + (month > 2 ? -3 : 9)) + 2, 5) + day - 1;
  const doe = yoe * 365 + floorDiv(yoe, 4) - floorDiv(yoe, 100) + doy;
  return era * 146097 + doe - 719468;
}

/** A day number as its year, month (1 to 12) and day of the month. */
export function dateOf(z: number): { year: number; month: number; day: number } {
  const shifted = z + 719468;
  const era = floorDiv(shifted, 146097);
  const doe = shifted - era * 146097;
  const yoe = floorDiv(doe - floorDiv(doe, 1460) + floorDiv(doe, 36524) - floorDiv(doe, 146096), 365);
  const doy = doe - (365 * yoe + floorDiv(yoe, 4) - floorDiv(yoe, 100));
  const mp = floorDiv(5 * doy + 2, 153);
  const day = doy - floorDiv(153 * mp + 2, 5) + 1;
  const month = mp < 10 ? mp + 3 : mp - 9;
  return { year: yoe + era * 400 + (month <= 2 ? 1 : 0), month, day };
}

/** The weekday of a day number, 0 for Sunday: 1970-01-01 was a Thursday. */
export const weekdayOf = (z: number): number => mod(z + 4, 7);

/** The day a number of local seconds falls on. */
export const dayOfSeconds = (seconds: number): number => floorDiv(seconds, DAY);

const pad = (v: number, width: number): string => String(Math.abs(v)).padStart(width, "0");

/** A day as `YYYY-MM-DD`. */
export function isoOf(z: number): string {
  const d = dateOf(z);
  return `${d.year < 0 ? "-" : ""}${pad(d.year, 4)}-${pad(d.month, 2)}-${pad(d.day, 2)}`;
}

/** The day `YYYY-MM-DD` names, or null when the text is no such date (1900-02-29 is none). */
export function parseIso(text: string): number | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(text.trim());
  if (!m) return null;
  const [year, month, day] = [Number(m[1]), Number(m[2]), Number(m[3])];
  if (month < 1 || month > 12 || day < 1 || day > daysIn(year, month)) return null;
  return dayOf(year, month, day);
}

/** A number of local seconds as a moment: `1872-12-21T00:00`, with seconds only when there are some. */
export function momentOf(seconds: number): string {
  const day = dayOfSeconds(seconds);
  return `${isoOf(day)}T${clockOf(seconds - day * DAY)}`;
}

/** Seconds after midnight as a clock: `20:45`, `20:45:30`. */
export function clockOf(seconds: number): string {
  const [h, m, s] = [floorDiv(seconds, 3600), floorDiv(mod(seconds, 3600), 60), mod(seconds, 60)];
  return `${pad(h, 2)}:${pad(m, 2)}${s ? `:${pad(s, 2)}` : ""}`;
}

/** `1st`, `2nd`, `3rd`, `11th`, `21st`. */
export function ordinal(n: number): string {
  const tens = n % 100;
  if (tens >= 11 && tens <= 13) return `${n}th`;
  return `${n}${["th", "st", "nd", "rd"][n % 10] ?? "th"}`;
}

const days = (n: number): string => `${n} ${n === 1 ? "day" : "days"}`;

// The answer, as much of it as the story reads. The generated
// `AnalyzeQueryResponse` has this shape, and a test writes it as a literal.

export interface TemporalIn {
  startEpochSeconds?: bigint;
  endEpochSeconds?: bigint;
  durationMs?: bigint;
  valueText: string;
  kind: string;
  ambiguous?: boolean;
}
export interface MoneyIn {
  currency: string;
  decimalText: string;
}
export interface QuantityIn {
  writtenUnit: string;
  writtenDecimalText: string;
  siBaseUnit: string;
  siPlainValue: string;
}
export interface PlaceIn {
  canonicalName: string;
  countryCode?: string;
  latitude?: number;
  longitude?: number;
}
export type PayloadIn =
  | { case: "temporal"; value: TemporalIn }
  | { case: "money"; value: MoneyIn }
  | { case: "quantity"; value: QuantityIn }
  | { case: "place"; value: PlaceIn }
  | { case: "glossary"; value: { term: string } }
  | { case: "entity"; value: { entityType: string; canonicalName?: string } }
  | { case: undefined; value?: undefined };
export interface FilterIn {
  spanStart: number;
  spanEnd: number;
  valueSpanStart: number;
  valueSpanEnd: number;
  surface: string;
  comparison: string;
  payload: PayloadIn;
}
export interface AnswerIn {
  query: string;
  filters: FilterIn[];
  residualTerms: { spanStart: number; spanEnd: number }[];
  freeText: string;
}

/** How a filter is marked: money, a quantity, a time, a place, or any other kind. */
export type Kind = "money" | "quantity" | "time" | "place" | "other";

/** One filter as the page shows it. */
export interface Shown {
  /** From 1, as the table numbers it. */
  n: number;
  kind: Kind;
  /** The table's kind: `money`, `quantity`, the temporal kind, `place`, `glossary` or `entity`. */
  kindName: string;
  /** Bytes of the query: the filter, and its value alone. */
  span: [number, number];
  value: [number, number];
  /** The same places in the query's characters (UTF-16), and the comparison words before the value, when there are some. */
  chars: [number, number];
  words: [number, number] | null;
  surface: string;
  comparison: string;
  /** The table's value, from and until. */
  shownValue: string;
  from: string;
  until: string;
  chip: string;
  says: string;
  reads: string;
}

/** A month the calendar draws, or the one row that stands for the months it leaves out. */
export type CalendarRow =
  | { kind: "month"; year: number; month: number; start: number; days: number; name: string }
  | { kind: "gap"; months: number; start: number; end: number; says: string };

/** A row the count passes, with the days counted in it (inclusive) and the total at its end. */
export interface CountRow {
  row: number;
  from: number;
  to: number;
  days: number;
  total: number;
  says: string;
}

export interface Calendar {
  /** The filter drawn, as an index into the filters. */
  filter: number;
  today: number | null;
  /** The filter's first and last day, inclusive; null for an end it does not have. */
  first: number | null;
  last: number | null;
  rows: CalendarRow[];
  /** The days counted, row by row; none when the count is not played. */
  count: CountRow[];
}

/** One frame: what is drawn and the sentence that says what just happened. */
export interface Frame {
  key: string;
  says: string;
  /** How many filters, in order, have their mark and their chip. */
  marks: number;
  /** Whether the free words have their boxes. */
  free: boolean;
  /** Whether today has its ring. */
  today: boolean;
  /** How many rows of the count are filled. */
  counted: number;
}

export interface Story {
  query: string;
  filters: Shown[];
  /** The free words, as character ranges of the query. */
  free: [number, number][];
  freeText: string;
  summary: string;
  table: string[][];
  calendar: Calendar | null;
  frames: Frame[];
}

export const TABLE_HEAD = ["#", "bytes", "as written", "comparison", "kind", "value", "from", "until"];

/** The character (UTF-16 unit) of `text` at which UTF-8 byte `byte` starts; a byte inside a character gives that character. */
export function charAt(text: string, byte: number): number {
  let bytes = 0;
  let i = 0;
  while (i < text.length) {
    const cp = text.codePointAt(i) ?? 0;
    const len = cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
    if (bytes + len > byte) return i;
    bytes += len;
    i += cp > 0xffff ? 2 : 1;
  }
  return text.length;
}

const SIGN: Record<string, string> = { gt: ">", gte: ">=", lt: "<", lte: "<=", eq: "=", range: "in" };
const SAID: Record<string, string> = { gt: "more than", gte: "at least", lt: "less than", lte: "at most", eq: "exactly", range: "within" };

/** A temporal comparison in words, around its value: `before 1872-10-22`, `from 1872-10-22 on`, `on 1872-10-22` for a range of one whole day. */
export function timeSaid(comparison: string, value: string, oneDay = false): string {
  switch (comparison) {
    case "gt":
      return `after ${value}`;
    case "gte":
      return `from ${value} on`;
    case "lt":
      return `before ${value}`;
    case "lte":
      return `up to ${value}`;
    case "eq":
      return `exactly ${value}`;
    case "range":
      return `${oneDay ? "on" : "within"} ${value}`;
    default:
      return `${comparison} ${value}`;
  }
}

/** A comparison of an amount in words: `more than 10000 GBP`. */
export const amountSaid = (comparison: string, value: string): string => `${SAID[comparison] ?? comparison} ${value}`;

/** Whether a temporal kind is a clock with no date (its bounds count from midnight). */
export const clockOnly = (kind: string): boolean => kind === "time" || kind === "timerange";

/** Whether a temporal value names a day the calendar can draw. */
export function namesDay(t: TemporalIn): boolean {
  return !clockOnly(t.kind) && t.kind !== "duration" && (t.startEpochSeconds !== undefined || t.endEpochSeconds !== undefined);
}

const num = (v: bigint | undefined): number | undefined => (v === undefined ? undefined : Number(v));

/** What a bound of a temporal filter is, in words: `1872-12-21T00:00`, or `20:45 after midnight` for a clock. */
const boundSaid = (seconds: number, clock: boolean): string => (clock ? `${clockOf(seconds)} after midnight` : momentOf(seconds));

/** Whether a temporal value is one whole day, from midnight to midnight. */
export function wholeDay(t: TemporalIn): boolean {
  const [from, until] = [num(t.startEpochSeconds), num(t.endEpochSeconds)];
  return !clockOnly(t.kind) && from !== undefined && until === from + DAY && mod(from, DAY) === 0;
}

/** The sentence of a temporal filter's reading that says where it runs. */
export function runsSaid(t: TemporalIn): string {
  const [from, until, clock] = [num(t.startEpochSeconds), num(t.endEpochSeconds), clockOnly(t.kind)];
  if (from !== undefined && until !== undefined) {
    // A clock range that crosses midnight ends below its start.
    const length = until - from + (clock && until < from ? DAY : 0);
    return `It runs from ${from}, which is ${boundSaid(from, clock)}, until ${until}, which is ${boundSaid(until, clock)}: ${length} seconds.`;
  }
  if (from !== undefined) return `It runs from ${from}, which is ${boundSaid(from, clock)}, with no end.`;
  if (until !== undefined) return `It runs until ${until}, which is ${boundSaid(until, clock)}, with no start.`;
  const ms = num(t.durationMs);
  return ms === undefined ? "It has no bounds." : `It has no bounds: it is a length of time of ${ms} ms.`;
}

/** One filter of the answer as the page shows it. */
export function shownOf(f: FilterIn, k: number, query: string): Shown {
  const span: [number, number] = [f.spanStart, f.spanEnd];
  const value: [number, number] = [f.valueSpanStart, f.valueSpanEnd];
  const chars: [number, number] = [charAt(query, f.spanStart), charAt(query, f.spanEnd)];
  const words: [number, number] | null = f.valueSpanStart > f.spanStart ? [chars[0], charAt(query, Math.min(f.valueSpanStart, f.spanEnd))] : null;
  const at = `"${f.surface}" at bytes ${f.spanStart} to ${f.spanEnd}`;
  const sign = SIGN[f.comparison] ?? f.comparison;
  const base = { n: k + 1, span, value, chars, words, surface: f.surface, comparison: f.comparison, from: "", until: "" };
  const p = f.payload;
  switch (p.case) {
    case "money": {
      const v = `${p.value.decimalText} ${p.value.currency}`;
      const said = amountSaid(f.comparison, v);
      const alone = f.valueSpanStart !== f.spanStart || f.valueSpanEnd !== f.spanEnd ? ` The amount alone is bytes ${f.valueSpanStart} to ${f.valueSpanEnd}.` : "";
      return { ...base, kind: "money", kindName: "money", shownValue: v, chip: `money ${sign} ${v}`, says: `"${f.surface}" became a filter on money: ${said}.`, reads: `${at}: a filter on money, ${said}.${alone}` };
    }
    case "quantity": {
      const q = p.value;
      const v = `${q.writtenDecimalText} ${q.writtenUnit}`;
      const said = amountSaid(f.comparison, v);
      // The same amount in the unit all units of its kind are converted to, when that is another way to write it.
      const si = `${q.siPlainValue} ${q.siBaseUnit}`;
      const converted = q.siPlainValue && q.siBaseUnit && si !== v ? `, which is ${si}` : "";
      return { ...base, kind: "quantity", kindName: "quantity", shownValue: v, chip: `quantity ${sign} ${v}`, says: `"${f.surface}" became a filter on a quantity: ${said}.`, reads: `${at}: a filter on a quantity, ${said}${converted}.` };
    }
    case "temporal": {
      const t = p.value;
      const said = timeSaid(f.comparison, t.valueText, wholeDay(t));
      const [from, until] = [t.startEpochSeconds, t.endEpochSeconds];
      return {
        ...base,
        kind: "time",
        kindName: t.kind,
        shownValue: t.valueText,
        from: from === undefined ? "" : String(from),
        until: until === undefined ? "" : String(until),
        chip: `time ${sign} ${t.valueText}`,
        says: `"${f.surface}" became a filter on time: ${said}.`,
        reads: `${at}: a filter on time, ${said}. ${runsSaid(t)}${t.ambiguous ? " It is marked ambiguous." : ""}`,
      };
    }
    case "place": {
      const q = p.value;
      const v = q.countryCode ? `${q.canonicalName} (${q.countryCode})` : q.canonicalName;
      const there = q.latitude || q.longitude ? ` It is at latitude ${q.latitude ?? 0} and longitude ${q.longitude ?? 0}.` : "";
      return { ...base, kind: "place", kindName: "place", shownValue: v, chip: `place ${sign} ${v}`, says: `"${f.surface}" became a filter on a place: ${v}.`, reads: `${at}: a filter on a place, ${v}.${there}` };
    }
    default: {
      const [name, what] = otherOf(p);
      return {
        ...base,
        kind: "other",
        kindName: name,
        shownValue: what,
        chip: what ? `${name} ${sign} ${what}` : name,
        says: `"${f.surface}" became a filter of the kind ${name}${what ? `: ${what}` : ""}.`,
        reads: `${at}: a filter of the kind ${name}${what ? `, ${what}` : ""}.`,
      };
    }
  }
}

/** A payload of any other kind: its name, and its canonical name or term. */
function otherOf(p: PayloadIn): [string, string] {
  if (p.case === "glossary") return ["glossary", p.value.term];
  if (p.case === "entity") return ["entity", p.value.canonicalName ?? p.value.entityType];
  return ["unknown", ""];
}

/** The note over the figure: `2 filters. Free text: bets end`. */
export function summaryOf(count: number, freeText: string): string {
  const head = count === 0 ? "No filter." : count === 1 ? "1 filter." : `${count} filters.`;
  return `${head} ${freeText ? `Free text: ${freeText}` : "No free text."}`;
}

/** The table's row for a filter. */
export const rowOf = (f: Shown): string[] => [String(f.n), `${f.span[0]}..${f.span[1]}`, f.surface, f.comparison, f.kindName, f.shownValue, f.from, f.until];

/** The months from the one of day `a` to the one of day `b`, as rows, at most `MOST_ROWS`. */
export function monthsOf(a: number, b: number): CalendarRow[] {
  const [from, to] = [dateOf(Math.min(a, b)), dateOf(Math.max(a, b))];
  const all: CalendarRow[] = [];
  for (let y = from.year, m = from.month; y < to.year || (y === to.year && m <= to.month); m === 12 ? ((m = 1), y++) : m++) {
    all.push({ kind: "month", year: y, month: m, start: dayOf(y, m, 1), days: daysIn(y, m), name: `${MONTHS[m - 1]} ${y}` });
  }
  if (all.length <= MOST_ROWS) return all;
  const left = all.slice(ENDS, all.length - ENDS) as Extract<CalendarRow, { kind: "month" }>[];
  const last = left[left.length - 1];
  const gap: CalendarRow = { kind: "gap", months: left.length, start: left[0].start, end: last.start + last.days, says: `${left.length} months are left out` };
  return [...all.slice(0, ENDS), gap, ...all.slice(all.length - ENDS)];
}

/** The first and last day a row stands for, inclusive. */
export const rowDays = (r: CalendarRow): [number, number] => (r.kind === "month" ? [r.start, r.start + r.days - 1] : [r.start, r.end - 1]);

/** Whether day `z` is one of the filter's days. */
export const inside = (c: Pick<Calendar, "first" | "last">, z: number): boolean => (c.first === null || z >= c.first) && (c.last === null || z <= c.last);

/** The days from the day after `today` to `first`, cut at the rows they pass, each with its sentence. */
export function countOf(rows: CalendarRow[], today: number, first: number): CountRow[] {
  const out: CountRow[] = [];
  let total = 0;
  const iso = isoOf(first);
  rows.forEach((r, row) => {
    const [a, b] = rowDays(r);
    const [from, to] = [Math.max(a, today + 1), Math.min(b, first)];
    if (from > to) return;
    const n = to - from + 1;
    total += n;
    let says: string;
    if (r.kind === "gap") says = `The ${r.months} months left out have ${n} days: ${total} so far.`;
    else {
      const name = MONTHS[r.month - 1];
      const hasToday = today >= a && today <= b;
      const hasFirst = first >= a && first <= b;
      if (hasToday && hasFirst) says = `${days(n)} on in ${name} is the ${ordinal(dateOf(first).day)}: the filter starts on ${iso}.`;
      else if (hasToday) says = `${days(n)} ${n === 1 ? "is" : "are"} left in ${name} after the ${ordinal(dateOf(today).day)}.`;
      else if (hasFirst) says = `${days(n)} of ${name} ${n === 1 ? "makes" : "make"} ${total}: the filter starts on ${iso}.`;
      else says = `${name} has ${n} days: ${total} so far.`;
    }
    out.push({ row, from, to, days: n, total, says });
  });
  return out;
}

/** The calendar for the first filter whose value names a day, or null when none does. */
export function calendarOf(filters: FilterIn[], today: number | null): Calendar | null {
  const filter = filters.findIndex((f) => f.payload.case === "temporal" && namesDay(f.payload.value));
  if (filter < 0) return null;
  const t = filters[filter].payload.value as TemporalIn;
  const [from, until] = [num(t.startEpochSeconds), num(t.endEpochSeconds)];
  const first = from === undefined ? null : dayOfSeconds(from);
  // The bound is the next midnight: the last day is the one before it.
  const last = until === undefined ? null : dayOfSeconds(until - 1);
  const [a, b] = [first ?? (last as number), last ?? (first as number)];
  const rows = monthsOf(today === null ? a : Math.min(today, a), today === null ? b : Math.max(today, b));
  const counted = today !== null && first !== null && first - today >= 1 && first - today <= MOST_COUNTED;
  return { filter, today, first, last, rows, count: counted ? countOf(rows, today, first) : [] };
}

/** What the calendar's one frame says when the count is not played. */
export function spanSaid(c: Calendar, until: number | undefined): string {
  const { today, first, last } = c;
  if (today !== null && first !== null) {
    if (first === today) return `The filter starts today, ${isoOf(first)}.`;
    if (first < today) return `The filter starts ${days(today - first)} before today, on ${isoOf(first)}.`;
  }
  const on = "On the calendar the filter";
  if (first !== null && last !== null) return first === last ? `${on} is the day ${isoOf(first)}.` : `${on} runs from ${isoOf(first)} up to and including ${isoOf(last)}.`;
  if (last !== null) return `${on} is every day before ${isoOf(dayOfSeconds(until ?? (last + 1) * DAY))}.`;
  return `${on} is every day from ${isoOf(first as number)} on.`;
}

/** What the reading line says for a day of the calendar. */
export function dayReads(c: Calendar, z: number): string {
  const rel = c.today === null ? "" : z === c.today ? ", today" : z > c.today ? `, ${days(z - c.today)} after today` : `, ${days(c.today - z)} before today`;
  return `${WEEKDAYS[weekdayOf(z)]} ${isoOf(z)}${rel}, ${inside(c, z) ? "inside" : "outside"} the filter.`;
}

/** The whole story of an answer, with the day sent as today (null when none was). */
export function story(answer: AnswerIn, today: number | null): Story {
  const query = answer.query;
  const filters = answer.filters.map((f, k) => shownOf(f, k, query));
  const covered = (a: number, b: number): boolean => filters.some((f) => a < f.chars[1] && b > f.chars[0]);
  const free = answer.residualTerms
    .map((r): [number, number] => [charAt(query, r.spanStart), charAt(query, r.spanEnd)])
    .filter(([a, b]) => b > a && !covered(a, b))
    .sort((x, y) => x[0] - y[0]);
  const calendar = calendarOf(answer.filters, today);
  const frames: Frame[] = [];
  const frame = (key: string, says: string, more: Partial<Frame> = {}): void => {
    const before = frames[frames.length - 1];
    frames.push({ key, says, marks: before?.marks ?? 0, free: false, today: before?.today ?? false, counted: before?.counted ?? 0, ...more });
  };
  frame("query", "The query as it was typed. A search engine could only match these words.");
  filters.forEach((f, k) => frame(`filter-${f.n}`, f.says, { marks: k + 1 }));
  if (calendar) {
    const t = answer.filters[calendar.filter].payload.value as TemporalIn;
    if (calendar.count.length && calendar.today !== null) {
      frame("today", `Today is ${isoOf(calendar.today)}, the day sent with the query. The server never looks at the clock.`, { today: true });
      calendar.count.forEach((r, k) => frame(`count-${k + 1}`, r.says, { counted: k + 1 }));
    } else frame("calendar", spanSaid(calendar, num(t.endEpochSeconds)), { today: calendar.today !== null });
  }
  frame("words", answer.freeText ? `The rest is the free text: "${answer.freeText}".` : "Nothing is left over, so there is no free text.", { free: true });
  return { query, filters, free, freeText: answer.freeText, summary: summaryOf(filters.length, answer.freeText), table: filters.map(rowOf), calendar, frames };
}
