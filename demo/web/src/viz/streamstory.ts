// The frames of the `run stream` figure: one call to
// AnalyzeDocumentProgressive as the events of its answer arrive. A run
// is what was sent, what arrived and when, and how the call ended; the
// story turns it into rows on a time axis, one sentence for each frame,
// the table under the picture and the block's status line. Nothing here
// touches a page, so all of it is tested under Node; learn/timeline.ts
// draws it.

/** The kinds of event the stream sends, as the proto names them. */
export type Kind = "started" | "layers_ready" | "step_failed" | "complete" | "receipt";

/** One layer an event lists: its id and its number of items. */
export interface Layer {
  id: string;
  items: number;
}

/**
 * What the page keeps of one event: never the event itself, whose
 * graph bytes add up to tens of megabytes, only what the picture needs.
 */
export interface Arrival {
  kind: Kind;
  /** The event's `sequence`. */
  seq: number;
  /** When it had arrived and been read, in ms after the page sent the call. */
  at: number;
  /** The step a `layers_ready` or `step_failed` names. */
  step?: string;
  stage?: number;
  /** How long the step ran on the server, in microseconds. */
  durationUs?: number;
  /** The layers a step wrote, or that the finished document holds. */
  layers?: Layer[];
  /** The length of the graph the event carries: the document so far. */
  graph?: number;
  /** The plan, for `started`: the step ids in plan order. */
  plan?: string[];
  /** For `step_failed`: the server's message and the steps that will not run. */
  failure?: string;
  skipped?: string[];
  /** For `receipt`: its status as the proto names it, and how many steps were asked and ran. */
  status?: string;
  requested?: number;
  executed?: number;
}

/** How a call ended: by itself, cancelled by the page as the block asks, by the reader's Stop, or at its deadline. */
export type How = "complete" | "cancelled" | "stopped" | "deadline";

export interface End {
  how: How;
  /** When it ended, in ms after the page sent the call: for a complete call, when its last event had been read. */
  at: number;
  /** For a deadline: the error's text. */
  error?: string;
}

/** What the page sent. */
export interface Sent {
  title: string;
  bytes: number;
  profile: string;
  model: string;
  /** The deadline the call was given, in ms. */
  deadline?: number;
  /** The event after which the page cancels the call. */
  cancelAfter?: number;
}

export interface Run {
  sent: Sent;
  arrivals: Arrival[];
  /** Null while the call runs. */
  end: End | null;
}

// ---------------------------------------------------------------- formats

/** A whole number with a comma between each three digits: `29,948`. */
export function group(n: number): string {
  const [whole, part] = String(Math.abs(n)).split(".");
  const grouped = whole.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  return `${n < 0 ? "-" : ""}${grouped}${part === undefined ? "" : `.${part}`}`;
}

/** A time on the page: `84 ms`, `1,341 ms`. */
export function ms(t: number): string {
  return `${group(Math.round(t))} ms`;
}

/** How long a step ran, from microseconds: `25.7 ms`. */
export function runTime(us: number): string {
  // Tenths counted in whole numbers, so 164,450 us is 164.5 ms and not the 164.4 a float would round to.
  const tenths = Math.round(us / 100);
  return `${group(Math.floor(tenths / 10))}.${tenths % 10} ms`;
}

/** A size in decimal units with one decimal, `525.0 KB`, `1.9 MB`; under 1,000 in bytes, `222 bytes`. */
export function bytesOf(n: number): string {
  if (n < 1000) return n === 1 ? "1 byte" : `${n} bytes`;
  const units = ["KB", "MB", "GB", "TB"];
  let v = n / 1000;
  let u = 0;
  while (u < units.length - 1 && Number(v.toFixed(1)) >= 1000) {
    v /= 1000;
    u++;
  }
  return `${v.toFixed(1)} ${units[u]}`;
}

/** A count with its noun: `1 step`, `9 steps`, `29,948 annotations`. */
export function counted(n: number, one: string, many = `${one}s`): string {
  return `${group(n)} ${n === 1 ? one : many}`;
}

/** `a`, `a and b`, `a, b and c`. */
export function listed(items: string[]): string {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

// ---------------------------------------------------------------- the axis

/** The steps an axis may use, in ms: 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, ... */
function steps(): number[] {
  const out: number[] = [];
  for (let p = 1; p <= 1e9; p *= 10) out.push(p, 2 * p, ...(p >= 10 ? [2.5 * p] : []), 5 * p);
  return out;
}
const STEPS = steps();

/** An axis from 0: its round right end, and its ticks at round numbers, 0 and the end included. */
export interface Axis {
  end: number;
  ticks: number[];
}

/**
 * The axis that holds `maxMs`: the smallest round end at or beyond it
 * that four to six ticks, 0 included, divide evenly; of two with the
 * same end, the one with fewer ticks.
 */
export function axisOf(maxMs: number): Axis {
  const max = Math.max(4, Number.isFinite(maxMs) ? maxMs : 4);
  let best: { end: number; step: number } | null = null;
  for (const step of STEPS) {
    const end = Math.ceil(max / step - 1e-9) * step;
    const parts = Math.round(end / step);
    if (parts < 3 || parts > 5) continue;
    if (!best || end < best.end || (end === best.end && step > best.step)) best = { end, step };
  }
  const { end, step } = best ?? { end: max, step: max };
  const ticks: number[] = [];
  for (let i = 0; i * step <= end + 1e-9; i++) ticks.push(i * step);
  return { end, ticks };
}

// ---------------------------------------------------------------- what the run holds

/** The plan, from the `started` event among the first `k` arrivals; null before it. */
export function planOf(run: Run, k = run.arrivals.length): string[] | null {
  return run.arrivals.slice(0, k).find((a) => a.kind === "started")?.plan ?? null;
}

/** The steps a failed step named as not to run, among the first `k` arrivals. */
function skippedOf(arrivals: Arrival[]): Set<string> {
  return new Set(arrivals.flatMap((a) => (a.kind === "step_failed" ? (a.skipped ?? []) : [])));
}

/** How many events the plan promises: the plan, one for each step that is to run, the finished document and the receipt. Null before the plan. */
export function promised(run: Run, k = run.arrivals.length): number | null {
  const plan = planOf(run, k);
  if (!plan) return null;
  const skipped = skippedOf(run.arrivals.slice(0, k));
  return 1 + plan.filter((s) => !skipped.has(s)).length + 2;
}

/** The status a call ended with, as the page's client library names it. */
const STATUS = { cancelled: "canceled", stopped: "canceled", deadline: "deadline_exceeded" } as const;

/** Whose words a deadline error's text is; "" for a text this page does not know. */
export function whoSaid(text: string): string {
  if (text === "the operation timed out") return "this page's own timer";
  if (text === "Connect deadline exceeded") return "the workbench's timer";
  if (text === "gRPC deadline exceeded") return "the server";
  return "";
}

// ---------------------------------------------------------------- sentences

/** What the page sent, as the first frame says it. */
export function sentSays(sent: Sent): string {
  let out = `The page sent one request with all of ${sent.title}, ${counted(sent.bytes, "byte")}. It names the profile ${sent.profile} and the model ${sent.model}.`;
  if (sent.deadline !== undefined) out += ` The call has a deadline of ${ms(sent.deadline)}.`;
  if (sent.cancelAfter !== undefined) out += ` The page will cancel the call after event ${group(sent.cancelAfter)}.`;
  return out;
}

/** What a step wrote: `867 annotations to turbo:structure`, or its layers listed. */
function wroteSays(layers: Layer[]): string {
  if (!layers.length) return "no layer";
  if (layers.length === 1) return `${counted(layers[0].items, "annotation")} to ${layers[0].id}`;
  return `${layers.length} layers: ${listed(layers.map((l) => `${l.id} (${counted(l.items, "annotation")})`))}`;
}

/** The sentence of the `i`th arrival, with what had arrived before it. */
export function arrivalSays(run: Run, i: number): string {
  const a = run.arrivals[i];
  const head = `Event ${group(a.seq)} arrived after ${ms(a.at)}:`;
  if (a.kind === "started") {
    const n = a.plan?.length ?? 0;
    return `${head} the plan. It names ${counted(n, "step")}${n ? `, and the server sends it before ${n === 1 ? "that step runs" : "any of them runs"}` : ""}.`;
  }
  if (a.kind === "layers_ready") {
    let out = `${head} ${a.step} has finished. It ran for ${runTime(a.durationUs ?? 0)} and wrote ${wroteSays(a.layers ?? [])}.`;
    const waiting = outOfTurn(run, i);
    if (waiting) out += ` The plan lists it after ${waiting}, which has not reported yet. Neither needs the other, so neither waits.`;
    return out;
  }
  if (a.kind === "step_failed") {
    const skipped = a.skipped ?? [];
    let out = `${head} ${a.step} failed. The server says: "${a.failure ?? ""}".`;
    if (skipped.length) out += ` ${counted(skipped.length, "step")} that needed it will not run: ${listed(skipped)}.`;
    return out;
  }
  if (a.kind === "complete") {
    const n = a.layers?.length ?? 0;
    return `${head} the finished document, with ${n === 0 ? "no layer" : n === 1 ? "its 1 layer" : `all ${group(n)} layers`}.`;
  }
  const [asked, ran] = [a.requested ?? 0, a.executed ?? 0];
  return `${head} the receipt. Its status is ${a.status ?? "UNSPECIFIED"}: ${asked > 1 && ran === asked ? `all ${group(asked)} steps` : `${group(ran)} of the ${counted(asked, "step")}`} ran.`;
}

/**
 * The nearest step the plan lists before the step of arrival `i` that
 * had not reported when it arrived, and is still to run; "" when none.
 */
export function outOfTurn(run: Run, i: number): string {
  const a = run.arrivals[i];
  const plan = planOf(run, i);
  if (!plan || !a.step) return "";
  const before = run.arrivals.slice(0, i);
  const reported = new Set(before.flatMap((b) => (b.step ? [b.step] : [])));
  const skipped = skippedOf(before);
  const at = plan.indexOf(a.step);
  for (let j = at - 1; j >= 0; j--) if (!reported.has(plan[j]) && !skipped.has(plan[j])) return plan[j];
  return "";
}

/** The sentence of the end frame. */
export function endSays(run: Run): string {
  const end = run.end;
  if (!end) return "";
  const n = run.arrivals.length;
  const total = promised(run);
  const left = total === null ? 0 : Math.max(0, total - n);
  const never = `${group(left)} of the ${group(total ?? 0)} events never arrived`;
  const noPlan = "No event arrived, so the page never learned the plan.";
  if (end.how === "complete") {
    if (total === null) return `The call ended after ${ms(end.at)}. ${noPlan}`;
    if (left) return `The server ended the call after ${counted(n, "event")}, ${ms(end.at)} after the page sent it: ${never}.`;
    let out = `All ${group(n)} events arrived, the last one after ${ms(end.at)}.`;
    const step = run.arrivals.find((a) => a.kind === "layers_ready" || a.kind === "step_failed");
    const whole = run.arrivals.find((a) => a.kind === "complete");
    if (step && whole) out += ` The first step reported after ${ms(step.at)}, ${step.at <= whole.at / 2 ? "long before" : "before"} the finished document at ${ms(whole.at)}.`;
    if (run.sent.deadline !== undefined) out += inTime(run) ? ` The deadline of ${ms(run.sent.deadline)} was never reached.` : ` That is past the deadline of ${ms(run.sent.deadline)}: the last events were already on their way when the time was up.`;
    if (run.sent.cancelAfter !== undefined && run.sent.cancelAfter > n) out += ` The page was to cancel the call after event ${group(run.sent.cancelAfter)}, and there was none.`;
    return out;
  }
  const status = STATUS[end.how];
  if (end.how === "deadline") {
    const [error, who] = [end.error ?? "", whoSaid(end.error ?? "")];
    const read = n ? `with ${counted(n, "event")} read` : "with no event read";
    const words = who ? `Its status is ${status}, and the message "${error}" comes from ${who}.` : `Its status is ${status}, with the message "${error}".`;
    return `The call ended at ${ms(end.at)}, ${afterDeadline(run)}, ${read}. ${words} ${total === null ? noPlan : left ? `${never}.` : `All ${group(total)} events had arrived by then.`}`;
  }
  const after = n ? `after event ${group(run.arrivals[n - 1].seq)}` : "before any event arrived";
  const lead = end.how === "cancelled" ? `The page cancelled the call ${after}, ${ms(end.at)} after sending it.` : `You stopped the call ${after}, ${ms(end.at)} after the page sent it.`;
  return `${lead} The call ended with the status ${status}${total === null ? ", so the page never learned the plan" : `, and ${never}`}.`;
}

/** Whether the last event of a complete run had been read before its deadline. */
function inTime(run: Run): boolean {
  return Math.round(run.end?.at ?? 0) <= (run.sent.deadline ?? Infinity);
}

/**
 * Where a deadline end lies against the deadline: `16 ms after its
 * deadline of 150 ms`, or `at its deadline of 150 ms` when it is not
 * later by a whole millisecond. A page's own timer fires late while the
 * page is busy reading an event, and the workbench's may answer first.
 */
export function afterDeadline(run: Run): string {
  const deadline = run.sent.deadline ?? 0;
  const late = Math.round((run.end?.at ?? deadline) - deadline);
  return late >= 1 ? `${ms(late)} after its deadline of ${ms(deadline)}` : `at its deadline of ${ms(deadline)}`;
}

/**
 * The end a run comes to. A Stop or a cancel that lands once every
 * promised event is in cut nothing, so the call is complete. A complete
 * call ended when its last event had been read: what follows until the
 * page sees the stream's end is the page's own drawing. A deadline end
 * keeps its status, which the server or a timer gave.
 */
export function settled(end: End, run: Run): End {
  if (end.how === "deadline") return end;
  const all = promised(run);
  const whole = all !== null && run.arrivals.length >= all && run.arrivals.some((a) => a.kind === "receipt");
  return end.how === "complete" || whole ? { how: "complete", at: run.arrivals.at(-1)?.at ?? end.at } : end;
}

/** The line above the picture. */
export function noteOf(sent: Sent): string {
  let out = `One call to AnalyzeDocumentProgressive with ${counted(sent.bytes, "byte")} of text. Each event of the answer is drawn on the time axis as it arrives.`;
  if (sent.deadline !== undefined) out += ` The call has a deadline of ${ms(sent.deadline)}.`;
  if (sent.cancelAfter !== undefined) out += ` The page cancels it after event ${group(sent.cancelAfter)}.`;
  return out;
}

/** The block's status line once the call is over. */
export function statusOf(run: Run): string {
  const end = run.end;
  const n = run.arrivals.length;
  if (!end) return "";
  if (end.how === "complete") return `${counted(n, "event")} in ${ms(end.at)}, measured in this browser. That includes the trip through the workbench.`;
  if (end.how === "cancelled") return `The page cancelled the call after ${counted(n, "event")}, as this block asks.`;
  if (end.how === "stopped") return n ? `Stopped after ${counted(n, "event")}.` : "Stopped before any event.";
  return `The call ended ${afterDeadline(run)}, ${n ? `after ${counted(n, "event")}` : "before any event"}.`;
}

// ---------------------------------------------------------------- frames

/** One frame: the first `filled` arrivals shown, the playhead at `at`, and its sentence. */
export interface Frame {
  kind: "sent" | "arrival" | "end";
  filled: number;
  at: number;
  says: string;
}

/** The frames of a run: what was sent, one for each arrival, and the end once there is one. */
export function framesOf(run: Run): Frame[] {
  const frames: Frame[] = [{ kind: "sent", filled: 0, at: 0, says: sentSays(run.sent) }];
  run.arrivals.forEach((a, i) => frames.push({ kind: "arrival", filled: i + 1, at: a.at, says: arrivalSays(run, i) }));
  if (run.end) frames.push({ kind: "end", filled: run.arrivals.length, at: run.end.at, says: endSays(run) });
  return frames;
}

// ---------------------------------------------------------------- rows

/** One row of the picture: an event the plan promises, or one that arrived unpromised. */
export interface Row {
  key: string;
  /** The row's name beside or above its lane. */
  name: string;
  kind: "started" | "step" | "complete" | "receipt";
  step?: string;
  /** The stage its step reported, once it has. */
  stage?: number;
  /** The arrival that filled it, by its place in the run's arrivals; undefined while empty. */
  arrival?: number;
  /** A step a failed step named: it will not run. */
  skipped: boolean;
  /** False for a row the plan did not promise. */
  promised: boolean;
}

function keyOf(a: Arrival): string {
  if (a.kind === "layers_ready" || a.kind === "step_failed") return `step:${a.step ?? ""}`;
  return a.kind;
}

/**
 * The rows with the first `k` arrivals: `started` alone before the plan;
 * then the plan's steps in its order, the finished document and the receipt.
 * A step the plan did not name gets a row at its arrival, after the
 * plan's steps.
 */
export function rowsOf(run: Run, k = run.arrivals.length): Row[] {
  const seen = run.arrivals.slice(0, k);
  const plan = planOf(run, k);
  const skipped = skippedOf(seen);
  const row = (key: string, name: string, kind: Row["kind"], step?: string, promised = true): Row => ({ key, name, kind, step, skipped: step !== undefined && skipped.has(step), promised });
  const rows: Row[] = [row("started", "started", "started")];
  if (plan) {
    for (const step of plan) rows.push(row(`step:${step}`, step, "step", step));
    rows.push(row("complete", "complete", "complete"), row("receipt", "receipt", "receipt"));
  }
  seen.forEach((a, i) => {
    const key = keyOf(a);
    let r = rows.find((x) => x.key === key);
    if (!r) {
      r = key.startsWith("step:") ? row(key, a.step ?? "", "step", a.step, false) : row(key, key, a.kind as Row["kind"], undefined, false);
      const before = rows.findIndex((x) => x.key === "complete");
      if (r.kind === "step" && before >= 0) rows.splice(before, 0, r);
      else rows.push(r);
    }
    if (r.arrival === undefined) {
      r.arrival = i;
      if (a.stage !== undefined) r.stage = a.stage;
    }
  });
  return rows;
}

/** The stages known so far, each with the first and last of its rows, for the brackets. */
export function stagesOf(rows: Row[]): { stage: number; first: number; last: number }[] {
  const out = new Map<number, { stage: number; first: number; last: number }>();
  rows.forEach((r, i) => {
    if (r.stage === undefined) return;
    const s = out.get(r.stage);
    if (s) s.last = i;
    else out.set(r.stage, { stage: r.stage, first: i, last: i });
  });
  return [...out.values()].sort((a, b) => a.first - b.first);
}

/** How an empty row reads: `ended` once the call is over and the frame is its end. */
export function emptySays(row: Row, ended: boolean, failedBy?: string): string {
  if (row.skipped) return `${row.name} will not run: ${failedBy ? `${failedBy}, which it needed, failed` : "a step it needed failed"}.`;
  const what = row.kind === "step" ? `${row.name} has not reported` : row.kind === "started" ? "The plan has not arrived" : row.kind === "complete" ? "The finished document has not arrived" : "The receipt has not arrived";
  return ended ? `${what}: the call ended before ${row.kind === "step" ? "its event" : "it"} arrived.` : `${what} yet.`;
}

/** How row `r` reads at a frame that shows the first `k` arrivals. */
export function rowSays(run: Run, rows: Row[], r: number, ended: boolean): string {
  const row = rows[r];
  if (row.arrival !== undefined) return arrivalSays(run, row.arrival);
  const failed = run.arrivals.find((a) => a.kind === "step_failed" && row.step !== undefined && (a.skipped ?? []).includes(row.step));
  return emptySays(row, ended, failed?.step);
}

/** What a row's mark is labelled with beside it: `turbo:sentences 1,393`. */
export function wroteOf(a: Arrival): string {
  if (a.kind === "layers_ready") return (a.layers ?? []).map((l) => `${l.id} ${group(l.items)}`).join(", ");
  if (a.kind === "step_failed") return "failed";
  return "";
}

// ---------------------------------------------------------------- the table

export interface TableRow {
  key: string;
  seq: string;
  arrived: string;
  event: string;
  step: string;
  stage: string;
  wrote: string;
  ran: string;
  doc: string;
  /** An event that never arrived, or a step that will not run. */
  missing: boolean;
}

/** The table under the picture: the events that arrived, in order, then the ones that never did once the call is over. */
export function tableOf(run: Run): TableRow[] {
  const out: TableRow[] = run.arrivals.map((a) => ({
    key: keyOf(a),
    seq: group(a.seq),
    arrived: ms(a.at),
    event: a.kind,
    step: a.step ?? "",
    stage: a.stage === undefined ? "" : String(a.stage),
    wrote:
      a.kind === "started"
        ? `the plan, ${counted(a.plan?.length ?? 0, "step")}`
        : a.kind === "complete"
          ? counted(a.layers?.length ?? 0, "layer")
          : a.kind === "receipt"
            ? `status ${a.status ?? ""}, ${group(a.executed ?? 0)} of ${counted(a.requested ?? 0, "step")} ran`
            : a.kind === "step_failed"
              ? `failed: ${a.failure ?? ""}`
              : wroteOf(a),
    ran: a.durationUs === undefined ? "" : runTime(a.durationUs),
    doc: a.graph === undefined ? "" : bytesOf(a.graph),
    missing: false,
  }));
  if (!run.end) return out;
  for (const r of rowsOf(run)) {
    if (r.arrival !== undefined) continue;
    const event = r.kind === "step" ? "layers_ready" : r.kind;
    out.push({ key: r.key, seq: "", arrived: r.skipped ? "will not run" : "never arrived", event, step: r.step ?? "", stage: "", wrote: "", ran: "", doc: "", missing: true });
  }
  return out;
}

/** The caption over the table. */
export function captionOf(run: Run): string {
  const n = run.arrivals.length;
  const ran = run.arrivals.some((a) => a.kind === "layers_ready") ? " The column run time is how long each step ran on the server." : "";
  const total = promised(run);
  const never = total === null ? 0 : Math.max(0, total - n);
  if (run.end?.how === "complete" && total !== null && !never) {
    const copies = run.arrivals.filter((a) => a.kind === "layers_ready" && a.graph !== undefined);
    const sum = copies.reduce((s, a) => s + (a.graph ?? 0), 0);
    return `Every event, in the order it arrived. The ${counted(copies.length, "copy", "copies")} of the document in the steps' events ${copies.length === 1 ? "is" : "add up to"} ${bytesOf(sum)}, for a text of ${bytesOf(run.sent.bytes)}.${ran}`;
  }
  if (!run.end) return (n ? `The ${counted(n, "event")} that ${n === 1 ? "has" : "have"} arrived so far, in the order ${n === 1 ? "it" : "they"} arrived.` : "No event has arrived yet.") + ran;
  const ended = `the call ended at ${ms(run.end.at)}`;
  if (total === null) return `No event arrived before ${ended}.`;
  return `The ${counted(n, "event")} that arrived before ${ended}, ${never ? `then the ${group(never)} that never did` : "in the order they arrived"}.${ran}`;
}

// ---------------------------------------------------------------- what the frame holds

/** A legend item: a kind of mark, or the hollow mark of a row still empty. */
export type LegendItem = Kind | "empty";

/**
 * The legend at a frame that shows the first `k` arrivals: each kind of
 * mark the picture holds then, in a fixed order, and the hollow mark
 * while some row is empty.
 */
export function legendOf(run: Run, k = run.arrivals.length): LegendItem[] {
  const kinds = new Set(run.arrivals.slice(0, k).map((a) => a.kind));
  const order: Kind[] = ["started", "layers_ready", "step_failed", "complete", "receipt"];
  const out: LegendItem[] = order.filter((kind) => kinds.has(kind));
  if (rowsOf(run, k).some((r) => r.arrival === undefined)) out.push("empty");
  return out;
}

/**
 * The longest sentences the narration and the reading line can say for
 * a call sent as `sent`, so their room is kept from the first frame and
 * nothing under them moves: the first frame, a step's frame at its
 * longest (two long names, large numbers, the out-of-turn clause),
 * the finished document, the receipt, and every end this block can come
 * to, a deadline end as late as it can read. A failed step's message is
 * the server's and has no longest form.
 */
export function reservedSays(sent: Sent): string[] {
  // Long but real: the default plan's longest names, and numbers a little past any this lesson sees.
  const late = 99_999.4;
  const plan = ["turbo-tokenize:uax29-untyped", "turbo:structure-boundaries"];
  const arrivals: Arrival[] = [
    { kind: "started", seq: 99, at: late, plan },
    { kind: "layers_ready", seq: 99, at: late, step: plan[1], stage: 9, durationUs: 9_999_999, layers: [{ id: "turbo:embeddings<turbo:chunks>", items: 999_999 }], graph: 9e7 },
    { kind: "complete", seq: 99, at: late, layers: plan.map((id) => ({ id, items: 1 })), graph: 9e7 },
    { kind: "receipt", seq: 99, at: late, status: "NOT_ASSESSED", requested: 99, executed: 99 },
  ];
  const big: Run = { sent, arrivals, end: null };
  const out = [sentSays(sent), ...arrivals.map((_, i) => arrivalSays(big, i))];
  const ends: End[] = [{ how: "complete", at: late }, { how: "stopped", at: late }];
  if (sent.cancelAfter !== undefined) ends.push({ how: "cancelled", at: late });
  if (sent.deadline !== undefined) {
    for (const error of ["the operation timed out", "Connect deadline exceeded", "gRPC deadline exceeded"]) ends.push({ how: "deadline", at: sent.deadline + 9_999, error });
  }
  for (const end of ends) {
    out.push(endSays({ ...big, end }));
    out.push(endSays({ sent, arrivals: [], end }));
  }
  return out;
}
