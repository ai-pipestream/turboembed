// The contract between a lesson page and what its live blocks draw
// (docs/manual.md, Figures and run recipes). A figure is one function
// that gets its element, its settings and a context. A run block is a
// recipe: the request its settings make, the one call that sends it, and
// how the answer is drawn. Both read the server through the context
// alone, so the same code runs live in the workbench and, later, from a
// recorded answer on a static site.

import type { DescMethod, Message } from "@bufbuild/protobuf";
import type { CapabilitiesResponse } from "../gen/turbo_analysis_pb.js";
import type * as rpc from "../rpc.js";

/** A block's `key: value` lines, as the lesson gives them. */
export interface Settings {
  /** The value of `key`, the first when it repeats; undefined when the block does not give it. */
  one(key: string): string | undefined;
  /** Every value of `key`, in the lesson's order. */
  all(key: string): string[];
}

/** The typed Connect clients: binary protobuf through the workbench's bridge. */
export interface Clients {
  inference: typeof rpc.inference;
  analysis: typeof rpc.analysis;
  search: typeof rpc.search;
  vocabulary: typeof rpc.vocabulary;
  catalog: typeof rpc.catalog;
  training: typeof rpc.training;
}

/**
 * Where an answer comes from: the server, or the saved bytes of one
 * answer, which the same generated code decodes.
 */
export type Source = { kind: "live" } | { kind: "recorded"; bytes(block: string): Promise<Uint8Array> };

/** What a figure or a recipe may read. */
export interface Context {
  clients: Clients;
  /** Workbench bridge for client streams on a live page. */
  put?: typeof import("../upload.js").put;
  /** What the server serves (`Capabilities`); null when it did not answer. */
  served: CapabilitiesResponse | null;
  /** The writes the bridge forwards (`Describe`); null when it did not say. */
  forwarded: string[] | null;
  /** Aborted when the reader presses Stop or leaves the page. */
  signal: AbortSignal;
  source: Source;
  /** A live recipe has taken control and may already have sent a request. */
  started?: boolean;
  /** Generated for this block's next or most recent run, also shown in its call panel. */
  resourceName?: string;
  /** A state change the reader should check even after Stop or an edit. */
  unconfirmed?: (message: string) => void;
  /** ModelInfer traffic for this live Run only. Other calls, such as metadata, are separate. */
  inference?: { attempts: number; retries: number; completed: number };
}

/** A `turbo figure NAME` block: draws into `box` from its settings. */
export type Figure = (box: HTMLElement, settings: Settings, ctx: Context) => void | Promise<void>;

/**
 * One setting the reader may change before a run: a choice among what
 * the server offers, such as which served model, or the lesson's own
 * lines of text, which the reader may replace with theirs.
 */
export type Pick =
  /**
   * `now` is the option chosen at first. Left out, it is the first one,
   * or with `ask` and several options none: the menu then starts on the
   * words of `ask`, and the block runs once the reader has chosen.
   */
  | { kind: "choice"; key: string; label: string; options: { value: string; label: string }[]; now?: string; ask?: string; onChoice?: (value: string) => void }
  /** A box with a value on each line. With `whole` it is one text, sent just as it stands, for a recipe that reads the escapes of its lines. */
  | { kind: "lines"; key: string; label: string; values: string[]; whole?: boolean; lessonSource?: boolean }
  /** One line of the reader's own, such as a query or a date; an `optional` one may be left empty for a run. */
  | { kind: "line"; key: string; label: string; value: string; optional?: boolean };

/** A `turbo run NAME` block: one gRPC call and how its answer is drawn. */
export interface Recipe<In extends Message = Message, Out extends Message = Message> {
  /** The method the block calls. */
  method: DescMethod;
  /** Set to true to put Run before the inputs at every screen width. */
  lead?: boolean;
  /** Why the block cannot run against this server, or "" when it can. */
  off(settings: Settings, ctx: Context): string;
  /** What the reader may change; a choice with one option is not shown. */
  picks(settings: Settings, ctx: Context): Pick[];
  /** The request the settings make: what is sent, and what "Show the call" lists. */
  freshName?: () => string;
  request(settings: Settings, ctx: Context): In;
  /** The one call. */
  call(request: In, ctx: Context): Promise<Out>;
  /** For a block that makes many calls: how many a successful run made. Its time is then theirs together, and not one round trip. */
  calls?(request: In): number;
  /** Draws `answer` into `box`. */
  draw(box: HTMLElement, answer: Out, request: In, ctx: Context): void;
  /**
   * Loads what the block's choices and its request are made of when
   * that is not in its settings, such as a sample text the block names:
   * awaited once before the block is brought up, and again before each
   * run and each look at the call, with the settings as they are then.
   * A load that fails before a run is that run's failure, with nothing sent.
   */
  ready?(settings: Settings, ctx: Context): Promise<void>;
  /**
   * For a block whose lesson is the call itself as it runs: makes the
   * live call, draws into `box` while its messages arrive, and resolves
   * with one line for the block's status once the call is over, by its
   * own end, by `ctx.signal` or by an end the block's settings ask
   * for, which is why it is given them: a deadline or a cancel is no
   * field of the request. It rejects when the call fails in a way the
   * block does not show. Used in place of `call` and `draw`, which
   * still serve a recorded answer.
   */
  watch?(box: HTMLElement, request: In, settings: Settings, ctx: Context): Promise<string>;
  /** Where the workbench takes the block further, for a block a tab can take. */
  tab?(settings: Settings, ctx: Context): Handover;
}

/**
 * What a block hands to a tab of the workbench: the tab by its name in
 * the address (`#embed`) and on its button, and the tab's own fields,
 * by element id, with what the block holds now. The tab reads them as
 * it reads what a visitor typed before a reload (keep.ts).
 */
export interface Handover {
  tab: string;
  label: string;
  fields: Record<string, string>;
}

/** A recipe as the registry holds it, whatever its messages. */
export function recipe<In extends Message, Out extends Message>(r: Recipe<In, Out>): Recipe {
  return r as unknown as Recipe;
}

/** A reader's box of text as a setting's values: one per line, blank lines left out. */
export function linesOf(text: string): string[] {
  return text.split("\n").map((line) => line.trim()).filter(Boolean);
}

/**
 * A reader's box as the lines of one text, just as they stand: joined by
 * line breaks, with their escapes read, they are what is in the box. The
 * spaces at the ends of a line belong to it, and a blank line, which no
 * setting of a program can be, goes with the line before it as the
 * escape of its line break.
 */
export function textLines(text: string): string[] {
  const out: string[] = [];
  let blank = "";
  for (const line of text.split("\n")) {
    if (line.trim()) {
      out.push(blank + line);
      blank = "";
    } else if (out.length) out[out.length - 1] += `\\u{A}${line}`;
    else blank += `${line}\\u{A}`;
  }
  return out;
}

/** `/<package>.<Service>/<Method>`, as the bridge and the server name a method. */
export function path(method: DescMethod): string {
  return `/${method.parent.typeName}/${method.name}`;
}

/**
 * The settings of a block's element: one `data-set-KEY` attribute per
 * setting, a repeated setting's values joined by line breaks
 * (turbo-manual). `over` replaces a setting with what the reader chose
 * or typed.
 */
export function settingsOf(attributes: Iterable<{ name: string; value: string }>, over: Record<string, string[]> = {}): Settings {
  const all = valuesOf(attributes, over);
  return { one: (key) => all.get(key)?.[0], all: (key) => all.get(key) ?? [] };
}

/** Each setting's values, in the order the block first gives the settings. */
function valuesOf(attributes: Iterable<{ name: string; value: string }>, over: Record<string, string[]>): Map<string, string[]> {
  const all = new Map<string, string[]>();
  for (const a of attributes) if (a.name.startsWith("data-set-")) all.set(a.name.slice(9), a.value.split("\n"));
  for (const [key, values] of Object.entries(over)) all.set(key, values);
  return all;
}

/**
 * The command that runs the block's Rust example with these settings:
 * `--key 'value'` for each, quoted for a POSIX shell, as turbo-manual
 * writes it under the block for the lesson's own settings.
 */
export function commandOf(name: string, attributes: Iterable<{ name: string; value: string }>, over: Record<string, string[]> = {}): string {
  let out = `cargo run -p turbo-manual-examples --example ${name} --`;
  for (const [key, values] of valuesOf(attributes, over)) {
    for (const value of values) out += ` --${key} '${value.replaceAll("'", "'\\''")}'`;
  }
  return out;
}

/**
 * Brings each of `items` to life in turn. One that throws is handed to
 * `broken` with why, and the ones after it are still brought up: a
 * fault in one block of a page is not a fault in every later block.
 */
export async function each<T>(items: T[], bring: (item: T) => void | Promise<void>, broken: (item: T, why: string) => void): Promise<void> {
  for (const item of items) {
    try {
      await bring(item);
    } catch (e) {
      broken(item, e instanceof Error ? e.message : String(e));
    }
  }
}
