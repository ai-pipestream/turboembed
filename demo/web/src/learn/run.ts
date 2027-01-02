// A run block on a lesson page: Run, Stop, how long the round trip took,
// the answer drawn by the block's recipe, and "Show the call". An error
// shows its gRPC status and the server's message. A block whose lesson
// lacks a need, or that this server cannot run, keeps its button off
// and says why.

import { fromBinary, type Message } from "@bufbuild/protobuf";
import { ConnectError } from "@connectrpc/connect";
import { el, elapsed } from "../dom.js";
import { recall, remember } from "../keep.js";
import { cancelled, codeName, explain } from "../errors.js";
import { callPanel } from "./call.js";
import { commandOf, linesOf, path, settingsOf, textLines, type Context, type Recipe, type Settings } from "./contract.js";

/** What every block of a page shares: the context without a call's own signal, and why the lesson's blocks are off. */
export interface Page {
  context: Omit<Context, "signal">;
  /** The lesson's unmet needs, as reasons; none when every need is met. */
  unmet: string[];
}

/**
 * A failed call in two parts: `STATUS: message` with the status as gRPC
 * names it (`NOT_FOUND`), and one plain sentence. A failure that is not
 * the call's, such as a recipe that could not build its request, has no
 * status: nothing was sent.
 */
export function failure(e: unknown): { status: string; text: string } {
  if (!(e instanceof ConnectError)) return { status: "", text: `This block could not make its call, and nothing was sent: ${e instanceof Error ? e.message : String(e)}` };
  const c = ConnectError.from(e);
  return { status: `${codeName(c.code).toUpperCase()}: ${c.rawMessage}`, text: explain(e).text };
}

/**
 * Draws an answer that arrived, and says why it could not be drawn: a
 * failure here comes after a call that worked, so it is never told as a
 * call that sent nothing. "" when the answer is drawn.
 */
export function drawn(draw: () => void): string {
  try {
    draw();
    return "";
  } catch (e) {
    return `The server answered, but this block could not draw it: ${e instanceof Error ? e.message : String(e)}`;
  }
}

/**
 * Fills the call panel, or says why the request cannot be made for the
 * settings the reader chose: a recipe's `request` may throw, and an edit
 * must still clear the old answer.
 */
export function shown(fill: () => void): string {
  try {
    fill();
    return "";
  } catch (e) {
    return `This block cannot show the call for these settings: ${e instanceof Error ? e.message : String(e)}`;
  }
}

/** The calls open on this page, ended when the reader leaves it: one listener for every block. */
const open = new Set<AbortController>();

/** How many boxes of settings this page has drawn, for an id of its own for each. */
let boxesDrawn = 0;

/**
 * A box of a setting under its name. The name is a `label` for the box
 * alone, so the box has the name for a screen reader and a click on the
 * name goes to the box; the button that puts the lesson's own value back
 * stands beside the name and outside it. (A label that held both named
 * the button, which comes first, and left the box without a name.)
 */
function named(name: string, reset: HTMLElement, box: HTMLElement): HTMLElement {
  boxesDrawn += 1;
  box.id = `turbo-box-${boxesDrawn}`;
  return el("div", { class: "turbo-lines" }, el("span", {}, el("label", { for: box.id }, name), " ", reset), box);
}
if (typeof addEventListener === "function") addEventListener("pagehide", () => open.forEach((c) => c.abort()));

/**
 * A block whose boxes show more rows of the lesson's text than this has
 * Run above them: the button is then on the screen the block starts on,
 * and not a screen of sentences further down.
 */
export const LEAD_LINES = 6;

/** How many characters of a line a box shows in one row before it wraps, near enough for sizing. */
const WRAP = 90;

/** The most rows a box of the reader's text shows before it scrolls inside itself. */
const MOST_ROWS = 12;

/**
 * How many rows of a box `lines` take: a line longer than the box is
 * wide wraps, so a paragraph on one line counts as the rows it fills.
 */
export function rows(lines: readonly string[]): number {
  return lines.reduce((n, line) => n + Math.max(1, Math.ceil(line.length / WRAP)), 0);
}

/** The space kept between the top of the screen and an answer the page scrolled to, in CSS pixels. */
const HEADROOM = 16;

/**
 * How far to scroll down so that an answer whose box runs from `top` to
 * `bottom` on a screen `height` tall is in view: as far as shows all of
 * it, and never so far that its first line leaves the screen. Nothing
 * for an answer that is in view already, or that starts above the
 * screen: the reader scrolled there themself.
 */
export function reach(top: number, bottom: number, height: number): number {
  const hidden = bottom + HEADROOM - height;
  if (hidden <= 0 || top <= HEADROOM) return 0;
  return Math.min(hidden, top - HEADROOM);
}

/**
 * Brings a drawn answer into view, at once for a reader who asked for
 * less motion. With `from`, an element above the answer, that element
 * stays on the screen as well: a call that is drawn while it runs keeps
 * its Stop button in reach.
 */
function reveal(answer: HTMLElement, from: HTMLElement = answer): void {
  if (typeof scrollBy !== "function" || typeof answer.getBoundingClientRect !== "function") return;
  const box = answer.getBoundingClientRect();
  const top = typeof from.getBoundingClientRect === "function" ? Math.min(box.top, from.getBoundingClientRect().top) : box.top;
  const down = reach(top, box.bottom, innerHeight);
  if (down <= 0) return;
  const calm = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
  scrollBy({ top: down, behavior: calm ? "auto" : "smooth" });
}

/** Wall time includes warmup, refused attempts and time spent waiting before a retry. */
export function inferenceLine(ms: number, { attempts, completed, retries }: NonNullable<Context["inference"]>): string {
  const time = Math.round(ms) < 1000 ? `${Math.max(1, Math.round(ms))} ms` : elapsed(ms);
  const calls = completed === 1 ? "call" : "calls";
  const tried = attempts === 1 ? "attempt" : "attempts";
  return `${completed} inference ${calls} completed in ${attempts} ${tried} (${retries} ${retries === 1 ? "retry" : "retries"}). Wall time in this browser was ${time}.`;
}

/** How the round trip is reported, so nobody reads it as the server's own time, nor the time of many calls as that of one. */
export function tripLine(ms: number, calls = 1): string {
  // Under a second, tenths of a second would read "0.0 s".
  const took = Math.round(ms) < 1000 ? `${Math.max(1, Math.round(ms))} ms` : elapsed(ms);
  return calls > 1 ? `${calls} calls took ${took}, measured in this browser.` : `Answered in ${took}, measured in this browser: the round trip through the workbench.`;
}

/**
 * One run of a block: the request its settings make, and the answer,
 * from the server or from the saved bytes of one. A recipe that throws
 * while it builds its request is a run that failed, as a refused call
 * is: the caller's one `catch` sees both.
 */
export async function once(recipe: Recipe, settings: Settings, ctx: Context, name: string): Promise<{ request: Message; reply: Message }> {
  const request = recipe.request(settings, ctx);
  const source = ctx.source;
  if (source.kind === "live") ctx.started = true;
  const reply: Message = source.kind === "live" ? await recipe.call(request, ctx) : fromBinary(recipe.method.output, await source.bytes(name));
  return { request, reply };
}

/** Brings the run block `block` to life with `recipe`. */
export function mount(block: HTMLElement, recipe: Recipe, page: Page): void {
  const chosen: Record<string, string[]> = {};
  const settings = (): Settings => settingsOf(block.attributes, chosen);
  let resourceName = recipe.freshName?.();
  let used = false;
  const context = (signal: AbortSignal): Context => ({ ...page.context, signal, resourceName });
  const never = new AbortController().signal;

  const why = [...page.unmet];
  const own = recipe.off(settings(), context(never));
  if (own && !why.length) why.push(own);

  const run = el("button", { type: "button", class: "turbo-run", text: "Run" });
  run.disabled = why.length > 0;
  const stop = el("button", { type: "button", class: "turbo-stop", text: "Stop" });
  stop.hidden = true;
  const status = el("span", { class: "turbo-status", role: "status" });
  const answer = el("div", { class: "turbo-answer" });
  const call = el("details", { class: "turbo-call" }, el("summary", { text: "Show the call" }));
  const body = el("div", {});
  call.append(body);
  let looks = 0;
  const showCall = (): void => {
    const fill = (): void => {
      const why = shown(() => body.replaceChildren(callPanel(recipe.method, recipe.request(settings(), context(never)))));
      if (why) body.replaceChildren(el("p", { text: why }));
    };
    if (!recipe.ready) return fill();
    // What the request is made of may still be loading: the panel shows the settings of the latest look only.
    const look = ++looks;
    const cannot = (e: unknown): void => body.replaceChildren(el("p", { text: `This block cannot show the call for these settings: ${e instanceof Error ? e.message : String(e)}` }));
    recipe.ready(settings(), context(never)).then(
      () => void (look === looks && fill()),
      (e) => void (look === looks && cannot(e)),
    );
  };
  call.addEventListener("toggle", () => call.open && showCall());
  // The block as a Rust program, which turbo-manual renders under the
  // block where the manual carries one: it reads as part of the call,
  // and its command follows what the reader sets.
  // A block mounted again (the page asks a loading server more than
  // once) finds the program where the mount before put it.
  const example = block.querySelector<HTMLElement>(":scope > details.turbo-example");
  let rust = block.querySelector<HTMLElement>(":scope > .turbo-live .turbo-rust");
  if (example) {
    const parts = [...example.children].filter((part) => part.tagName !== "SUMMARY");
    rust = el("div", { class: "turbo-rust" }, el("p", { class: "turbo-rust-title", text: example.querySelector("summary")?.textContent ?? "" }), parts);
    example.remove();
  }
  if (rust) call.append(rust);
  const command = rust?.querySelector("p code") ?? null;
  const showCommand = (): void => void (command && (command.textContent = commandOf(block.dataset.turboName ?? "", block.attributes, chosen)));
  // The settings the reader writes line by line: a run needs a line in each.
  const lineKeys: string[] = [];
  // The choices that start on none.
  const asked: { key: string; ask: string }[] = [];
  // What each box starts with. A recipe may fill one from elsewhere, such as from a sample text, and then the settings do not have it.
  const given: Record<string, readonly string[]> = {};
  /** What the reader has yet to give before a run, or "". */
  const missing = (): string => {
    const open = asked.find((a) => !chosen[a.key].length);
    if (open) return `${open.ask[0].toUpperCase()}${open.ask.slice(1)} to run.`;
    return lineKeys.some((k) => !(chosen[k] ?? given[k]).length) ? "Write at least one line to run." : "";
  };
  let running: AbortController | null = null;
  let revision = 0;
  const changed = (key: string, values: string[]): void => {
    chosen[key] = values;
    if (used) {
      resourceName = recipe.freshName?.();
      used = false;
    }
    showCommand();
    if (call.open) showCall();
    // A recorded response or an already resolved call can still arrive
    // after abort. Only the current inputs may update the result.
    revision++;
    running?.abort();
    // The answer shown was for other settings: it goes, and the status says so.
    answer.replaceChildren();
    run.disabled = running !== null || missing() !== "";
    status.className = "turbo-status";
    status.textContent = missing() || "Changed. Press Run.";
  };

  // What the reader may change. A block that is off keeps the lesson's own words.
  const picks: HTMLElement[] = [];
  const boxes: HTMLElement[] = [];
  // Each box's own sizing, done again once the block is on the page and its width is known.
  const fits: (() => void)[] = [];
  let lessonLines = 0;
  for (const p of why.length ? [] : recipe.picks(settings(), context(never))) {
    if (p.kind === "choice") {
      // Even when there is no menu to draw, the command needs the only
      // available value (a relation run needs both served model names).
      if (p.options.length === 1) chosen[p.key] = [p.options[0].value];
      if (p.options.length < 2) continue;
      const start = p.now ?? (p.ask ? "" : p.options[0].value);
      const offered = start || !p.ask ? p.options : [{ value: "", label: p.ask }, ...p.options];
      const select = el("select", {}, offered.map((o) => el("option", { value: o.value, text: o.label })));
      select.value = start;
      const values = (): string[] => (select.value || !p.ask ? [select.value] : []);
      if (!start && p.ask) asked.push({ key: p.key, ask: p.ask });
      chosen[p.key] = values();
      select.addEventListener("change", () => {
        changed(p.key, values());
        p.onChoice?.(select.value);
      });
      picks.push(el("label", { class: "turbo-pick" }, `${p.label} `, select));
    } else if (p.kind === "line") {
      // One line, sent as typed; a box left blank is a setting not given, which an optional box allows.
      if (!p.optional) lineKeys.push(p.key);
      given[p.key] = p.value.trim() ? [p.value] : [];
      lessonLines += 1;
      const box = el("input", { type: "text", class: "turbo-line", spellcheck: "false", autocomplete: "off" });
      box.value = p.value;
      const reset = el("button", { type: "button", class: "turbo-reset", text: "The lesson's own" });
      reset.hidden = true;
      const read = (): void => {
        reset.hidden = box.value === p.value;
        changed(p.key, box.value.trim() ? [box.value] : []);
      };
      box.addEventListener("input", read);
      // Enter runs from the box, as a form's own field would; an Enter that ends a composed character is not one.
      box.addEventListener("keydown", (e) => e.key === "Enter" && !e.isComposing && run.click());
      reset.addEventListener("click", () => {
        box.value = p.value;
        read();
      });
      boxes.push(named(p.label, reset, box));
    } else {
      lineKeys.push(p.key);
      given[p.key] = p.values;
      lessonLines += rows(p.values);
      const box = el("textarea", { spellcheck: "false" });
      box.value = p.values.join("\n");
      // The box is as tall as its text, wrapped lines included, so little of it hides below its edge.
      const fit = (): void => {
        box.rows = Math.min(MOST_ROWS, Math.max(2, rows(box.value.split("\n"))));
        // A narrow page wraps sooner than that count knows: grow until the text shows, up to the same cap.
        while (box.rows < MOST_ROWS && box.scrollHeight > box.clientHeight) box.rows += 1;
      };
      fit();
      fits.push(fit);
      const reset = el("button", { type: "button", class: "turbo-reset", text: "The lesson's own" });
      reset.hidden = true;
      const read = (): void => {
        fit();
        reset.hidden = box.value === p.values.join("\n");
        changed(p.key, p.whole ? textLines(box.value) : linesOf(box.value));
      };
      box.addEventListener("input", read);
      // Ctrl+Enter runs from the box, as a form's own field would.
      box.addEventListener("keydown", (e) => (e.ctrlKey || e.metaKey) && e.key === "Enter" && run.click());
      reset.addEventListener("click", () => {
        box.value = p.values.join("\n");
        read();
      });
      boxes.push(named(p.label, reset, box));
      const source = p.lessonSource ? block.closest("article.lesson")?.querySelector<HTMLTemplateElement>("template.lesson-markdown")?.content.textContent : null;
      if (source) {
        const load = el("button", { type: "button", class: "turbo-source", text: "Use this lesson’s Markdown" });
        load.addEventListener("click", () => {
          box.value = source;
          read();
        });
        boxes.push(load);
      }
    }
  }

  // A model picked for the reader is named in the command too.
  showCommand();
  if (!why.length && missing()) {
    run.disabled = true;
    status.textContent = missing();
  }

  stop.addEventListener("click", () => running?.abort());
  run.addEventListener("click", async () => {
    if (running || run.disabled) return;
    const submitted = revision;
    const mine = new AbortController();
    running = mine;
    open.add(mine);
    if (recipe.freshName) {
      if (used) resourceName = recipe.freshName();
      used = true;
      answer.replaceChildren();
      if (call.open) showCall();
    }
    const ctx = context(mine.signal);
    ctx.unconfirmed = (text) => answer.before(el("p", { class: "turbo-error", role: "alert", text }));
    if (ctx.source.kind === "live") ctx.inference = { attempts: 0, retries: 0, completed: 0 };
    run.disabled = true;
    stop.hidden = false;
    block.setAttribute("aria-busy", "true");
    const t0 = performance.now();
    const tick = setInterval(() => {
      if (submitted === revision) status.textContent = `Running, ${elapsed(performance.now() - t0)}`;
    }, 200);
    status.textContent = "Running";
    status.className = "turbo-status";
    let drew = false;
    try {
      await recipe.ready?.(settings(), ctx);
      if (submitted !== revision) return;
      if (recipe.watch && ctx.source.kind === "live") {
        // The block draws its call as it runs, and says itself how it ended.
        const request = recipe.request(settings(), ctx);
        ctx.started = true;
        const watching = recipe.watch(answer, request, settings(), ctx);
        // While it runs the buttons stay on the screen with it: the reader may want to press Stop.
        reveal(answer, run);
        const line = await watching;
        // Settings changed meanwhile: what was drawn is for a call nobody asked for any more.
        if (submitted !== revision) return void answer.replaceChildren();
        status.textContent = line;
        drew = true;
        return;
      }
      const { request, reply } = await once(recipe, settings(), ctx, block.dataset.turboName ?? "");
      if (submitted !== revision) return;
      if (mine.signal.aborted) {
        status.textContent = "Stopped.";
        return;
      }
      const ms = performance.now() - t0;
      const broken = drawn(() => recipe.draw(answer, reply, request, ctx));
      if (broken) {
        answer.replaceChildren();
        status.textContent = broken;
        status.className = "turbo-status turbo-error";
      } else {
        if (ctx.source.kind === "recorded") status.textContent = "A recorded answer: nothing was sent.";
        else status.textContent = ctx.inference?.attempts ? inferenceLine(ms, ctx.inference) : tripLine(ms, recipe.calls?.(request));
        drew = true;
      }
    } catch (e) {
      if (submitted !== revision) return;
      if (cancelled(e) || mine.signal.aborted) {
        status.textContent = "Stopped.";
      } else {
        const failed = failure(e);
        status.textContent = (ctx.started || ctx.inference?.attempts) && !(e instanceof ConnectError)
          ? `This run failed. ${e instanceof Error ? e.message : String(e)}`
          : failed.text;
        status.className = "turbo-status turbo-error";
        answer.replaceChildren(failed.status ? el("p", { class: "turbo-error" }, "The call failed with ", el("code", { text: failed.status })) : "");
      }
    } finally {
      clearInterval(tick);
      if (submitted === revision && !drew && ctx.inference?.attempts) {
        if (!status.classList.contains("turbo-error")) answer.replaceChildren();
        status.textContent += ` ${inferenceLine(performance.now() - t0, ctx.inference)}`;
      }
      open.delete(mine);
      running = null;
      run.disabled = missing() !== "";
      stop.hidden = true;
      block.removeAttribute("aria-busy");
      // A run may have learned what a part of its call is made of: an open panel shows it now.
      if (drew && call.open) showCall();
      // Once Stop is gone the controls are as tall as they stay, so the answer is where it stays.
      if (drew) reveal(answer);
    }
  });

  const off = why.length ? el("p", { class: "turbo-off", text: `Off: ${why[0]}` }) : null;
  // The same texts in the full tab: its fields are filled as a reload
  // fills them, from what the block holds when the link is followed.
  let onward: HTMLElement | null = null;
  // A page with no workbench beside it, such as an exported one, has no tab to open.
  const home = document.querySelector("a.manual-workbench")?.getAttribute("href");
  const to = why.length || !home ? undefined : recipe.tab?.(settings(), context(never));
  if (to) {
    const title = Object.keys(to.fields).length
      ? `Opens the workbench's ${to.label} tab with what this block holds, in place of what the tab held.`
      : `Opens the workbench's ${to.label} tab.`;
    const link = el("a", { href: `${home}#${to.tab}`, title, text: `Open in the ${to.label} tab` });
    const warning = el("span", { role: "alert" });
    const handover = (event: MouseEvent): void => {
      warning.textContent = "";
      for (const [id, value] of Object.entries(recipe.tab?.(settings(), context(never)).fields ?? {})) {
        remember(id, value);
        // Storage can be blocked or full. Only leave if the tab can read
        // the current text back, or it could open a previous document.
        if (recall(id) !== value) {
          event.preventDefault();
          warning.className = "turbo-error";
          warning.textContent = ` Your browser couldn't save this text. Copy it and paste it into the ${to.label} tab.`;
          return;
        }
      }
    };
    link.addEventListener("click", handover);
    // A middle click opens the tab beside the lesson and fires no click.
    link.addEventListener("auxclick", (event) => {
      if (event.button === 1) handover(event);
    });
    onward = el("p", { class: "turbo-open" }, link, warning);
  }
  const controls = el("div", { class: "turbo-controls" }, picks, run, stop, status);
  const lead = recipe.lead || lessonLines > LEAD_LINES;
  const live = el("div", { class: lead ? "turbo-live turbo-lead" : "turbo-live" }, lead ? [controls, ...boxes] : [...boxes, controls], off, answer, call, onward);
  block.querySelector(".turbo-live")?.remove();
  // The lesson's own words for the block stay above it while it is off;
  // a block that runs shows them in its boxes instead.
  const fallback = block.querySelector(".turbo-fallback");
  if (fallback) fallback.after(live);
  else block.prepend(live);
  block.dataset.turboLive = why.length ? "off" : "on";
  for (const fit of fits) fit();
}

/** The method a block calls, for a page that lists what it will send. */
export function methodOf(recipe: Recipe): string {
  return path(recipe.method).slice(1);
}
