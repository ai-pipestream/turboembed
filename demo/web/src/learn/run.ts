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
import { commandOf, linesOf, path, settingsOf, type Context, type Recipe, type Settings } from "./contract.js";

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
if (typeof addEventListener === "function") addEventListener("pagehide", () => open.forEach((c) => c.abort()));

/** How the round trip is reported, so nobody reads it as the server's own time. */
export function tripLine(ms: number): string {
  // Under a second, tenths of a second would read "0.0 s".
  const took = Math.round(ms) < 1000 ? `${Math.max(1, Math.round(ms))} ms` : elapsed(ms);
  return `Answered in ${took}, measured in this browser: the round trip through the workbench.`;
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
  const reply: Message = source.kind === "live" ? await recipe.call(request, ctx) : fromBinary(recipe.method.output, await source.bytes(name));
  return { request, reply };
}

/** Brings the run block `block` to life with `recipe`. */
export function mount(block: HTMLElement, recipe: Recipe, page: Page): void {
  const chosen: Record<string, string[]> = {};
  const settings = (): Settings => settingsOf(block.attributes, chosen);
  const context = (signal: AbortSignal): Context => ({ ...page.context, signal });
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
  const showCall = (): void => {
    const why = shown(() => body.replaceChildren(callPanel(recipe.method, recipe.request(settings(), context(never)))));
    if (why) body.replaceChildren(el("p", { text: why }));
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
  const empty = (): boolean => lineKeys.some((k) => !settings().all(k).length);
  let running: AbortController | null = null;
  let revision = 0;
  const changed = (key: string, values: string[]): void => {
    chosen[key] = values;
    showCommand();
    if (call.open) showCall();
    // A recorded response or an already resolved call can still arrive
    // after abort. Only the current inputs may update the result.
    revision++;
    running?.abort();
    // The answer shown was for other settings: it goes, and the status says so.
    answer.replaceChildren();
    run.disabled = running !== null || empty();
    status.className = "turbo-status";
    status.textContent = empty() ? "Write at least one line to run." : "Changed. Press Run.";
  };

  // What the reader may change. A block that is off keeps the lesson's own words.
  const picks: HTMLElement[] = [];
  const boxes: HTMLElement[] = [];
  for (const p of why.length ? [] : recipe.picks(settings(), context(never))) {
    if (p.kind === "choice") {
      if (p.options.length < 2) continue;
      const select = el("select", {}, p.options.map((o) => el("option", { value: o.value, text: o.label })));
      chosen[p.key] = [p.options[0].value];
      select.addEventListener("change", () => changed(p.key, [select.value]));
      picks.push(el("label", { class: "turbo-pick" }, `${p.label} `, select));
    } else {
      lineKeys.push(p.key);
      const box = el("textarea", { spellcheck: "false" });
      box.value = p.values.join("\n");
      // The box is as tall as its lines, so no text hides above its edge.
      const fit = (): void => void (box.rows = Math.min(12, Math.max(2, box.value.split("\n").length)));
      fit();
      const reset = el("button", { type: "button", class: "turbo-reset", text: "The lesson's own" });
      reset.hidden = true;
      const read = (): void => {
        fit();
        reset.hidden = box.value === p.values.join("\n");
        changed(p.key, linesOf(box.value));
      };
      box.addEventListener("input", read);
      // Ctrl+Enter runs from the box, as a form's own field would.
      box.addEventListener("keydown", (e) => (e.ctrlKey || e.metaKey) && e.key === "Enter" && run.click());
      reset.addEventListener("click", () => {
        box.value = p.values.join("\n");
        read();
      });
      boxes.push(el("label", { class: "turbo-lines" }, el("span", {}, p.label, " ", reset), box));
    }
  }

  // A model picked for the reader is named in the command too.
  showCommand();

  stop.addEventListener("click", () => running?.abort());
  run.addEventListener("click", async () => {
    if (running || run.disabled) return;
    const submitted = revision;
    const mine = new AbortController();
    running = mine;
    open.add(mine);
    const ctx = context(mine.signal);
    run.disabled = true;
    stop.hidden = false;
    block.setAttribute("aria-busy", "true");
    const t0 = performance.now();
    const tick = setInterval(() => {
      if (submitted === revision) status.textContent = `Running, ${elapsed(performance.now() - t0)}`;
    }, 200);
    status.textContent = "Running";
    status.className = "turbo-status";
    try {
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
        status.textContent = ctx.source.kind === "live" ? tripLine(ms) : "A recorded answer: nothing was sent.";
      }
    } catch (e) {
      if (submitted !== revision) return;
      if (cancelled(e) || mine.signal.aborted) {
        status.textContent = "Stopped.";
      } else {
        const failed = failure(e);
        status.textContent = failed.text;
        status.className = "turbo-status turbo-error";
        answer.replaceChildren(failed.status ? el("p", { class: "turbo-error" }, "The call failed with ", el("code", { text: failed.status })) : "");
      }
    } finally {
      clearInterval(tick);
      open.delete(mine);
      running = null;
      run.disabled = empty();
      stop.hidden = true;
      block.removeAttribute("aria-busy");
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
    const link = el("a", { href: `${home}#${to.tab}`, title: `Opens the workbench's ${to.label} tab with what this block holds, in place of what the tab held.`, text: `Open in the ${to.label} tab` });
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
  const live = el("div", { class: "turbo-live" }, boxes, el("div", { class: "turbo-controls" }, picks, run, stop, status), off, answer, call, onward);
  block.querySelector(".turbo-live")?.remove();
  // The lesson's own words for the block stay above it while it is off;
  // a block that runs shows them in its boxes instead.
  const fallback = block.querySelector(".turbo-fallback");
  if (fallback) fallback.after(live);
  else block.prepend(live);
  block.dataset.turboLive = why.length ? "off" : "on";
}

/** The method a block calls, for a page that lists what it will send. */
export function methodOf(recipe: Recipe): string {
  return path(recipe.method).slice(1);
}
