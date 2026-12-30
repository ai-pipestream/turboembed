// The top of `run models` once Run has answered: the sample as text,
// with a number before each sentence and every place, date and amount of
// money underlined with its kind written under it, and the card "Built
// into the server" with the same things as a table. A mark and its item
// in the table light each other: with a pointer, with a finger (which
// takes the mark within 16 px of it and holds it) and with the arrow
// keys. What is found and every word of it come from viz/modelfinds.ts.

import { el } from "../dom.js";
import { BUILT_IN, BUILT_IN_WHAT, FOUND_NAME, NONE, SAMPLE_NAME, markReads, piecesOf, rowSays, rowsOf, type Found, type RowKind } from "../viz/modelfinds.js";
import { chipParts, named } from "./modelparts.js";
import { pointIn } from "./pointing.js";

/** How long after one kind's marks and row the next kind's come in. */
const APART_MS = 350;

/** How far from a mark a press may land and still take it, in CSS pixels. */
const REACH = 16;

/** The kinds in the order they come in. */
const ORDER: readonly RowKind[] = ["sentence", "place", "date", "money"];

export interface SampleView {
  /** The sample as text. */
  text: HTMLElement;
  /** The card "Built into the server". */
  card: HTMLElement;
  /** Brings the marks and the rows in, one kind after another, each with its sentence for the reading line. Ends when the last is in, or when `signal` is aborted. */
  play(say: (text: string) => void, signal: AbortSignal): Promise<void>;
}

/** Draws the sample and its card, with every mark and row still to come in. */
export function drawSample(found: Found): SampleView {
  /** Everything that lights for a mark, by the mark's index; the count of the sentences, which has no index, is at -1. */
  const spots = new Map<number, HTMLElement[]>();
  const spot = <T extends HTMLElement>(e: T, mark: number | null): T => {
    const k = mark ?? -1;
    e.dataset.m = String(k);
    spots.set(k, [...(spots.get(k) ?? []), e]);
    return e;
  };

  // The text, cut where a sentence or a mark starts or ends.
  const text = el("p", { class: "ms-text", tabindex: "0", role: "group", "aria-label": SAMPLE_NAME });
  for (const piece of piecesOf(found)) {
    if (piece.sentence !== null) text.append(spot(el("span", { class: "ms-no", "data-in": "sentence", text: String(piece.sentence) }), null));
    let inner: (string | HTMLElement)[] = [piece.text];
    if (piece.starts.length) {
      // The kind is written under the mark's first word, which stays on one line, so a mark that wraps keeps it.
      const cut = (piece.text + " ").indexOf(" ");
      const kinds = [...new Set(piece.starts.map((k) => found.marks[k].kind))].join(" and ");
      inner = [el("span", { class: "ms-first" }, piece.text.slice(0, cut), el("span", { class: "ms-kind", text: kinds })), piece.text.slice(cut)];
    }
    for (const k of [...piece.marks].reverse()) inner = [spot(el("span", { class: "ms-spot", "data-in": found.marks[k].kind }, inner), k)];
    text.append(...inner);
  }

  // The card: one row a kind, each with what was found or that nothing was.
  const rows = rowsOf(found);
  const walk: number[] = [];
  const table = el(
    "table",
    { class: "ms-found" },
    el(
      "tbody",
      {},
      rows.map((r) =>
        el(
          "tr",
          { "data-in": r.kind },
          el("th", { scope: "row", text: r.label }),
          el(
            "td",
            {},
            r.items.length
              ? r.items.map((item, i) => {
                  walk.push(item.mark ?? -1);
                  return [spot(el("span", { class: "ms-find", text: item.text }), item.mark), i < r.items.length - 1 ? ", " : null];
                })
              : NONE,
          ),
        ),
      ),
    ),
  );
  const title = named(el("h3", { class: "ms-title", text: BUILT_IN }));
  const box = el("div", { class: "ms-found-box", tabindex: "0", role: "group", "aria-label": FOUND_NAME }, table);
  const read = el("p", { class: "ms-sr", role: "status" });
  const card = el(
    "article",
    { class: "ms-card ms-built", "data-state": "ready", "aria-labelledby": title.id },
    el("div", { class: "ms-head" }, title, el("span", { class: "ms-state", "data-state": "ready" }, chipParts("ready"))),
    el("p", { class: "ms-what", text: BUILT_IN_WHAT }),
    box,
    read,
  );

  // Pointing: what the pointer is over wins while it is there, and what a key or a press chose holds.
  let held: number | null = null;
  let over: number | null = null;
  let shown: number | null = null;
  const light = (): void => {
    const next = over ?? held;
    if (next === shown) return;
    if (shown !== null) for (const e of spots.get(shown) ?? []) e.classList.remove("lit");
    if (next !== null) for (const e of spots.get(next) ?? []) e.classList.add("lit");
    shown = next;
  };
  const hold = (k: number | null): void => {
    held = k;
    light();
    read.textContent = k === null ? "" : markReads(found, k < 0 ? null : k);
  };
  const at = (e: MouseEvent): number | null => {
    const hit = e.target instanceof Element ? e.target.closest<HTMLElement>("[data-m]") : null;
    if (hit) return Number(hit.dataset.m);
    // A finger is wider than a mark: the nearest one within reach is taken.
    let best: number | null = null;
    let near = REACH;
    for (const [k, all] of spots) {
      for (const r of all.filter((x) => (e.currentTarget as HTMLElement).contains(x)).flatMap((x) => [...x.getClientRects()])) {
        const away = Math.hypot(Math.max(r.left - e.clientX, 0, e.clientX - r.right), Math.max(r.top - e.clientY, 0, e.clientY - r.bottom));
        if (away <= near) [best, near] = [k, away];
      }
    }
    return best;
  };
  const inText = [-1, ...found.marks.keys()].filter((k) => spots.has(k));
  for (const [area, order] of [[text, inText], [box, walk]] as const) {
    const hover = (hit: HTMLElement | null | undefined): void => {
      over = hit ? Number(hit.dataset.m) : null;
      light();
    };
    pointIn(area, (e) => hover((e.target as Element | null)?.closest?.<HTMLElement>("[data-m]")), () => hover(null), null);
    area.addEventListener("click", (e) => hold(at(e)));
    area.addEventListener("blur", () => hold(null));
    area.addEventListener("keydown", (e) => {
      if (!order.length) return;
      const now = held === null ? -1 : order.indexOf(held);
      const to: Record<string, number> = { ArrowRight: now + 1, ArrowDown: now + 1, ArrowLeft: Math.max(0, now - 1), ArrowUp: Math.max(0, now - 1), Home: 0, End: order.length - 1 };
      if (e.key === "Escape" && held !== null) hold(null);
      else if (Object.hasOwn(to, e.key)) hold(order[Math.min(order.length - 1, to[e.key])]);
      else return;
      e.preventDefault();
    });
  }

  const reveal = (kind: RowKind): void => {
    for (const root of [text, card]) for (const e of root.querySelectorAll<HTMLElement>(`[data-in="${kind}"]`)) e.classList.add("in");
  };
  return {
    text,
    card,
    async play(say, signal) {
      const lines = rowSays(found);
      if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
        ORDER.forEach(reveal);
        return say(lines[lines.length - 1]);
      }
      for (const [i, kind] of ORDER.entries()) {
        if (i) await new Promise((done) => setTimeout(done, APART_MS));
        if (signal.aborted) return;
        reveal(kind);
        say(lines[i]);
      }
    },
  };
}
