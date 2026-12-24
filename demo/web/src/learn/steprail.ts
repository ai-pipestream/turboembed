// The rail over a figure of normalization steps: a line with a stop for
// each view, in the order the steps made them, and over it the way back
// from the last view to the text as sent, where the story has one. A
// stop is a tab that shows its view. The rail is one stop of the Tab
// key, and the arrow keys go along it.

import { el } from "../dom.js";
import { tabKeys } from "./tabkeys.js";

/** One stop: the view's short name, a small note under it, and what it is in full. */
export interface Stop {
  name: string;
  note: string;
  title: string;
}

export interface StepRail {
  root: HTMLElement;
  /** Marks stop `at` as the one shown, or the way back. */
  show(at: number | "back"): void;
  /** Called with the stop the reader chose. */
  onStop(tell: (stop: number | "back") => void): void;
}

/** From this many stops on, a name that does not fit is cut short. */
const MANY = 7;

let rails = 0;

/** The rail of `stops`, which shows its views in the element with the id `panel`. `back` is the name of the way back. */
export function stepRail(stops: readonly Stop[], panel: HTMLElement, back?: { name: string; title: string }): StepRail {
  const id = `nz-rail-${++rails}`;
  const tab = (cls: string, key: string, title: string, ...inside: HTMLElement[]): HTMLButtonElement =>
    el("button", { type: "button", role: "tab", class: cls, id: `${id}-${key}`, "aria-controls": panel.id, title }, ...inside);
  const stopEls = stops.map((s, k) => tab("nz-stop", String(k), s.title, el("i", { class: "nz-node" }), el("span", { class: "nz-name", text: s.name }), el("span", { class: "nz-size", text: s.note })));
  const backEl = back ? tab("nz-home", "back", back.title, el("span", { class: "nz-name", text: back.name })) : null;
  const tabs: { el: HTMLButtonElement; stop: number | "back" }[] = [...stopEls.map((e, k) => ({ el: e, stop: k })), ...(backEl ? [{ el: backEl, stop: "back" as const }] : [])];
  const root = el(
    "div",
    { class: `nz-rail${backEl ? " nz-round" : ""}${stops.length >= MANY ? " nz-many" : ""}`, role: "tablist", "aria-label": "The views, in the order the steps made them", style: `--stops: ${stops.length}` },
    el("i", { class: "nz-track", "aria-hidden": "true" }, el("i", { class: "nz-done" })),
    backEl ? el("i", { class: "nz-loop", "aria-hidden": "true" }) : null,
    stopEls,
    backEl,
  );
  let tell: (stop: number | "back") => void = () => {};
  for (const t of tabs) t.el.addEventListener("click", () => tell(t.stop));
  tabKeys(root, tabs.map((t) => t.el), (k) => tell(tabs[k].stop));
  return {
    root,
    show(at) {
      const last = stops.length - 1;
      for (const t of tabs) {
        const own = t.stop === at;
        t.el.setAttribute("aria-selected", own ? "true" : "false");
        t.el.tabIndex = own ? 0 : -1;
        t.el.classList.toggle("past", at === "back" || (t.stop !== "back" && t.stop < at));
        if (own) panel.setAttribute("aria-labelledby", t.el.id);
      }
      // On the way back the first stop is where the text is again.
      stopEls[0].classList.toggle("again", at === "back");
      root.classList.toggle("back", at === "back");
      root.style.setProperty("--done", String(last > 0 ? (at === "back" ? 1 : at / last) : 0));
    },
    onStop(f) {
      tell = f;
    },
  };
}
