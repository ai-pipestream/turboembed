// The three settings of `run widths` over its list: the question with or
// without the prompt in front, which token vectors are used, and how much
// of the vector is kept. A frame changes one of them, and the figure
// shows which.

import { el } from "../dom.js";
import { PLAN, type WidthDoc } from "../viz/widthstory.js";

/** How many tokens the picture has: enough to tell one from all. */
const TOKENS = 9;

export function widthStrip(doc: WidthDoc): { root: HTMLElement; show(frame: number): void } {
  const prefix = el("span", { class: "wd-prefix", text: doc.prefix.trimEnd() });
  const tokens = Array.from({ length: TOKENS }, () => el("i", {}));
  const pooling = el("b", {});
  const kept = el("b", {});
  const step = (title: string, value: HTMLElement | null, picture: HTMLElement): HTMLElement => el("div", { class: "wd-step" }, el("span", { class: "wd-title" }, title, value), picture);
  const steps = [
    step("What the model reads", null, el("p", { class: "wd-ask" }, prefix, " ", el("span", { text: doc.query }))),
    step("Token vectors used: ", pooling, el("span", { class: "wd-tokens", "aria-hidden": "true" }, tokens)),
    step("Numbers kept: ", kept, el("span", { class: "wd-keep", "aria-hidden": "true" }, el("i", {}))),
  ];
  const root = el("div", { class: "wd-strip" }, steps);
  return {
    root,
    show(frame) {
      const [plan, before] = [PLAN[frame], PLAN[frame - 1]];
      root.classList.toggle("wd-prompted", plan.prompt);
      prefix.hidden = !plan.prompt;
      tokens.forEach((t, i) => t.classList.toggle("on", plan.mean || i === 0));
      pooling.textContent = plan.mean ? "the average of all" : "the first, CLS";
      kept.textContent = `${plan.width} of 768`;
      root.style.setProperty("--kept", `${(100 * plan.width) / 768}%`);
      const changed = [plan.prompt !== before?.prompt, plan.mean !== before?.mean, plan.width !== before?.width];
      steps.forEach((s, i) => s.classList.toggle("wd-changed", before !== undefined && changed[i]));
    },
  };
}
