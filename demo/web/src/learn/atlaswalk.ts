// The figure of `run atlas`: the dots of the map, the line that joins
// them in reading order and the pair a frame is about
// (viz/atlasstory.ts has the frames). When the sections gather, each dot
// goes to the place the server gave its section on the same two axes.

import { el } from "../dom.js";
import { dotReads, dotRows, heading, sectionsOf, closest, walkStory, type AtlasDoc, type Dot } from "../viz/atlasstory.js";
import { labelSpots, nearest } from "../viz/labelspots.js";
import { scale } from "../viz/model.js";
import { n as px, s as svg } from "../viz/svg.js";
import { howOf, narrated } from "./narrated.js";
import { pictureWalk } from "./picturewalk.js";
import { rowWalk } from "./rowwalk.js";

let figures = 0;

/** The size of a dot, and how far from its middle a reader can point at it. */
const DOT = 6;
const HIT = 13;

export function atlasWalk(doc: AtlasDoc): HTMLElement {
  const frames = walkStory(doc);
  const groups = sectionsOf(doc);
  const id = `aw-${++figures}`;
  const narrow = matchMedia("(max-width: 40rem)").matches;
  const [W, H, pad] = narrow ? [330, 330, 34] : [660, 380, 46];
  const every = [...doc.chunks, ...(groups.length ? doc.sections!.dots : [])];
  const sx = scale(Math.min(...every.map((d) => d.x)), Math.max(...every.map((d) => d.x)), pad, W - pad);
  const sy = scale(Math.min(...every.map((d) => d.y)), Math.max(...every.map((d) => d.y)), H - pad, pad);
  const place = (d: Dot): [number, number] => [sx(d.x), sy(d.y)];
  const at = doc.chunks.map(place);
  const of = doc.chunks.map((_, i) => groups.findIndex((g) => g.includes(i)));
  const homes = groups.length ? doc.sections!.dots.map(place) : [];
  const hue = (s: number): string => `--hue: var(--hue-${Math.max(0, s) % 6})`;
  const label = labelSpots(at, at.map((_, i) => [9 * String(i + 1).length, 13]), DOT, [W, H]);

  const steps = at.slice(1).map(([x, y], i) => svg("line", { class: "aw-step", x1: px(at[i][0]), y1: px(at[i][1]), x2: px(x), y2: px(y), pathLength: 1 }));
  const bridge = svg("line", { class: "aw-pair" });
  const dots = at.map(([x, y], i) => {
    const g = svg("g", { class: "aw-dot", "data-dot": i, style: hue(of[i]) }, svg("circle", { class: "aw-hit", r: HIT }), svg("circle", { class: "aw-mark", r: DOT }), svg("text", { x: px(label[i][0]), y: px(label[i][1] + 5) }, String(i + 1)));
    g.style.transform = `translate(${px(x)}px, ${px(y)}px)`;
    return g;
  });
  const names = homes.map(([x, y], s) =>
    svg("g", { class: "aw-section", style: hue(s) }, svg("circle", { cx: px(x), cy: px(y), r: 11 }), svg("text", { x: px(x + (x > W / 2 ? -18 : 18)), y: px(y + 5), class: x > W / 2 ? "aw-left" : "aw-right" }, heading(doc, s).replaceAll(/[“”]/g, ""))),
  );
  const picture = svg("svg", { class: "aw-map", viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" }, ...steps, bridge, ...dots, ...names);
  const root = el("div", { class: "aw-frame", tabindex: "0", role: "group", "aria-label": "The map. The arrow keys go from chunk to chunk in reading order." }, picture);

  const heads = ["chunk", "begins", "closest", "cosine"];
  const lines = dotRows(doc).map((c) => el("tr", {}, c.map((text, k) => (k ? el("td", { class: k > 1 ? "num" : undefined, text }) : el("th", { scope: "row", text })))));
  const table = el("table", { class: "turbo-matrix vt-table rk-table", "aria-labelledby": id }, el("thead", {}, el("tr", {}, heads.map((text) => el("th", { scope: "col", text })))), el("tbody", {}, lines));
  const box = el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "Each chunk with the one closest to it" }, table);

  const join = (pair: readonly [number, number] | null): void => {
    bridge.classList.toggle("on", pair !== null);
    if (!pair) return;
    const [[x1, y1], [x2, y2]] = pair.map((i) => at[i]);
    for (const [k, v] of Object.entries({ x1, y1, x2, y2 })) bridge.setAttribute(k, px(v));
  };
  const told = narrated<number>(
    {
      frames,
      frameMs: 5200,
      moveMs: 1100,
      label: "The chunks in reading order, section by section",
      idle: "Point at a dot or a row of the table to read the chunk.",
      readings: doc.chunks.map((_, i) => dotReads(doc, i)),
      reads: (i) => dotReads(doc, i),
      show(k) {
        const f = frames[k];
        steps.forEach((step, i) => step.classList.toggle("on", i + 1 < f.reached && !f.gathered));
        dots.forEach((dot, i) => {
          const [x, y] = f.gathered && of[i] >= 0 ? homes[of[i]] : at[i];
          dot.style.transform = `translate(${px(x)}px, ${px(y)}px)`;
          dot.classList.toggle("aw-later", k > 0 && i >= f.reached);
          dot.classList.toggle("aw-past", f.section !== null && of[i] !== f.section && !f.pair?.includes(i));
          dot.classList.toggle("aw-gone", f.gathered);
        });
        names.forEach((name) => name.classList.toggle("on", f.gathered));
      },
      light(i, k) {
        dots.forEach((dot, d) => dot.classList.toggle("lit", d === i));
        lines.forEach((tr, d) => tr.classList.toggle("lit", d === i));
        join(frames[k].gathered ? null : i === null ? frames[k].pair : [i, closest(doc, i).at]);
      },
    },
    matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  const last = dots.length - 1;
  // Dots that are close lie over each other, so the nearest one is read and not the one on top.
  const under = (e: Event): number | null => {
    const hit = (e.target as Element | null)?.closest?.("[data-dot]");
    if (!hit) return null;
    // A number is beside its own dot and may be nearer to another.
    if ((e.target as Element).localName === "text") return Number(hit.getAttribute("data-dot"));
    const { clientX, clientY } = e as MouseEvent;
    const middles = dots.map((dot): [number, number] => {
      const { left, top, width, height } = dot.querySelector(".aw-mark")!.getBoundingClientRect();
      return [left + width / 2, top + height / 2];
    });
    const wide = dots[0].querySelector(".aw-hit")!.getBoundingClientRect().width / 2;
    return nearest(middles, [clientX, clientY], wide) ?? Number(hit.getAttribute("data-dot"));
  };
  pictureWalk<number>(root, under, (from, key) => {
    if (key === "Escape") return from === null ? undefined : null;
    const go: Record<string, number> = { ArrowRight: from === null ? 0 : Math.min(last, from + 1), ArrowLeft: from === null ? 0 : Math.max(0, from - 1), Home: 0, End: last };
    return go[key];
  }, (i, by) => told.point(i, howOf(by)));
  rowWalk(box, lines, (i, by) => told.point(i, howOf(by)));
  return el("div", { class: "rc-figure atlas-walk" }, el("div", { class: "turbo-stage rk-stage" }, told.says, root, told.clock, told.line), el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id, text: "Each chunk with the one closest to it" }), box));
}
