// The picture of `run parse`: the words of a sentence, an arc from every
// word's head to the word with the name of its relation on it, and then
// the same words hanging from the root as a tree.
//
// The arcs of near words are drawn first, then the far ones, over them.
// Then the root goes up and takes the sentence with it: an arc becomes
// the branch that its word hangs on, and every word stays where it is
// along the sentence. Where everything stands is computed
// (viz/deplayout.ts) from the widths that the words have on the page.
//
// The picture is one stop of the Tab key: two arrow keys walk the words,
// and the other two go to a word's head and to the words under it.

import { el } from "../dom.js";
import { between, climbed, columnOf, phraseBox, rowOf, type Box, type Curve, type Layout, type Point, type Widths } from "../viz/deplayout.js";
import type { Frame, Marked, Stage } from "../viz/depstory.js";
import { depths, keyFrom, subtree, type Parse } from "../viz/deptree.js";
import { n as px, s as svg } from "../viz/svg.js";
import { pictureWalk } from "./picturewalk.js";
import type { By } from "./rowwalk.js";
import { move, type Move } from "./tween.js";
import { wordMoves } from "./wordmoves.js";

export interface TreePicture {
  root: HTMLElement;
  /** Shows a frame; the move into it takes `ms`. */
  show(frame: Frame, ms: number): void;
  /** Lights word `at` with its head and the words under it, or nothing. */
  light(at: number | null): void;
  /** Called when the sentence, in a row at first, turns to a column and back: whether it is in a row now. */
  onTurn(tell: (row: boolean) => void): void;
  /** Called with the word the reader points at or walks to, or null. */
  onPoint(tell: (at: number | null, by: By) => void): void;
}

const ORDER: readonly Stage[] = ["words", "near", "far", "root", "tree", "phrases"];

/** How far a word that is pulled up is, `t` of its way: a little past its place, back, and there. */
const pulled = (t: number): number => (t <= 0 ? 0 : t >= 1 ? 1 : 1 - Math.cos(t * Math.PI * 1.5) * Math.exp(-4 * t));

const LABEL = {
  row: "The words and their arcs. Left and Right walk the words, Up goes to a word's head and Down to the first word under it.",
  column: "The words and their arcs. Up and Down walk the words, Left goes to a word's head and Right to the first word under it.",
};

export function treePicture(parse: Parse): TreePicture {
  const { words } = parse;
  const tagged = words.some((w) => w.tag !== "");
  const deep = depths(words);
  const kind = (i: number): Stage => (words[i].head === null ? "root" : Math.abs(i - (words[i].head as number)) === 1 ? "near" : "far");

  const nodes = words.map((w, i) => el("span", { class: `dp-word${w.head === null ? " dp-top" : ""}`, "data-word": String(i) }, el("span", { class: "dp-name", text: w.written }), tagged ? el("i", { class: "dp-tag", text: w.tag.toLowerCase() }) : null));
  const labels = words.map((w, i) => el("span", { class: `dp-label dp-${kind(i)}`, "data-word": String(i), text: w.relation }));
  const lines = words.map(() => svg("path", { class: "dp-line", pathLength: 1 }));
  const tips = words.map(() => svg("path", { class: "dp-tip" }));
  const arcs = words.map((_, i) => svg("g", { class: `dp-arc dp-${kind(i)}` }, lines[i], tips[i]));
  const drawn = svg("svg", { class: "dp-lines", "aria-hidden": "true" }, ...arcs);
  const boxes = el("div", { class: "dp-boxes" });
  const under = el("div", { class: "dp-box dp-under" });
  // For a screen reader the words are in the reading line and the table.
  const field = el("div", { class: "dp-field", "aria-hidden": "true" }, under, boxes, drawn, nodes, labels);
  const root = el("div", { class: "dp-picture", tabindex: "0", role: "group", "aria-label": LABEL.row }, field);

  let layout: Layout | null = null;
  let widths: Widths = { words: [], labels: [] };
  /** How much of the lift is done: 0 for the sentence in a line, 1 for the tree. */
  let lift = 0;
  let frame: Frame = { stage: "words", says: [], marked: [] };
  let at: number | null = null;
  let tell: (at: number | null, by: By) => void = () => {};
  let turn: (row: boolean) => void = () => {};
  let lifting: Move | null = null;
  /** Whether the words are on their way up now. */
  let rises = false;
  const moves = wordMoves();

  const put = (what: HTMLElement, a: Point, b: Point, share: number): void => void (what.style.transform = `translate(${px(a.x + (b.x - a.x) * share)}px, ${px(a.y + (b.y - a.y) * share)}px)`);
  const pathOf = ([a, b, c, d]: Curve): string => `M${px(a.x)} ${px(a.y)}C${px(b.x)} ${px(b.y)} ${px(c.x)} ${px(c.y)} ${px(d.x)} ${px(d.y)}`;

  /** Puts everything where it is with `lift` of the way to the tree done. */
  const pose = (): void => {
    if (!layout) return;
    const { row, line, tree } = layout;
    const share = climbed(deep, lift).map(pulled);
    words.forEach((w, i) => {
      put(nodes[i], line.words[i], tree.words[i], share[i]);
      put(labels[i], line.labels[i], tree.labels[i], share[i]);
      // A label is out of sight while it is halfway, where other words pass.
      labels[i].style.opacity = px(Math.min(1, Math.abs(1 - 2 * share[i]) ** 2));
      const curve = between(line.arcs[i], tree.arcs[i], w.head === null ? share[i] : share[w.head], share[i]);
      lines[i].setAttribute("d", pathOf(curve));
      const { x, y } = curve[3];
      tips[i].setAttribute("d", row ? `M${px(x - 3.5)} ${px(y - 6)}h7l-3.5 6.5z` : `M${px(x - 6)} ${px(y - 3.5)}v7l6.5 -3.5z`);
    });
  };

  const frameBox = (box: Box | null, what: HTMLElement): void => {
    what.hidden = box === null;
    if (box) what.style.cssText = `left: ${px(box.x)}px; top: ${px(box.y)}px; width: ${px(box.width)}px; height: ${px(box.height)}px`;
  };
  const boxOf = (head: number): Box | null => layout && phraseBox(words, widths, layout, lift < 1 ? "line" : "tree", head, tagged);

  const mark = (): void => {
    const its = at === null ? [] : subtree(words, at);
    const head = at === null ? null : words[at].head;
    root.classList.toggle("dp-lit", at !== null);
    words.forEach((_, i) => {
      const role = frame.marked.find((m) => subtree(words, m.head).includes(i))?.role;
      for (const part of [nodes[i], labels[i], arcs[i]]) {
        part.classList.toggle("main", i === at);
        part.classList.toggle("in", its.includes(i));
        part.classList.toggle("head", i === head);
        if (role) part.setAttribute("data-role", role);
        else part.removeAttribute("data-role");
      }
    });
    frameBox(at !== null && its.length > 1 && !rises ? boxOf(at) : null, under);
    // Round a phrase that the frame has a box round already, the outline goes outside that box.
    under.classList.toggle("dp-around", frame.marked.some((m) => m.head === at));
  };

  /** Puts a box round each phrase that the frame marks. */
  const frameAll = (): void =>
    boxes.replaceChildren(
      ...frame.marked.map(({ head, role }: Marked) => {
        const box = el("div", { class: "dp-box", "data-role": role }, el("i", { text: role }));
        frameBox(boxOf(head), box);
        return box;
      }),
    );

  /** Reads the widths off the page and finds everything its place. */
  const place = (): void => {
    const room = field.clientWidth;
    if (!room) return;
    const wide = (all: readonly HTMLElement[]): number[] => all.map((e) => e.offsetWidth);
    const measure = (close: boolean): Widths => {
      root.classList.toggle("dp-close", close);
      return (widths = { words: wide(nodes), labels: wide(labels) });
    };
    const was = layout?.row ?? true;
    // A long sentence is set smaller before it is turned.
    layout = rowOf(words, measure(false), room, tagged) ?? rowOf(words, measure(true), room, tagged, true) ?? columnOf(words, measure(false), room, tagged);
    field.style.height = `${px(layout.height)}px`;
    root.classList.toggle("dp-column", !layout.row);
    root.setAttribute("aria-label", layout.row ? LABEL.row : LABEL.column);
    pose();
    mark();
    frameAll();
    if (layout.row !== was) turn(layout.row);
  };
  new ResizeObserver(place).observe(field);

  /** The arcs of `stage` are drawn one after another, each from the head to its word, which lights up as the arrow gets there. */
  const draw = (stage: Stage, ms: number): void => {
    const its = words.flatMap((w, i) => (kind(i) === stage ? [{ i, far: w.head === null ? 0 : Math.abs(w.head - i) }] : []));
    its.sort((a, b) => a.far - b.far || a.i - b.i);
    const long = ms * 0.45;
    its.forEach(({ i }, k) => {
      const delay = ((ms - long) * k) / Math.max(1, its.length - 1);
      moves.animate(lines[i], [{ strokeDasharray: "1 1", strokeDashoffset: 1 }, { strokeDasharray: "1 1", strokeDashoffset: 0 }], { delay, duration: long, easing: "ease-in-out" });
      moves.animate(tips[i], [{ opacity: 0 }, { opacity: 0, offset: 0.85 }, { opacity: 1 }], { delay, duration: long });
      moves.animate(nodes[i].firstElementChild as Element, [{ backgroundColor: "transparent" }, { backgroundColor: "transparent", offset: 0.62 }, { backgroundColor: "color-mix(in srgb, var(--hue-4) 45%, transparent)", offset: 0.76 }, { backgroundColor: "transparent" }], { delay, duration: long * 1.3 });
      moves.animate(labels[i], [{ opacity: 0 }, { opacity: 0, offset: 0.45 }, { opacity: 1 }], { delay, duration: long });
    });
  };

  /** The boxes open from the words that their phrases hang from. */
  const open = (ms: number): void => {
    [...boxes.children].forEach((box, k) => {
      const delay = (ms * 0.4 * k) / Math.max(1, boxes.children.length - 1);
      moves.animate(box, [{ opacity: 0, clipPath: "inset(0 0 100% 0)" }, { opacity: 1, clipPath: "inset(0 0 0% 0)" }], { delay, duration: ms * 0.6, easing: "ease-out" });
    });
  };

  const wordAt = (e: Event): number | null => {
    const node = (e.target as Element | null)?.closest?.("[data-word]");
    return node && root.contains(node) ? Number(node.getAttribute("data-word")) : null;
  };
  pictureWalk(root, wordAt, (from, key) => keyFrom(words, from, key, layout?.row ?? true), (to, by) => tell(to, by));

  return {
    root,
    show(to, ms) {
      moves.stop();
      lifting?.stop();
      frame = to;
      lift = ORDER.indexOf(to.stage) >= ORDER.indexOf("tree") ? 1 : 0;
      root.classList.toggle("dp-still", !(ms > 0));
      root.dataset.stage = to.stage;
      root.dataset.past = ORDER.slice(0, ORDER.indexOf(to.stage) + 1).join(" ");
      rises = ms > 0 && to.stage === "tree";
      mark();
      frameAll();
      if (rises) {
        const up = (share: number): void => {
          lift = share;
          pose();
        };
        const there = (): void => {
          rises = false;
          mark();
        };
        lifting = move(ms, up, () => field.isConnected, there);
        return;
      }
      pose();
      if (!(ms > 0)) return;
      if (to.stage === "phrases") open(ms);
      else draw(to.stage, ms);
    },
    light(to) {
      if (to === at) return;
      at = to;
      mark();
    },
    onTurn(f) {
      turn = f;
    },
    onPoint(f) {
      tell = f;
    },
  };
}
