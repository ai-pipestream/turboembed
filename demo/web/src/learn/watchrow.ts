// The picture of `run tiers`: the two sentences on a card, and a pocket
// watch on a chain under it for each vector. The first copy's vector is
// twelve o'clock, and the minute hand of every other watch is as many
// degrees after twelve as its vector is away from that one.
//
// Every watch is in its place from the start, so nothing under the
// picture moves. The picture is one stop of the Tab key: Left and Right
// walk the watches.

import { el } from "../dom.js";
import { differs, watchesOf, type Focus, type Frame, type TierDoc } from "../viz/tierstory.js";
import { degreesOf, onTheWay, SECONDS_PER_DEGREE } from "../viz/watch.js";
import { pictureWalk } from "./picturewalk.js";
import type { By } from "./rowwalk.js";
import { move, type Move } from "./tween.js";
import { TOP, watch } from "./watch.js";
import { wordMoves } from "./wordmoves.js";

export interface WatchRow {
  root: HTMLElement;
  /** Shows a frame; the move into it takes `ms`. */
  show(frame: Frame, ms: number): void;
  /** Lights the watch of a line, or of the frame with null. */
  light(focus: Focus | null): void;
  /** Called with what the reader points at or walks to, or null. */
  onPoint(tell: (focus: Focus | null, by: By) => void): void;
}

/** The share of a move in which the light comes down the chain. The hands go in the rest. */
const DOWN = 0.2;

/** A swing that dies away, from `far` degrees. */
const swinging = (far: number): Keyframe[] => [0, 1, -0.72, 0.5, -0.32, 0.18, -0.08, 0].map((share) => ({ transform: `rotate(${(share * far).toFixed(2)}deg)` }));

/** A sentence with the words in which it differs from the other one marked. */
function marked(text: string, { start, end }: { start: number; end: number }): (Node | string)[] {
  return [text.slice(0, start), ...(end > start ? [el("mark", { class: "tw-other", text: text.slice(start, end) })] : []), text.slice(end)];
}

export function watchRow(doc: TierDoc): WatchRow {
  const watches = watchesOf(doc);
  const last = watches.length - 1;
  const places = differs(...doc.texts);
  const lines = doc.texts.map((text, i) => el("p", { class: "tw-line" }, el("b", { class: "tw-no", text: String(i + 1) }), el("span", { dir: "auto" }, marked(text, places[i]))));
  const card = el("div", { class: "tw-card" }, lines);

  const all = watches.map(({ copy, second }, i) => {
    const own = watch();
    const { name, on, type } = doc.copies[copy];
    const read = el("b", { class: "tw-read" });
    const label = el("span", { class: "tw-label" }, read, el("code", { class: "tw-name", text: name }), el("span", { class: "tw-runs", text: second ? "sentence 2" : `${on}, ${type}` }));
    // The colour is the copy's, and the second sentence has one of its own.
    const root = el("div", { class: "tw-one", "data-watch": String(i), "data-hue": second ? "other" : String(copy) }, own.root, label);
    return { own, label, read, root, degrees: watches[i].apart.degrees };
  });
  const root = el("div", { class: "tw-picture", tabindex: "0", role: "group", "aria-label": "A watch for each vector. Left and Right walk the watches." }, el("div", { class: "tw-field", "aria-hidden": "true" }, card, el("div", { class: "tw-row", "data-count": String(all.length) }, all.map((w) => w.root))));

  let frame: Frame | null = null;
  let focus: Focus | null = null;
  let tell: (focus: Focus | null, by: By) => void = () => {};
  let going: Move[] = [];
  const moves = wordMoves();

  /** Puts the hands of watch `i` at `seconds` after twelve, and the angle under it. */
  const put = (i: number, seconds: number): void => {
    all[i].own.set(seconds);
    all[i].read.textContent = degreesOf(seconds / SECONDS_PER_DEGREE);
  };

  const light = (): void => {
    const on = focus === null ? (frame?.on ?? []) : [focus.second ? last : focus.copy];
    root.classList.toggle("tw-lit", on.length < all.length);
    all.forEach((w, i) => w.root.classList.toggle("lit", on.includes(i)));
  };

  /** The light of a vector comes down the chain from `from` on, the angle shows under the watch, and the hands go to their place. */
  const arrive = (i: number, ms: number, from: number): void => {
    const { own, read, degrees } = all[i];
    const down = ms * DOWN;
    const crown = `translateY(${TOP - 96}px)`;
    moves.animate(own.spark, [{ transform: "none", opacity: 0, easing: "ease-in" }, { opacity: 1, offset: 0.2 }, { transform: crown, opacity: 1, offset: 0.85 }, { transform: crown, opacity: 0 }], { duration: down / 0.85, delay: from });
    moves.animate(own.ring, [{ opacity: 0.95, transform: "scale(0.97)" }, { opacity: 0, transform: "scale(1.06)" }], { duration: 620, delay: from + down * 0.95, easing: "ease-out", fill: "none" });
    moves.animate(read, [{ opacity: 0 }, { opacity: 1 }], { duration: 160, delay: from + down * 0.95 });
    if (i === 0) return;
    const seconds = degrees * SECONDS_PER_DEGREE;
    const start = (from + down) / ms;
    going.push(move(ms, (share) => put(i, onTheWay(seconds, (share - start) / (1 - start))), () => root.isConnected));
  };

  const show = (next: Frame, ms: number): void => {
    moves.stop();
    going.forEach((g) => g.stop());
    going = [];
    const before = frame;
    frame = next;
    const second = next.set > last;
    const comes = ms > 0 && second && (before?.set ?? 0) <= last;
    root.classList.toggle("tw-second", second);
    all.forEach((w, i) => {
      const set = i < next.set;
      w.root.classList.toggle("set", set);
      put(i, set ? w.degrees * SECONDS_PER_DEGREE : 0);
    });
    light();
    if (ms <= 0) return;
    if (before && next.set > before.set) {
      const i = next.set - 1;
      if (comes) {
        // The second sentence is written under the first, and its watch comes down.
        moves.animate(lines[1], [{ opacity: 0, transform: "translateY(-0.7em)" }, { opacity: 1, transform: "none" }], { duration: ms * 0.16, easing: "ease-out" });
        const word = lines[1].querySelector(".tw-other");
        if (word) moves.animate(word, [{ transform: "scale(1)" }, { transform: "scale(1.45)", offset: 0.4 }, { transform: "scale(1)" }], { duration: ms * 0.2, delay: ms * 0.12, easing: "ease-in-out" });
        moves.animate(all[i].own.root, [{ transform: "translateY(-100%)" }, { transform: "none" }], { duration: ms * 0.24, easing: "cubic-bezier(0.3, 0, 0.3, 1)" });
        moves.animate(all[i].label, [{ opacity: 0 }, { opacity: 1 }], { duration: ms * 0.2, delay: ms * 0.12 });
        moves.animate(all[i].own.swings, swinging(5), { duration: ms * 0.62, delay: ms * 0.16, easing: "linear", fill: "none" });
        arrive(i, ms, ms * 0.24);
      } else {
        arrive(i, ms, 0);
        moves.animate(all[i].own.swings, swinging(1.6), { duration: ms * 0.5, delay: ms * DOWN, easing: "linear", fill: "none" });
      }
    }
  };

  /** The watches swing when they are first seen, each a little later than the one before. */
  const greet = (): void => all.slice(0, last).forEach((w, i) => moves.animate(w.own.swings, swinging(i % 2 ? -4.5 : 4.5), { duration: 2600, delay: i * 140, easing: "linear", fill: "none" }));

  const under = (e: Event): Focus | null => {
    const at = (e.target as Element | null)?.closest?.("[data-watch]");
    if (!at || !root.contains(at)) return null;
    const i = Number(at.getAttribute("data-watch"));
    return i < last || root.classList.contains("tw-second") ? { copy: watches[i].copy, second: watches[i].second } : null;
  };
  const step = (from: Focus | null, key: string): Focus | null | undefined => {
    const most = root.classList.contains("tw-second") ? last : last - 1;
    const here = from === null ? -1 : from.second ? last : from.copy;
    const go = (i: number): Focus => {
      const { copy, second } = watches[Math.min(most, Math.max(0, i))];
      return { copy, second };
    };
    if (key === "ArrowRight") return go(here + 1);
    if (key === "ArrowLeft") return go(here - 1);
    if (key === "Home") return go(0);
    if (key === "End") return go(most);
    if (key === "Escape") return from ? null : undefined;
    return undefined;
  };
  pictureWalk(root, under, step, (to, by) => tell(to, by));

  let greeted = false;
  return {
    root,
    show(next, ms) {
      show(next, ms);
      if (greeted) return;
      greeted = true;
      if (next.set === 0) requestAnimationFrame(() => frame === next && root.isConnected && greet());
    },
    light(to) {
      focus = to;
      light();
    },
    onPoint(f) {
      tell = f;
    },
  };
}
