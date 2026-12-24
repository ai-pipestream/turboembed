// The picture of `run checks`: every number of the text in its digits,
// under each digit what it counts as, and beside them a dial. The digits
// go to the dial one after another and move its hand. For a right number
// it stops at one place: at 0, at 1, or at the number's own letter.
//
// Each stage has its own place in the page's layout, so nothing under the
// picture moves. The picture is one stop of the Tab key: Left and Right
// walk the digits, Up and Down go from number to number.

import { el } from "../dom.js";
import type { Check } from "../viz/checkdigits.js";
import { before, dialNames, handAt, keyFrom, toldOf, type Focus, type Frame, type Stage } from "../viz/checkstory.js";
import { s as svg } from "../viz/svg.js";
import { dial, type Dial } from "./dial.js";
import { pictureWalk } from "./picturewalk.js";
import type { By } from "./rowwalk.js";
import { move, type Move } from "./tween.js";
import { TRAVEL, wordMoves } from "./wordmoves.js";
import { worded } from "./worded.js";

export interface CheckDial {
  root: HTMLElement;
  /** Shows a frame; the move into it takes `ms`. */
  show(frame: Frame, ms: number): void;
  /** Lights a digit or a whole number, and turns the dial back to that digit; null goes back to the frame. */
  light(focus: Focus | null): void;
  /** Called with what the reader points at or walks to, or null. */
  onPoint(tell: (focus: Focus | null, by: By) => void): void;
}

const ORDER: readonly Stage[] = ["written", "ready", "counted", "turned", "told"];
/** The share of a turn that a digit is on its way to the dial. */
const FLIGHT = 0.13;

const mark = (ok: boolean): SVGSVGElement => svg("svg", { class: "cd-sign", viewBox: "0 0 16 16", "aria-hidden": "true" }, svg("path", { d: ok ? "M3 8.6l3.4 3.4L13 4.6" : "M4 4l8 8M12 4l-8 8" }));

/** One number on the page. */
interface Row {
  check: Check;
  root: HTMLElement;
  tiles: HTMLElement[];
  groups: HTMLElement[];
  dial: Dial;
  stage: Stage;
}

function rowOf(text: string, check: Check, num: number, from: number): Row {
  const tiles = check.marks.map((m, i) => {
    const twice = m.twice === undefined ? null : el("i", { class: "cd-times", text: "×2" });
    const counts = el("b", { class: "cd-counts" }, (m.twice ?? 0) > 9 ? el("span", { class: "cd-long", text: String(m.twice) }) : null, el("span", { class: "cd-short", text: m.counts }));
    return el("span", { class: `cd-mark${twice ? " cd-double" : ""}${/\d/.test(m.written) ? "" : " cd-letter"}`, "data-mark": String(i) }, el("b", { class: "cd-written", text: m.written }), twice, counts);
  });
  const groups = Array.from({ length: Math.max(...check.marks.map((m) => m.group)) + 1 }, (_, g) => el("span", { class: "cd-group" }, tiles.filter((_t, i) => check.marks[i].group === g)));
  // The sign says what the server does, and the dial what the sum does. The two can differ.
  const told = el("p", { class: "cd-told", "data-end": check.found ? "right" : "wrong" }, mark(check.found), el("span", {}, worded(toldOf(check))));
  const its = dial(check.around, dialNames(check), check.wants);
  const root = el(
    "div",
    { class: `cd-num cd-${check.kind}${check.marks.length > 19 ? " cd-close" : ""}`, "data-num": String(num), "data-end": check.passes ? "right" : "wrong" },
    el("div", { class: "cd-side" }, el("p", { class: "cd-before", dir: "auto", text: before(text, check.start, from) }), el("div", { class: "cd-marks" }, groups), told),
    its.root,
  );
  return { check, root, tiles, groups, dial: its, stage: "written" };
}

export function checkDial(text: string, checks: readonly Check[]): CheckDial {
  const rows = checks.map((c, i) => rowOf(text, c, i, checks[i - 1]?.end ?? 0));
  // For a screen reader the numbers are in the reading line and the table.
  const root = el("div", { class: "cd-picture", tabindex: "0", role: "group", "aria-label": "The numbers and their dials. Left and Right walk the digits, Up and Down go from number to number." }, el("div", { class: "cd-field", "aria-hidden": "true" }, rows.map((r) => r.root)));

  let focus: Focus | null = null;
  let tell: (focus: Focus | null, by: By) => void = () => {};
  let turning: Move[] = [];
  const moves = wordMoves();

  /** Puts the hand of a row where the frame, or the digit that is read, has it. */
  const rest = ({ check, dial: its, stage }: Row, num: number): void => {
    const { steps } = check;
    if (focus?.num === num && focus.mark !== null) {
      const { turned, value } = handAt(check, focus.mark);
      return its.set(turned, 0, String(value));
    }
    const end = steps[steps.length - 1];
    if (ORDER.indexOf(stage) < ORDER.indexOf("turned")) return its.set(0, 0, "");
    // What is left between the place the hand should have stopped at and the one it stands at.
    its.set(end.turned, stage === "told" && !check.passes ? (check.ends - check.wants + check.around) % check.around : 0, String(check.result));
  };

  const light = (): void => {
    root.classList.toggle("cd-lit", focus !== null);
    rows.forEach((r, num) => {
      r.root.classList.toggle("lit", focus?.num === num);
      r.tiles.forEach((t, i) => t.classList.toggle("main", focus?.num === num && focus.mark === i));
      if (!turning.length) rest(r, num);
    });
  };

  /** The digits go to the dial one after another, and each moves the hand as it gets there. */
  const turn = (row: Row, num: number, ms: number): void => {
    const { check, tiles, dial: its } = row;
    const { steps } = check;
    const flight = ms * FLIGHT;
    const each = (ms - flight) / steps.length;
    const to = its.root.getBoundingClientRect();
    const field = root.getBoundingClientRect();
    steps.forEach((s, k) => {
      if (k > 0 && steps[k - 1].mark === s.mark) return;
      const tile = tiles[s.mark];
      const from = (check.kind === "es-dni" ? tile.querySelector(".cd-written") : tile.querySelector(".cd-counts")) as HTMLElement;
      const box = from.getBoundingClientRect();
      const copy = moves.pass(root, el("b", { class: `cd-flying${tile.classList.contains("cd-double") || tile.classList.contains("cd-letter") ? " cd-new" : ""}`, text: check.marks[s.mark].counts }));
      const [x, y] = [box.left + box.width / 2 - field.left, box.top + box.height / 2 - field.top];
      const [dx, dy] = [to.left + to.width / 2 - box.left - box.width / 2, to.top + to.height / 2 - box.top - box.height / 2];
      copy.style.left = `${x}px`;
      copy.style.top = `${y}px`;
      const middle = "translate(-50%, -50%)";
      const delay = k * each;
      moves.animate(copy, [{ transform: middle, opacity: 0 }, { transform: `${middle} translateY(-9px) scale(1.25)`, opacity: 1, offset: 0.28 }, { opacity: 1, offset: 0.8 }, { transform: `${middle} translate(${dx}px, ${dy}px) scale(0.7)`, opacity: 0 }], { duration: Math.max(flight, 380), delay, easing: "ease-in", fill: "both" });
      moves.animate(from, [{ backgroundColor: "color-mix(in srgb, var(--hue-4) 60%, transparent)" }, {}], { duration: Math.max(each * 2, 420), delay, fill: "none" });
    });
    turning.push(
      move(ms, (share) => {
        const time = (share * ms - flight) / each;
        const k = Math.min(steps.length - 1, Math.floor(time));
        if (time <= 0) return its.set(0, 0, "0");
        const [last, now] = [k > 0 ? steps[k - 1].turned : 0, steps[k].turned];
        const way = Math.min(1, time - k);
        // A quick start and a soft stop on each mark.
        const hand = last + (now - last) * (1 - (1 - way) ** 3);
        its.set(hand, Math.min(hand, check.around * 0.3) * Math.min(1, (1 - share) * 6), String(steps[k].value));
      }, () => root.isConnected, () => {
        turning = [];
        rest(row, num);
      }),
    );
  };

  /**
   * What each digit counts as comes down from it, one after another; a card
   * number is read from the right. A doubled one has "×2" above it, so its
   * value grows where it stands.
   */
  const drop = (row: Row, ms: number): void => {
    const all = row.check.kind === "card" ? [...row.tiles].reverse() : row.check.order.map((i) => row.tiles[i]);
    all.forEach((tile, k) => {
      const delay = (ms * 0.55 * k) / Math.max(1, all.length - 1);
      const [times, counts] = [tile.querySelector(".cd-times"), tile.querySelector(".cd-counts") as HTMLElement];
      if (times) moves.animate(times, [{ opacity: 0, transform: "scale(0.2)" }, { opacity: 1, transform: "translateY(-1px) scale(1.4)", offset: 0.6 }, { opacity: 1, transform: "none" }], { delay, duration: ms * 0.3 });
      const from = times ? "scale(0.3)" : "translateY(-26px)";
      moves.animate(counts, [{ opacity: 0, transform: from }, { opacity: 1, offset: 0.4 }, { opacity: 1, transform: "none" }], { delay: delay + ms * (times ? 0.12 : 0.06), duration: ms * 0.34, easing: TRAVEL });
    });
  };

  /** A double with two digits becomes their sum. */
  const flip = (row: Row, ms: number): void => {
    const all = row.tiles.filter((t) => t.querySelector(".cd-long")).reverse();
    all.forEach((tile, k) => {
      const delay = (ms * 0.5 * k) / Math.max(1, all.length - 1);
      const long = moves.pass(tile.querySelector(".cd-counts") as HTMLElement, el("span", { class: "cd-was", text: tile.querySelector(".cd-long")?.textContent ?? "" }));
      moves.animate(long, [{ transform: "none", opacity: 1 }, { transform: "translateY(-14px) scale(0.6)", opacity: 0 }], { delay, duration: ms * 0.3, easing: "ease-in", fill: "both" });
      moves.animate(tile.querySelector(".cd-short") as HTMLElement, [{ transform: "translateY(12px) scale(0.6)", opacity: 0 }, { transform: "none", opacity: 1 }], { delay: delay + ms * 0.2, duration: ms * 0.3, easing: "ease-out" });
    });
  };

  const show = (frame: Frame, ms: number): void => {
    moves.stop();
    turning.forEach((t) => t.stop());
    turning = [];
    rows.forEach((row, num) => {
      const to = frame.stages[num];
      const from = row.stage;
      const forward = ms > 0 && to !== from;
      // The first four characters of an IBAN change their place, so every group is measured before and after.
      const places = forward && row.check.kind === "iban" && to === "ready" ? row.groups.map((g) => g.getBoundingClientRect()) : null;
      row.stage = to;
      row.root.dataset.past = ORDER.slice(0, ORDER.indexOf(to) + 1).join(" ");
      row.root.dataset.stage = to;
      row.root.classList.toggle("on", frame.on.includes(num));
      if (!forward) return rest(row, num);
      if (to === "turned") return turn(row, num, ms);
      rest(row, num);
      if (places) {
        row.groups.forEach((g, k) => {
          const [was, is] = [places[k], g.getBoundingClientRect()];
          const back = `translate(${was.left - is.left}px, ${was.top - is.top}px)`;
          // The first group goes through the empty lines under the digits. The others close up behind it, and one that changes its line would pass through them, so it goes and comes.
          const way = k === 0 ? [{ transform: back }, { transform: `${back} translateY(36px)`, offset: 0.22 }, { transform: "translateY(36px)", offset: 0.72 }, { transform: "none" }]
            : Math.abs(was.top - is.top) > 2 ? [{ transform: back, opacity: 1 }, { transform: back, opacity: 0, offset: 0.24 }, { transform: "none", opacity: 0, offset: 0.25 }, { opacity: 0, offset: 0.66 }, { opacity: 1, offset: 0.9 }, {}]
            : [{ transform: back }, { transform: back, offset: places.some((p) => p.top !== places[0].top) ? 0.5 : 0.3 }, { transform: "none", offset: 0.75 }, { transform: "none" }];
          moves.animate(g, way, { duration: ms * 0.8, easing: "ease-in-out" });
        });
      } else if (to === "ready" || (to === "counted" && row.check.kind === "iban")) drop(row, ms);
      else if (to === "counted") flip(row, ms);
      else if (to === "told") {
        const told = row.root.querySelector(".cd-told") as HTMLElement;
        moves.animate(told, [{ opacity: 0, transform: "translateY(8px)" }, { opacity: 1, transform: "none" }], { delay: ms * 0.25, duration: ms * 0.3, easing: "ease-out" });
        if (row.check.passes) moves.animate(row.root.querySelector(".cd-halo") as Element, [{ opacity: 0.75, transform: "scale(1)" }, { opacity: 0, transform: "scale(1.42)" }], { duration: ms * 0.5, easing: "ease-out" });
      }
    });
    light();
  };

  const under = (e: Event): Focus | null => {
    const at = (e.target as Element | null)?.closest?.("[data-mark], [data-num]");
    if (!at || !root.contains(at)) return null;
    const num = Number(at.closest("[data-num]")?.getAttribute("data-num"));
    const its = at.getAttribute("data-mark");
    return { num, mark: its === null ? null : Number(its) };
  };
  pictureWalk(root, under, (from, key) => keyFrom(checks, from, key), (to, by) => tell(to, by));

  return {
    root,
    show,
    light(to) {
      if (to?.num === focus?.num && to?.mark === focus?.mark) return;
      focus = to;
      light();
    },
    onPoint(f) {
      tell = f;
    },
  };
}
