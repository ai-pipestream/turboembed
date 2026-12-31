// The picture of `run trips`: a track from the browser to the server for
// each copy of the model, with a small train on it, and under the tracks
// every round trip as a dot on one scale, with each copy's median. In
// the last frames a row of squares says, round by round, whether a copy
// was back before the first one.
//
// The first round runs slowly, and what is true in it is the time at
// which each train is back. Where a train is on its way is not known:
// the page measures when a call leaves and when its answer is there.
//
// The picture is one stop of the Tab key: Left and Right walk the
// rounds, Up and Down the copies.

import { el } from "../dom.js";
import { axisOf, measured, median, piled, RACE_MS, tripOf, versus, type Focus, type Frame, type Stage, type TripDoc } from "../viz/tripstory.js";
import { pictureWalk } from "./picturewalk.js";
import type { By } from "./rowwalk.js";
import { train, TRAIN } from "./train.js";
import { move, type Move } from "./tween.js";
import { wordMoves } from "./wordmoves.js";

export interface TrainLanes {
  root: HTMLElement;
  /** Shows a frame; the move into it takes `ms`. */
  show(frame: Frame, ms: number): void;
  /** Lights a copy, or a round of every copy, or nothing with null. */
  light(focus: Focus | null): void;
  /** Called with what the reader points at or walks to, or null. */
  onPoint(tell: (focus: Focus | null, by: By) => void): void;
}

/** The puffs of steam an engine leaves, how far apart in time they are, and how long each is seen, in ms on the page. */
const PUFFS = 13;
const PUFF_EVERY = 60;
const PUFF_MS = 780;

/** A dot is this wide, in px, and the dots of a row pile up to this height. */
const DOT = 9;
const PILE = 36;

/** How far a train is on its way, from 0 at the browser to 1 at the server and back to 0, when `share` of its time is over. */
export const away = (share: number): number => (1 - Math.cos(2 * Math.PI * Math.min(1, Math.max(0, share)))) / 2;

/** A number at the end of a row, with what it is in small type over it. */
const figureOf = (what: string, value: string): HTMLElement => el("span", { class: "tr-mid" }, el("small", { text: what }), el("b", { text: value }));

export function trainLanes(doc: TripDoc): TrainLanes {
  const { copies } = doc;
  const n = copies[0].ms.length;
  const axis = axisOf(doc);
  const share = (ms: number): number => Math.min(1, ms / axis.end);
  const left = (ms: number): string => `${(100 * share(ms)).toFixed(3)}%`;

  const lanes = copies.map((c, i) => {
    const own = train();
    const puffs = Array.from({ length: PUFFS }, () => el("i", { class: "tr-puff" }));
    const car = el("div", { class: "tr-car" }, own.root);
    const track = el("div", { class: "tr-track" }, puffs, car);
    const round = el("span", { class: "tr-round" });
    const clock = el("b", { class: "tr-clock" });
    const root = el("div", { class: "tr-lane", "data-copy": String(i), "data-hue": String(i) }, el("div", { class: "tr-head" }, el("code", { class: "tr-name", text: c.name }), el("span", { class: "tr-runs", text: `${c.on}, ${c.type}` }), round, clock), track);
    return { own, car, puffs, track, round, clock, root };
  });
  const browser = el("div", { class: "tr-end tr-browser" }, el("span", { text: "browser" }));
  const server = el("div", { class: "tr-end tr-server" }, el("span", { text: "server" }));
  const line = el("div", { class: "tr-line" }, browser, el("div", { class: "tr-lanes" }, lanes.map((l) => l.root)), server);

  const rows = copies.map((c, i) => {
    const dots = c.ms.map((ms, k) => el("i", { class: `tr-dot${ms > axis.end ? " tr-late" : ""}`, "data-round": String(k), style: `left: ${left(ms)}` }));
    const most = Math.max(...c.ms);
    const mid = median(c.ms);
    const mark = el("i", { class: "tr-median", style: `left: ${left(mid)}` });
    const plot = el("div", { class: "tr-plot" }, dots, mark, most > axis.end ? el("span", { class: "tr-beyond", text: tripOf(most) }) : null);
    const read = figureOf("median", measured(doc, mid));
    const root = el("div", { class: "tr-row", "data-copy": String(i), "data-hue": String(i) }, el("code", { class: "tr-name", text: c.name }), plot, read);
    return { root, dots, mark, read, plot };
  });
  const scale = el("div", { class: "tr-row tr-scale" }, el("span"), el("div", { class: "tr-plot" }, axis.ticks.map((t) => el("span", { class: "tr-tick", style: `left: ${left(t)}`, text: String(t) }))), el("span", { class: "tr-unit", text: "ms" }));

  const flags = copies.slice(1).map((c, k) => {
    const i = k + 1;
    const { before } = versus(doc, i);
    const cells = c.ms.map((ms, r) => el("i", { class: `tr-flag ${ms < copies[0].ms[r] ? "yes" : ms > copies[0].ms[r] ? "no" : "same"}`, "data-round": String(r) }));
    // With three copies two of them can both beat the first, so each row says whom it is compared with.
    const who = el("div", { class: "tr-who" }, el("code", { class: "tr-name", text: c.name }), el("small", {}, "back before ", el("code", { text: copies[0].name })));
    return { cells, root: el("div", { class: "tr-row tr-flags", "data-hue": String(i) }, who, el("div", { class: "tr-cells" }, cells), figureOf("rounds", `${before} of ${n}`)) };
  });

  const field = el("div", { class: "tr-field", "aria-hidden": "true" }, line, el("div", { class: "tr-rows" }, rows.map((r) => r.root), scale), el("div", { class: "tr-rows tr-won" }, flags.map((f) => f.root)));
  const root = el("div", { class: "tr-picture", tabindex: "0", role: "group", "aria-label": "Each copy's round trips. Left and Right walk the rounds, Up and Down the copies." }, field);

  let frame: Frame | null = null;
  let focus: Focus | null = null;
  let tell: (focus: Focus | null, by: By) => void = () => {};
  let going: Move | null = null;
  const moves = wordMoves();

  /** Puts train `i` where it is when `at` of its trip is over; `now` is how long it has been on its way, in ms on the page, for its steam. */
  const place = (i: number, at: number, now: number, lasts: number): void => {
    const { own, car, puffs, track } = lanes[i];
    const room = track.clientWidth;
    const far = (u: number): number => away(u) * room;
    const back = at >= 0.5;
    car.style.transform = `translateX(${far(at).toFixed(1)}px)${back ? " scaleX(-1)" : ""}`;
    car.classList.toggle("tr-back", back);
    own.roll(back ? 2 * room - far(at) : far(at));
    puffs.forEach((puff, k) => {
      // The newest puffs first: each stands where the funnel was when it left it.
      const left = (Math.floor(now / PUFF_EVERY) - k) * PUFF_EVERY;
      const age = (now - left) / PUFF_MS;
      const seen = left > 0 && left < lasts && age < 1;
      puff.style.opacity = seen ? (0.7 * (1 - age)).toFixed(3) : "0";
      if (!seen) return;
      const u = left / lasts;
      const funnel = u >= 0.5 ? TRAIN.width - TRAIN.funnel.x : TRAIN.funnel.x;
      puff.style.transform = `translate(${(far(u) + funnel).toFixed(1)}px, ${(-14 * age).toFixed(1)}px) scale(${(0.5 + 1.3 * age).toFixed(2)})`;
    });
  };
  /** Every train back at the browser, or before it leaves. */
  const stand = (gone: boolean): void => lanes.forEach((_, i) => place(i, gone ? 1 : 0, 0, 1));

  /** How many rounds have their dots: none before the trains leave, then the first, then all. */
  const shown = (): number => (root.classList.contains("tr-all") ? n : root.classList.contains("tr-first") ? 1 : 0);
  /** What stands at the right end of each lane: the time of a round. */
  const clocks = (round: number): void =>
    lanes.forEach((l, i) => {
      l.round.textContent = `round ${round + 1}`;
      l.clock.textContent = measured(doc, copies[i].ms[round]);
    });

  /** Piles up the dots of each row as wide as the rows are now. A high pile is pressed together, so that it stays in its row. */
  const pile = (): void =>
    rows.forEach((r, i) => {
      const width = r.plot.clientWidth;
      const up = piled(copies[i].ms.map((ms) => (share(ms) * width) / DOT));
      const step = Math.min(DOT, (PILE - DOT) / 2 / Math.max(1, ...up.map(Math.abs)));
      r.dots.forEach((d, k) => d.style.setProperty("--up", `${(up[k] * step).toFixed(1)}px`));
    });

  const light = (): void => {
    const round = focus !== null && "round" in focus ? focus.round : null;
    const copy = focus !== null && "copy" in focus ? focus.copy : null;
    root.classList.toggle("tr-asked", round !== null);
    for (const [i, r] of rows.entries()) {
      r.dots.forEach((d, k) => d.classList.toggle("lit", round === k));
      r.root.classList.toggle("lit", copy === i);
      lanes[i].root.classList.toggle("lit", copy === i);
    }
    for (const f of flags) f.cells.forEach((c, r) => c.classList.toggle("lit", round === r));
    // With no round pointed at, the times are those of the last one that has been.
    if (!going) clocks(round ?? Math.max(0, shown() - 1));
  };

  /** The first round, each train on its way as long as its trip took, that many times slower. */
  const race = (ms: number, slower: number): void => {
    going = move(
      ms,
      (done) => {
        const now = done * ms;
        copies.forEach((c, i) => {
          // show() has already put a trip shorter than one clock tick at home.
          if (c.ms[0] === 0) return;
          const lasts = c.ms[0] * slower;
          place(i, now / lasts, now, lasts);
          lanes[i].clock.textContent = tripOf(Math.min(c.ms[0], now / slower));
          lanes[i].root.classList.toggle("tr-home", now >= lasts);
        });
      },
      () => root.isConnected,
      () => {
        going = null;
        // The last steam is gone, and every train is where a reader finds it later.
        stand(true);
        light();
      },
    );
  };

  const STAGES: Stage[] = ["start", "race", "rest", "median", "versus"];

  const show = (next: Frame, ms: number): void => {
    moves.stop();
    going?.stop();
    going = null;
    frame = next;
    const stage = STAGES.indexOf(next.stage);
    root.dataset.stage = next.stage;
    root.classList.toggle("tr-first", stage >= 1);
    root.classList.toggle("tr-all", stage >= 2 || n === 1);
    root.classList.toggle("tr-half", stage >= 3);
    flags.forEach((f, k) => f.root.classList.toggle("tr-seen", stage === 4 && (next.copy ?? 0) > k));
    lanes.forEach((l) => l.root.classList.toggle("tr-home", stage >= 1));
    stand(stage >= 1);
    light();
    if (ms <= 0) return;
    if (next.stage === "race") {
      // A coarse clock can read zero for every trip. Those trains are already home.
      const slowest = Math.max(...copies.map((c) => c.ms[0]));
      const slower = slowest > 0 ? Math.min(RACE_MS, ms) / slowest : 0;
      if (slower) race(ms, slower);
      // Its dots come down when the trains are back.
      rows.forEach((r, i) => moves.animate(r.dots[0], drop(), { duration: 380, delay: slower * copies[i].ms[0], easing: "ease-in" }));
    }
    if (next.stage === "rest") {
      const each = (ms * 0.86) / Math.max(1, n - 1);
      // The rounds go by at the lanes as their dots come down.
      const last = (): void => {
        going = null;
        light();
      };
      going = move(ms, (done) => clocks(Math.min(n - 1, 1 + Math.floor((done * ms) / each))), () => root.isConnected, last);
      rows.forEach((r) => r.dots.slice(1).forEach((d, k) => moves.animate(d, drop(), { duration: 380, delay: k * each, easing: "ease-in" })));
    }
    if (next.stage === "median") rows.forEach((r, i) => {
      moves.animate(r.mark, [{ transform: "translateX(-50%) scaleY(0)" }, { transform: "translateX(-50%)" }], { duration: 420, delay: i * 260, easing: "ease-out" });
      moves.animate(r.read, [{ opacity: 0 }, { opacity: 1 }], { duration: 300, delay: 260 + i * 260 });
    });
    if (next.stage === "versus" && next.copy) {
      const f = flags[next.copy - 1];
      const each = (ms * 0.7) / n;
      f.cells.forEach((c, k) => moves.animate(c, [{ transform: "scale(0)" }, { transform: "scale(1.25)", offset: 0.7 }, { transform: "none" }], { duration: 260, delay: k * each, easing: "ease-out" }));
      moves.animate(f.root.lastElementChild!, [{ opacity: 0 }, { opacity: 1 }], { duration: 260, delay: ms * 0.72 });
    }
  };
  const drop = (): Keyframe[] => [{ transform: "translate(-50%, -50%) translateY(-46px)", opacity: 0 }, { opacity: 1, offset: 0.35 }, { transform: "translate(-50%, -50%) translateY(var(--up))", opacity: 1 }];

  /** The round of the dot of row `i` that is nearest to the pointer, when one is near: in a thick pile a dot may lie under another. */
  const nearest = (i: number, { clientX, clientY }: MouseEvent): number | null => {
    let [round, near]: [number | null, number] = [null, 1.5 * DOT];
    for (const [k, d] of rows[i].dots.slice(0, shown()).entries()) {
      const at = d.getBoundingClientRect();
      const far = Math.hypot(clientX - (at.left + at.right) / 2, clientY - (at.top + at.bottom) / 2);
      if (far < near) [round, near] = [k, far];
    }
    return round;
  };
  const under = (e: Event): Focus | null => {
    const hit = (e.target as Element | null)?.closest?.(".tr-flag, [data-copy]");
    if (!hit || !root.contains(hit) || !shown()) return null;
    const flag = hit.getAttribute("data-round");
    if (flag !== null) return { round: Number(flag) };
    const copy = Number(hit.getAttribute("data-copy"));
    const round = hit === rows[copy].root && e instanceof MouseEvent ? nearest(copy, e) : null;
    return round === null ? { copy } : { round };
  };
  const step = (from: Focus | null, key: string): Focus | null | undefined => {
    if (!shown()) return undefined;
    const last = shown() - 1;
    const round = from !== null && "round" in from ? from.round : null;
    const copy = from !== null && "copy" in from ? from.copy : null;
    if (key === "ArrowRight") return { round: round === null ? 0 : Math.min(last, round + 1) };
    if (key === "ArrowLeft") return { round: round === null ? 0 : Math.max(0, round - 1) };
    if (key === "ArrowDown") return { copy: copy === null ? 0 : Math.min(copies.length - 1, copy + 1) };
    if (key === "ArrowUp") return { copy: copy === null ? 0 : Math.max(0, copy - 1) };
    if (key === "Home") return { round: 0 };
    if (key === "End") return { round: last };
    if (key === "Escape") return from ? null : undefined;
    return undefined;
  };
  pictureWalk(root, under, step, (to, by) => tell(to, by));

  // On a narrower scale the dots are nearer to each other, so another width piles them again.
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(pile).observe(line);

  return {
    root,
    show,
    light(to) {
      focus = to;
      light();
    },
    onPoint(f) {
      tell = f;
    },
  };
}
