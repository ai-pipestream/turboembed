// The picture of `run money`. A text with its amounts marked and, before
// each `$`, room for the letters that say whose it is. Under it a coin for
// each country with a dollar, and beside it a board of split flaps with a
// row for each amount. The names in the text go to the coin of their
// country, which counts them, and so does an amount that says its
// currency. The coin that both agree on turns to gold and sends its letter
// back to the amounts, and the board turns row by row: to the currency,
// then to the amount in the reader's own. An amount that stays undecided
// has a question mark in all three places, and what keeps it open is
// marked where the picture has it: the coin of another country, or the
// name of a news agency.
//
// What is seen at the end of a move is in its place from the start, and
// what moves are copies. The picture is one stop of the Tab key.

import { el } from "../dom.js";
import { clipping, type Reach } from "../viz/clipping.js";
import { countryLabel, dayShown, dollarOf, homeOf, lettersOf, rateShown, SIX } from "../viz/dollars.js";
import { bareOnes, bareSign, countedOf, writtenDollars, type MoneyDoc } from "../viz/moneydata.js";
import { coinsOf, keyFrom, marksOf, ratesOf, same, SAME_SIGN, spanAt, STAGES, type Focus, type Frame, type Stage } from "../viz/moneystory.js";
import { grouped } from "../viz/modelfinds.js";
import { flaps } from "./flaps.js";
import { pictureWalk } from "./picturewalk.js";
import type { By } from "./rowwalk.js";
import { TRAVEL, wordMoves } from "./wordmoves.js";

export interface MoneyPicture {
  root: HTMLElement;
  /** Shows a frame; the move into it takes `ms`. */
  show(frame: Frame, ms: number): void;
  /** Lights what is read, or nothing. */
  light(focus: Focus | null): void;
  /** Called with what the reader points at or walks to, or null. */
  onPoint(tell: (focus: Focus | null, by: By) => void): void;
}

/** How much of a long text stays around each mark: less on a phone. */
const WIDE: Reach = { before: 4, after: 3, whole: 420 };
const NARROW: Reach = { before: 2, after: 2, whole: 420 };
/** A text with more characters than this is as high as the board and the coins together. */
const LONG = 380;

/** How an amount looks: not read yet, read by its sign alone, with a currency, or undecided. */
type Tone = "" | "sign" | "known" | "open";

/** What the board says decided a currency, and what it says of an undecided one. */
const BY = { sign: "SIGN", written: "WRITTEN", given: "GIVEN", document: "DOCUMENT", undecided: "UNDECIDED" } as const;
const OPEN = BY.undecided;

export function moneyPicture(doc: MoneyDoc, narrow: boolean): MoneyPicture {
  const { amounts, rates } = doc;
  const marks = marksOf(doc);
  const coins = coinsOf(doc);
  const bare = bareOnes(doc);
  const its = ratesOf(doc);
  const writes = new Set(writtenDollars(doc).map((i) => homeOf(amounts[i].currency)));
  // The dollar that the evidence settles on, or the one of the amounts themselves when no other is open.
  const won = new Set(amounts.filter((a, i) => a.currency && a.source !== "sign" && (!bare.length || bare.includes(i))).map((a) => homeOf(a.currency)));
  // What keeps an amount undecided.
  const against = new Set(amounts.map((a) => a.other));
  const byAgency = amounts.some((a) => a.why === "AGENCY");

  // The text.
  const slots: (HTMLElement | undefined)[] = [];
  const amountMark = (i: number, words: string): HTMLElement[] => {
    const own = /^\p{L}+(?=[$£¥])/u.exec(words)?.[0] ?? "";
    if (own || bareSign(words)) slots[i] = el("i", { class: "mo-slot", "data-own": own });
    return [slots[i], el("span", { text: words.slice(own.length) })].filter((e) => e !== undefined);
  };
  const markEls = marks.map((m) => el("span", { class: `mo-mark mo-${Object.keys(m)[0]}` }));
  const paper = el(
    "div",
    { class: "mo-paper" },
    clipping(doc.text, marks.map((m) => spanAt(doc, m)!), narrow ? NARROW : WIDE).map((pieces) =>
      el("p", {}, pieces.map((p, k) => {
        // The dots stay on the line of the word before them, and at the start of a paragraph on that of the next.
        if ("gap" in p) return el("span", { class: "mo-gap", text: k ? "\u00a0… " : "…\u00a0" });
        if (!("mark" in p)) return p.words;
        const [mark, its] = [markEls[p.mark], marks[p.mark]];
        mark.append(...("amount" in its ? amountMark(its.amount, p.words) : [p.words]));
        return mark;
      })),
    ),
  );

  // The coins.
  const coinEls = coins.map((country, k) => {
    const face = el("b", { class: "mo-face", text: dollarOf(country) ? "$" : country });
    const disc = el("span", { class: "mo-disc" }, face);
    const count = el("i", { class: "mo-count" });
    const root = el("div", { class: `mo-coin${dollarOf(country) ? "" : " mo-other"}`, "data-coin": String(k) }, el("span", { class: "mo-top" }, disc, count), el("span", { class: "mo-land", text: countryLabel(country) }));
    return { country, root, disc, face, count };
  });
  const more = doc.step === "sign" ? el("p", { class: "mo-more", text: `and ${SAME_SIGN - SIX.length} more currencies with the sign $` }) : null;
  const purse = el("div", { class: "mo-purse" }, el("div", { class: "mo-coins", style: `--across: ${coins.length > SIX.length ? 4 : SIX.length}` }, coinEls.map((c) => c.root)), more);

  // The board.
  const value = (i: number): string => {
    if (amounts[i].excluded) return "LEFT OUT";
    const { converted, currency } = amounts[i];
    return converted ? grouped(converted.value) : !currency ? OPEN : rates?.from === "none" ? "NO DATE" : "NO RATE";
  };
  const wide = Math.max(OPEN.length, ...(rates ? amounts.map((_, i) => value(i).length) : []));
  const rowEls = amounts.map((a, i) => {
    const [code, field] = [flaps(3, "mo-code"), flaps(wide, "mo-field")];
    const words = el("span", { class: "mo-words", text: doc.text.slice(a.start, a.end).replace(/\s+/g, " ") });
    return { root: el("div", { class: "mo-row", "data-amount": String(i) }, words, code.root, field.root), words, code, field };
  });
  const day = rates && flaps(11, "mo-day");
  const lines = its.map((r) => `1 ${r.source} = ${rateShown(r.rate)} ${rates!.target}`);
  const rateEls = lines.map((line, k) => {
    const one = flaps(Math.max(...lines.map((l) => l.length)), "mo-rate");
    one.root.dataset.rate = String(k);
    return { root: one.root, one, line };
  });
  const heads = ["decided by", ...(rates ? [`in ${rates.target}`] : [])].map((text) => el("span", { text }));
  const board = el(
    "div",
    { class: "mo-board", style: `--field: ${wide}` },
    day ? el("div", { class: "mo-rates" }, day.root, rateEls.map((r) => r.root)) : null,
    el("div", { class: "mo-row mo-heads" }, el("span", { text: "amount" }), el("span", { text: "currency" }), el("span", { class: "mo-head" }, heads)),
    rowEls.map((r) => r.root),
  );

  const stage = el("div", { class: `mo-stage${!amounts.length ? " mo-empty" : paper.textContent!.length > LONG ? " mo-long" : ""}${doc.told ? " mo-told" : ""}`, "aria-hidden": "true" }, paper, purse, amounts.length ? board : null);
  const root = el("div", { class: "mo-picture", tabindex: "0", role: "group", "aria-label": "The text, the countries that write $ for their own money, and a board with the amounts. Left and Right walk what is marked in the text, Up and Down the countries and the board." }, stage);

  let at: Stage = "text";
  let focus: Focus | null = null;
  let tell: (focus: Focus | null, by: By) => void = () => {};
  const moves = wordMoves();
  const from = (s: Stage): boolean => STAGES.indexOf(at) >= STAGES.indexOf(s);

  /** How the amount `i` looks now. */
  const toneOf = (i: number): Tone => {
    const { source } = amounts[i];
    if (!from("signs")) return "";
    if (source === "written") return "known";
    if (source === "sign") return bare.includes(i) ? "sign" : "known";
    return !from("decided") ? "sign" : source === "undecided" ? "open" : "known";
  };
  /** The currency that the picture shows for it now; empty for none. */
  const codeOf = (i: number): string => ({ "": "", sign: amounts[i].sign, known: amounts[i].currency, open: "" })[toneOf(i)];
  const letterOf = (i: number): string => (toneOf(i) === "open" ? "?" : codeOf(i) && lettersOf(codeOf(i)));
  const fieldOf = (i: number): string => {
    if (!from("signs")) return "";
    if (rates && from("rate") && amounts[i].excluded) return value(i);
    if (rates && from("converted")) return value(i).padStart(amounts[i].converted ? wide : 0);
    return BY[from("decided") || amounts[i].source === "written" ? amounts[i].source : "sign"];
  };

  /** Lights what is read and all that goes with it. */
  const light = (): void => {
    const country = focus === null ? "" : "coin" in focus ? coins[focus.coin] : "name" in focus ? doc.names[focus.name].country : "amount" in focus ? homeOf(codeOf(focus.amount)) : "";
    const whole = focus !== null && "coin" in focus;
    const its = (i: number): boolean => focus !== null && (same(focus, { amount: i }) || (whole && homeOf(codeOf(i)) === country));
    marks.forEach((m, k) => markEls[k].classList.toggle("lit", "amount" in m ? its(m.amount) : same(m, focus) || (whole && from("names") && "name" in m && doc.names[m.name].country === country)));
    rowEls.forEach((r, i) => r.root.classList.toggle("lit", its(i)));
    coinEls.forEach((c) => c.root.classList.toggle("lit", c.country === country));
    rateEls.forEach((r, k) => r.root.classList.toggle("lit", same(focus, { rate: k })));
  };

  /** Puts all but the board as it is at the end of this frame. */
  const settle = (): void => {
    root.dataset.stage = at;
    for (const s of STAGES) root.toggleAttribute(`data-${s}`, from(s) && (s !== "converted" || rates !== undefined));
    marks.forEach((m, k) => {
      if ("agency" in m) markEls[k].dataset.tone = byAgency && from("decided") ? "open" : "";
      if (!("amount" in m)) return;
      markEls[k].dataset.tone = toneOf(m.amount);
      const slot = slots[m.amount];
      if (slot) slot.textContent = slot.dataset.own || letterOf(m.amount);
    });
    for (const { country, root: coin, face, count } of coinEls) {
      const { sure } = countedOf(doc, country);
      const assumed = country === "US" && from("signs") && !from("decided") && bare.some((i) => amounts[i].sign === "USD");
      coin.dataset.state = at === "others" ? "any" : assumed ? "assumed" : !from("decided") ? "" : won.has(country) ? "gold" : against.has(country) ? "open" : "";
      if (from("written") && writes.has(country)) face.textContent = `${lettersOf(dollarOf(country)!)}$`;
      else if (dollarOf(country)) face.textContent = "$";
      const home = from("home") && country === doc.home;
      count.classList.toggle("mo-home", home);
      count.textContent = home ? "home" : from("names") && sure ? String(sure) : "";
    }
  };

  /** What the board has to show now: each row of flaps with its letters, their look, and the amount it belongs to. */
  const texts = () => [
    ...rowEls.flatMap((r, i) => [{ row: r.code, text: toneOf(i) === "open" ? "???" : codeOf(i), i }, { row: r.field, text: fieldOf(i), i }]).map((t) => ({ ...t, tone: toneOf(t.i) as string })),
    ...(day ? [{ row: day, text: !from("rate") ? "" : rates.from === "none" ? "NO DATE" : dayShown(rates.date, true), i: -1, tone: "rate" }] : []),
    ...rateEls.map((r) => ({ row: r.one, text: from("rate") ? r.line : "", i: -2, tone: "rate" })),
  ];

  const middle = (e: Element): { x: number; y: number } => {
    const [b, box] = [e.getBoundingClientRect(), stage.getBoundingClientRect()];
    return { x: b.left + b.width / 2 - box.left, y: b.top + b.height / 2 - box.top };
  };
  /** Sends `copy` in an arc from the middle of one thing to that of another. */
  const send = (copy: HTMLElement, start: Element, end: Element, delay: number, duration: number, scale = 1): void => {
    const [a, b] = [middle(start), middle(end)];
    copy.classList.add("mo-sent");
    moves.pass(stage, copy);
    const to = (part: number, lift: number, size: number): string => `translate(-50%, -50%) translate(${a.x + (b.x - a.x) * part}px, ${a.y + (b.y - a.y) * part - lift}px) scale(${size})`;
    const lift = Math.min(34, Math.hypot(b.x - a.x, b.y - a.y) * 0.14);
    moves.animate(copy, [{ transform: to(0, 0, 1), opacity: 0 }, { opacity: 1, offset: 0.08 }, { transform: to(0.45, lift, 1.12), opacity: 1, offset: 0.5 }, { transform: to(1, 0, scale), opacity: 1, offset: 0.96 }, { transform: to(1, 0, scale), opacity: 0 }], { delay, duration, easing: TRAVEL, fill: "both" });
  };
  /** Shows `box` as it was until `until`: a copy with its old words lies on it. */
  const keep = (box: HTMLElement, words: string, tone: string, until: number): void => {
    const copy = moves.pass(box, el("i", { class: "mo-was", "data-tone": tone, text: words }));
    moves.animate(copy, [{ opacity: 1 }, { opacity: 1 }], { duration: until });
  };
  /** A ring that goes out from a mark of the text when it counts. */
  const ring = (mark: Element, color: string, delay: number): void => moves.animate(mark, [{ boxShadow: `0 0 0 0 ${color}` }, { boxShadow: `0 0 0 11px color-mix(in srgb, ${color} 0%, transparent)` }], { delay, duration: 640, easing: "ease-out", fill: "none" });
  const pop = (what: Element, delay: number): void => moves.animate(what, [{ transform: "scale(0.4)" }, { transform: "scale(1.25)", offset: 0.6 }, { transform: "none" }], { delay, duration: 320, easing: "ease-out", fill: "none" });
  /** Turns it to and fro, as one shakes a head, and up to `size` as large. */
  const shake = (what: Element, delay: number, size: number): void => moves.animate(what, [{ transform: "none" }, { transform: `rotate(-16deg) scale(${size})`, offset: 0.25 }, { transform: `rotate(13deg) scale(${size})`, offset: 0.5 }, { transform: `rotate(-7deg) scale(${(1 + size) / 2})`, offset: 0.75 }, { transform: "none" }], { delay, duration: 640, fill: "none" });
  /** When the move `k` of `n` starts in `ms`, when each takes `takes`. */
  const start = (k: number, n: number, ms: number, takes: number): number => (Math.max(0, ms - takes) * k) / Math.max(1, n - 1);
  const markOf = (f: Focus): HTMLElement => markEls[marks.findIndex((m) => same(m, f))];
  const coinOf = (country: string) => coinEls.find((c) => c.country === country);

  /** When the board's rows turn in this frame, by their amounts; -1 is the date and -2 the rates. */
  type Delays = (i: number) => number;

  /** The moves into a frame, all but the board's. Each tells when the board's rows turn. */
  const into: Partial<Record<Stage, (ms: number, was: { slots: string[]; tones: string[] }) => Delays>> = {
    found(ms) {
      const takes = ms * 0.4;
      rowEls.forEach((r, i) => {
        const [mark, delay] = [markOf({ amount: i }), start(i, rowEls.length, ms * 0.9, takes)];
        moves.animate(mark, [{ backgroundSize: "0% 100%" }, { backgroundSize: "100% 100%" }], { delay, duration: 260 });
        send(el("span", { class: "mo-flies", text: r.words.textContent! }), mark, r.words, delay + 160, takes);
        moves.animate(r.words, [{ opacity: 0 }, { opacity: 0 }], { duration: delay + 160 + takes * 0.96 });
      });
      return () => 0;
    },
    signs(ms) {
      const delay: Delays = (i) => start(i, rowEls.length, ms * 0.72, 0);
      // The room for the letters stays, empty, until they come.
      const letters = [{ color: "transparent", transform: "none" }, { color: "transparent", transform: "scale(0.6)", offset: 0.02 }, { transform: "scale(1.3)", offset: 0.6 }, { transform: "none" }];
      slots.forEach((slot, i) => slot && !slot.dataset.own && moves.animate(slot, letters, { delay: delay(i), duration: 320, easing: "ease-out" }));
      return delay;
    },
    others(ms) {
      coinEls.forEach(({ disc }, k) => moves.animate(disc, [{ transform: "none" }, { transform: "translateY(-11px) rotateY(180deg)", offset: 0.5 }, { transform: "rotateY(360deg)" }], { delay: start(k, coinEls.length, ms * 0.7, 620), duration: 620, easing: "ease-in-out" }));
      if (more) moves.animate(more, [{ opacity: 0 }, { opacity: 1 }], { delay: ms * 0.7, duration: 400 });
      return () => 0;
    },
    names(ms) {
      const takes = ms * 0.36;
      const arrivals = new Map<string, number[]>();
      doc.names.forEach((n, k) => {
        const [mark, coin, delay] = [markOf({ name: k }), coinOf(n.country), start(k, doc.names.length, ms * 0.94, takes)];
        moves.animate(mark, [{ backgroundSize: "0% 2px" }, { backgroundSize: "100% 2px" }], { delay, duration: 240 });
        if (!coin) return;
        send(el("span", { class: "mo-flies mo-named", text: mark.textContent! }), mark, coin.disc, delay + 120, takes, 0.5);
        arrivals.set(n.country, [...(arrivals.get(n.country) ?? []), delay + 120 + takes * 0.96]);
      });
      for (const [country, times] of arrivals) {
        const { count, disc } = coinOf(country)!;
        times.forEach((t, k) => {
          moves.animate(disc, [{ transform: "none" }, { transform: "scale(1.12)" }, { transform: "none" }], { delay: t, duration: 220, fill: "none" });
          if (k === times.length - 1) return moves.animate(count, [{ opacity: 0 }, { opacity: 1, transform: "scale(1.3)", offset: 0.01 }, { opacity: 1, transform: "none" }], { delay: t, duration: 260 });
          const step = moves.pass(count.parentElement!, el("i", { class: "mo-count mo-step", text: String(k + 1) }));
          moves.animate(step, [{ opacity: 1, transform: "scale(1.3)" }, { opacity: 1, transform: "none", offset: 0.3 }, { opacity: 1, transform: "none" }], { delay: t, duration: times[k + 1] - t, fill: "none" });
        });
      }
      return () => 0;
    },
    home(ms) {
      const coin = coinOf(doc.home);
      if (coin) moves.animate(coin.count, [{ transform: "translateY(-40px)", opacity: 0 }, { transform: "none", opacity: 1, offset: 0.7 }, { transform: "scale(1.15)", offset: 0.85 }, { transform: "none", opacity: 1 }], { delay: ms * 0.1, duration: ms * 0.4, easing: "ease-in" });
      return () => 0;
    },
    written(ms) {
      writtenDollars(doc).forEach((i, k, all) => {
        const coin = coinOf(homeOf(amounts[i].currency));
        if (!coin) return;
        const [mark, delay] = [markOf({ amount: i }), start(k, all.length, ms * 0.5, 0)];
        ring(mark, "var(--mo-gold)", delay);
        send(el("span", { class: "mo-flies mo-writes", text: rowEls[i].words.textContent! }), mark, coin.disc, delay + 260, ms * 0.42, 0.5);
        if (k) return;
        const there = delay + 260 + ms * 0.42 * 0.96;
        keep(coin.disc, "$", "face", there);
        pop(coin.face, there);
      });
      return () => 0;
    },
    decided(ms, was) {
      for (const country of won) {
        const coin = coinOf(country);
        if (!coin) continue;
        moves.animate(coin.disc, [{ transform: "rotateY(0deg)" }, { transform: "rotateY(720deg)" }], { duration: 900, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)" });
        const glint = moves.pass(coin.disc, el("i", { class: "mo-glint" }));
        moves.animate(glint, [{ transform: "translateX(-130%) skewX(-18deg)", opacity: 1 }, { transform: "translateX(130%) skewX(-18deg)", opacity: 1 }], { delay: 760, duration: 520, fill: "none" });
      }
      const open = coinEls.filter((c) => c.root.dataset.state === "open");
      open.forEach((c) => shake(c.disc, 0, 1.08));
      if (byAgency && doc.agencyAt) ring(markOf({ agency: 0 }), "var(--mo-faint)", 0);
      const takes = ms * 0.3;
      const leaves = won.size ? 480 : open.length || byAgency ? 620 : 120;
      const there: Delays = (i) => {
        const k = bare.indexOf(i);
        if (k < 0) return 0;
        return leaves + start(k, bare.length, ms * 0.86 - leaves, takes) + (toneOf(i) === "open" ? 0 : takes * 0.94);
      };
      for (const i of bare) {
        const [slot, coin] = [slots[i], coinOf(homeOf(amounts[i].currency))];
        if (!slot) continue;
        keep(slot, was.slots[i], was.tones[i], there(i));
        if (toneOf(i) === "open") shake(slot, there(i), 1.4);
        else if (coin) {
          send(el("span", { class: "mo-letter", text: letterOf(i) }), coin.disc, slot, there(i) - takes * 0.94, takes, 0.9);
          pop(slot, there(i));
        }
      }
      return there;
    },
    rate(ms) {
      if (!day) return () => 0;
      const takes = ms * 0.4;
      if (doc.dateAt) {
        const mark = markOf({ date: 0 });
        send(el("span", { class: "mo-flies mo-dated", text: mark.textContent! }), mark, day.root, 0, takes);
      }
      return (i) => (i === -1 ? (doc.dateAt ? takes * 0.9 : ms * 0.1) : ms * 0.5);
    },
    converted: (ms) => (i) => (i < 0 ? 0 : start(i, rowEls.length, ms * 0.72, 0)),
  };

  pictureWalk<Focus>(
    root,
    (e) => {
      const part = (e.target as Element).closest<HTMLElement>(".mo-mark, .mo-coin, .mo-rate, .mo-row[data-amount]");
      if (!part) return null;
      if (part.dataset.coin) return { coin: Number(part.dataset.coin) };
      if (part.dataset.rate) return from("rate") ? { rate: Number(part.dataset.rate) } : null;
      if (part.dataset.amount) return { amount: Number(part.dataset.amount) };
      return marks[markEls.indexOf(part)];
    },
    (at, key) => keyFrom(doc, at, key),
    (at, by) => tell(at, by),
  );

  return {
    root,
    show(frame, ms) {
      moves.stop();
      const was = { slots: amounts.map((_, i) => slots[i]?.textContent ?? ""), tones: amounts.map((_, i) => toneOf(i) as string) };
      at = frame.stage;
      settle();
      const delay = ms > 0 ? into[at]?.(ms, was) : undefined;
      for (const { row, text, tone, i } of texts()) {
        if (delay) row.turn(moves, text, tone, delay(i));
        else row.put(text, tone);
      }
      light();
    },
    light(next) {
      focus = next;
      light();
    },
    onPoint(next) {
      tell = next;
    },
  };
}
