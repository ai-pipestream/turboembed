// The picture of `run pii`: a text, and under it a row for each kind of
// PII in it. A light reads the text from its first word to its last, and
// what the server found lights up as the light passes. Then the bars of
// the rows add up to the score. When the PII is replaced, its characters
// turn into stars one by one, or its place gets a placeholder and the words
// after it close up; the new text is scored again.
//
// The text as it was sent and the new one lie on each other, each with
// its own layout, so nothing under them moves. The picture is one stop of
// the Tab key: Left and Right walk the pieces of PII, Up and Down the rows.

import { el } from "../dom.js";
import { one } from "../viz/piinames.js";
import { keyFrom, knownBy, LEVELS, points, rowsOf, story, stretches, type Focus, type Frame, type PiiDoc, type Risk, type Span, type Stage, type Stretch } from "../viz/piistory.js";
import { pictureWalk } from "./picturewalk.js";
import type { By } from "./rowwalk.js";
import { move, type Move } from "./tween.js";
import { TRAVEL, wordMoves } from "./wordmoves.js";

export interface PiiText {
  root: HTMLElement;
  /** Shows a frame; the move into it takes `ms`. */
  show(frame: Frame, ms: number): void;
  /** Lights a piece or a kind, or goes back to what the frame lights. */
  light(focus: Focus | null): void;
  /** Called with what the reader points at or walks to, or null. */
  onPoint(tell: (focus: Focus | null, by: By) => void): void;
}

const FOUND: readonly Stage[] = ["found", "checksum", "labelled", "format", "score", "masked", "again"];
/** The share of a move in which the light gets from the first word to the last. */
const READ = 0.88;
/** A word that is wider than this many letters may break, so that it fits a phone. A character of Chinese or Japanese is two letters wide, and a sentence of them is one word. */
const LONG = 30;
const wide = (word: string): number => [...word].reduce((sum, c) => sum + (/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}\u3000-\u303f\uff00-\uffef]/u.test(c) ? 2 : 1), 0);

const meet = (a: Span, b: Span | undefined): boolean => b !== undefined && a.start < b.end && b.start < a.end;

/** The words of a text and the spaces between them, each with its place; the first is at `from`. */
function split(text: string, from: number): (Span & { text: string; word: boolean })[] {
  return [...text.matchAll(/\s+|\S+/g)].map((m) => ({ text: m[0], word: /\S/.test(m[0]), start: from + m.index, end: from + m.index + m[0].length }));
}

/** The words of `word` with the part of it that lies in one of `marks` in a box of its own. */
function marked(word: Span & { text: string }, marks: readonly { span: Span; name: string }[]): (Node | string)[] {
  const hit = marks.find((m) => meet(word, m.span));
  if (!hit) return [word.text];
  const [from, to] = [Math.max(0, hit.span.start - word.start), Math.min(word.text.length, hit.span.end - word.start)];
  return [word.text.slice(0, from), el("span", { class: hit.name, "data-from": String(hit.span.start), text: word.text.slice(from, to) }), word.text.slice(to)].filter((p) => p !== "");
}

/** True when a piece's new text can take the place of the old one character by character. */
const alike = ({ text, now }: Stretch): boolean => [...text].length === [...now].length;

export function piiText(doc: PiiDoc): PiiText {
  const rows = rowsOf(doc);
  const all = stretches(doc);
  const frames = story(doc);
  const { masked } = doc;
  const after: Risk = masked?.risk ?? doc.risk;
  // The scale has room for the highest level, also when a text's score is low.
  const scale = Math.max(doc.risk.score, 12);
  const share = (n: number): string => `${((100 * n) / scale).toFixed(3)}%`;
  const inPlace = !masked || all.every(alike);

  const wrong = frames.find((f) => f.wrong)?.wrong;
  const marks = [...doc.found.flatMap((f) => (f.label ? [{ span: f.label, name: "pi-label" }] : [])), ...(wrong ? [{ span: wrong, name: "pi-wrong" }] : [])];

  /** One layer of the text. In `now` the pieces are as they are in the new text. */
  const layer = (now: boolean): { root: HTMLElement; words: HTMLElement[]; pieces: Map<number, HTMLElement> } => {
    const words: HTMLElement[] = [];
    const pieces = new Map<number, HTMLElement>();
    const root = el("p", { class: `pi-text ${now ? "pi-now" : "pi-was"}`, dir: "auto" });
    all.forEach((s, k) => {
      const piece = s.found.length ? el("span", { class: "pi-piece", "data-piece": String(s.found[0]), "data-tier": doc.found[s.found[0]].tier }) : null;
      const into = piece ?? root;
      if (piece) {
        pieces.set(k, piece);
        root.append(piece);
      }
      const news = [...s.now];
      let c = 0;
      for (const w of split(now ? s.now : s.text, s.start)) {
        if (!w.word) {
          // A line breaks at a space and nowhere else.
          into.append(el("span", { class: "pi-gap", text: w.text }));
          c += [...w.text].length;
          continue;
        }
        const word = el("span", { class: `pi-word${wide(w.text) > LONG ? " pi-long" : ""}` });
        if (piece && masked && inPlace) {
          // Both characters of a place are there from the start, so the line never moves.
          for (const char of w.text) {
            const next = news[c++];
            word.append(char === next ? char : el("span", { class: "pi-cell" }, el("i", { class: "pi-old", text: char }), el("i", { class: "pi-new", text: next })));
          }
        } else word.append(...marked(w, piece ? [] : marks));
        words.push(word);
        into.append(word);
      }
    });
    return { root, words, pieces };
  };
  const was = layer(false);
  const now = masked && !inPlace ? layer(true) : null;
  const scan = el("i", { class: "pi-scan" });
  const letter = el("div", { class: "pi-letter" }, was.root, now?.root, scan);

  let sum = 0;
  const bars = rows.map(({ risk }) => {
    const bar = el("i", { class: "pi-bar", style: `left: ${share(sum)}; width: ${share(risk.points)}` });
    sum += risk.points;
    return bar;
  });
  const pointsOf = rows.map(({ risk }) => el("b", { class: "pi-points", text: points(risk.points) }));
  const rowEls = rows.map((r, k) =>
    el("div", { class: "pi-row", "data-row": String(k), "data-tier": doc.found[r.found[0]].tier }, el("span", { class: "pi-name", text: `${one(r.kind)}${r.found.length > 1 ? ` ×${r.found.length}` : ""}` }), el("span", { class: "pi-by", text: [...new Set(r.found.map((i) => knownBy(doc.found[i])))].join(", ") }), el("span", { class: "pi-track" }, bars[k]), pointsOf[k]),
  );
  const level = el("span", { class: "pi-level", text: doc.risk.level });
  const total = el("b", { class: "pi-points", text: points(doc.risk.score) });
  const pin = el("i", { class: "pi-pin" });
  const levels = LEVELS.map(([name, from]) => el("i", { class: "pi-mark", style: `left: ${share(from)}`, "data-level": name, text: String(from) }));
  const totalRow = el("div", { class: "pi-row pi-total", "data-row": String(rows.length) }, el("span", { class: "pi-name", text: "score" }), level, el("span", { class: "pi-track" }, levels, pin), total);
  const list = el("div", { class: "pi-rows" }, rowEls, rows.length ? totalRow : null);

  // For a screen reader the text is in its box, and what was found is in the reading line and the table. The new text gets a paragraph of its own.
  const root = el("div", { class: `pi-picture${masked ? " pi-masks" : ""}`, tabindex: "0", role: "group", "aria-label": "The text and the PII in it. Left and Right walk the pieces that were found, Up and Down the kinds and the score." }, el("div", { class: "pi-field", "aria-hidden": "true" }, letter, list), masked && el("p", { class: "pi-spoken", text: `The new text: ${masked.text}` }));

  let frame: Frame = frames[0];
  let focus: Focus | null = null;
  let tell: (focus: Focus | null, by: By) => void = () => {};
  let counting: Move | null = null;
  const moves = wordMoves();

  /** Lights what is read, or what the frame is about. */
  const light = (): void => {
    const lit = focus === null ? frame.lit : "piece" in focus ? [focus.piece] : rows[focus.row]?.found;
    const has = (which: readonly number[]): boolean => lit === undefined || which.some((i) => lit.includes(i));
    root.classList.toggle("pi-lit", lit !== undefined);
    for (const l of [was, now]) l?.pieces.forEach((p, k) => p.classList.toggle("lit", has(all[k].found)));
    rowEls.forEach((r, k) => r.classList.toggle("lit", has(rows[k].found)));
    // With a piece its own label lights up, and in the frame about labels those of all its pieces.
    const labels = new Set(focus !== null || frame.stage === "labelled" ? lit?.map((i) => String(doc.found[i].label?.start)) : []);
    for (const label of letter.querySelectorAll<HTMLElement>(".pi-label")) label.classList.toggle("lit", labels.has(label.dataset.from ?? ""));
  };

  /** Puts the bars and the sum at `part` of the way to the score `to`. */
  const score = (to: Risk, part: number): void => {
    const at = to.score * part;
    let from = 0;
    rows.forEach(({ kind }, k) => {
      const its = to.kinds.find((r) => r.kind === kind)?.points ?? 0;
      const shown = Math.min(its, Math.max(0, at - from));
      bars[k].style.left = share(from);
      bars[k].style.width = share(shown);
      bars[k].classList.toggle("pi-none", shown === 0);
      pointsOf[k].textContent = points(shown);
      pointsOf[k].classList.toggle("pi-none", shown === 0);
      from += its;
    });
    pin.style.left = share(at);
    total.textContent = points(at);
    const name = part < 1 ? ([...LEVELS].reverse().find(([, least]) => at >= least)?.[0] ?? (at > 0 ? "low" : "none")) : to.level;
    level.textContent = name;
    totalRow.dataset.level = name;
  };

  /** The lines of these words, each with how far along the text it starts. */
  const lines = (words: readonly HTMLElement[]): { left: number; right: number; top: number; from: number }[] => {
    const out: { left: number; right: number; top: number; from: number }[] = [];
    for (const w of words) {
      const last = out[out.length - 1];
      const [left, right] = [w.offsetLeft, w.offsetLeft + w.offsetWidth];
      if (last && Math.abs(last.top - w.offsetTop) < 6) last.right = Math.max(last.right, right);
      else out.push({ left, right, top: w.offsetTop, from: last ? last.from + last.right - last.left : 0 });
    }
    return out;
  };

  /** A light reads these words in `ms`. What comes back tells when it has passed a piece. */
  const pass = (words: readonly HTMLElement[], ms: number): ((piece: HTMLElement) => number) => {
    const its = lines(words);
    if (!its.length) return () => 0;
    const end = its[its.length - 1];
    const way = end.from + end.right - end.left;
    const steps = its.flatMap((l) => [0, l.right - l.left].map((along) => ({ transform: `translate(${l.left + along}px, ${l.top}px)`, opacity: 1, offset: (l.from + along) / way })));
    moves.animate(scan, steps, { duration: ms, fill: "none" });
    return (piece) => {
      const all = piece.querySelectorAll<HTMLElement>(".pi-word");
      const last = all[all.length - 1] ?? piece;
      const line = its.find((l) => Math.abs(l.top - last.offsetTop) < 6) ?? end;
      return (ms * (line.from + last.offsetLeft + last.offsetWidth - line.left)) / way;
    };
  };

  /** The light reads the text, and each piece shows, with its row, when the light has passed it. */
  const read = (ms: number): void => {
    const passed = pass(was.words, ms * READ);
    const seen = new Set<number>();
    was.pieces.forEach((piece, k) => {
      const delay = passed(piece);
      moves.animate(piece, [{ backgroundColor: "transparent", boxShadow: "none" }, { backgroundColor: "color-mix(in srgb, var(--tier) 55%, transparent)", offset: 0.25 }, {}], { duration: 700, delay });
      for (const [r, { found }] of rows.entries()) {
        if (seen.has(r) || !all[k].found.some((i) => found.includes(i))) continue;
        seen.add(r);
        moves.animate(rowEls[r], [{ opacity: 0, transform: "translateY(-10px)" }, { opacity: 1, transform: "none" }], { duration: 380, delay, easing: "ease-out" });
      }
    });
  };

  /** Every character of a piece turns over, one after another. */
  const flip = (ms: number): void => {
    const pieces = [...was.pieces.values()];
    pieces.forEach((piece, p) => {
      const cells = [...piece.querySelectorAll(".pi-cell")];
      const start = (ms * 0.42 * p) / Math.max(1, pieces.length - 1);
      cells.forEach((cell, k) => {
        const delay = start + (ms * 0.34 * k) / Math.max(1, cells.length);
        const [old, next] = [cell.firstElementChild as Element, cell.lastElementChild as Element];
        moves.animate(old, [{ visibility: "visible", transform: "rotateX(0)" }, { visibility: "visible", transform: "rotateX(90deg)" }], { duration: ms * 0.09, delay, easing: "ease-in" });
        moves.animate(next, [{ transform: "rotateX(-90deg)" }, { transform: "none" }], { duration: ms * 0.11, delay: delay + ms * 0.09, easing: "ease-out" });
      });
    });
  };

  /** The placeholders take their places, and the words between them close up. */
  const close = (ms: number, before: readonly DOMRect[]): void => {
    if (!now) return;
    const box = letter.getBoundingClientRect();
    /** A word that goes: a copy of it, where it was, that fades. */
    const leave = (word: HTMLElement, from: DOMRect, delay: number, cls: string): void => {
      const copy = moves.pass(letter, el("span", { class: cls, text: word.textContent ?? "" }));
      copy.style.left = `${from.left - box.left}px`;
      copy.style.top = `${from.top - box.top}px`;
      moves.animate(copy, [{ opacity: 1, transform: "none" }, { opacity: 0, transform: "translateY(-7px)" }], { duration: ms * 0.24, delay, easing: "ease-in", fill: "both" });
    };
    // The words between the pieces are the same ones in both layers, in the same order.
    now.words.filter((w) => !w.closest(".pi-piece")).forEach((word, k) => {
      const [from, is] = [before[k], word.getBoundingClientRect()];
      const dx = from.left - is.left;
      const same = Math.abs(from.top - is.top) < 2;
      if (same && Math.abs(dx) < 0.5) return;
      // A word that stays on its line slides along it. One that changes its line would pass through the others, so it goes and comes.
      if (same) return moves.animate(word, [{ transform: `translateX(${dx}px)` }, { transform: "none" }], { duration: ms * 0.4, delay: ms * 0.28, easing: TRAVEL });
      leave(word, from, ms * 0.14, "pi-gone pi-plain");
      moves.animate(word, [{ opacity: 0 }, { opacity: 1 }], { duration: ms * 0.22, delay: ms * 0.56 });
    });
    was.pieces.forEach((piece, k) => {
      for (const word of piece.querySelectorAll<HTMLElement>(".pi-word")) leave(word, word.getBoundingClientRect(), 0, "pi-gone");
      const holder = now.pieces.get(k);
      if (holder) moves.animate(holder, [{ opacity: 0, transform: "scale(0.5)" }, { opacity: 1, transform: "scale(1.12)", offset: 0.7 }, { opacity: 1, transform: "none" }], { duration: ms * 0.3, delay: ms * 0.6, easing: "ease-out" });
    });
  };

  const show = (to: Frame, ms: number): void => {
    moves.stop();
    counting?.stop();
    counting = null;
    const before = ms > 0 && to.stage === "masked" && now ? was.words.filter((w) => !w.closest(".pi-piece")).map((w) => w.getBoundingClientRect()) : null;
    frame = to;
    root.dataset.stage = to.stage;
    root.toggleAttribute("data-found", FOUND.includes(to.stage));
    root.toggleAttribute("data-now", to.stage === "masked" || to.stage === "again");
    root.classList.toggle("pi-refused", to.wrong !== undefined);
    const scored = to.stage === "score" || to.stage === "masked" || to.stage === "again";
    root.toggleAttribute("data-scored", scored);
    light();
    if (rows.length) {
      if (ms > 0 && to.stage === "score") counting = move(ms * 0.85, (s) => score(doc.risk, s * s * (3 - 2 * s)), () => root.isConnected, () => score(doc.risk, 1));
      else if (ms > 0 && to.stage === "again" && !after.score) counting = move(ms * READ, (s) => score(doc.risk, 1 - s * s * (3 - 2 * s)), () => root.isConnected, () => score(after, 1));
      else score(to.stage === "again" ? after : doc.risk, scored ? 1 : 0);
    }
    if (!(ms > 0)) return;
    if (to.stage === "found") read(ms);
    if (to.stage === "masked") before ? close(ms, before) : flip(ms);
    // The new text is read as the old one was, and the score goes with the light.
    if (to.stage === "again") pass((now ?? was).words, ms * READ);
  };

  const under = (e: Event): Focus | null => {
    const at = (e.target as Element | null)?.closest?.("[data-piece], [data-row]");
    if (!at || !root.contains(at)) return null;
    const row = at.getAttribute("data-row");
    return row === null ? { piece: Number(at.getAttribute("data-piece")) } : { row: Number(row) };
  };
  // The row after the last kind is the score.
  pictureWalk(root, under, (from, key) => keyFrom(doc.found.length, rows.length + 1, from, key), (to, by) => tell(to, by));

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
