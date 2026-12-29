// The clock of a figure that moves: Play, Pause, Step and a scrubber
// over its frames. The reader plays it; nothing moves by itself. A
// figure that is the answer to the reader's own Run press may ask to
// start playing (`autoplay`): the press is what started it. With
// `prefers-reduced-motion` the figure opens on its last frame, the
// finished picture, and has no Play: Step and the scrubber remain.
//
// The state is apart from the controls, so it is tested with no page.

import { el } from "../dom.js";

/** Where a figure is: the frame shown, of how many, and whether it is playing. */
export interface Clock {
  frame: number;
  frames: number;
  playing: boolean;
}

/** What the reader, or the passing of one interval (`tick`), does to a clock. */
export type Press = "play" | "pause" | "step" | "back" | "tick" | { seek: number };

/**
 * Where a figure opens: stopped on its first frame, or on its last where
 * motion is to be reduced. With `autoplay` it opens playing from its
 * first frame, unless motion is to be reduced or it has one frame.
 */
export function rest(frames: number, reduced: boolean, autoplay = false): Clock {
  const n = Math.max(1, Math.floor(frames));
  return { frame: reduced ? n - 1 : 0, frames: n, playing: autoplay && !reduced && n > 1 };
}

/**
 * The clock after `p`. Play on the last frame starts over. A tick moves
 * one frame while playing and stops on the last. Step, Back and the
 * scrubber stop the play: the reader has taken the figure in hand.
 */
export function press(c: Clock, p: Press): Clock {
  const last = c.frames - 1;
  const at = (frame: number): number => (Number.isFinite(frame) ? Math.min(last, Math.max(0, Math.round(frame))) : c.frame);
  if (p === "play") return { ...c, frame: c.frame >= last ? 0 : c.frame, playing: last > 0 };
  if (p === "pause") return { ...c, playing: false };
  if (p === "step") return { ...c, frame: at(c.frame + 1), playing: false };
  if (p === "back") return { ...c, frame: at(c.frame - 1), playing: false };
  if (p === "tick") return c.playing ? { ...c, frame: at(c.frame + 1), playing: c.frame + 1 < last } : c;
  return { ...c, frame: at(p.seek), playing: false };
}

/** How long a frame takes to read aloud at an even pace: this much per word. */
export const MS_PER_WORD = 260;

/**
 * How long a frame that says `sentence` stays while playing: its
 * figure's fixed time `present`, or longer when the sentence needs it,
 * the strip's move of `move` and then `MS_PER_WORD` for each word.
 */
export function readingTime(sentence: string, present: number, move: number): number {
  return Math.max(present, move + MS_PER_WORD * wordsOf(sentence).length);
}

const wordsOf = (sentence: string): string[] => sentence.split(/\s+/).filter(Boolean);

/**
 * How many words of `sentence` its reader has not just read in
 * `before`: each word of `before` stands for one word of `sentence`.
 */
export function fresh(sentence: string, before: string): number {
  const had = new Map<string, number>();
  for (const word of wordsOf(before)) had.set(word, (had.get(word) ?? 0) + 1);
  let count = 0;
  for (const word of wordsOf(sentence)) {
    const left = had.get(word) ?? 0;
    if (left > 0) had.set(word, left - 1);
    else count += 1;
  }
  return count;
}

/**
 * How long each frame of a story stays while playing, from its
 * sentences in order. A reader reads what is new, so the words a
 * sentence shares with the one before it are not counted again: a story
 * that says one sentence over with other numbers moves at the pace of
 * its numbers, and a frame with a sentence of its own stays as long as
 * `readingTime` says. No frame stays less than `present`. `opening` is
 * the move of the first frame: 0 for a figure whose first frame is
 * there at once.
 */
export function readingTimes(sentences: string[], present: number, move: number, opening = move): number[] {
  return sentences.map((sentence, k) => Math.max(present, (k > 0 ? move : opening) + MS_PER_WORD * fresh(sentence, k > 0 ? sentences[k - 1] : "")));
}

/** How the clock reads, for the page and for a screen reader. */
export function reading(c: Clock): string {
  return `Frame ${c.frame + 1} of ${c.frames}`;
}

/**
 * The controls of a figure with `frames` frames. `draw` is called with
 * the frame to show, now and at every change. `ms` is how long a frame
 * stays while playing; `times`, when given, is how long each frame
 * stays, and a frame it has no time for stays `ms`. `reduced` is read from the reader's settings
 * when it is left out. `autoplay` is for a figure a Run press brings
 * up: it opens playing.
 */
export function clock(frames: number, draw: (frame: number) => void, options: { ms?: number; times?: number[]; label?: string; reduced?: boolean; autoplay?: boolean } = {}): HTMLElement {
  const reduced = options.reduced ?? matchMedia("(prefers-reduced-motion: reduce)").matches;
  let state = rest(frames, reduced, options.autoplay);
  const play = el("button", { type: "button", class: "turbo-play", text: "Play" });
  play.hidden = reduced || state.frames < 2;
  const back = el("button", { type: "button", class: "turbo-back", text: "Back" });
  const step = el("button", { type: "button", class: "turbo-step", text: "Step" });
  const scrub = el("input", { type: "range", min: "0", max: String(state.frames - 1), step: "1", "aria-label": `${options.label ?? "Figure"}: frame` });
  const says = el("span", { class: "turbo-frame", role: "status" });
  const root = el("div", { class: "turbo-clock" }, play, back, step, scrub, says);
  let timer: ReturnType<typeof setTimeout> | null = null;
  const stays = (frame: number): number => options.times?.[frame] ?? options.ms ?? 700;
  const show = (next: Clock): void => {
    const moved = next.frame !== state.frame;
    state = next;
    play.textContent = state.playing ? "Pause" : "Play";
    scrub.value = String(state.frame);
    says.textContent = reading(state);
    // The slider counts from 0 and the page from 1: a screen reader is told the page's words.
    scrub.setAttribute("aria-valuetext", reading(state));
    back.disabled = state.frame === 0;
    step.disabled = state.frame === state.frames - 1;
    // One timer per frame shown, for as long as that frame stays.
    if (state.playing && (timer === null || moved)) {
      if (timer !== null) clearTimeout(timer);
      timer = setTimeout(() => {
        timer = null;
        // A figure taken off the page takes its timer with it.
        if (root.isConnected) show(press(state, "tick"));
        else show(press(state, "pause"));
      }, stays(state.frame));
    } else if (!state.playing && timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
    if (moved) draw(state.frame);
  };
  play.addEventListener("click", () => show(press(state, state.playing ? "pause" : "play")));
  back.addEventListener("click", () => show(press(state, "back")));
  step.addEventListener("click", () => show(press(state, "step")));
  scrub.addEventListener("input", () => show(press(state, { seek: Number(scrub.value) })));
  draw(state.frame);
  show(state);
  return root;
}
