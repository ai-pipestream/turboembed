// The clock of a figure that moves: Play, Pause, Step and a scrubber
// over its frames. The reader plays it; nothing moves by itself. With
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

/** Where a figure opens: stopped on its first frame, or on its last where motion is to be reduced. */
export function rest(frames: number, reduced: boolean): Clock {
  const n = Math.max(1, Math.floor(frames));
  return { frame: reduced ? n - 1 : 0, frames: n, playing: false };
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

/** How the clock reads, for the page and for a screen reader. */
export function reading(c: Clock): string {
  return `Frame ${c.frame + 1} of ${c.frames}`;
}

/**
 * The controls of a figure with `frames` frames. `draw` is called with
 * the frame to show, now and at every change. `ms` is how long a frame
 * stays while playing. `reduced` is read from the reader's settings
 * when it is left out.
 */
export function clock(frames: number, draw: (frame: number) => void, options: { ms?: number; label?: string; reduced?: boolean } = {}): HTMLElement {
  const reduced = options.reduced ?? matchMedia("(prefers-reduced-motion: reduce)").matches;
  let state = rest(frames, reduced);
  const play = el("button", { type: "button", class: "turbo-play", text: "Play" });
  play.hidden = reduced || state.frames < 2;
  const back = el("button", { type: "button", class: "turbo-back", text: "Back" });
  const step = el("button", { type: "button", class: "turbo-step", text: "Step" });
  const scrub = el("input", { type: "range", min: "0", max: String(state.frames - 1), step: "1", "aria-label": `${options.label ?? "Figure"}: frame` });
  const says = el("span", { class: "turbo-frame", role: "status" });
  const root = el("div", { class: "turbo-clock" }, play, back, step, scrub, says);
  let timer: ReturnType<typeof setInterval> | null = null;
  const show = (next: Clock): void => {
    const moved = next.frame !== state.frame;
    state = next;
    play.textContent = state.playing ? "Pause" : "Play";
    scrub.value = String(state.frame);
    says.textContent = reading(state);
    back.disabled = state.frame === 0;
    step.disabled = state.frame === state.frames - 1;
    if (state.playing && timer === null) {
      timer = setInterval(() => {
        // A figure taken off the page takes its timer with it.
        if (root.isConnected) show(press(state, "tick"));
        else show(press(state, "pause"));
      }, options.ms ?? 700);
    } else if (!state.playing && timer !== null) {
      clearInterval(timer);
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
