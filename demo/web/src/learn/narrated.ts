// A figure whose frames are told: a sentence over the picture for each
// frame, the clock under it, and one line that reads what the reader
// points at. What the parts of the picture are, and how they are lit, is
// the figure's own. Here is what every such figure does the same way: a
// frame forward moves and a jump does not, the sentence and the line
// keep the room of the longest they can be, what the pointer is over
// goes before what was chosen, choosing something holds the story, and
// what was chosen stays read from frame to frame until Play is pressed.

import { el } from "../dom.js";
import { plain, type Sentence } from "../viz/sentence.js";
import { clock, readingTimes } from "./clock.js";
import { keepInSight } from "./readbar.js";
import type { By } from "./rowwalk.js";
import { worded } from "./worded.js";

/** How a focus was set: by pointing (it lasts while the pointer stays) or by a tap or a key (it stays). */
export type How = "hover" | "pick";

/** How a table's row that was reached `by` something counts. */
export const howOf = (by: By): How => (by === "over" ? "hover" : "pick");

/** The picture of one figure. `F` is what a reader can point at in it. */
export interface Picture<F> {
  frames: readonly { says: Sentence }[];
  /** Sentences that the frames do not say yet and may say later (`again`): room is kept for them too. */
  later?: readonly Sentence[];
  /** How long a frame stays while the figure plays, and how long the move into it takes. */
  frameMs: number;
  moveMs: number;
  /** What the clock plays, for a screen reader. */
  label: string;
  /** What the reading line says while nothing is chosen, and everything else it can say, which it keeps room for. */
  idle: string;
  readings: readonly Sentence[];
  reads(focus: F, frame: number): Sentence;
  /** Draws a frame; `ms` 0 puts it in place at once. */
  show(frame: number, ms: number): void;
  /** Lights what is read now, or nothing, on the frame that is drawn. */
  light(focus: F | null, frame: number): void;
}

export interface Narrated<F> {
  /** The sentences' box, the clock and the reading line's box, for the figure to place. */
  says: HTMLElement;
  clock: HTMLElement;
  line: HTMLElement;
  /** Reads what the reader points at or chose; null for nothing. */
  point(focus: F | null, how: How): void;
  /** Goes to a frame, as the scrubber does, which also ends the play. */
  seek(frame: number): void;
  /** Says and reads the frame that is drawn again, for a figure whose `frames` have changed since. */
  again(): void;
}

/** How many of the longest readings the line keeps room for: a line breaks where a word ends, so the longest is not always the tallest. */
const ROOMS = 12;

/** Tells `picture`. `reduced` is whether the reader asked for reduced motion. */
export function narrated<F>(picture: Picture<F>, reduced: boolean): Narrated<F> {
  const { frames } = picture;
  const says = el("p", { class: "turbo-says vt-says", role: "status" });
  const saysBox = el("div", { class: "vt-says-box" }, says, el("div", { class: "vt-room", "aria-hidden": "true" }, [...frames.map((f) => f.says), ...(picture.later ?? [])].map((s) => el("p", { class: "turbo-says" }, worded(s)))));
  const idle: Sentence = [picture.idle];
  const longest = [idle, ...picture.readings]
    .map((reading) => ({ reading, size: plain(reading).length }))
    .sort((a, b) => b.size - a.size)
    .slice(0, ROOMS);
  const line = el("p", { class: "turbo-pointed vt-reads", "aria-live": "off" });
  const lineBox = el("div", { class: "vt-reads-box" }, line, longest.map((l) => el("p", { class: "turbo-pointed vt-room", "aria-hidden": "true" }, worded(l.reading))));

  let at = 0;
  let picked: F | null = null;
  let hovered: F | null = null;
  const render = (): void => {
    const focus = hovered ?? picked;
    picture.light(focus, at);
    line.replaceChildren(...worded(focus === null ? idle : picture.reads(focus, at)));
    keepInSight(line, focus !== null);
    // The line is read aloud only for what was reached with the keys or held with a tap, never for the pointer passing.
    line.setAttribute("aria-live", hovered === null && picked !== null ? "polite" : "off");
  };

  let first = true;
  const ticker = clock(
    frames.length,
    (frame) => {
      const forward = frame === at + 1;
      at = frame;
      picture.show(frame, first || reduced || !forward ? 0 : picture.moveMs);
      first = false;
      says.replaceChildren(...worded(frames[at].says));
      render();
    },
    { ms: picture.frameMs, times: readingTimes(frames.map((f) => plain(f.says)), picture.frameMs, picture.moveMs, 0), label: picture.label, reduced, autoplay: true },
  );
  const play = ticker.querySelector<HTMLButtonElement>(".turbo-play");
  play?.addEventListener("click", () => {
    if (play.textContent !== "Pause" || picked === null) return;
    picked = null;
    render();
  });
  const scrub = ticker.querySelector<HTMLInputElement>("input[type=range]");

  return {
    says: saysBox,
    clock: ticker,
    line: lineBox,
    point(focus, how) {
      if (how === "hover") hovered = focus;
      else {
        picked = focus;
        hovered = null;
        // What the reader chooses holds the story where it is.
        if (focus !== null && play?.textContent === "Pause") play.click();
      }
      render();
    },
    seek(frame) {
      if (!scrub) return;
      scrub.value = String(frame);
      scrub.dispatchEvent(new Event("input"));
    },
    again() {
      says.replaceChildren(...worded(frames[at].says));
      render();
    },
  };
}
