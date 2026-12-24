// What a figure reads stays in sight (docs/manual.md, "The rules every
// block keeps"). Each figure has one line of text that reads what the
// reader points at. In a tall figure, and at a row of a long table, that
// line may be off the screen. Its words are then also shown in a bar at
// the edge of the window, until the line comes into sight, nothing is
// read any more, or the figure has left the window. Escape puts the bar
// away, and so does a tap on something that reads nothing.
//
// The bar is for the eye alone: a screen reader hears the line itself.
// A pointer goes through the bar to what is under it.
//
// The line keeps the room of the tallest reading it has had. A table
// under it would otherwise move at each reading of another height, away
// from the finger or the mouse that is on it.

import { byFinger, lastPlace, tapsRead } from "./pointing.js";
import { walkedRow } from "./rowwalk.js";

type Edge = "top" | "bottom";

/** Where something is in the window, in CSS pixels from its top. */
interface Band {
  top: number;
  bottom: number;
}

/** The space between the bar and the edge of the window (manual.css has the same), and between the bar and what is pointed at. */
const MARGIN = 8;
const CLEAR = 20;

/**
 * The edge of a window `high` px high where a bar `bar` px high goes: the
 * one on the side of `line`, the figure's own line, unless the bar would
 * cover `eye` there, which is what the reader points at or walked to.
 */
export function barEdge(line: Band, high: number, bar: number, eye: Band | null): Edge {
  const near: Edge = line.top < 0 ? "top" : "bottom";
  const far: Edge = near === "top" ? "bottom" : "top";
  const covers = (edge: Edge): boolean => eye !== null && (edge === "top" ? eye.top < bar + CLEAR : eye.bottom > high - bar - CLEAR);
  return covers(near) && !covers(far) ? far : near;
}

/** The line that reads something now, and its words when it was last told to. */
let reading: HTMLElement | null = null;
let said = "";
/** The edge the bar went to for this reading. It stays there while the page scrolls. */
let edge: Edge | null = null;
/** True when the reader has put the bar away. The next reading brings it back. */
let away = false;
/** How often a figure has read something, to tell a click that reads from one that does not. */
let readings = 0;
/** The state of the reader's last input: a key, and the click whose listeners are running. */
let keyed = false;
let clicking = false;

/** The lines whose room was set. */
const roomy = new Set<HTMLElement>();

let bar: HTMLElement | null = null;
let replaced: MutationObserver | null = null;
let asked = false;

/** Puts the bar where it belongs before the next paint, once however often it is asked. */
function later(): void {
  if (asked || (!reading && !bar?.classList.contains("on"))) return;
  asked = true;
  requestAnimationFrame(() => {
    asked = false;
    place();
  });
}

function make(): HTMLElement {
  const made = document.createElement("div");
  made.className = "turbo-readbar";
  made.setAttribute("aria-hidden", "true");
  document.body.append(made);
  return made;
}

function place(): void {
  const area = reading?.closest<HTMLElement>(".turbo-answer");
  // An answer that was replaced took its line with it.
  if (!area) reading = null;
  if (reading) reading.style.minHeight = `${reading.offsetHeight}px`;
  const high = innerHeight;
  const own = reading?.getBoundingClientRect();
  const all = area?.getBoundingClientRect();
  if (!reading || !own || !all || away || (own.top >= 0 && own.bottom <= high) || all.bottom <= 0 || all.top >= high) {
    bar?.classList.remove("on");
    edge = null;
    return;
  }
  bar ??= make();
  bar.replaceChildren(...reading.cloneNode(true).childNodes);
  bar.style.left = `${all.left}px`;
  bar.style.width = `${all.width}px`;
  if (!edge) {
    const row = keyed ? walkedRow()?.getBoundingClientRect() : null;
    const at = keyed ? undefined : lastPlace();
    edge = barEdge(own, high, bar.offsetHeight + MARGIN, row ?? (at ? { top: at[1], bottom: at[1] } : null));
  }
  bar.dataset.edge = edge;
  bar.classList.add("on");
}

/**
 * Keeps what `line` reads in sight while the reader points at something,
 * `on`. A figure calls it each time it has written the line; with `on`
 * false, for the prompt or for words of a playing frame, it lets go.
 */
export function keepInSight(line: HTMLElement, on: boolean): void {
  if (!on) {
    if (reading !== line) return;
    reading = null;
    return later();
  }
  readings++;
  const words = line.textContent ?? "";
  // A playing figure writes the same words again at each frame: that is no new reading.
  if (reading !== line || said !== words || clicking) {
    away = false;
    edge = null;
  }
  if (reading !== line) {
    const area = line.closest(".turbo-answer");
    replaced ??= new MutationObserver(later);
    replaced.disconnect();
    if (area) replaced.observe(area, { childList: true });
  }
  reading = line;
  // A line that is off the page would keep its whole figure in memory.
  for (const old of roomy) if (!old.isConnected) roomy.delete(old);
  roomy.add(line);
  said = words;
  later();
}

/** Writes `words` in a figure's `line`, whose prompt is `idle`, and keeps them in sight when they are not the prompt. */
export function readIn(line: HTMLElement, words: string, idle: string): void {
  line.textContent = words;
  keepInSight(line, words !== idle);
}

if (typeof document !== "undefined") {
  addEventListener("scroll", later, { passive: true });
  addEventListener("resize", () => {
    // At another width the readings wrap in another way.
    for (const line of roomy) line.style.minHeight = "";
    roomy.clear();
    later();
  });
  const pointed = (): void => void (keyed = false);
  document.addEventListener("pointermove", pointed, true);
  document.addEventListener("pointerdown", pointed, true);
  document.addEventListener(
    "keydown",
    (e) => {
      keyed = true;
      if (e.key !== "Escape") return;
      away = true;
      later();
    },
    true,
  );
  // A click no figure has read: the reader has gone on to something else, and the bar goes. A mouse may
  // click the part it is over, which is read already, so a mouse has to click outside the figure. A tap
  // on the part that is read already brings the bar back.
  let before = 0;
  let tapped = 0;
  document.addEventListener("click", () => ((before = readings), (tapped = tapsRead()), (clicking = true)), true);
  document.addEventListener("click", (e) => {
    clicking = false;
    if (readings !== before) return;
    const again = tapsRead() !== tapped;
    if (!again && !byFinger() && reading?.closest(".turbo-answer")?.contains(e.target as Node)) return;
    away = !again;
    edge = null;
    later();
  });
}
