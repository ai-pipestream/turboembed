// What a mouse points at, a finger taps (docs/manual.md, "The rules every
// block keeps"). A mouse or a pen reads the part it is over, until it
// leaves. A finger is over nothing: it reads the part it taps, the
// reading stays when it lifts, and a finger that scrolls the page reads
// nothing.
//
// A tap is read at its click, the last of its events. By then the browser
// knows that the finger did not scroll, and the focus has moved: the
// `blur` that lets go of what was read before has already run.

type Place = readonly [number, number];
/** An HTML or an SVG element. */
type Part = GlobalEventHandlers;
type Read = (e: PointerEvent) => void;

/**
 * Where on the screen each kind of pointer last moved to or pressed, for
 * the whole page. It is noted from the moment the page's script loads: a
 * reader who clicks Run without moving the mouse again has told the page
 * where the pointer rests.
 */
const last = new Map<string, Place>();
/** The kind of pointer the reader used last. */
let latest = "";

if (typeof document !== "undefined") {
  const note = (e: PointerEvent): void => {
    last.set(e.pointerType, [e.clientX, e.clientY]);
    latest = e.pointerType;
  };
  document.addEventListener("pointermove", note, true);
  document.addEventListener("pointerdown", note, true);
}

/**
 * True when a pointer event at (`x`, `y`) came with the pointer where it
 * last moved to, `at`: the page moved under it, and the pointer did not.
 * An enter that a moving pointer causes comes before its move, so its
 * place is still new.
 */
export function resting(at: Place | undefined, x: number, y: number): boolean {
  return at !== undefined && at[0] === x && at[1] === y;
}

/**
 * True when no reader caused `e`. A page that scrolls sends a mouse at
 * rest an enter for what comes under it and a leave for what goes, both
 * at the place the mouse already had.
 */
export const rests = (e: PointerEvent): boolean => resting(last.get(e.pointerType), e.clientX, e.clientY);

/** Where the pointer the reader used last is, and whether that was a finger. */
export const lastPlace = (): Place | undefined => last.get(latest);
export const byFinger = (): boolean => latest === "touch";

/**
 * True for an event that says nothing of what a mouse points at: a
 * finger's own, and those of a mouse left at rest by a reader who has
 * gone on with a finger, on a laptop with a touch screen.
 */
export const stray = (e: PointerEvent): boolean => e.pointerType === "touch" || (latest === "touch" && rests(e));

/** How many taps a figure has had to read, so that a tap on one of its parts is told from a tap elsewhere. */
let taps = 0;
export const tapsRead = (): number => taps;

/**
 * Calls `read` with the press of a finger or a pen on `part` once it is a
 * tap. The press says where the finger was; a browser may give the click
 * to a button near it.
 */
export function onTap(part: Part, read: Read): void {
  let press: PointerEvent | null = null;
  part.addEventListener("pointerdown", (e) => void (press = e.pointerType === "mouse" ? null : e));
  part.addEventListener("pointercancel", () => void (press = null));
  part.addEventListener("click", () => {
    const tap = press;
    press = null;
    if (!tap) return;
    taps++;
    read(tap);
  });
}

function listen(part: Part, over: "pointerenter" | "pointermove", read: Read, leave: () => void, tap: Read | null): void {
  part.addEventListener(over, (e) => stray(e) || read(e));
  part.addEventListener("pointerleave", (e) => stray(e) || leave());
  if (tap) onTap(part, tap);
}

/**
 * Reads `part` as a whole: `read` when a mouse comes over it or a finger
 * taps it, `leave` when the mouse goes. `tap` is what a tap does where
 * that is something else, or null where the caller sees to taps itself.
 */
export function pointAt(part: Part, read: Read, leave: () => void, tap: Read | null = read): void {
  listen(part, "pointerenter", read, leave, tap);
}

/** The same for an `area` whose parts `read` tells apart by the event's place or target: it is called as the mouse moves. */
export function pointIn(area: Part, read: Read, leave: () => void, tap: Read | null = read): void {
  listen(area, "pointermove", read, leave, tap);
}
