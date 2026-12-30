// One move of a figure from where it is to where it is going: `step` is
// called with the share of the move done, once per screen refresh, and
// with 1 at the end. A move of no length, which is what a reader who
// asked for reduced motion gets, calls `step(1)` at once and never asks
// the browser for a frame.

/** A move under way. `stop` ends it where it is; a move that has ended ignores it. */
export interface Move {
  stop(): void;
}

/** The share of a move of `ms` done `elapsed` after its start. */
export function share(elapsed: number, ms: number): number {
  if (!(ms > 0)) return 1;
  return Math.min(1, Math.max(0, elapsed / ms));
}

/** Runs `step` from 0 to 1 over `ms`, then `done`. A figure taken off the page (`alive` false) ends its move. */
export function move(ms: number, step: (share: number) => void, alive: () => boolean = () => true, done: () => void = () => {}): Move {
  if (!(ms > 0)) {
    step(1);
    done();
    return { stop() {} };
  }
  let handle = 0;
  let start = -1;
  const tick = (now: number): void => {
    if (!alive()) return;
    if (start < 0) start = now;
    const at = share(now - start, ms);
    step(at);
    if (at < 1) handle = requestAnimationFrame(tick);
    else done();
  };
  handle = requestAnimationFrame(tick);
  return { stop: () => cancelAnimationFrame(handle) };
}
