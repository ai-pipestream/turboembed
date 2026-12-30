// The angle between two vectors, shown by the minute hand of a watch. A
// cosine of 0.999964 says little to most people, and an angle of 0.49
// degrees can be seen, if only just. It is easier to see on the small
// dial for the seconds, whose hand turns 60 times as far.

/** How long the minute hand takes for one degree, in seconds: it goes round once in an hour. */
export const SECONDS_PER_DEGREE = 10;

/** The cosine of two vectors and the angle between them, in degrees from 0 to 180. */
export interface Apart {
  cosine: number;
  degrees: number;
}

/**
 * How far apart two vectors point. Near 0 degrees a cosine is so close
 * to 1 that its arc cosine has lost most of the digits, so the angle is
 * taken from the distance between the two vectors at length 1: that is
 * the chord of the angle, twice the sine of its half.
 */
export function apart(a: ArrayLike<number>, b: ArrayLike<number>): Apart {
  if (a.length !== b.length) throw new Error(`one vector has ${a.length} numbers and the other ${b.length}, so there is no angle between them`);
  let [aa, bb, ab] = [0, 0, 0];
  for (let i = 0; i < a.length; i++) {
    aa += a[i] * a[i];
    bb += b[i] * b[i];
    ab += a[i] * b[i];
  }
  const [la, lb] = [Math.sqrt(aa), Math.sqrt(bb)];
  if (!(la > 0 && lb > 0)) throw new Error("a vector of zeros points nowhere, so it has no angle to another: the model knows no word of the text");
  let square = 0;
  for (let i = 0; i < a.length; i++) square += (a[i] / la - b[i] / lb) ** 2;
  const degrees = (2 * Math.asin(Math.min(1, Math.sqrt(square) / 2)) * 180) / Math.PI;
  return { cosine: Math.min(1, Math.max(-1, ab / (la * lb))), degrees };
}

/** The largest difference between two numbers in the same place of two vectors. */
export function largestGap(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let most = 0;
  for (let i = 0; i < a.length; i++) most = Math.max(most, Math.abs(a[i] - b[i]));
  return most;
}

/** `x` with two digits that count, never written with an exponent: 0.0015, 0.000061. */
export function counting(x: number): string {
  if (!(x > 0)) return "0";
  // Rounded first: 0.0999 has its two digits as 0.10, and not as 0.100.
  const places = 1 - Math.floor(Math.log10(Number(x.toPrecision(2))));
  return x.toFixed(Math.min(20, Math.max(0, places)));
}

/** An angle for the page: `24.16°`, `0.49°`. Below a tenth of a degree two decimals would hide it, so there it has two digits that count: `0.000061°`. */
export const degreesOf = (degrees: number): string => `${degrees < 0.095 ? counting(degrees) : degrees.toFixed(2)}°`;

/** A cosine with six decimals, in which even the faster copies of a model differ from the first. */
export const cosineOf = (cosine: number): string => cosine.toFixed(6);

/** A number for a sentence that says "about": `62`, `1,700`. */
export const roughly = (x: number): string => Number(x.toPrecision(2)).toLocaleString("en-US");

/** How many times as large `a` is as `b`: `4.2`, `49`, `110,000`. */
export function timesOf(a: number, b: number): string {
  const times = a / b;
  return times < 9.95 ? times.toFixed(1) : times < 999.5 ? String(Math.round(times)) : roughly(times);
}

/** The most seconds that a small hand goes in ticks. More than that it goes in one sweep. */
const TICKS = 10;
/** The share of a tick in which the hand moves. The rest of it, it stands. */
const JUMP = 0.42;

/**
 * Where the hands are when `share` of their move to `seconds` is done,
 * in seconds. A few seconds are ticked off one by one, as a watch does.
 * Minutes go by in one sweep that starts and ends slowly.
 */
export function onTheWay(seconds: number, share: number): number {
  if (share >= 1) return seconds;
  if (share <= 0) return 0;
  if (seconds > TICKS) return seconds * (share < 0.5 ? 4 * share ** 3 : 1 - (-2 * share + 2) ** 3 / 2);
  const ticks = Math.max(1, Math.ceil(seconds - 0.05));
  const at = share * ticks;
  const tick = Math.floor(at);
  const from = tick;
  const to = Math.min(seconds, tick + 1);
  const moved = Math.min(1, (at - tick) / JUMP);
  return from + (to - from) * (1 - (1 - moved) ** 3);
}
