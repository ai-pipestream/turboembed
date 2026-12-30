// The letters on the drum of a split-flap cell, in the order in which they
// come round: a cell can only turn forward, so from one letter to another
// it passes those between them. Words pass letters only.

const LETTERS = " ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const ALL = `${LETTERS}0123456789,.-=`;

/** The most letters that a cell shows on its way, so that a turn from A to Z is not much longer than one from A to B. */
const MOST = 3;

/** What a cell shows on its way from one letter to another, with both of them; one letter when it stays. A sign that is not on the drum, such as `?`, is where the blank is. */
export function lettersBetween(from: string, to: string): string[] {
  if (from === to) return [to];
  const drum = LETTERS.includes(from) && LETTERS.includes(to) ? LETTERS : ALL;
  const [a, b] = [Math.max(0, drum.indexOf(from)), Math.max(0, drum.indexOf(to))];
  const way = (b - a + drum.length) % drum.length;
  const passes = Math.min(MOST, Math.max(0, way - 1));
  return [from, ...Array.from({ length: passes }, (_, k) => drum[(a + Math.round(((k + 1) * way) / (passes + 1))) % drum.length]), to];
}
