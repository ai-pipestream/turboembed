// A text cut to fit a label, shared by the tabs and the lessons.

// Cuts `t` to at most `n` characters, the last an ellipsis when it was cut.
// A character is a grapheme cluster where the browser has Intl.Segmenter,
// else a code point, so a cut never splits a surrogate pair (and, with
// graphemes, never an emoji sequence or a letter from its combining mark).
export function short(t: string, n = 28): string {
  const chars = typeof Intl !== "undefined" && Intl.Segmenter
    ? Array.from(new Intl.Segmenter(undefined, { granularity: "grapheme" }).segment(t), (g) => g.segment)
    : Array.from(t);
  return chars.length > n ? chars.slice(0, n - 1).join("") + "\u2026" : t;
}
