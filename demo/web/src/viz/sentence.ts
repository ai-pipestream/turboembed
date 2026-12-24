// A sentence of a figure in its parts: words, and names such as a
// step's, which a page sets as code. The parts are data, so what a
// figure says is tested without a page.

/** A name that a page sets as code. */
export interface Code {
  readonly code: string;
}

/** A sentence, in order. */
export type Sentence = readonly (string | Code)[];

export const code = (name: string): Code => ({ code: name });

/** Builds a sentence from a template: `` say`The step ${code("nfkc")} ran.` ``. A sentence put into another goes in as its parts. */
export function say(words: TemplateStringsArray, ...parts: readonly (string | number | Code | Sentence)[]): Sentence {
  const out: (string | Code)[] = [];
  const add = (part: string | Code): void => {
    const last = out[out.length - 1];
    if (typeof part === "string" && typeof last === "string") out[out.length - 1] = last + part;
    else if (part !== "") out.push(part);
  };
  words.forEach((text, i) => {
    add(text);
    if (i >= parts.length) return;
    const part = parts[i];
    if (typeof part === "number") add(String(part));
    else if (typeof part === "string" || "code" in part) add(part);
    else part.forEach(add);
  });
  return out;
}

/** The sentence as plain text. */
export const plain = (sentence: Sentence): string => sentence.map((p) => (typeof p === "string" ? p : p.code)).join("");
