// The server's answers for the telegram of the normalization lesson
// (manual/text/normalization.md): the text of every view and the edits
// that made it, `[start, end)` in the view before and in the view, and
// the views of each query. `TELEGRAM` has the lesson's four steps in the
// lesson's order, and `SPACES_FIRST` has the whitespace step first.

import type { Edit } from "../src/viz/views.js";
import { normDoc, type NormDoc } from "../src/viz/normstory.js";

/** One answer: the steps as they were asked for, each view's text, and each step's edits. */
export interface Answered {
  steps: string[];
  texts: string[];
  edits: [number, number, number, number][][];
  queries: { typed: string; texts: string[] }[];
}

export const TELEGRAM: Answered = {
  steps: ["turbo:normalize:invisible","turbo:normalize:nfkc","turbo:normalize:whitespace","turbo:normalize:case-fold"],
  texts: [
    "Suez a\u0300 Londres. Rowan, directeur police, adminis\u00adtration centrale, Scotland place.\nJe \ufb01le voleur de Banque, Phileas\u00a0Fogg. Envoyez sans retard mandat \u200b\nd'arrestation a\u0300 Bombay (Inde anglaise). Fix, de\u0301tective.",
    "Suez a\u0300 Londres. Rowan, directeur police, administration centrale, Scotland place.\nJe \ufb01le voleur de Banque, Phileas\u00a0Fogg. Envoyez sans retard mandat \nd'arrestation a\u0300 Bombay (Inde anglaise). Fix, de\u0301tective.",
    "Suez à Londres. Rowan, directeur police, administration centrale, Scotland place.\nJe file voleur de Banque, Phileas Fogg. Envoyez sans retard mandat \nd'arrestation à Bombay (Inde anglaise). Fix, détective.",
    "Suez à Londres. Rowan, directeur police, administration centrale, Scotland place. Je file voleur de Banque, Phileas Fogg. Envoyez sans retard mandat d'arrestation à Bombay (Inde anglaise). Fix, détective.",
    "suez à londres. rowan, directeur police, administration centrale, scotland place. je file voleur de banque, phileas fogg. envoyez sans retard mandat d'arrestation à bombay (inde anglaise). fix, détective.",
  ],
  edits: [
    [[50, 52, 50, 50], [155, 158, 153, 153]],
    [[5, 8, 5, 7], [87, 90, 86, 88], [118, 120, 116, 117], [168, 171, 165, 167], [202, 205, 198, 200]],
    [[82, 83, 82, 83], [149, 151, 149, 150]],
    [[0, 1, 0, 1], [8, 9, 8, 9], [17, 18, 17, 18], [67, 68, 67, 68], [83, 84, 83, 84], [101, 102, 101, 102], [109, 110, 109, 110], [117, 118, 117, 118], [123, 124, 123, 124], [167, 168, 167, 168], [175, 176, 175, 176], [191, 192, 191, 192]],
  ],
  queries: [
    { typed: "administration", texts: ["administration", "administration", "administration", "administration", "administration"] },
    { typed: "détective", texts: ["détective", "détective", "détective", "détective", "détective"] },
    { typed: "file", texts: ["file", "file", "file", "file", "file"] },
    { typed: "Phileas Fogg", texts: ["Phileas Fogg", "Phileas Fogg", "Phileas Fogg", "Phileas Fogg", "phileas fogg"] },
    { typed: "mandat d'arrestation", texts: ["mandat d'arrestation", "mandat d'arrestation", "mandat d'arrestation", "mandat d'arrestation", "mandat d'arrestation"] },
    { typed: "londres", texts: ["londres", "londres", "londres", "londres", "londres"] },
  ],
};

export const SPACES_FIRST: Answered = {
  steps: ["turbo:normalize:whitespace","turbo:normalize:invisible","turbo:normalize:nfkc","turbo:normalize:case-fold"],
  texts: [
    "Suez a\u0300 Londres. Rowan, directeur police, adminis\u00adtration centrale, Scotland place.\nJe \ufb01le voleur de Banque, Phileas\u00a0Fogg. Envoyez sans retard mandat \u200b\nd'arrestation a\u0300 Bombay (Inde anglaise). Fix, de\u0301tective.",
    "Suez a\u0300 Londres. Rowan, directeur police, adminis\u00adtration centrale, Scotland place. Je \ufb01le voleur de Banque, Phileas Fogg. Envoyez sans retard mandat \u200b d'arrestation a\u0300 Bombay (Inde anglaise). Fix, de\u0301tective.",
    "Suez a\u0300 Londres. Rowan, directeur police, administration centrale, Scotland place. Je \ufb01le voleur de Banque, Phileas Fogg. Envoyez sans retard mandat  d'arrestation a\u0300 Bombay (Inde anglaise). Fix, de\u0301tective.",
    "Suez à Londres. Rowan, directeur police, administration centrale, Scotland place. Je file voleur de Banque, Phileas Fogg. Envoyez sans retard mandat  d'arrestation à Bombay (Inde anglaise). Fix, détective.",
    "suez à londres. rowan, directeur police, administration centrale, scotland place. je file voleur de banque, phileas fogg. envoyez sans retard mandat  d'arrestation à bombay (inde anglaise). fix, détective.",
  ],
  edits: [
    [[85, 86, 85, 86], [120, 122, 120, 121], [158, 159, 157, 158]],
    [[50, 52, 50, 50], [154, 157, 152, 152]],
    [[5, 8, 5, 7], [87, 90, 86, 88], [167, 170, 165, 167], [201, 204, 198, 200]],
    [[0, 1, 0, 1], [8, 9, 8, 9], [17, 18, 17, 18], [67, 68, 67, 68], [83, 84, 83, 84], [101, 102, 101, 102], [109, 110, 109, 110], [117, 118, 117, 118], [123, 124, 123, 124], [168, 169, 168, 169], [176, 177, 176, 177], [192, 193, 192, 193]],
  ],
  queries: [
    { typed: "administration", texts: ["administration", "administration", "administration", "administration", "administration"] },
    { typed: "détective", texts: ["détective", "détective", "détective", "détective", "détective"] },
    { typed: "file", texts: ["file", "file", "file", "file", "file"] },
    { typed: "Phileas Fogg", texts: ["Phileas Fogg", "Phileas Fogg", "Phileas Fogg", "Phileas Fogg", "phileas fogg"] },
    { typed: "mandat d'arrestation", texts: ["mandat d'arrestation", "mandat d'arrestation", "mandat d'arrestation", "mandat d'arrestation", "mandat d'arrestation"] },
    { typed: "londres", texts: ["londres", "londres", "londres", "londres", "londres"] },
  ],
};

export const editsOf = (runs: Answered["edits"]): Edit[][] => runs.map((view) => view.map(([a, b, c, d]) => ({ parent: { start: a, end: b }, child: { start: c, end: d } })));

/** The figure's document of an answer, with the queries through the same steps or as typed. */
export function docOf(a: Answered, same = true): NormDoc {
  return normDoc(
    { steps: a.steps, texts: a.texts, edits: editsOf(a.edits) },
    a.queries.map((q) => (same ? q : { typed: q.typed })),
  );
}
