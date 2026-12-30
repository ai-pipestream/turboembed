// Every live block a lesson may place, by the name the lesson writes:
// `turbo run NAME` is a recipe, `turbo figure NAME` a figure. The names
// here are the rows of manual/blocks.md and no others, which a test
// holds (test/learn-registry.test.ts): a block is added in both places.

import type { Figure, Recipe } from "./contract.js";
import { circle } from "./figures/circle.js";
import { blocks } from "./runs/blocks.js";
import { centroids } from "./runs/centroids.js";
import { checks } from "./runs/checks.js";
import { context } from "./runs/context.js";
import { cosine } from "./runs/cosine.js";
import { cuts } from "./runs/cuts.js";
import { clients, embed } from "./runs/embed.js";
import { exportRun } from "./runs/export.js";
import { filters } from "./runs/filters.js";
import { graph } from "./runs/graph.js";
import { kmeansRun } from "./runs/kmeans.js";
import { lemmas } from "./runs/lemmas.js";
import { models } from "./runs/models.js";
import { money } from "./runs/money.js";
import { nearest } from "./runs/nearest.js";
import { normalize } from "./runs/normalize.js";
import { offsets } from "./runs/offsets.js";
import { pairs } from "./runs/pairs.js";
import { entities } from "./runs/entities.js";
import { parse } from "./runs/parse.js";
import { pii } from "./runs/pii.js";
import { atlas } from "./runs/atlas.js";
import { relations } from "./runs/relations.js";
import { salience } from "./runs/salience.js";
import { search } from "./runs/search.js";
import { answers } from "./runs/answers.js";
import { distill } from "./runs/distill.js";
import { drift } from "./runs/drift.js";
import { catalog } from "./runs/catalog.js";
import { pooled } from "./runs/pooled.js";
import { quantize } from "./runs/quantize.js";
import { recall } from "./runs/recall.js";
import { roundtrip } from "./runs/roundtrip.js";
import { solveRun } from "./runs/solve.js";
import { stems } from "./runs/stems.js";
import { stream } from "./runs/stream.js";
import { tiers } from "./runs/tiers.js";
import { tokens } from "./runs/tokens.js";
import { tripsRun } from "./runs/trips.js";
import { triples } from "./runs/triples.js";
import { values } from "./runs/values.js";
import { views } from "./runs/views.js";
import { widths } from "./runs/widths.js";

export const RUNS: Record<string, Recipe> = { answers, atlas, blocks, catalog, centroids, checks, clients, context, cosine, cuts, distill, drift, embed, entities, export: exportRun, filters, graph, kmeans: kmeansRun, lemmas, models, money, nearest, normalize, offsets, pairs, parse, pii, pooled, quantize, recall, relations, roundtrip, salience, search, solve: solveRun, stems, stream, tiers, tokens, triples, trips: tripsRun, values, views, widths };

export const FIGURES: Record<string, Figure> = { "centroid-circle": circle };

/** Every block as blocks.md writes it: `run embed`, `figure cuts`. */
export function names(): string[] {
  return [...Object.keys(RUNS).map((n) => `run ${n}`), ...Object.keys(FIGURES).map((n) => `figure ${n}`)].sort();
}
