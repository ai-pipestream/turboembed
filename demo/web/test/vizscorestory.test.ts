// The lanes, links, reading lines, tables and frames of the `run graph`
// figure, "the score" (viz/scorestory.ts), with no page. The fixtures are
// the lesson's own text as the development server analysed it with
// `default-v1` and potion-base-8M at a budget of 48 tokens: every span
// and value of every item, the vectors cut to their first numbers with
// their real dim, and one vector whole.

import { test } from "node:test";
import assert from "node:assert/strict";
import { create } from "@bufbuild/protobuf";
import { LayerWireStatus, TypedDocumentResultSchema, type TypedAnnotation } from "../src/gen/turbo_typed_annotations_pb.js";
import {
  chainOf,
  columnReads,
  countWords,
  cut,
  firstChosen,
  fromWords,
  grouped,
  holdsOf,
  IDLE,
  itemReads,
  itemRows,
  ITEMS_HEAD,
  laneSays,
  layerRows,
  madeFrom,
  namesOf,
  NO_ITEMS,
  notWritten,
  scoreLabel,
  scoreOf,
  stepInLane,
  stepLane,
  stripesOf,
  textOf,
  type Item,
  type LayerFact,
  type Score,
  type ScoreInput,
} from "../src/viz/scorestory.js";

export const TEXT =
  "# Round the world in eighty days\n\nMr. Phileas Fogg left London on 2 October 1872 with one servant and one bag.\n\n## East to India\n\nHe went by rail to Brindisi and by steamer to Suez. The Mongolia took him down the Red Sea to Bombay.\n\n## Across the Pacific\n\nFrom Calcutta he sailed to Hong Kong and Yokohama. He crossed the Pacific to San Francisco and took the train to New York.";

const STRUCTURE: [number, number, string, number | undefined][] = [[0,378,"section",undefined], [0,32,"heading",0], [34,110,"paragraph",0], [112,231,"section",0], [112,128,"heading",3], [130,231,"paragraph",3], [233,378,"section",0], [233,254,"heading",6], [256,378,"paragraph",6]];
const SENTENCES: [number, number, string][] = [[0,32,"# Round the world in eighty days"], [34,110,"Mr. Phileas Fogg left London on 2 October 1872 with one servant and one bag."], [112,128,"## East to India"], [130,181,"He went by rail to Brindisi and by steamer to Suez."], [182,231,"The Mongolia took him down the Red Sea to Bombay."], [233,254,"## Across the Pacific"], [256,306,"From Calcutta he sailed to Hong Kong and Yokohama."], [307,378,"He crossed the Pacific to San Francisco and took the train to New York."]];
const TOKENS: [number, number, number, string][] = [[2,7,0,"Round"], [8,11,0,"the"], [12,17,0,"world"], [18,20,0,"in"], [21,27,0,"eighty"], [28,32,0,"days"], [34,36,1,"Mr"], [38,45,1,"Phileas"], [46,50,1,"Fogg"], [51,55,1,"left"], [56,62,1,"London"], [63,65,1,"on"], [66,67,1,"2"], [68,75,1,"October"], [76,80,1,"1872"], [81,85,1,"with"], [86,89,1,"one"], [90,97,1,"servant"], [98,101,1,"and"], [102,105,1,"one"], [106,109,1,"bag"], [115,119,2,"East"], [120,122,2,"to"], [123,128,2,"India"], [130,132,3,"He"], [133,137,3,"went"], [138,140,3,"by"], [141,145,3,"rail"], [146,148,3,"to"], [149,157,3,"Brindisi"], [158,161,3,"and"], [162,164,3,"by"], [165,172,3,"steamer"], [173,175,3,"to"], [176,180,3,"Suez"], [182,185,4,"The"], [186,194,4,"Mongolia"], [195,199,4,"took"], [200,203,4,"him"], [204,208,4,"down"], [209,212,4,"the"], [213,216,4,"Red"], [217,220,4,"Sea"], [221,223,4,"to"], [224,230,4,"Bombay"], [236,242,5,"Across"], [243,246,5,"the"], [247,254,5,"Pacific"], [256,260,6,"From"], [261,269,6,"Calcutta"], [270,272,6,"he"], [273,279,6,"sailed"], [280,282,6,"to"], [283,287,6,"Hong"], [288,292,6,"Kong"], [293,296,6,"and"], [297,305,6,"Yokohama"], [307,309,7,"He"], [310,317,7,"crossed"], [318,321,7,"the"], [322,329,7,"Pacific"], [330,332,7,"to"], [333,336,7,"San"], [337,346,7,"Francisco"], [347,350,7,"and"], [351,355,7,"took"], [356,359,7,"the"], [360,365,7,"train"], [366,368,7,"to"], [369,372,7,"New"], [373,377,7,"York"]];
const BOUNDARIES: [number, number, number, number, string][] = [[0,32,0,4400,"paragraph"], [34,110,1,0,"section"], [112,128,2,4400,"paragraph"], [130,181,3,1000,"sentence"], [182,231,4,0,"section"], [233,254,5,4400,"paragraph"], [256,306,6,1000,"sentence"], [307,378,7,0,"section"]];
const ENTITIES: [number, number, number, number, string][] = [[56,62,10,11,"London"], [149,157,29,30,"Brindisi"], [176,180,34,35,"Suez"], [224,230,44,45,"Bombay"], [261,269,49,50,"Calcutta"], [283,292,53,55,"Hong Kong"], [297,305,56,57,"Yokohama"], [333,346,62,64,"San Francisco"], [369,377,69,71,"New York"]];
const SUBWORDS: [number, number, number, number, string][] = [[0,1,7,0,"#"], [2,7,1467,0,"Round"], [8,11,1002,1,"the"], [12,17,1094,2,"world"], [18,20,1005,3,"in"], [21,27,11027,4,"eighty"], [28,32,1426,5,"days"], [34,36,1726,6,"Mr"], [36,37,18,6,"."], [38,42,5322,7,"Phil"], [42,44,4249,7,"ea"], [44,45,1021,7,"s"], [46,49,8672,8,"Fog"], [49,50,1296,8,"g"], [51,55,1193,9,"left"], [56,62,1420,10,"London"], [63,65,1012,11,"on"], [66,67,22,12,"2"], [68,75,1261,13,"October"], [76,80,6578,14,"1872"], [81,85,1013,15,"with"], [86,89,1034,16,"one"], [90,97,6953,17,"servant"], [98,101,1004,18,"and"], [102,105,1034,19,"one"], [106,109,3530,20,"bag"], [109,110,18,20,"."], [112,113,7,20,"#"], [113,114,7,20,"#"], [115,119,1270,21,"East"], [120,122,1006,22,"to"], [123,128,1640,23,"India"], [130,132,1008,24,"He"], [133,137,1259,25,"went"], [138,140,1017,26,"by"], [141,145,3340,27,"rail"], [146,148,1006,28,"to"], [149,151,6993,29,"Br"], [151,154,21260,29,"ind"], [154,157,16423,29,"isi"], [158,161,1004,30,"and"], [162,164,1017,31,"by"], [165,172,17033,32,"steamer"], [173,175,1006,33,"to"], [176,180,20980,34,"Suez"], [180,181,18,34,"."], [182,185,1002,35,"The"], [186,194,12912,36,"Mongolia"], [195,199,1171,37,"took"], [200,203,1038,38,"him"], [204,208,1097,39,"down"], [209,212,1002,40,"the"], [213,216,1423,41,"Red"], [217,220,1718,42,"Sea"], [221,223,1006,43,"to"], [224,230,10837,44,"Bombay"], [230,231,18,44,"."], [233,234,7,44,"#"], [234,235,7,44,"#"], [236,242,1414,45,"Across"], [243,246,1002,46,"the"], [247,254,2540,47,"Pacific"], [256,260,1019,48,"From"], [261,269,12425,49,"Calcutta"], [270,272,1008,50,"he"], [273,279,6440,51,"sailed"], [280,282,1006,52,"to"], [283,287,3297,53,"Hong"], [288,292,3296,54,"Kong"], [293,296,1004,55,"and"], [297,305,19513,56,"Yokohama"], [305,306,18,56,"."], [307,309,1008,57,"He"], [310,317,3631,58,"crossed"], [318,321,1002,59,"the"], [322,329,2540,60,"Pacific"], [330,332,1006,61,"to"], [333,336,1630,62,"San"], [337,346,2805,63,"Francisco"], [347,350,1004,64,"and"], [351,355,1171,65,"took"], [356,359,1002,66,"the"], [360,365,2351,67,"train"], [366,368,1006,68,"to"], [369,372,1053,69,"New"], [373,377,1265,70,"York"], [377,378,18,70,"."]];
const CHUNKS: [number, number, number, number | undefined, number, number, string, number, number, boolean][] = [[0,378,1,undefined,0,8,"document_start",0,87,true], [0,110,0,0,0,2,"document_start",15,27,false], [112,231,0,0,2,5,"section",62,30,false], [233,378,0,0,5,8,"section",62,30,false]];
const LEVELS: [number, number, string, number, number | undefined][] = [[0,378,"document",0,undefined], [0,378,"section",0,0], [0,110,"chunk",1,1], [112,231,"section",3,1], [112,231,"chunk",2,3], [233,378,"section",6,1], [233,378,"chunk",3,5]];
/** The first four numbers of each vector, its target and its real dim. */
const VECTORS: [number, number, number, number[]][] = [[0,378,0,[0.19050409,-0.051450368,0.16780823,0.18429326]], [0,110,1,[0.05954143,0.06390113,0.0982804,0.28176036]], [112,231,2,[0.19933566,-0.15538758,0.12761386,0.068569094]], [233,378,3,[0.13914388,-0.006160617,0.1314382,0.079363644]]];
const FULL_VECTOR_2 = [0.19933566,-0.15538758,0.12761386,0.068569094,0.09165176,0.077563785,0.17789729,0.10352783,-0.08018401,0.16552164,-0.06101085,0.027369736,-0.006405518,-0.20363349,0.1471836,0.034190256,0.10001963,0.008257792,0.09645831,-0.07454875,0.11753801,-0.04046262,-0.14322639,0.006795331,0.03100858,0.15545888,0.008747505,-0.10758098,-0.05886885,0.12244152,0.05740945,-0.082620636,-0.040472236,-0.03350783,0.018992445,-0.009736434,-0.022036418,-0.04786264,-0.010757783,-0.09555695,0.043255404,0.05929408,-0.08250022,0.04407335,0.1757242,-0.0138170635,-0.03397,-0.10454846,0.023651507,0.07470731,-0.0014046966,-0.03571611,-0.002563314,0.06705334,0.01152847,0.11100155,-0.021118432,-0.04895757,0.11885021,-0.16740379,-0.074656434,0.072055705,-0.027769107,-0.0343949,-0.110447474,0.040844344,-0.03220547,-0.10391523,0.025515106,0.009223236,0.16752541,-0.085837685,0.012419829,-0.06564439,-0.04360854,-0.08104715,0.020069057,0.05826953,-0.085748844,0.06284394,0.016942486,-0.030347554,0.0144518465,-0.008964715,-0.03421165,-0.007949092,-0.06134962,-0.049429517,-0.0031819954,-0.05862045,0.027832542,-0.053886883,-0.13666305,0.16967073,-0.028924678,0.1847845,-0.021898678,-0.032398667,0.051244766,-0.053954612,-0.04721301,0.015075772,0.05499933,0.028226206,0.010820146,-0.095724136,0.033541758,-0.014908029,0.0052995463,0.08614167,-0.006607475,-0.05466134,-0.016569013,0.040073194,0.041911837,0.08700071,-0.015401232,0.003071546,0.11766799,-0.027042313,-0.04256275,-0.06929212,0.08871025,0.06603115,-0.04711797,0.009086239,-0.032224603,0.0008099343,-0.06446261,-0.026877906,-0.017719163,-0.059634466,0.07714349,0.014510497,-0.07275865,0.031869054,0.025126752,0.08256447,-0.039414376,0.00058732036,-0.006942984,-0.07851016,-0.01933125,0.00115986,0.013673559,-0.0102567095,0.00810756,-0.050323587,0.024171537,-0.014914174,-0.0093028145,-0.09640034,-0.023528999,0.06548903,-0.02621024,-0.11572468,0.10135438,0.049736664,-0.005721057,-0.002401268,-0.051366054,-0.018685123,0.0262575,0.07638618,0.020133018,-0.06928933,-0.012564712,0.0210073,-0.03432338,0.015119701,0.08890825,-0.06638945,0.03462624,0.027209753,0.037581313,-0.0034837949,-0.0679046,-0.02341849,-0.052798837,-0.017315445,-0.060011294,-0.011478781,0.025525434,0.0032126773,-0.046969183,-0.005635069,0.05227433,0.018174663,0.01595451,0.00029112477,0.028624512,0.019445946,0.044596512,0.0055864076,0.01659242,0.007531616,0.003976478,0.0517573,-0.016670879,-0.025336072,-0.048928566,0.09190231,-0.01160772,-0.027906755,0.01707462,-0.008657419,-0.012985666,-0.036596823,-0.011091329,0.00515233,0.003468198,0.06729142,0.06810986,0.024780994,-0.0018226145,-0.026983995,0.040245783,-0.021608032,-0.04048342,-0.026007496,-0.033385262,-0.026851425,0.021510513,-0.010807207,0.018038474,-0.052917585,-0.016060442,-0.040899195,0.00018711202,0.026688095,-0.0007325177,0.063500114,0.006192649,0.01483986,-0.022658184,0.017262356,-0.03631982,0.018032653,0.032616526,-0.007126062,-0.03410111,0.05368618,-0.03827074,-0.03003697,0.02734149,0.03145389,0.03457039,0.060211774,0.0011245026,-0.035360925,0.014898628,-0.0041375277,0.019612445,0.0619372,0.027441958,0.013183934];

type Value = TypedAnnotation["value"];
const ann = (start: number, end: number, value: Value, probability?: number) => ({ spans: [{ start, end }], value, probability });

/** Each layer's annotations, in the graph's order. */
const ANNOTATIONS: [string, ReturnType<typeof ann>[]][] = [
  ["turbo:structure", STRUCTURE.map(([a, b, kind, parentIndex]) => ann(a, b, { case: "structure", value: { kind, parentIndex, depth: 0 } } as Value))],
  ["turbo:sentences", SENTENCES.map(([a, b, text], index) => ann(a, b, { case: "sentence", value: { index, text } } as Value))],
  ["turbo:tokens", TOKENS.map(([a, b, sentenceIndex, surface]) => ann(a, b, { case: "token", value: { sentenceIndex, surface } } as Value))],
  ["turbo:boundaries", BOUNDARIES.map(([a, b, sentenceIndex, cost, reason]) => ann(a, b, { case: "boundary", value: { sentenceIndex, cost, reason } } as Value))],
  ["turbo:entities", ENTITIES.map(([a, b, tokenStart, tokenEnd, canonical]) => ann(a, b, { case: "entity", value: { tagset: "turbo-geo:names", kind: "location", tokenStart, tokenEnd, canonical } } as Value))],
  ["turbo:subwords", SUBWORDS.map(([a, b, vocabId, tokenIndex, surface]) => ann(a, b, { case: "subword", value: { vocabId, tokenIndex, surface } } as Value))],
  [
    "turbo:chunks",
    CHUNKS.map(([a, b, level, parentIndex, sentenceStart, sentenceEnd, cutReason, cost, modelTokens, overBudget]) =>
      ann(a, b, { case: "chunk", value: { level, parentIndex, sentenceStart, sentenceEnd, cutReason, cost: BigInt(cost), modelTokens, overBudget } } as Value),
    ),
  ],
  ["turbo:levels", LEVELS.map(([a, b, kind, unitIndex, parentIndex]) => ann(a, b, { case: "levelUnit", value: { kind, unitIndex, parentIndex } } as Value))],
  ["turbo:embeddings<turbo:chunks>", VECTORS.map(([a, b, targetIndex, first], k) => ann(a, b, { case: "vector", value: { targetIndex, dim: 256, values: k === 2 ? FULL_VECTOR_2 : first } } as Value))],
];

const READS: Record<string, string[]> = {
  "turbo:structure": ["turbo:view"],
  "turbo:sentences": ["turbo:view"],
  "turbo:tokens": ["turbo:view", "turbo:sentences"],
  "turbo:boundaries": ["turbo:sentences", "turbo:structure"],
  "turbo:entities": ["turbo:view", "turbo:tokens"],
  "turbo:subwords": ["turbo:view", "turbo:tokens"],
  "turbo:chunks": ["turbo:sentences", "turbo:subwords", "turbo:boundaries", "turbo:structure"],
  "turbo:levels": ["turbo:view", "turbo:sentences", "turbo:chunks", "turbo:structure"],
  "turbo:embeddings<turbo:chunks>": ["turbo:subwords", "turbo:chunks"],
};

const WRITERS: [string, string, string, string][] = [
  ["turbo:structure", "turbo-structure:blocks", "1", ""],
  ["turbo:sentences", "turbo-sentdetect:rules", "3", ""],
  ["turbo:tokens", "turbo-tokenize:uax29-untyped", "0", ""],
  ["turbo:boundaries", "turbo:structure-boundaries", "0", ""],
  ["turbo:entities", "turbo-geo:names", "0", ""],
  ["turbo:subwords", "turbo:subwords", "0", "minishlab/potion-base-8M"],
  ["turbo:chunks", "turbo:chunker", "2", ""],
  ["turbo:levels", "turbo:level-builder", "0", ""],
  ["turbo:embeddings<turbo:chunks>", "turbo:chunk-vectors", "1", "minishlab/potion-base-8M"],
];

/** The lesson's answer as the story reads it, with `over` changing what a layer says of itself. */
function lesson(over: Partial<Record<string, Partial<LayerFact>>> = {}): ScoreInput {
  const layers: LayerFact[] = WRITERS.map(([layer, annotator, version, model]) => ({
    layer,
    instance: "",
    status: LayerWireStatus.OK,
    annotator,
    version,
    model,
    items: ANNOTATIONS.find(([id]) => id === layer)![1].length,
    ...over[layer],
  }));
  const typed = create(TypedDocumentResultSchema, {
    rawText: TEXT,
    layers: ANNOTATIONS.map(([id, annotations]) => ({ id, status: LayerWireStatus.OK, annotations })),
    provenance: [{ layer: "turbo:view" }, ...Object.entries(READS).map(([layer, reads]) => ({ layer, reads: reads.map((r) => ({ layer: r })) }))],
  });
  return { text: TEXT, graphBytes: 11591, layers, typed };
}

const S = scoreOf(lesson());
const lane = (id: string): number => S.lanes.findIndex((l) => l.id === id);
const E = lane("turbo:entities");

test("the score has the nine layers in the graph's order, their counts, and 207 annotations over 378 bytes", () => {
  assert.equal(S.utf8.length, 378);
  assert.deepEqual(
    S.lanes.map((l) => [l.id, l.kind, l.count, l.items.length]),
    [
      ["turbo:structure", "structure", 9, 9],
      ["turbo:sentences", "sentences", 8, 8],
      ["turbo:tokens", "tokens", 71, 71],
      ["turbo:boundaries", "boundaries", 8, 8],
      ["turbo:entities", "entities", 9, 9],
      ["turbo:subwords", "subwords", 87, 87],
      ["turbo:chunks", "chunks", 4, 4],
      ["turbo:levels", "levels", 7, 7],
      ["turbo:embeddings<turbo:chunks>", "embeddings", 4, 4],
    ],
  );
  assert.equal(S.total, 207);
  assert.equal(S.summary, "9 layers over 378 bytes of text: 207 annotations. The graph is 11,591 bytes.");
  assert.equal(grouped(11591), "11,591");
  assert.equal(grouped(378), "378");
  assert.equal(grouped(1234567), "1,234,567");
  // Six paragraphs, and a guide in the middle of each of the five breaks.
  assert.deepEqual(S.paragraphs, [{ start: 0, end: 32 }, { start: 34, end: 110 }, { start: 112, end: 128 }, { start: 130, end: 231 }, { start: 233, end: 254 }, { start: 256, end: 378 }]);
  assert.deepEqual(S.guides, [33, 111, 129, 232, 255]);
});

test("the sub-rows: structure blocks by their depth in the tree, chunks by level with the parent on top, units by depth, vectors under their chunks", () => {
  const rows = (id: string) => S.lanes[lane(id)].items.map((it) => it.row);
  assert.deepEqual(rows("turbo:structure"), [0, 1, 1, 1, 2, 2, 1, 2, 2]);
  assert.equal(S.lanes[lane("turbo:structure")].rows, 3);
  assert.deepEqual(rows("turbo:chunks"), [0, 1, 1, 1]);
  assert.equal(S.lanes[lane("turbo:chunks")].rows, 2);
  assert.deepEqual(rows("turbo:levels"), [0, 1, 2, 2, 3, 2, 3]);
  assert.equal(S.lanes[lane("turbo:levels")].rows, 4);
  assert.deepEqual(rows("turbo:embeddings<turbo:chunks>"), [0, 1, 1, 1]);
  assert.equal(S.lanes[lane("turbo:embeddings<turbo:chunks>")].rows, 2);
  for (const id of ["turbo:sentences", "turbo:tokens", "turbo:boundaries", "turbo:entities", "turbo:subwords"]) assert.equal(S.lanes[lane(id)].rows, 1, id);
  // A boundary's tick is its share of the largest cost, 4400; a cut that costs nothing is 0, drawn as a ring.
  assert.deepEqual(S.lanes[lane("turbo:boundaries")].items.map((it) => Math.round(1000 * (it.height ?? -1)) / 1000), [1, 0, 1, 0.227, 0, 1, 0.227, 0]);
});

test("a vector's strip is 64 stripes, each the mean of four of its 256 numbers, shaded on one scale over the layer", () => {
  const means = stripesOf(FULL_VECTOR_2);
  assert.equal(means.length, 64);
  for (let k = 0; k < 64; k++) assert.ok(Math.abs(means[k] - (FULL_VECTOR_2[4 * k] + FULL_VECTOR_2[4 * k + 1] + FULL_VECTOR_2[4 * k + 2] + FULL_VECTOR_2[4 * k + 3]) / 4) < 1e-12, `stripe ${k}`);
  assert.deepEqual(stripesOf([1, 2, 3]), [1, 2, 3]);
  const shades = S.lanes[lane("turbo:embeddings<turbo:chunks>")].items.flatMap((it) => it.shades ?? []);
  assert.equal(shades.length, 4 + 4 + 64 + 4);
  assert.ok(shades.every((x) => x >= 0 && x <= 1));
  assert.equal(Math.min(...shades), 0);
  assert.equal(Math.max(...shades), 1);
});

test("entity 5 lights its tokens, their sentence, the chunk that holds it and that chunk's vector, and reads them", () => {
  const r = { lane: E, i: 5 };
  assert.deepEqual(chainOf(S, r), [
    { lane: lane("turbo:tokens"), i: 53 },
    { lane: lane("turbo:tokens"), i: 54 },
    { lane: lane("turbo:sentences"), i: 6 },
    { lane: lane("turbo:chunks"), i: 3 },
    { lane: lane("turbo:embeddings<turbo:chunks>"), i: 3 },
  ]);
  assert.equal(itemReads(S, r), 'Entity 5, "Hong Kong", bytes 283 to 292: tokens 53 and 54 ("Hong", "Kong"), in sentence 6, in chunk 3, which has vector 3.');
  assert.equal(itemReads(S, { lane: E, i: 0 }), 'Entity 0, "London", bytes 56 to 62: token 10 ("London"), in sentence 1, in chunk 1, which has vector 1.');
});

test("a token, a chunk, a boundary, a block, a unit and a vector each read what they name", () => {
  const T = lane("turbo:tokens");
  assert.deepEqual(chainOf(S, { lane: T, i: 10 }), [
    { lane: lane("turbo:sentences"), i: 1 },
    { lane: lane("turbo:chunks"), i: 1 },
    { lane: lane("turbo:embeddings<turbo:chunks>"), i: 1 },
  ]);
  assert.equal(itemReads(S, { lane: T, i: 10 }), 'Token 10, "London", bytes 56 to 62: in sentence 1, in chunk 1, which has vector 1.');

  const C = lane("turbo:chunks");
  assert.deepEqual(chainOf(S, { lane: C, i: 2 }), [
    { lane: lane("turbo:sentences"), i: 2 },
    { lane: lane("turbo:sentences"), i: 3 },
    { lane: lane("turbo:sentences"), i: 4 },
    { lane: C, i: 0 },
    { lane: lane("turbo:embeddings<turbo:chunks>"), i: 2 },
  ]);
  assert.equal(itemReads(S, { lane: C, i: 2 }), "Chunk 2, bytes 112 to 231: sentences 2 to 4, 30 tokens of the model, under chunk 0. It has vector 2.");
  assert.equal(itemReads(S, { lane: C, i: 1 }), "Chunk 1, bytes 0 to 110: sentences 0 and 1, 27 tokens of the model, under chunk 0. It has vector 1.");
  assert.equal(itemReads(S, { lane: C, i: 0 }), "Chunk 0, bytes 0 to 378: sentences 0 to 7, 87 tokens of the model, over the budget. It has vector 0.");

  const B = lane("turbo:boundaries");
  assert.deepEqual(chainOf(S, { lane: B, i: 3 }), [{ lane: lane("turbo:sentences"), i: 3 }]);
  assert.equal(itemReads(S, { lane: B, i: 3 }), "Boundary 3, after sentence 3: a cut here costs 1000 (sentence).");
  assert.equal(itemReads(S, { lane: B, i: 1 }), "Boundary 1, after sentence 1: a cut here costs 0 (section).");

  const K = lane("turbo:structure");
  assert.deepEqual(chainOf(S, { lane: K, i: 4 }), [{ lane: K, i: 3 }]);
  assert.equal(itemReads(S, { lane: K, i: 4 }), "Block 4, a heading, bytes 112 to 128: inside block 3, a section.");
  assert.equal(itemReads(S, { lane: K, i: 0 }), "Block 0, a section, bytes 0 to 378.");

  const U = lane("turbo:levels");
  assert.deepEqual(chainOf(S, { lane: U, i: 4 }), [
    { lane: C, i: 2 },
    { lane: U, i: 3 },
  ]);
  assert.equal(itemReads(S, { lane: U, i: 4 }), "Unit 4, a chunk, bytes 112 to 231: it is chunk 2, under unit 3, a section.");
  assert.deepEqual(chainOf(S, { lane: U, i: 3 }), [
    { lane: K, i: 3 },
    { lane: U, i: 1 },
  ]);
  assert.equal(itemReads(S, { lane: U, i: 3 }), "Unit 3, a section, bytes 112 to 231: it is block 3, under unit 1, a section.");
  assert.equal(itemReads(S, { lane: U, i: 0 }), "Unit 0, a document, bytes 0 to 378.");

  const V = lane("turbo:embeddings<turbo:chunks>");
  assert.deepEqual(chainOf(S, { lane: V, i: 2 }), [{ lane: C, i: 2 }]);
  assert.equal(itemReads(S, { lane: V, i: 2 }), "Vector 2, 256 numbers: the vector of chunk 2.");

  const W = lane("turbo:subwords");
  assert.equal(itemReads(S, { lane: W, i: 67 }), 'Subword 67, "Hong", bytes 283 to 287: token 53 ("Hong"), in sentence 6, in chunk 3, which has vector 3.');
  assert.equal(itemReads(S, { lane: lane("turbo:sentences"), i: 6 }), "Sentence 6, bytes 256 to 306: in chunk 3, which has vector 3.");
});

test("off a mark the reading line reads the column: the innermost item of each layer that covers the byte", () => {
  assert.equal(columnReads(S, 285), 'Byte 285: block 8 (paragraph), sentence 6, token 53 "Hong", entity 5 "Hong Kong", subword 67 "Hong", chunk 3.');
  // Between two paragraphs only the blocks and the chunk that span the break hold the byte.
  assert.equal(columnReads(S, 33), "Byte 33: block 0 (section), chunk 1.");
  // Only the lanes shown are read.
  assert.equal(columnReads(S, 285, 2), "Byte 285: block 8 (paragraph), sentence 6.");
  assert.equal(columnReads(S, 285, 0), "Byte 285: no annotation in the layers shown covers it.");
  assert.equal(IDLE, "Point at an annotation to see what it refers to in the other layers.");
});

test("each layer says what it was made from, with turbo:view written the text", () => {
  assert.deepEqual(
    S.lanes.map(madeFrom),
    [
      "the text",
      "the text",
      "the text and turbo:sentences",
      "turbo:sentences and turbo:structure",
      "the text and turbo:tokens",
      "the text and turbo:tokens",
      "turbo:sentences, turbo:subwords, turbo:boundaries and turbo:structure",
      "the text, turbo:sentences, turbo:chunks and turbo:structure",
      "turbo:subwords and turbo:chunks",
    ],
  );
});

test("the frames: the text, one per layer with what it was made from glowing, then the finished score", () => {
  assert.deepEqual(
    S.frames.map((f) => f.says),
    [
      "The text as it was sent: 378 bytes. Every layer is a list of annotations on these bytes.",
      "The step turbo-structure:blocks wrote the layer turbo:structure: 9 annotations, each a section, a heading or a paragraph. It was made from the text.",
      "The step turbo-sentdetect:rules wrote the layer turbo:sentences: 8 annotations, each a sentence. It was made from the text.",
      "The step turbo-tokenize:uax29-untyped wrote the layer turbo:tokens: 71 annotations, each a word. It was made from the text and turbo:sentences.",
      "The step turbo:structure-boundaries wrote the layer turbo:boundaries: 8 annotations, each the cost of a cut after a sentence. It was made from turbo:sentences and turbo:structure.",
      "The step turbo-geo:names wrote the layer turbo:entities: 9 annotations, each the name of a place. It was made from the text and turbo:tokens.",
      "The step turbo:subwords wrote the layer turbo:subwords: 87 annotations, each a word, part of a word or punctuation, as the model reads it. It was made from the text and turbo:tokens.",
      "The step turbo:chunker wrote the layer turbo:chunks: 4 annotations, each a passage that gets a vector. It was made from turbo:sentences, turbo:subwords, turbo:boundaries and turbo:structure.",
      "The step turbo:level-builder wrote the layer turbo:levels: 7 annotations, each a level of the document's outline. It was made from the text, turbo:sentences, turbo:chunks and turbo:structure.",
      "The step turbo:chunk-vectors wrote the layer turbo:embeddings<turbo:chunks>: 4 annotations, each a vector of 256 numbers. It was made from turbo:subwords and turbo:chunks.",
      "9 layers over one text: 207 annotations. Point at an annotation to see what it refers to in the other layers.",
    ],
  );
  assert.deepEqual(S.frames.map((f) => f.lanes), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9]);
  assert.deepEqual(S.frames.map((f) => f.adding), [null, 0, 1, 2, 3, 4, 5, 6, 7, 8, null]);
  assert.deepEqual(S.frames[7].sources, [1, 5, 3, 0]);
  assert.equal(S.frames[7].fromText, false);
  assert.deepEqual(S.frames[5].sources, [2]);
  assert.equal(S.frames[5].fromText, true);
  assert.deepEqual(S.frames[10].sources, []);
});

test("one item says it in the singular, a layer this module does not know has no clause, and names that are not all places are names", () => {
  const typed = create(TypedDocumentResultSchema, {
    rawText: "Ann met Bo.",
    layers: [
      { id: "x:custom", status: LayerWireStatus.OK, annotations: [ann(0, 3, { case: undefined, value: undefined } as Value)] },
      { id: "turbo:entities", status: LayerWireStatus.OK, annotations: [ann(0, 3, { case: "entity", value: { kind: "person", tokenStart: 0, tokenEnd: 1 } } as Value)] },
    ],
    provenance: [{ layer: "x:custom", reads: [{ layer: "turbo:view" }] }],
  });
  const fact = (layer: string, annotator: string): LayerFact => ({ layer, instance: "", status: LayerWireStatus.OK, annotator, version: "0", model: "", items: 1 });
  const s = scoreOf({ text: "Ann met Bo.", graphBytes: 1000, layers: [fact("x:custom", "x:step"), fact("turbo:entities", "x:names")], typed });
  assert.equal(s.lanes[0].kind, "other");
  assert.deepEqual(s.frames.map((f) => f.says), [
    "The text as it was sent: 11 bytes. Every layer is a list of annotations on these bytes.",
    "The step x:step wrote the layer x:custom: 1 annotation. It was made from the text.",
    "The step x:names wrote the layer turbo:entities: 1 annotation, a name.",
    "2 layers over one text: 2 annotations. Point at an annotation to see what it refers to in the other layers.",
  ]);
  assert.equal(s.summary, "2 layers over 11 bytes of text: 2 annotations. The graph is 1,000 bytes.");
  assert.equal(itemReads(s, { lane: 0, i: 0 }), "Annotation 0 of x:custom, bytes 0 to 3.");
  assert.equal(columnReads(s, 1), 'Byte 1: annotation 0 of x:custom, entity 0 "Ann".');
  assert.equal(countWords(s.lanes[0]), "1 annotation");
});

/** The story of one layer of names, each with its kind and how sure the step `annotator` is of it, from 0 to 1. */
function named(text: string, annotator: string, all: [number, number, string, number?][]): Score {
  const annotations = all.map(([start, end, kind, score]) => ann(start, end, { case: "entity", value: { kind, tokenStart: 0, tokenEnd: 0 } } as Value, score));
  const typed = create(TypedDocumentResultSchema, { rawText: text, layers: [{ id: "turbo:entities", status: LayerWireStatus.OK, annotations }] });
  return scoreOf({ text, graphBytes: 1000, layers: [{ layer: "turbo:entities", instance: "", status: LayerWireStatus.OK, annotator, version: "0", model: "", items: all.length }], typed });
}

test("a layer with doubtful names, or with persons and organizations, has names, and says how many of them are read as places", () => {
  const says = (s: Score): string => laneSays(s.lanes[0]).replace(/^The step \S+ wrote the layer turbo:entities: /, "");
  const details = (s: Score): string[] => itemRows(s, 0).map((r) => `${r[2]}: ${r[4]}`);
  // Each text with the names that the server finds in it, and their scores.
  const alice = named("Alice was beginning to get very tired of reading. Mary Ann left Paris.", "turbo-geo:names", [[0, 5, "location", 0.15], [50, 54, "location", 0.15], [64, 69, "location", 0.8]]);
  assert.equal(says(alice), "3 annotations, each a name, 1 of them read as a place.");
  assert.deepEqual(details(alice), ["Alice: a location, with a score of only 0.15", "Mary: a location, with a score of only 0.15", "Paris: a location"]);
  const kevin = named("Kevin Windsor of the University of Leeds left Windsor for Leeds.", "turbo-geo:names", [[0, 13, "person", 0.57], [6, 13, "location", 0.01], [21, 40, "organization", 0.77], [35, 40, "location", 0.8], [46, 53, "location", 0.01], [46, 53, "person", 0.57], [58, 63, "location", 0.8]]);
  assert.equal(kevin.lanes[0].rows, 2);
  assert.deepEqual(kevin.lanes[0].items.map((it) => it.row), [0, 1, 0, 1, 0, 1, 0]);
  const crossed = named("ABCDEF", "turbo-geo:names", [[2, 5, "person", 0.51], [0, 3, "location", 0.1], [3, 5, "location", 0.8], [5, 6, "person", 0.6]]);
  assert.deepEqual(crossed.lanes[0].items.map((it) => [it.i, it.row]), [[0, 1], [1, 0], [2, 0], [3, 0]]);
  assert.equal(says(kevin), "7 annotations, each a name, 2 of them read as places.");
  assert.deepEqual(details(kevin).slice(0, 4), ["Kevin Windsor: a person, with a score of only 0.57", "Windsor: a location, with a score of only 0.01", "University of Leeds: an organization, with a score of only 0.77", "Leeds: a location"]);
  assert.equal(says(named("Alice was reading.", "turbo-geo:names", [[0, 5, "location", 0.15]])), "1 annotation, a name.");
  assert.equal(says(named("Alice met Mary.", "turbo-geo:names", [[0, 5, "location", 0.15], [10, 14, "location", 0.15]])), "2 annotations, each a name.");
  // The lesson's own names, each with the score that the server gives it.
  const scores = [0.8, 0.8, 0.8, 0.8, 0.94, 0.9, 0.8, 0.9, 0.9];
  const own = named(TEXT, "turbo-geo:names", ENTITIES.map(([start, end], k) => [start, end, "location", scores[k]]));
  assert.equal(says(own), "9 annotations, each the name of a place.");
  assert.deepEqual(details(own), ENTITIES.map((e) => `${e[4]}: a location`));
  // Names without a score, and names of another step, whose scores have another meaning.
  for (const [step, score] of [["turbo-geo:names", undefined], ["x:names", 0.15]] as [string, number | undefined][]) {
    const paris = named("Paris and Rome", step, [[0, 5, "location", score], [10, 14, "location", score]]);
    assert.equal(says(paris), "2 annotations, each the name of a place.");
    assert.deepEqual(details(paris), ["Paris: a location", "Rome: a location"]);
  }
});

test("the layers table: written by, version, model, annotations and made from for every layer", () => {
  assert.deepEqual(layerRows(S), [
    ["turbo:structure", "turbo-structure:blocks", "1", "", "9", "the text"],
    ["turbo:sentences", "turbo-sentdetect:rules", "3", "", "8", "the text"],
    ["turbo:tokens", "turbo-tokenize:uax29-untyped", "0", "", "71", "the text, turbo:sentences"],
    ["turbo:boundaries", "turbo:structure-boundaries", "0", "", "8", "turbo:sentences, turbo:structure"],
    ["turbo:entities", "turbo-geo:names", "0", "", "9", "the text, turbo:tokens"],
    ["turbo:subwords", "turbo:subwords", "0", "minishlab/potion-base-8M", "87", "the text, turbo:tokens"],
    ["turbo:chunks", "turbo:chunker", "2", "", "4", "turbo:sentences, turbo:subwords, turbo:boundaries, turbo:structure"],
    ["turbo:levels", "turbo:level-builder", "0", "", "7", "the text, turbo:sentences, turbo:chunks, turbo:structure"],
    ["turbo:embeddings<turbo:chunks>", "turbo:chunk-vectors", "1", "minishlab/potion-base-8M", "4", "turbo:subwords, turbo:chunks"],
  ]);
  assert.equal(laneSays(S.lanes[E]), S.frames[E + 1].says);
});

test("the items table shows the entities first, one row each, with its bytes, its text cut at 40 characters and what it refers to", () => {
  assert.equal(firstChosen(S), E);
  assert.deepEqual(itemRows(S, E), [
    ["0", "56..62", "London", "token 10, sentence 1", "a location"],
    ["1", "149..157", "Brindisi", "token 29, sentence 3", "a location"],
    ["2", "176..180", "Suez", "token 34, sentence 3", "a location"],
    ["3", "224..230", "Bombay", "token 44, sentence 4", "a location"],
    ["4", "261..269", "Calcutta", "token 49, sentence 6", "a location"],
    ["5", "283..292", "Hong Kong", "tokens 53 and 54, sentence 6", "a location"],
    ["6", "297..305", "Yokohama", "token 56, sentence 6", "a location"],
    ["7", "333..346", "San Francisco", "tokens 62 and 63, sentence 7", "a location"],
    ["8", "369..377", "New York", "tokens 69 and 70, sentence 7", "a location"],
  ]);
  assert.deepEqual(itemRows(S, lane("turbo:chunks")), [
    ["0", "0..378", "# Round the world in eighty days Mr. Phi...", "sentences 0 to 7", "87 tokens of the model, over the budget"],
    ["1", "0..110", "# Round the world in eighty days Mr. Phi...", "sentences 0 and 1, chunk 0", "27 tokens of the model"],
    ["2", "112..231", "## East to India He went by rail to Brin...", "sentences 2 to 4, chunk 0", "30 tokens of the model"],
    ["3", "233..378", "## Across the Pacific From Calcutta he s...", "sentences 5 to 7, chunk 0", "30 tokens of the model"],
  ]);
  assert.deepEqual(itemRows(S, lane("turbo:tokens"))[10], ["10", "56..62", "London", "sentence 1", ""]);
  assert.deepEqual(itemRows(S, lane("turbo:subwords"))[67], ["67", "283..287", "Hong", "token 53, sentence 6", ""]);
  assert.deepEqual(itemRows(S, lane("turbo:structure"))[4], ["4", "112..128", "## East to India", "block 3", "a heading"]);
  assert.deepEqual(itemRows(S, lane("turbo:levels"))[4], ["4", "112..231", "## East to India He went by rail to Brin...", "chunk 2, unit 3", "a chunk"]);
  assert.deepEqual(itemRows(S, lane("turbo:embeddings<turbo:chunks>"))[2][3], "chunk 2");
  assert.equal(namesOf(S, { lane: lane("turbo:sentences"), i: 0 }), "");
  assert.equal(cut("x".repeat(40)), "x".repeat(40));
  assert.equal(cut("x".repeat(41)), `${"x".repeat(40)}...`);
});

test("a layer that is not OK keeps its lane with its status in words and no annotations", () => {
  const s = scoreOf(lesson({ "turbo:entities": { status: LayerWireStatus.FAILED, items: 0 } }));
  const l = s.lanes[E];
  assert.equal(l.status, "failed");
  assert.deepEqual(l.items, []);
  assert.equal(countWords(l), "failed, no annotations");
  assert.equal(s.frames[E + 1].says, "The step turbo-geo:names did not write the layer turbo:entities: its status is failed, and its row is empty. It was made from the text and turbo:tokens.");
  assert.deepEqual(layerRows(s)[E], ["turbo:entities", "turbo-geo:names", "0", "", "0 (failed)", "the text, turbo:tokens"]);
  // With no entities, the items table shows the first layer.
  assert.equal(firstChosen(s), 0);
  assert.equal(s.total, 198);
  assert.equal(columnReads(s, 285), 'Byte 285: block 8 (paragraph), sentence 6, token 53 "Hong", subword 67 "Hong", chunk 3.');
  const skipped = scoreOf(lesson({ "turbo:levels": { status: LayerWireStatus.SKIPPED } }));
  assert.equal(skipped.lanes[lane("turbo:levels")].status, "skipped");
});

test("the keys: Left and Right walk a lane, Home and End go to its ends, Up and Down to the lane above and below at the cursor's byte", () => {
  const T = lane("turbo:tokens");
  assert.deepEqual(stepInLane(S, { lane: T, i: 10 }, "next"), { lane: T, i: 11 });
  assert.deepEqual(stepInLane(S, { lane: T, i: 0 }, "prev"), { lane: T, i: 0 });
  assert.deepEqual(stepInLane(S, { lane: T, i: 10 }, "last"), { lane: T, i: 70 });
  assert.deepEqual(stepInLane(S, { lane: T, i: 10 }, "first"), { lane: T, i: 0 });
  // From token 53 at byte 283: up to sentence 6, down past the boundaries (none holds the byte, the next after it is boundary 7) to entity 5.
  assert.deepEqual(stepLane(S, { lane: T, i: 53 }, -1, 283), { lane: lane("turbo:sentences"), i: 6 });
  assert.deepEqual(stepLane(S, { lane: T, i: 53 }, 1, 283), { lane: lane("turbo:boundaries"), i: 6 });
  assert.deepEqual(stepLane(S, { lane: lane("turbo:boundaries"), i: 6 }, 1, 283), { lane: E, i: 5 });
  // A byte no entity holds goes to the next entity after it.
  assert.deepEqual(stepLane(S, { lane: lane("turbo:boundaries"), i: 0 }, 1, 0), { lane: E, i: 0 });
  // The innermost chunk at a byte, and nothing past the lanes shown.
  assert.deepEqual(stepLane(S, { lane: lane("turbo:subwords"), i: 67 }, 1, 283), { lane: lane("turbo:chunks"), i: 3 });
  assert.deepEqual(stepLane(S, { lane: lane("turbo:subwords"), i: 67 }, 1, 283, 6), { lane: lane("turbo:subwords"), i: 67 });
  assert.deepEqual(stepLane(S, { lane: 0, i: 0 }, -1, 0), { lane: 0, i: 0 });
});

test("a subword whose bytes lie in no word names no token: its sentence is the one its own bytes are in, as the column reading finds it, and so are its chunk and vector", () => {
  const W = lane("turbo:subwords");
  const [T, Z, C, V] = [lane("turbo:tokens"), lane("turbo:sentences"), lane("turbo:chunks"), lane("turbo:embeddings<turbo:chunks>")];
  // The four # of the two ## headings: the graph stores the token before each (20, "bag", and 44, "Bombay").
  const cases: [number, string, number, number][] = [
    [27, `Subword 27, "#", bytes 112 to 113: in no word, in sentence 2, in chunk 2, which has vector 2.`, 2, 2],
    [28, `Subword 28, "#", bytes 113 to 114: in no word, in sentence 2, in chunk 2, which has vector 2.`, 2, 2],
    [57, `Subword 57, "#", bytes 233 to 234: in no word, in sentence 5, in chunk 3, which has vector 3.`, 5, 3],
    [58, `Subword 58, "#", bytes 234 to 235: in no word, in sentence 5, in chunk 3, which has vector 3.`, 5, 3],
  ];
  for (const [i, reads, sentence, chunk] of cases) {
    const r = { lane: W, i };
    assert.equal(itemReads(S, r), reads, `subword ${i}`);
    assert.deepEqual(chainOf(S, r), [{ lane: Z, i: sentence }, { lane: C, i: chunk }, { lane: V, i: chunk }], `subword ${i} lights its sentence, chunk and vector, and no token`);
    assert.equal(namesOf(S, r), `sentence ${sentence}`);
    assert.deepEqual(itemRows(S, W)[i], [String(i), `${S.lanes[W].items[i].start}..${S.lanes[W].items[i].end}`, "#", `sentence ${sentence}`, ""]);
    // The column reading at the subword's first byte names the same sentence and chunk.
    const column = columnReads(S, S.lanes[W].items[i].start);
    assert.ok(column.includes(`sentence ${sentence},`) && column.endsWith(`chunk ${chunk}.`), column);
  }
  // A subword inside its token reads through the token, as before.
  assert.equal(itemReads(S, { lane: W, i: 67 }), `Subword 67, "Hong", bytes 283 to 287: token 53 ("Hong"), in sentence 6, in chunk 3, which has vector 3.`);
  assert.deepEqual(chainOf(S, { lane: W, i: 67 }), [{ lane: T, i: 53 }, { lane: Z, i: 6 }, { lane: C, i: 3 }, { lane: V, i: 3 }]);
  assert.equal(namesOf(S, { lane: W, i: 67 }), "token 53, sentence 6");
  // A full stop is in no word either; its sentence is the one it ends.
  assert.equal(itemReads(S, { lane: W, i: 8 }), `Subword 8, ".", bytes 36 to 37: in no word, in sentence 1, in chunk 1, which has vector 1.`);
});

test("the items table's column details has what each item holds of its own, in the words its reading line says it in, for every kind", () => {
  const holds = (id: string): string[] => itemRows(S, lane(id)).map((r) => r[4]);
  assert.deepEqual(holds("turbo:structure"), ["a section", "a heading", "a paragraph", "a section", "a heading", "a paragraph", "a section", "a heading", "a paragraph"]);
  assert.deepEqual(holds("turbo:sentences"), Array(8).fill(""));
  assert.deepEqual(holds("turbo:tokens"), Array(71).fill(""));
  assert.deepEqual(holds("turbo:boundaries"), ["a cut here costs 4400 (paragraph)", "a cut here costs 0 (section)", "a cut here costs 4400 (paragraph)", "a cut here costs 1000 (sentence)", "a cut here costs 0 (section)", "a cut here costs 4400 (paragraph)", "a cut here costs 1000 (sentence)", "a cut here costs 0 (section)"]);
  assert.deepEqual(holds("turbo:entities"), Array(9).fill("a location"));
  assert.deepEqual(holds("turbo:subwords"), Array(87).fill(""));
  assert.deepEqual(holds("turbo:chunks"), ["87 tokens of the model, over the budget", "27 tokens of the model", "30 tokens of the model", "30 tokens of the model"]);
  assert.deepEqual(holds("turbo:levels"), ["a document", "a section", "a chunk", "a section", "a chunk", "a section", "a chunk"]);
  assert.deepEqual(holds("turbo:embeddings<turbo:chunks>"), Array(4).fill("256 numbers"));
  // The reading line says the same words: made once, used by both. (An entity's reading names its tokens, not its kind.)
  for (const [k, l] of S.lanes.entries()) {
    if (l.kind === "entities") continue;
    for (const it of l.items) if (holdsOf(it)) assert.ok(itemReads(S, { lane: k, i: it.i }).includes(holdsOf(it)), `${l.id} item ${it.i}: ${itemReads(S, { lane: k, i: it.i })}`);
  }
  assert.equal(ITEMS_HEAD.join(), "#,bytes,text,refers to,details");
});

test("every count the block prints is grouped by one function: a long text's 8,746 annotations as well as its bytes", () => {
  const s = scoreOf({ ...lesson({ "turbo:tokens": { items: 8610 } }), graphBytes: 324232 });
  assert.equal(s.total, 8746);
  assert.equal(s.summary, "9 layers over 378 bytes of text: 8,746 annotations. The graph is 324,232 bytes.");
  const T = lane("turbo:tokens");
  assert.equal(countWords(s.lanes[T]), "8,610 annotations");
  assert.equal(layerRows(s)[T][4], "8,610");
  assert.equal(s.frames[T + 1].says, "The step turbo-tokenize:uax29-untyped wrote the layer turbo:tokens: 8,610 annotations, each a word. It was made from the text and turbo:sentences.");
  assert.equal(s.frames[s.frames.length - 1].says, "9 layers over one text: 8,746 annotations. Point at an annotation to see what it refers to in the other layers.");
  assert.ok(scoreLabel(s).startsWith("9 layers and 8,746 annotations over the 378 bytes of the text, one row per layer."), scoreLabel(s));
  assert.equal(holdsOf({ i: 0, start: 0, end: 1, row: 0, value: { case: "chunk", value: { modelTokens: 1234, overBudget: false } } as Item["value"] }), "1,234 tokens of the model");
  assert.equal(holdsOf({ i: 0, start: 0, end: 1, row: 0, value: { case: "chunk", value: { modelTokens: 1, overBudget: true } } as Item["value"] }), "1 token of the model, over the budget");
});

test("the score's other sentences are made here: its name for a screen reader, what a lane was made from, a layer not written and an empty layer", () => {
  assert.equal(scoreLabel(S), "9 layers and 207 annotations over the 378 bytes of the text, one row per layer. Left and Right move along a row, Up and Down go to the row above or below, Home and End go to a row's first and last annotation, and Escape clears the choice.");
  assert.equal(fromWords(S.lanes[lane("turbo:tokens")]), "made from: the text, turbo:sentences");
  const failed = scoreOf(lesson({ "turbo:entities": { status: LayerWireStatus.FAILED, items: 0 } }));
  assert.equal(notWritten(failed.lanes[E]), "The step did not write this layer: its status is failed.");
  assert.equal(NO_ITEMS, "This layer has no annotations.");
});

test("an annotation that starts with U+FEFF keeps it", () => {
  assert.equal(textOf({ utf8: new TextEncoder().encode("\ufeffFogg") } as Score, 0, 7), "\ufeffFogg");
});
