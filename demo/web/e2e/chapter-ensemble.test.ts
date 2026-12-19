// Live-device acceptance. Start the workbench with the four named checkpoints
// and set TURBO_E2E_NER_BACKEND to the encoder backend expected in the graph.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { writeFileSync } from "node:fs";
import { test } from "node:test";
import { chromium } from "playwright";
import { fromBinary } from "@bufbuild/protobuf";
import { LayerWireStatus, TypedDocumentResultSchema } from "../src/gen/turbo_typed_annotations_pb.js";

const backend = process.env.TURBO_E2E_NER_BACKEND;
const primary = "urchade-gliner-small-v2.1";
const others = ["urchade-gliner-multi-v2.1", "gliner-community-gliner-small-v2.5"];
const relation = "fastino-gliner2-base-v1";

test("Chapter I runs three NER checkpoints, keeps two votes and draws GLiNER2 relations", { skip: !backend }, async () => {
  const browser = await chromium.launch({ executablePath: process.env.TURBO_E2E_CHROME });
  try {
    const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
    page.setDefaultTimeout(180000);
    await page.goto((process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080") + "/#analyze");
    await page.selectOption("#analyze-model", primary);
    await page.check("#ensemble-enable");
    for (const name of others) await page.check(`#ensemble-members input[value="${name}"]`);
    await page.fill("#ensemble-quorum", "2");
    await page.fill("#analyze-labels", "person, location");
    await page.fill("#analyze-threshold", "0.50");
    await page.selectOption("#analyze-relation-model", relation);
    await page.fill("#analyze-relation-threshold", "0.50");
    await page.check("#analyze-relation-sentence");
    await page.fill("#analyze-relation-labels", "sibling of, spouse of, lives in");
    await page.selectOption("#sample-document", "pride_and_prejudice.txt");
    await page.selectOption("#sample-length", "chapter");
    await page.click("#sample-load");
    await page.waitForFunction(() => (document.querySelector("#analyze-text") as HTMLTextAreaElement).value.endsWith("visiting and news."));
    const text = await page.inputValue("#analyze-text");
    const source = createHash("sha256").update(new TextEncoder().encode(text)).digest("hex");
    assert.equal(source, "a28d11d0a51026a9377f51bf90887a028b24ef686379ce80ff4d8cd4170a768b");
    const inspect = page.waitForResponse(r => r.url().endsWith("/InspectDocumentGraph") && r.ok());
    await page.click("#analyze-run");
    const graph = fromBinary(TypedDocumentResultSchema, await (await inspect).body());
    assert.equal(graph.rawText, text);
    const layers = graph.layers.filter(l => l.id === "turbo:entities");
    const voters = layers.filter(l => l.instance.startsWith("ner-voter-"));
    const consensus = layers.find(l => !l.instance)!;
    const relations = graph.layers.find(l => l.id === "turbo:relations" && !l.instance)!;
    assert.equal(voters.length, 3);
    const placements = [...voters, relations].map(layer => {
      assert.equal(layer.status, LayerWireStatus.OK);
      const ref = graph.provenance.find(p => p.layer === layer.id && p.instance === layer.instance)?.modelRef;
      const model = graph.models.find(m => m.modelRef === ref)!;
      assert.equal(model.execution?.backend, backend);
      return { id: model.bundle!.id, backend, device: model.execution!.device };
    });
    assert.equal(new Set(placements.slice(0, 3).map(m => m.id)).size, 3);
    assert.equal(placements[3].id, "fastino/gliner2-base-v1");
    assert.equal(consensus.status, LayerWireStatus.OK);
    assert.ok(consensus.annotations.length);
    for (const mention of consensus.annotations) {
      if (mention.value.case !== "entity") throw new Error("expected a consensus entity");
      const kind = mention.value.value.kind;
      const votes = voters.filter(v => v.annotations.some(a =>
        a.value.case === "entity" && a.value.value.kind === kind &&
        a.spans.some(span => mention.spans.some(m => span.start < m.end && m.start < span.end))));
      assert.ok(votes.length >= 2, "a consensus mention needs at least two distinct voters");
    }
    // Check the saved graph, not just the rendered arrow count. Bennet hears
    // about a letting. Jane and Lizzy are sisters, despite the comparison.
    const name = (index: number) => {
      const value = consensus.annotations[index].value;
      if (value.case !== "entity") throw new Error("expected an entity endpoint");
      return value.value.canonical;
    };
    const expected = [
      "Lady Lucas spouse of Sir William",
      "Lizzy sibling of Jane",
      "Lizzy sibling of Lydia",
      "Mr. Bingley lives in neighbourhood",
    ];
    const triples = relations.annotations.map(({ value }) => {
      if (value.case !== "relation") throw new Error("expected a relation");
      const { subjectEntity, objectEntity, kind } = value.value;
      return [name(subjectEntity), kind, name(objectEntity)].join(" ");
    });
    const edges = graph.layers.find(l => l.id === "turbo:edges<turbo:entities, turbo:entities>" && !l.instance)!;
    const links = edges.annotations.map(({ value }) => {
      if (value.case !== "edge") throw new Error("expected a relation edge");
      const { fromIndex, toIndex, kind } = value.value;
      return [name(fromIndex), kind, name(toIndex)].join(" ");
    });
    await page.click("[data-tab=relationships]");
    await page.locator("#relationships-slot .edge").first().waitFor();
    assert.equal(await page.inputValue("#entities-layer"), "turbo:entities#");
    assert.ok(await page.locator("#ensemble-disagreements").isVisible());
    const arrows = await page.locator("#relationships-slot .edge title").allTextContents();
    const prefix = process.env.TURBO_E2E_NER_RECEIPT;
    if (prefix) {
      await page.locator("#relationships-slot .figure").first().screenshot({ path: prefix + ".png" });
      writeFileSync(prefix + ".json", JSON.stringify({ source, minVotes: 2, placements, mentions: consensus.annotations.length,
        relations: relations.annotations.length, arrows }, null, 2));
    }
    assert.deepEqual(triples.sort(), expected);
    assert.deepEqual(links.sort(), expected);
    assert.deepEqual(arrows.map(title => title.split(", score ")[0]).sort(), expected);
  } finally {
    await browser.close();
  }
});
