// Live-device acceptance. Start the workbench with the four named checkpoints
// and set TURBO_E2E_NER_BACKEND to the encoder backend expected in the graph.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { writeFileSync } from "node:fs";
import { test } from "node:test";
import { chromium } from "playwright";
import { fromBinary } from "@bufbuild/protobuf";
import { CapabilitiesResponseSchema, DeviceBackend } from "../src/gen/turbo_analysis_pb.js";
import { LayerWireStatus, TypedDocumentResultSchema } from "../src/gen/turbo_typed_annotations_pb.js";

const backend = process.env.TURBO_E2E_NER_BACKEND;
const english = process.env.TURBO_E2E_H8_ENGLISH === "1";
const primary = english ? "small21" : "urchade-gliner-small-v2.1";
const others = english ? ["small25", "multi"] : ["urchade-gliner-multi-v2.1", "gliner-community-gliner-small-v2.5"];
const relation = english ? "gliner2-cpu" : "fastino-gliner2-base-v1";

test("Chapter I runs three NER checkpoints, keeps two votes and draws GLiNER2 relations", { skip: !backend }, async () => {
  const browser = await chromium.launch({ executablePath: process.env.TURBO_E2E_CHROME });
  try {
    const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
    page.setDefaultTimeout(180000);
    const capabilities = page.waitForResponse(r => r.url().endsWith("/Capabilities") && r.ok());
    await page.goto((process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080") + "/#analyze");
    const served = fromBinary(CapabilitiesResponseSchema, await (await capabilities).body());
    const relationExecution = served.bundles.find(b => b.name === relation)?.execution;
    if (english) {
      for (const name of [primary, ...others, relation]) {
        const parts = served.bundles.find(b => b.name === name)?.execution?.parts;
        assert.equal(parts?.encoder?.backend, name === relation ? DeviceBackend.CPU : DeviceBackend.HAILO);
        assert.equal(parts?.recurrent?.backend, DeviceBackend.CPU);
        assert.equal(parts?.heads?.backend, DeviceBackend.CPU);
      }
    }
    await page.selectOption("#analyze-model", primary);
    await page.check("#ensemble-enable");
    for (const name of others) await page.check(`#ensemble-members input[value="${name}"]`);
    await page.fill("#ensemble-quorum", "2");
    await page.fill("#analyze-labels", "person, location");
    assert.equal(await page.isChecked("#analyze-verify-english"), false);
    if (english) {
      assert.equal(backend, "hailo");
      await page.check("#analyze-token-windows");
      await page.check("#analyze-verify-english");
    }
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
      // Native CPU GLiNER2 reports its placement in Capabilities.
      if (english && layer === relations && !model.execution) {
        assert.equal(relationExecution?.backend, DeviceBackend.CPU);
        return { id: model.bundle!.id, backend: "cpu", device: relationExecution!.deviceName };
      }
      assert.equal(model.execution?.backend, english && layer === relations ? "cpu" : backend);
      return { id: model.bundle!.id, backend: model.execution!.backend, device: model.execution!.device };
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
    assert.ok(relations.annotations.length);
    if (english) {
      assert.equal(consensus.annotations.length, 33);
      for (const start of [1214, 2480, 2494]) {
        assert.ok(!consensus.annotations.some(a => a.spans.some(s => s.start === start)), "unexpected mention at " + start);
      }
      assert.ok(relations.annotations.some(a => {
        if (a.value.case !== "relation") return false;
        const r = a.value.value;
        return r.kind === "lives in" && consensus.annotations[r.subjectEntity].spans[0].start === 171
          && consensus.annotations[r.objectEntity].spans[0].start === 206;
      }), "missing relationship to the first neighbourhood");
    }
    // Check the saved graph, not just the rendered arrow count. Bennet hears
    // about a letting. Jane and Lizzy are sisters, despite the comparison.
    const name = (index: number) => {
      const value = consensus.annotations[index].value;
      if (value.case !== "entity") throw new Error("expected an entity endpoint");
      return value.value.canonical;
    };
    // The Hailo-8 English run uses the shorter CPU relation window. It
    // still predicts the incorrect spouse relation between the sisters.
    const expected = [
      ...(english ? ["Jane spouse of Lizzy"] : []),
      "Lady Lucas spouse of Sir William",
      "Lizzy sibling of Jane",
      "Lizzy sibling of Lydia",
      english ? "man lives in neighbourhood" : "Mr. Bingley lives in neighbourhood",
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
