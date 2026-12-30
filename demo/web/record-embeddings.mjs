// Invoked by turbo-manual, at the repository root. The input lists the
// run positions and text settings already parsed by the manual renderer.
import { gzipSync } from "node:zlib";
import { build } from "esbuild";
import { mkdtemp, mkdir, readFile, writeFile, rm } from "node:fs/promises";
import { readFileSync } from "node:fs";
import { join, sep } from "node:path";
import { tmpdir } from "node:os";
import { pathToFileURL } from "node:url";

const [command, target, commit] = process.argv.slice(2);
const entries = readFileSync(0, "utf8").trimEnd().split("\n").map((line) => {
  const [slug, index, name, ...fields] = line.split("\t");
  if (!/^[a-z0-9-]+\/[a-z0-9-]+$/.test(slug) || !/^[1-9][0-9]*$/.test(index)) throw Error("Invalid lesson path");
  const kind = ["money", "values", "filters", "views", "offsets", "normalize", "pairs", "stems", "tokens"].includes(name) ? name : "embedding";
  return { name, kind, fields, path: join(slug, kind + "-" + index) };
});

const scratch = await mkdtemp(join(tmpdir(), "turbo-recorder-"));
try {
  const money = entries.some((entry) => entry.name === "money");
  const article = money ? await readFile("demo/static/samples/texts/flood_levy.txt", "utf8") : "";
  const define = { RECORDED_FLOOD: JSON.stringify(article), RECORDED_RULES: String(entries.some((entry) => entry.kind !== "embedding")) };
  const file = join(scratch, "record.mjs");
  await build({entryPoints: ["demo/web/record/capture.ts"], outfile: file, define, platform: "node", bundle: true, format: "esm"});
  const { capture, exercise, description, rules, events, filters, stemReplies } = await import(pathToFileURL(file).href);
  let infer;
  if (command === "record") {
    const url = new URL(target);
    if (url.protocol !== "http:" || !["127.0.0.1", "[::1]"].includes(url.hostname) || url.origin !== target) {
      throw Error("Use a local HTTP workbench origin without a trailing slash.");
    }
    if (!/^[a-f0-9]{40}$/.test(commit)) throw Error("Supply the full server commit.");
    infer = await capture(target);
  }
  const answers = [];
  for (const { name, kind, fields, path } of entries) {
    const input = join("manual/recorded", path);
    const values = Object.create(null);
    for (const field of fields) {
      const at = field.indexOf(" ");
      if (at <= 0) throw Error("Missing setting name in " + path);
      (values[field.slice(0, at)] ??= []).push(field.slice(at + 1));
    }
    const block = kind === "embedding" ? exercise(name, values) : rules(name, values);
    const stream = "requests" in block;
    const suffix = stream ? ".pb.gz" : ".pb";
    const data = !infer ? await readFile(input + suffix)
      : stream ? gzipSync(await events(target, block.requests))
      : "queries" in block ? await stemReplies(target, block.queries)
      : "query" in block ? await filters(target, block.query) : await infer(block.request);
    await block.decode(data);
    const pin = kind === "embedding" ? description(block.request.modelName)
      : kind === "tokens" ? description(block.requests[0].model)
      : ["views", "offsets", "normalize", "pairs", "stems"].includes(kind) ? "model none (text rules)\ndevice CPU"
      : kind === "money" ? "model none (currency rules)\ndevice CPU" : "model none (value rules)\ndevice CPU";
    const pair = block.pair(data);
    const note = (sha) => [pin, "request-response-sha256 " + pair, "server " + sha, "block " + name, ...fields, ""].join("\n");
    const metadata = infer ? note(commit) : await readFile(input + ".txt", "utf8");
    const sha = /^server ([a-f0-9]{40})$/m.exec(metadata)?.[1];
    if (!sha || metadata !== note(sha)) throw Error("Stale recording for " + path);
    answers.push({ path, data, metadata, pair, suffix });
  }
  const portable = command === "portable";
  const exporting = portable || command === "export";
  if (exporting) {
    // A file: page cannot fetch sibling files. Let the bundler load
    // the verified binary assets directly into the classic script.
    const inject = [];
    if (portable) {
      const imports = [], files = [];
      for (const [i, {path, data}] of answers.entries()) {
        await writeFile(join(scratch, i + ".bin"), data);
        imports.push(`import file${i} from "./${i}.bin";`);
        files.push(`[${JSON.stringify(path.split(sep).join("/"))}, file${i}]`);
      }
      const assets = join(scratch, "assets.mjs");
      await writeFile(assets, imports.join("\n") + `\nexport const RECORDED_FILES = new Map([${files.join(",")}]);`);
      inject.push(assets);
    } else {
      define.RECORDED_FILES = "null";
    }
    await build({entryPoints: ["demo/web/src/learn/replay.ts"], outfile: join(target, "replay.js"),
                 inject, loader: { ".bin": "binary" },
                 define: { ...define, RECORDED_PAIRS: JSON.stringify(answers.map((a) => a.pair)) },
                 platform: "browser", target: "es2022", bundle: true, format: portable ? "iife" : "esm", minify: true});
  }
  if (command === "record" || exporting) {
    const out = exporting ? target : "manual/recorded";
    for (const {path, data, metadata, suffix} of answers) {
      await mkdir(join(out, path, ".."), {recursive: true});
      await writeFile(join(out, path + suffix), data);
      await writeFile(join(out, path + ".txt"), metadata);
    }
  }
  console.log(answers.length, "recordings,", answers.reduce((n,a) => n + a.data.length, 0), "recorded bytes");
} finally {
  await rm(scratch, {recursive: true, force: true});
}
