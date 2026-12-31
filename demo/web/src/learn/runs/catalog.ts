// Three reads. The existing Models tab owns each action that changes the server.
import { Code, ConnectError } from "@connectrpc/connect";
import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { DescribeModelRequestSchema, TurboCatalogService, type CatalogEntry, type DescribeModelRequest, type DescribeModelResponse, type InstalledModel } from "../../gen/turbo_training_pb.js";
import { catalogView } from "../catalogview.js";
import { recipe, type Context } from "../contract.js";

const access = new WeakMap<Context["clients"], string>();
const alongside = new WeakMap<DescribeModelResponse, { entries: CatalogEntry[]; files: InstalledModel[] }>();

export const installed = (entry: CatalogEntry, files: InstalledModel[]): boolean =>
  files.some((m) => m.id === entry.id && m.version === entry.version);

/** A name as the catalog writes it: `urchade/gliner_small` is `urchade-gliner-small` there. */
const plainName = (name: string): string => name.toLowerCase().replaceAll("/", "-").replaceAll("_", "-");

/** The names of the served models whose own name is the entry's. They may have come from another folder than the catalog's. */
export const carrying = (id: string, served: Context["served"]): string[] =>
  (served?.bundles ?? []).filter((b) => plainName(b.model?.id ?? "") === plainName(id)).map((b) => b.name);

export const catalog = recipe<DescribeModelRequest, DescribeModelResponse>({
  method: TurboCatalogService.method.describeModel,
  calls: () => 3,
  async ready(_, ctx) {
    if (ctx.source.kind !== "live" || access.has(ctx.clients)) return;
    const reply = await ctx.clients.catalog.listLicenceAcceptances({}, { signal: ctx.signal }).catch((error: unknown) => {
      if (error instanceof ConnectError && error.code === Code.Unimplemented) return null;
      throw error;
    });
    if (!reply) {
      access.set(ctx.clients, "Start the local server with --catalog-dir.");
      return;
    }
    access.set(ctx.clients, !reply.user ? "Set --workbench-user for the Models tab." : !reply.admin ? "Use a local server with --admin and --catalog-dir." : "");
  },
  off(_, ctx) {
    if (ctx.source.kind !== "live") return "";
    if (!ctx.forwarded) return "This workbench did not report the changes it allows.";
    return access.get(ctx.clients) ?? "Could not check the catalog. Start the local server with --catalog-dir.";
  },
  picks: (s) => [{ kind: "line", key: "artifact", label: "Catalog id", value: s.one("artifact") ?? "" }],
  request(s) {
    const artifactId = (s.one("artifact") ?? "").trim();
    if (!artifactId) throw new Error("Give a catalog id.");
    return create(DescribeModelRequestSchema, { artifactId });
  },
  async call(request, ctx) {
    const c = ctx.clients.catalog;
    const opts = { signal: ctx.signal };
    const [cat, reply, local] = await Promise.all([c.listModelCatalog({}, opts), c.describeModel(request, opts), c.listInstalledModels({}, opts)]);
    const [id, version] = request.artifactId.split("@");
    const row = cat.entries.find((item) => item.id === id);
    const e = reply.entry;
    // The list shows the latest revision. A pinned description can be older.
    const pinned = version && (version.endsWith("-no-revision") || version.includes("-revision-"));
    if (!row || !e || row.id !== e.id || (row.version !== e.version && !(pinned && version === e.version))
        || row.licenceClass !== e.licenceClass || row.licence !== e.licence) {
      throw new Error("The catalog changed. Read it again.");
    }
    alongside.set(reply, { entries: cat.entries, files: local.models });
    return reply;
  },
  draw(box, reply, _, ctx) {
    const e = reply.entry;
    if (!e) throw new Error("The server returned no description.");
    const other = alongside.get(reply);
    const result = el("div", { class: "catalog-read" });
    if (other) {
      result.append(catalogView({
        entries: other.entries.map(({ id, licenceClass }) => ({ id, licenceClass })),
        id: e.id, version: e.version, licence: e.licence, licenceClass: e.licenceClass,
        sources: e.trainedOn.map(({ name, licence }) => ({ name, licence })),
        terms: e.terms.map((t) => t.licence), files: e.files.length, bytes: Number(e.totalBytes),
        installed: installed(e, other.files), loaded: carrying(e.id, ctx.served),
      }));
    } else result.append(el("p", { text: `${e.id}, version ${e.version}. Licence: ${e.licence}. Class: ${e.licenceClass}.` }));
    if (other) {
      const head = el("thead", {}, el("tr", {}, ["Catalog id", "Licence", "Class"].map((text) => el("th", { scope: "col", text }))));
      const rows = other.entries.map((entry) => el("tr", {}, el("th", { text: entry.id, scope: "row" }), el("td", { text: entry.licence }), el("td", { text: entry.licenceClass })));
      const table = el("table", {}, head, el("tbody", {}, rows));
      result.append(el("details", {}, el("summary", { text: `All ${rows.length} entries` }), table));
    }
    box.replaceChildren(result);
  },
  tab: () => ({ tab: "models", label: "Models", fields: {} }),
});
