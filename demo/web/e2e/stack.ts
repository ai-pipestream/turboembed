// A turbo-kserve and a turbo-kserve-demo of a test's own, from the
// binaries scripts/e2e-web.sh built (TURBO_E2E_BIN), for tests that stop
// and start the server under an open page or need a demo started with
// other flags than the shared one. Run from the repository root, as the
// script does, so the test bundle paths resolve.
//
// With TURBO_E2E_WORKBENCH=1 the first page is the server's own
// workbench (`--workbench-listen`) with the same settings, and no demo
// is started for it. A test that needs its page to outlive the server
// asks for a demo with `standalone`, and `addDemo` always starts one.

import { spawn, type ChildProcess } from "node:child_process";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";

// A process started with variables of its own, beside test/node.d.ts.
declare module "node:child_process" {
  export function spawn(command: string, args: string[], options: { stdio: string[]; env: Record<string, string | undefined> }): ChildProcess;
}

const BIN = process.env.TURBO_E2E_BIN ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const WORKBENCH = process.env.TURBO_E2E_WORKBENCH === "1";

/**
 * A loopback port nothing listens on now. Another process can take it
 * before the server binds it, so a start that finds it taken is retried
 * (`inUse`).
 */
function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const s = createServer();
    s.once("error", reject);
    s.listen(0, "127.0.0.1", () => {
      const port = (s.address() as { port: number }).port;
      s.close(() => resolve(port));
    });
  });
}

/**
 * The line turbo-kserve ends its start with. The word alone is not enough:
 * "Address already in use", the last line of a server whose port was
 * taken, has it too.
 */
const READY = "turbo-kserve: ready\n";

/**
 * Starts `exe` and resolves once its output contains `word`; rejects if it
 * exits first or takes over 60 s. `env` is added to the test's environment.
 */
function started(exe: string, args: string[], word: string, env: Record<string, string> = {}): Promise<ChildProcess> {
  return new Promise((resolve, reject) => {
    const child = spawn(`${BIN}/${exe}`, args, { stdio: ["ignore", "pipe", "pipe"], env: { ...process.env, ...env } });
    let out = "";
    said.set(child, () => out.slice(-2000));
    const timer = setTimeout(() => (child.kill(), reject(new Error(`${exe} was not ready in 60 s:\n${out}`))), 60_000);
    const read = (d: Uint8Array) => {
      out += new TextDecoder().decode(d);
      if (out.includes(word)) {
        clearTimeout(timer);
        resolve(child);
      }
    };
    child.stdout?.on("data", read);
    child.stderr?.on("data", read);
    // Not "exit", which can come before the last of the output is read.
    child.once("close", (code) => {
      clearTimeout(timer);
      reject(new Error(`${exe} stopped (${code}) before it was ready:\n${out}`));
    });
  });
}

/** Whether `e` is a start that failed because its port was taken. */
function inUse(e: unknown): boolean {
  return e instanceof Error && e.message.includes("Address already in use");
}

const pause = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/** What each started process has written, its last 2000 characters, for an error that names it. */
const said = new WeakMap<ChildProcess, () => string>();

/**
 * Sends `child` SIGTERM and waits until it has exited, so its port is free
 * again. One still running after `ms` is killed outright, and the promise
 * rejects naming it with its last output, so a process that does not stop
 * fails the test instead of hanging the run.
 */
export function ended(child: ChildProcess | null, name: string, ms = 10_000): Promise<void> {
  if (!child || child.exitCode !== null || child.signalCode !== null) return Promise.resolve();
  return new Promise((resolve, reject) => {
    let killed = false;
    const timer = setTimeout(() => {
      killed = true;
      child.kill("SIGKILL");
    }, ms);
    child.once("exit", () => {
      clearTimeout(timer);
      if (!killed) return resolve();
      reject(new Error(`${name} did not stop within ${ms} ms of SIGTERM and was killed. It last wrote:\n${said.get(child)?.() ?? ""}`));
    });
    child.kill("SIGTERM");
  });
}

export interface DemoOptions {
  /** The user this demo acts for (`--user`). */
  user?: string;
  /** Method paths the demo forwards with `--allow`. */
  allow?: string[];
  /** The bearer token every call to the demo must carry (`--token-file`). */
  token?: string;
  /** A folder of lessons served under `/learn/` in place of the ones built in (`--manual-dir`). */
  manualDir?: string;
}

export interface StackOptions extends DemoOptions {
  /** `--model` values; the default serves the tiny BERT bundle. */
  models?: string[];
  /** Starts the server with `--admin`. */
  admin?: boolean;
  /** Starts the server with `--zoo`. */
  zoo?: boolean;
  /** `--catalog-index` path. */
  catalogIndex?: string;
  /** `--catalog-store` URL. */
  catalogStore?: string;
  /** Always a demo in front of the server, for a page that must outlive it. */
  standalone?: boolean;
  /** False starts the server without `--catalog-dir`, so it has no catalog; the default has one. */
  catalog?: boolean;
  /** False starts the server without `--exchange-rates`; the default has the few rates of the lesson on currencies. */
  rates?: boolean;
  /** Variables added to the server's environment, such as a proxy that nothing answers. */
  env?: Record<string, string>;
  /** The gRPC address of a server that is already running: only a demo is started, in front of it, and the other options of the server are not read. */
  running?: string;
}

/** A server and one or more demos in front of it. */
export class Stack {
  url = "";
  private server: ChildProcess | null = null;
  private demos: ChildProcess[] = [];
  private serverPort = 0;
  private serverArgs: string[] = [];
  private serverEnv: Record<string, string> = {};
  private running = "";
  private work = "";

  /** The server's own gRPC address, for a client that is not the page. */
  get grpc(): string {
    return this.running || `http://127.0.0.1:${this.serverPort}`;
  }

  /** The server's `--vocabulary-dir`, for a test that obstructs a stored file. */
  get vocabularyDir(): string {
    return `${this.work}/vocabulary`;
  }

  /** The server's `--catalog-dir`, for a test that reads what the catalog wrote there. */
  get catalogDir(): string {
    return `${this.work}/catalog`;
  }
  private tokenIndex = 0;

  /** Starts a server and demo; a port taken between pick and bind is picked again, up to three times. */
  static async start(o: StackOptions = {}): Promise<Stack> {
    if (!BIN) throw new Error("TURBO_E2E_BIN names no directory: run this through scripts/e2e-web.sh");
    for (let attempt = 1; ; attempt++) {
      try {
        return await Stack.once(o);
      } catch (e) {
        if (attempt >= 3 || !inUse(e)) throw e;
      }
    }
  }

  private static async once(o: StackOptions): Promise<Stack> {
    const s = new Stack();
    s.work = mkdtempSync(`${tmpdir()}/turbo-e2e-`);
    if (o.running) {
      s.running = o.running;
      try {
        s.url = await s.addDemo(o);
      } catch (e) {
        await s.close();
        throw e;
      }
      return s;
    }
    for (const d of ["vocabulary", "catalog", "training"]) mkdirSync(`${s.work}/${d}`);
    s.serverPort = await freePort();
    // An empty variable is one that is not set, whatever the test's own environment has.
    s.serverEnv = { ...(o.rates === false ? { TURBO_KSERVE_EXCHANGE_RATES: "" } : {}), ...o.env };
    const models = o.models ?? [`bundle=testdata/tiny-bert-bundle,device=${DEVICE},sessions=1`];
    s.serverArgs = [
      "--listen", `127.0.0.1:${s.serverPort}`,
      "--vocabulary-dir", `${s.work}/vocabulary`,
      ...(o.catalog === false ? [] : ["--catalog-dir", `${s.work}/catalog`]),
      ...(o.rates === false ? [] : ["--exchange-rates", "examples/manual/ecb-rates.csv"]),
      "--training-dir", `${s.work}/training`,
      ...models.flatMap((m) => ["--model", m]),
      ...(o.admin ? ["--admin"] : []),
      ...(o.zoo ? ["--zoo"] : []),
      ...(o.catalogIndex ? ["--catalog-index", o.catalogIndex] : []),
      ...(o.catalogStore ? ["--catalog-store", o.catalogStore] : []),
    ];
    try {
      if (WORKBENCH && !o.standalone) {
        s.url = await s.startWithWorkbench(o);
      } else {
        await s.startServer();
        s.url = await s.addDemo(o);
      }
    } catch (e) {
      await s.close();
      throw e;
    }
    return s;
  }

  /** Starts the server with a workbench of its own in place of a first demo, and answers the workbench's URL. */
  private async startWithWorkbench(o: DemoOptions): Promise<string> {
    const port = await freePort();
    this.serverArgs.push("--workbench-listen", `127.0.0.1:${port}`);
    for (const m of o.allow ?? []) this.serverArgs.push("--workbench-allow", m);
    if (o.user) this.serverArgs.push("--workbench-user", o.user);
    if (o.manualDir) this.serverArgs.push("--workbench-manual-dir", o.manualDir);
    if (o.token) {
      const tokenPath = `${this.work}/token-${this.tokenIndex++}`;
      writeFileSync(tokenPath, o.token, { mode: 0o600 });
      this.serverArgs.push("--workbench-token-file", tokenPath);
    }
    await this.startServer();
    return `http://127.0.0.1:${port}`;
  }

  /** Starts an additional demo proxy in front of the same server; retries up to three times if the picked port is taken. */
  async addDemo(o: DemoOptions = {}): Promise<string> {
    const tokenArgs: string[] = [];
    if (o.token) {
      const tokenPath = `${this.work}/token-${this.tokenIndex++}`;
      writeFileSync(tokenPath, o.token, { mode: 0o600 });
      tokenArgs.push("--token-file", tokenPath);
    }
    for (let attempt = 1; ; attempt++) {
      const demoPort = await freePort();
      const demoArgs = [
        "--listen", `127.0.0.1:${demoPort}`,
        "--server", this.grpc,
        ...(o.allow ?? []).flatMap((m) => ["--allow", m]),
        ...(o.user ? ["--user", o.user] : []),
        ...(o.manualDir ? ["--manual-dir", o.manualDir] : []),
        ...tokenArgs,
      ];
      try {
        const demo = await started("turbo-kserve-demo", demoArgs, "open http");
        this.demos.push(demo);
        return `http://127.0.0.1:${demoPort}`;
      } catch (e) {
        if (attempt >= 3 || !inUse(e)) throw e;
      }
    }
  }

  /**
   * Starts the server again on the same port, with the same flags. The
   * port is the test's own, so one still held is waited for, up to five
   * tries a quarter second apart.
   */
  async startServer(): Promise<void> {
    for (let attempt = 1; ; attempt++) {
      try {
        this.server = await started("turbo-kserve", this.serverArgs, READY, this.serverEnv);
        return;
      } catch (e) {
        if (attempt >= 5 || !inUse(e)) throw e;
        await pause(250);
      }
    }
  }

  /** Stops the server; the demo keeps running in front of nothing. */
  async stopServer(): Promise<void> {
    const server = this.server;
    this.server = null;
    await ended(server, "turbo-kserve");
  }

  /**
   * Kills the server outright (SIGKILL) and waits until it has exited: a
   * server that dies, which unlike one stopped (`stopServer`) finishes
   * nothing it was doing.
   */
  async killServer(): Promise<void> {
    const server = this.server;
    this.server = null;
    if (!server || server.exitCode !== null || server.signalCode !== null) return;
    await new Promise<void>((resolve) => {
      server.once("exit", () => resolve());
      server.kill("SIGKILL");
    });
  }

  /** Stops the demos and the server; rejects naming any one that had to be killed. */
  async close(): Promise<void> {
    const all = await Promise.allSettled([...this.demos.map((d) => ended(d, "turbo-kserve-demo")), ended(this.server, "turbo-kserve")]);
    if (this.work) rmSync(this.work, { recursive: true, force: true });
    const failed = all.find((r): r is PromiseRejectedResult => r.status === "rejected");
    if (failed) throw failed.reason;
  }
}
