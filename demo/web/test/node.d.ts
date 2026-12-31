// The little of Node the unit and browser tests use, so the page needs no @types/node.

declare module "node:test" {
  export function test(name: string, options: { skip: boolean }, fn: () => Promise<void>): void;
  export function test(name: string, fn: () => void | Promise<void>): void;
}

declare module "node:assert/strict" {
  const assert: {
    ok(value: unknown, message?: string): void;
    equal(actual: unknown, expected: unknown, message?: string): void;
    deepEqual(actual: unknown, expected: unknown, message?: string): void;
    notEqual(actual: unknown, expected: unknown, message?: string): void;
    match(actual: string, expected: RegExp, message?: string): void;
    rejects(promise: Promise<unknown>, expected: RegExp, message?: string): Promise<void>;
    throws(fn: () => unknown, expected?: unknown): void;
  };
  export default assert;
}

declare module "node:crypto" {
  export function createHash(algorithm: string): { update(data: Uint8Array): { digest(encoding: "hex"): string } };
}

declare module "node:fs" {
  export function readFileSync(path: string): Uint8Array;
  export function writeFileSync(path: string, data: string, options?: { mode?: number }): void;
}

declare module "node:fs" {
  export function mkdtempSync(prefix: string): string;
  export function mkdirSync(path: string): void;
  export function rmSync(path: string, options: { recursive: boolean; force: boolean }): void;
}

declare module "node:os" {
  export function tmpdir(): string;
}

declare module "node:net" {
  export function createServer(): {
    once(event: "error", l: (e: Error) => void): void;
    listen(port: number, host: string, l: () => void): void;
    address(): unknown;
    close(l?: () => void): void;
  };
}

declare module "node:child_process" {
  export interface ChildProcess {
    stdout: { on(event: "data", l: (d: Uint8Array) => void): void } | null;
    stderr: { on(event: "data", l: (d: Uint8Array) => void): void } | null;
    exitCode: number | null;
    signalCode: string | null;
    once(event: "exit" | "close", l: (code: number | null) => void): void;
    kill(signal?: "SIGTERM" | "SIGKILL"): boolean;
  }
  export function spawn(command: string, args: string[], options: { stdio: string[] }): ChildProcess;
}
