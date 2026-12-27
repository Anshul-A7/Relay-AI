import { describe, expect, it } from "vitest";

import fixtures from "../../contracts/fixtures.json";
import { encodeFrame, parseMessage } from "@/lib/protocol";
import { initialState, reducer, speakable, type SessionState } from "@/lib/session";

const server = (s: SessionState, message: object) =>
  reducer(s, { type: "server", now: 1000, message: message as never });

describe("protocol", () => {
  it("encodes frames exactly as the Python server expects", () => {
    const f = fixtures.frame;
    expect([...encodeFrame(f.seq, f.captureMs, new Uint8Array(f.payload))]).toEqual(f.bytes);
  });
  it("rejects junk", () => {
    expect(parseMessage("nope")).toBeNull();
    expect(parseMessage('{"type":"other"}')).toBeNull();
    expect(parseMessage(JSON.stringify(fixtures.transcript))?.type).toBe("transcript");
  });
});

describe("session reducer", () => {
  const ready = server(initialState, { type: "ready", sessionId: "a", model: true, maxInFlight: 3 });
  const final = { ...fixtures.transcript, status: "ok" };

  it("never speaks an uncertain result until the signer confirms it", () => {
    const s = server(ready, fixtures.transcript);
    expect(speakable(s.entries[0]!)).toBe(false);
    expect(speakable(reducer(s, { type: "confirm", key: "a:1" }).entries[0]!)).toBe(true);
  });
  it("ignores a late provisional result after the final one", () => {
    const s = server(server(ready, final), { ...final, final: false, text: "stale" });
    expect(s.entries[0]).toMatchObject({ state: "final", text: "hello" });
  });
  it("drops unfinished phrases on reconnect and keeps finished ones", () => {
    let s = server(ready, final);
    s = server(s, { type: "segment", id: 2, state: "started", durationMs: 0 });
    s = reducer(s, { type: "connection", value: "reconnecting" });
    expect(s.entries.map((e) => e.key)).toEqual(["a:1"]);
    expect(s.points).toBeNull();
  });
  it("turns a fatal server error into the error state", () => {
    const s = server(ready, { type: "error", code: "auth", message: "Wrong code", recoverable: false });
    expect(s).toMatchObject({ connection: "error", error: "Wrong code" });
  });
});
