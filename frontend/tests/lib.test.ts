import { describe, expect, it } from "vitest";

import fixtures from "../../contracts/fixtures.json";
import {
  encodeFrame,
  HealthResponseSchema,
  ModelInfoSchema,
  ModelsListResponseSchema,
  parseMessage,
} from "@/lib/protocol";
import { initialState, reducer, speakable, type SessionState } from "@/lib/session";

const server = (s: SessionState, message: object) =>
  reducer(s, { type: "server", now: 1000, message: message as never });

describe("protocol (Zod runtime validation)", () => {
  it("encodes frames exactly as the Python server expects", () => {
    const f = fixtures.frame;
    expect([...encodeFrame(f.seq, f.captureMs, new Uint8Array(f.payload))]).toEqual(f.bytes);
  });
  it("rejects junk and malformed payloads at runtime", () => {
    expect(parseMessage("nope")).toBeNull();
    expect(parseMessage('{"type":"other"}')).toBeNull();
    expect(parseMessage('{"type":"transcript","segmentId":"bad"}')).toBeNull();
    expect(parseMessage(JSON.stringify(fixtures.transcript))?.type).toBe("transcript");
  });
  it("accepts ready.protocol, frame.boxes, segment.truncated, and phrasebook kind", () => {
    const ready = parseMessage(JSON.stringify({ type: "ready", sessionId: "abc", protocol: 1, model: true, maxInFlight: 3 }));
    expect(ready?.type).toBe("ready");
    const frame = parseMessage(JSON.stringify({
      type: "frame", seq: 1, captureMs: 10, activity: "idle", hint: "ok",
      points: { pose: [], leftHand: [], rightHand: [], face: [] },
      boxes: { leftHand: [0.1, 0.1, 0.2, 0.2], rightHand: null, face: null },
      timing: { decodeMs: 1, perceiveMs: 2 }, dropped: 0,
    }));
    expect(frame?.type).toBe("frame");
    const seg = parseMessage(JSON.stringify({
      type: "segment", id: 1, state: "ended", reason: "max_duration_truncated", frames: 70, durationMs: 5000, truncated: true,
    }));
    expect(seg?.type).toBe("segment");
    const pb = parseMessage(JSON.stringify({ ...fixtures.transcript, kind: "phrasebook" }));
    expect(pb?.type).toBe("transcript");
  });
  it("validates REST API response schemas", () => {
    expect(HealthResponseSchema.parse({
      status: "ok", perception: true, model: true, sessions: 0, protocol: 1, recording: false, tokenRequired: false,
    }).status).toBe("ok");
    expect(ModelInfoSchema.parse({
      installed: true, id: "experimental", displayName: "Relay Sign-1", tag: "Experimental", featureSchema: "isl-mc-v1",
    }).installed).toBe(true);
    expect(ModelsListResponseSchema.parse({
      activeId: "experimental",
      models: [{ id: "experimental", displayName: "Relay Sign-1", tag: "Experimental", description: "demo", installed: true, active: true }],
    }).activeId).toBe("experimental");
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
