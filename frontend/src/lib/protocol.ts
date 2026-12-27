/** Wire protocol v1. Mirrors backend/islserver/protocol.py. */
export const PROTOCOL = 1;
const HEADER_BYTES = 16;

export function encodeFrame(seq: number, captureMs: number, jpeg: Uint8Array): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(HEADER_BYTES + jpeg.length);
  const view = new DataView(out.buffer);
  view.setUint8(0, PROTOCOL);
  view.setUint8(1, 1); // JPEG
  view.setUint32(4, seq, true);
  view.setFloat64(8, captureMs, true);
  out.set(jpeg, HEADER_BYTES);
  return out;
}

export type Point = [number, number];
export type Hint = "ok" | "no_person" | "too_dark" | "too_far" | "too_close" | "shoulders_hidden" | "hands_cut_off";
export type Points = { pose: Point[]; leftHand: Point[]; rightHand: Point[]; face: Point[] };
export type Status = "ok" | "uncertain" | "unavailable";

export type ServerMessage =
  | { type: "ready"; sessionId: string; model: boolean; maxInFlight: number }
  | { type: "frame"; seq: number; captureMs: number; activity: "idle" | "signing"; hint: Hint; points: Points;
      timing: { decodeMs: number; perceiveMs: number }; dropped: number }
  | { type: "ack"; seq: number }
  | { type: "segment"; id: number; state: "started" | "ended"; reason: string; frames: number; durationMs: number }
  | { type: "transcript"; segmentId: number; final: boolean; kind: "translation" | "signs" | "none"; status: Status;
      text: string; signs: string[]; confidence: number; latencyMs: number }
  | { type: "error"; code: string; message: string; recoverable: boolean }
  | { type: "pong"; t: number };

const TYPES = new Set(["ready", "frame", "ack", "segment", "transcript", "error", "pong"]);

export function parseMessage(raw: string): ServerMessage | null {
  try {
    const value = JSON.parse(raw) as { type?: unknown };
    return typeof value.type === "string" && TYPES.has(value.type) ? (value as ServerMessage) : null;
  } catch {
    return null;
  }
}
