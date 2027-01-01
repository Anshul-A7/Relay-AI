/** Wire protocol v1 with strict Zod runtime validation. Mirrors backend/islserver/protocol.py. */
import { z } from "zod";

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

export const PointSchema = z.tuple([z.number(), z.number()]);
export const HintSchema = z.enum([
  "ok", "no_person", "too_dark", "too_far", "too_close", "shoulders_hidden", "hands_cut_off",
]);
export const PointsSchema = z.object({
  pose: z.array(PointSchema),
  leftHand: z.array(PointSchema),
  rightHand: z.array(PointSchema),
  face: z.array(PointSchema),
});
export const BoxSchema = z.tuple([z.number(), z.number(), z.number(), z.number()]).nullable();
export const BoxesSchema = z.object({
  leftHand: BoxSchema,
  rightHand: BoxSchema,
  face: BoxSchema,
}).optional();
export const StatusSchema = z.enum(["ok", "uncertain", "unavailable"]);
export const TranscriptKindSchema = z.enum(["translation", "phrasebook", "signs", "none"]);

export const ServerMessageSchema = z.discriminatedUnion("type", [
  z.object({
    type: z.literal("ready"),
    sessionId: z.string(),
    protocol: z.number().optional(),
    model: z.boolean(),
    maxInFlight: z.number(),
  }),
  z.object({
    type: z.literal("frame"),
    seq: z.number(),
    captureMs: z.number(),
    activity: z.enum(["idle", "signing"]),
    hint: HintSchema,
    points: PointsSchema,
    boxes: BoxesSchema,
    timing: z.object({ decodeMs: z.number(), perceiveMs: z.number() }),
    dropped: z.number(),
  }),
  z.object({ type: z.literal("ack"), seq: z.number() }),
  z.object({
    type: z.literal("segment"),
    id: z.number(),
    state: z.enum(["started", "ended"]),
    reason: z.string(),
    frames: z.number(),
    durationMs: z.number(),
    truncated: z.boolean().optional(),
  }),
  z.object({
    type: z.literal("transcript"),
    segmentId: z.number(),
    final: z.boolean(),
    kind: TranscriptKindSchema,
    status: StatusSchema,
    text: z.string(),
    signs: z.array(z.string()),
    confidence: z.number(),
    latencyMs: z.number(),
  }),
  z.object({
    type: z.literal("error"),
    code: z.string(),
    message: z.string(),
    recoverable: z.boolean(),
  }),
  z.object({ type: z.literal("pong"), t: z.number() }),
]);

export const HealthResponseSchema = z.object({
  status: z.string(),
  perception: z.boolean(),
  model: z.boolean(),
  sessions: z.number(),
  protocol: z.number(),
  recording: z.boolean(),
  tokenRequired: z.boolean(),
});

export const ModelInfoSchema = z.object({
  installed: z.boolean(),
  id: z.string().optional(),
  displayName: z.string().optional(),
  tag: z.string().optional(),
  reason: z.string().optional(),
  featureSchema: z.string(),
  name: z.string().optional(),
  version: z.string().optional(),
  lane: z.string().optional(),
  capabilities: z.array(z.string()).optional(),
  threshold: z.number().optional(),
  languages: z.array(z.string()).optional(),
  labels: z.array(z.string()).optional(),
  device: z.string().optional(),
  metrics: z.record(z.string(), z.unknown()).optional(),
  evaluation: z.record(z.string(), z.unknown()).optional(),
});

export const ModelsListResponseSchema = z.object({
  activeId: z.string(),
  models: z.array(z.object({
    id: z.string(),
    displayName: z.string(),
    tag: z.string(),
    description: z.string(),
    installed: z.boolean(),
    active: z.boolean(),
    name: z.string().optional(),
    version: z.string().optional(),
    parameters: z.number().optional(),
    labelCount: z.number().optional(),
    metrics: z.record(z.string(), z.unknown()).optional(),
    evaluation: z.record(z.string(), z.unknown()).optional(),
  })),
});

export type Point = z.infer<typeof PointSchema>;
export type Hint = z.infer<typeof HintSchema>;
export type Points = z.infer<typeof PointsSchema>;
export type Status = z.infer<typeof StatusSchema>;
export type TranscriptKind = z.infer<typeof TranscriptKindSchema>;
export type ServerMessage = z.infer<typeof ServerMessageSchema>;

export function parseMessage(raw: string): ServerMessage | null {
  try {
    const value: unknown = JSON.parse(raw);
    const parsed = ServerMessageSchema.safeParse(value);
    return parsed.success ? parsed.data : null;
  } catch {
    return null;
  }
}
