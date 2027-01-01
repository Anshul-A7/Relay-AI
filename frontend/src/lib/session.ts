/** Pure session state: every server message goes through this reducer. */
import type { Hint, Points, ServerMessage, Status } from "./protocol";

export type Connection = "idle" | "connecting" | "live" | "paused" | "reconnecting" | "error";

export type Entry = {
  key: string;
  state: "capturing" | "interpreting" | "provisional" | "final" | "confirmed" | "typed" | "discarded";
  text: string;
  signs: string[];
  kind: "translation" | "phrasebook" | "signs" | "none" | "typed";
  status: Status;
  confidence: number;
  durationMs: number;
  latencyMs: number;
  at: number;
};

export type SessionState = {
  connection: Connection;
  error: string;
  sessionId: string;
  model: boolean | null;
  signing: boolean;
  hint: Hint | null;
  points: Points | null;
  ribbon: boolean[];
  roundTripMs: number;
  perceiveMs: number;
  dropped: number;
  entries: Entry[];
};

export const RIBBON = 90;

export const initialState: SessionState = {
  connection: "idle", error: "", sessionId: "", model: null, signing: false, hint: null, points: null,
  ribbon: [], roundTripMs: 0, perceiveMs: 0, dropped: 0, entries: [],
};

export type Action =
  | { type: "connection"; value: Connection; error?: string }
  | { type: "server"; message: ServerMessage; now: number }
  | { type: "typed"; text: string; now: number }
  | { type: "edit"; key: string; text: string }
  | { type: "confirm" | "discard"; key: string }
  | { type: "clear" };

const blank = (key: string, now: number): Entry => ({
  key, state: "capturing", text: "", signs: [], kind: "none", status: "ok", confidence: 0,
  durationMs: 0, latencyMs: 0, at: now,
});

function upsert(entries: Entry[], key: string, now: number, change: (e: Entry) => Entry): Entry[] {
  const found = entries.some((e) => e.key === key);
  return found ? entries.map((e) => (e.key === key ? change(e) : e)) : [...entries, change(blank(key, now))];
}

const settled = (e: Entry) => e.state === "final" || e.state === "confirmed" || e.state === "discarded";

export function reducer(state: SessionState, action: Action): SessionState {
  switch (action.type) {
    case "connection": {
      const live = action.value === "live";
      // Unfinished phrases cannot survive a new or closed session.
      const lost = action.value === "reconnecting" || action.value === "idle" || action.value === "error";
      return {
        ...state, connection: action.value, error: action.error ?? "",
        signing: live && state.signing, points: live ? state.points : null, hint: live ? state.hint : null,
        entries: lost
          ? state.entries.filter((e) => e.state !== "capturing" && e.state !== "interpreting")
          : state.entries,
      };
    }
    case "typed":
      return { ...state, entries: [...state.entries,
        { ...blank(`typed:${action.now}`, action.now), state: "typed", kind: "typed", text: action.text }] };
    case "edit":
      return { ...state, entries: state.entries.map((e) =>
        e.key === action.key ? { ...e, text: action.text, state: "confirmed", status: "ok" } : e) };
    case "confirm":
    case "discard":
      return { ...state, entries: state.entries.map((e) =>
        e.key === action.key ? { ...e, state: action.type === "confirm" ? "confirmed" : "discarded" } : e) };
    case "clear":
      return { ...state, entries: [] };
    case "server": {
      const m = action.message;
      const key = (id: number) => `${state.sessionId}:${id}`;
      switch (m.type) {
        case "ready":
          return { ...state, sessionId: m.sessionId, model: m.model, connection: "live", error: "" };
        case "frame":
          return { ...state, signing: m.activity === "signing", hint: m.hint, points: m.points,
            perceiveMs: m.timing.perceiveMs, roundTripMs: Math.max(0, action.now - m.captureMs),
            dropped: m.dropped, ribbon: [...state.ribbon, m.activity === "signing"].slice(-RIBBON) };
        case "segment":
          return { ...state, entries: upsert(state.entries, key(m.id), action.now, (e) =>
            settled(e) ? e : { ...e, state: m.state === "started" ? "capturing" : "interpreting",
              durationMs: m.durationMs }) };
        case "transcript":
          return { ...state, error: "", entries: upsert(state.entries, key(m.segmentId), action.now, (e) =>
            settled(e) ? e : { ...e, state: m.final ? "final" : "provisional", text: m.text, signs: m.signs,
              kind: m.kind, status: m.status, confidence: m.confidence, latencyMs: m.latencyMs }) };
        case "error":
          return { ...state, error: m.message, connection: m.recoverable ? state.connection : "error" };
        default:
          return state;
      }
    }
  }
}

/** Only confident finals and user-confirmed or typed text may be spoken or saved. */
export function speakable(e: Entry): boolean {
  if (!e.text) return false;
  return e.state === "typed" || e.state === "confirmed" || (e.state === "final" && e.status === "ok");
}
