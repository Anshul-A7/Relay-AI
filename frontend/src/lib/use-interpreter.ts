"use client";
/** Camera + WebSocket lifecycle. Frames are sent only while fewer than N are unacknowledged. */
import { useCallback, useEffect, useReducer, useRef } from "react";

import { getToken } from "./auth";
import { encodeFrame, parseMessage, PROTOCOL } from "./protocol";
import { initialState, reducer } from "./session";
import { read, serverBase } from "./store";

function socketUrl(): string {
  const base = serverBase() || window.location.origin;
  return `${base.replace(/^http/, "ws")}/ws/interpret`;
}

function cameraError(error: unknown): string {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError") return "Camera access was blocked. Allow the camera in the address bar, then start again.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "That camera was not found. Choose another in Settings.";
  if (name === "NotReadableError") return "Another app is using the camera. Close it, then start again.";
  return "The camera could not start. It needs HTTPS or localhost.";
}

export function useInterpreter() {
  const [state, dispatch] = useReducer(reducer, initialState);
  const videoRef = useRef<HTMLVideoElement>(null);
  const run = useRef({ active: false, id: 0, seq: 0, acked: 0, window: 3, retries: 0, paused: false,
    socket: null as WebSocket | null, stream: null as MediaStream | null, timers: [] as number[] });

  const teardownSocket = () => {
    const r = run.current;
    r.timers.forEach((t) => window.clearInterval(t));
    r.timers = [];
    r.socket?.close();
    r.socket = null;
  };

  const connect = useCallback((id: number) => {
    const r = run.current;
    const socket = new WebSocket(socketUrl());
    r.socket = socket;
    r.seq = r.acked = 0;
    let encoding = false;
    let fatal = false;
    const canvas = document.createElement("canvas");

    const capture = () => {
      const video = videoRef.current;
      if (!video || !video.videoWidth || r.paused || encoding || socket.readyState !== WebSocket.OPEN) return;
      if (r.seq - r.acked >= r.window || socket.bufferedAmount > 1_000_000) return; // drop, never queue
      // Match training cache.py max-side 960px + high JPEG quality (q=0.90 cuts landmark MAE 0.0375 -> 0.0167)
      const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      canvas.getContext("2d")?.drawImage(video, 0, 0, canvas.width, canvas.height);
      const at = performance.now();
      encoding = true;
      canvas.toBlob((blob) => {
        if (!blob) { encoding = false; return; }
        void blob.arrayBuffer().then((buffer) => {
          encoding = false;
          if (socket.readyState === WebSocket.OPEN && !r.paused)
            socket.send(encodeFrame(++r.seq, at, new Uint8Array(buffer)));
        });
      }, "image/jpeg", 0.90);
    };

    socket.onopen = () => {
      void getToken().then((jwt) => {
        if (socket.readyState === WebSocket.OPEN)
          socket.send(JSON.stringify({ type: "start", protocol: PROTOCOL, token: read("settings").accessCode || null, jwt }));
      });
    };
    socket.onmessage = (event) => {
      if (r.id !== id || typeof event.data !== "string") return;
      const message = parseMessage(event.data);
      if (!message) return;
      if (message.type === "ready") {
        r.window = message.maxInFlight;
        r.retries = 0;
        r.timers.push(window.setInterval(capture, 1000 / read("settings").fps));
        r.timers.push(window.setInterval(() => socket.send(JSON.stringify({ type: "ping", t: Date.now() })), 15_000));
        if (r.paused) socket.send(JSON.stringify({ type: "pause" }));
      }
      if (message.type === "frame" || message.type === "ack") r.acked = Math.max(r.acked, message.seq);
      if (message.type === "error" && !message.recoverable) fatal = true;
      dispatch({ type: "server", message, now: performance.now() });
    };
    socket.onclose = () => {
      if (r.id !== id || !r.active) return;
      teardownSocket();
      if (!fatal && r.retries < 5) {
        dispatch({ type: "connection", value: "reconnecting" });
        const delay = 500 * 2 ** r.retries++;
        window.setTimeout(() => { if (r.id === id && r.active) connect(id); }, delay);
      } else {
        r.active = false;
        r.stream?.getTracks().forEach((t) => t.stop());
        if (!fatal) dispatch({ type: "connection", value: "error",
          error: "Lost the interpreter server. Check that it is running, then start again." });
      }
    };
  }, []);

  const stop = useCallback(() => {
    const r = run.current;
    r.active = false;
    r.id++;
    if (r.socket?.readyState === WebSocket.OPEN) r.socket.send(JSON.stringify({ type: "stop" }));
    teardownSocket();
    r.stream?.getTracks().forEach((t) => t.stop());
    r.stream = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    dispatch({ type: "connection", value: "idle" });
  }, []);

  const start = useCallback(async () => {
    const r = run.current;
    if (r.active) return;
    r.active = true;
    r.paused = false;
    r.retries = 0;
    const id = ++r.id;
    dispatch({ type: "connection", value: "connecting" });
    try {
      const { camera } = read("settings");
      const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: {
        width: { ideal: 960 }, height: { ideal: 720 },
        ...(camera ? { deviceId: { exact: camera } } : { facingMode: "user" }) } });
      if (r.id !== id) { stream.getTracks().forEach((t) => t.stop()); return; }
      r.stream = stream;
      stream.getVideoTracks()[0]?.addEventListener("ended", () => { if (r.id === id) stop(); });
      const video = videoRef.current;
      if (video) { video.srcObject = stream; await video.play(); }
      connect(id);
    } catch (error) {
      if (r.id !== id) return;
      r.active = false;
      r.stream?.getTracks().forEach((t) => t.stop());
      dispatch({ type: "connection", value: "error", error: cameraError(error) });
    }
  }, [connect, stop]);

  const control = useCallback((type: "pause" | "resume" | "done") => {
    const r = run.current;
    if (type !== "done") {
      r.paused = type === "pause";
      dispatch({ type: "connection", value: r.paused ? "paused" : "live" });
      r.acked = r.seq;
    }
    if (r.socket?.readyState === WebSocket.OPEN) r.socket.send(JSON.stringify({ type }));
  }, []);

  useEffect(() => () => stop(), [stop]);

  return { state, dispatch, videoRef, start, stop, control };
}
