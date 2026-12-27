"use client";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useRef, type ReactNode, type RefObject } from "react";

import LivingHands from "@/components/LivingHands";

import type { Hint, Point, Points } from "@/lib/protocol";
import { RIBBON, type SessionState } from "@/lib/session";

const HINTS: Record<Hint, string> = {
  ok: "Looking good", no_person: "Step into view", too_dark: "A bit more light", too_far: "Come closer",
  too_close: "Step back a little", shoulders_hidden: "Show both shoulders", hands_cut_off: "Keep your hands in frame",
};
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]] as const;
// indices into the server's 15-point upper-body list
const BODY = [[7, 8], [7, 9], [9, 11], [8, 10], [10, 12], [7, 13], [8, 14], [13, 14]] as const;

export default function Stage({ state, videoRef, status, tone, children }:
  { state: SessionState; videoRef: RefObject<HTMLVideoElement | null>; status: string; tone: string; children: ReactNode }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const live = state.connection === "live" || state.connection === "paused" || state.connection === "reconnecting";

  useEffect(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (canvas) paint(canvas, video?.videoWidth || 640, video?.videoHeight || 480, state.points);
  }, [state.points, videoRef]);

  return (
    <div className="stage">
      <video ref={videoRef} playsInline muted aria-label="Your camera, mirrored" />
      <canvas ref={canvasRef} aria-hidden="true" />
      {!live && (
        <div className="idle">
          <LivingHands />
          <h2>Ready when you are.</h2>
          <p className="muted">Keep your face, shoulders and both hands in view.</p>
        </div>
      )}
      <span className={`status badge ${tone}`} role="status">{status}</span>
      {state.connection === "live" && state.roundTripMs > 0 && <span className="status speed">{Math.round(state.roundTripMs)} ms</span>}
      <AnimatePresence mode="wait">
        {live && state.hint && (
          <motion.span key={state.hint} className={`status hint ${state.hint === "ok" ? "good" : "warn"}`}
            initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }}>{HINTS[state.hint]}</motion.span>
        )}
      </AnimatePresence>
      <motion.div layout className="dock">{children}</motion.div>
      {live && (
        <div className="ribbon" role="img" aria-label={state.signing ? "Signing detected" : "Waiting for signing"}>
          {Array.from({ length: RIBBON }, (_, i) => (
            <i key={i} className={state.ribbon[state.ribbon.length - RIBBON + i] ? "on" : ""} />
          ))}
        </div>
      )}
    </div>
  );
}

function paint(canvas: HTMLCanvasElement, width: number, height: number, frame: Points | null): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  canvas.width = width;
  canvas.height = height;
  if (!frame) return;
  const xy = ([x, y]: Point): Point => [(1 - x) * width, y * height]; // mirrored like the preview
  const draw = (points: Point[], edges: readonly (readonly [number, number])[], colour: string, dot: number) => {
    ctx.strokeStyle = ctx.fillStyle = colour;
    ctx.lineWidth = Math.max(2, width / 260);
    for (const [a, b] of edges) {
      const p = points[a], q = points[b];
      if (!p || !q) continue;
      ctx.beginPath(); ctx.moveTo(...xy(p)); ctx.lineTo(...xy(q)); ctx.stroke();
    }
    for (const p of points) { ctx.beginPath(); ctx.arc(...xy(p), dot, 0, 7); ctx.fill(); }
  };
  draw(frame.pose, BODY, "rgba(255,255,255,0.6)", 2);
  draw(frame.face, [], "rgba(255,255,255,0.85)", 1.6);
  draw(frame.leftHand, BONES, "#8fb0ff", 3);
  draw(frame.rightHand, BONES, "#ff9a6b", 3);
}
