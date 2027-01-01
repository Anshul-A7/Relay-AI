"use client";
import { Camera, Captions, CaptionsOff, Maximize2, Minimize2, Volume2, VolumeX } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";

import type { Hint, Point, Points } from "@/lib/protocol";
import { RIBBON, type SessionState } from "@/lib/session";

const HINTS: Record<Hint, string> = {
  ok: "Looking good", no_person: "Step into view", too_dark: "A bit more light", too_far: "Come closer",
  too_close: "Step back a little", shoulders_hidden: "Show both shoulders", hands_cut_off: "Keep your hands in frame",
};
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]] as const;
const FINGERTIPS = new Set([4, 8, 12, 16, 20]);
// indices into the server's 15-point upper-body list
const BODY = [[7, 8], [7, 9], [9, 11], [8, 10], [10, 12], [7, 13], [8, 14], [13, 14]] as const;
// exact contours for the 24-point FACE_IDX list: brows (0-4, 5-9), eyes (10-13, 14-17), mouth (18-23)
const FACE = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [5, 6], [6, 7], [7, 8], [8, 9],
  [10, 12], [12, 11], [11, 13], [13, 10],
  [14, 16], [16, 15], [15, 17], [17, 14],
  [18, 22], [22, 19], [19, 23], [23, 18],
  [18, 20], [20, 19], [19, 21], [21, 18],
] as const;

export default function Stage({
  state, videoRef, status, tone, caption, captionFinal,
  showCaptions = true, onToggleCaptions, speakingEnabled = true, onToggleSpeaking, onSilence, children,
}: {
  state: SessionState; videoRef: RefObject<HTMLVideoElement | null>; status: string; tone: string;
  caption?: string; captionFinal?: boolean;
  showCaptions?: boolean; onToggleCaptions?: () => void;
  speakingEnabled?: boolean; onToggleSpeaking?: () => void; onSilence?: () => void;
  children: ReactNode;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const pointsRef = useRef<Points | null>(state.points);
  const [expanded, setExpanded] = useState(false);
  const live = state.connection === "live" || state.connection === "paused" || state.connection === "reconnecting";
  const words = showCaptions ? (caption ?? "").trim().split(/\s+/).filter(Boolean) : [];

  pointsRef.current = state.points;

  useEffect(() => {
    if (!expanded) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setExpanded(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [expanded]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (canvas) paint(canvas, video?.videoWidth || 640, video?.videoHeight || 480, state.points);
  }, [state.points, videoRef, expanded]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      const video = videoRef.current;
      paint(canvas, video?.videoWidth || 640, video?.videoHeight || 480, pointsRef.current);
    });
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [videoRef]);

  return (
    <div className={`stage${expanded ? " expanded" : ""}${words.length ? " has-caption" : ""}`}>
      <video ref={videoRef} playsInline muted aria-label="Your camera, mirrored" />
      <canvas ref={canvasRef} aria-hidden="true" />
      {!live && (
        <div className="idle">
          <div className="reticle" aria-hidden="true">
            <span className="r-corner tl" /><span className="r-corner tr" />
            <span className="r-corner bl" /><span className="r-corner br" />
            <Camera size={28} strokeWidth={1.5} />
          </div>
          <h2>Ready when you are.</h2>
          <p className="muted">Keep your face, shoulders and both hands in view.</p>
        </div>
      )}
      <span className={`status badge ${tone}`} role="status">{status}</span>
      <div className="top-right">
        {state.connection === "live" && state.roundTripMs > 0 && <span className="status speed">{Math.round(state.roundTripMs)} ms</span>}
        {onToggleCaptions && (
          <button
            type="button"
            className="expand-btn"
            aria-label={showCaptions ? "Hide video captions" : "Show video captions"}
            title={showCaptions ? "Hide captions" : "Show captions"}
            onClick={onToggleCaptions}
          >
            {showCaptions ? <Captions size={16} /> : <CaptionsOff size={16} />}
          </button>
        )}
        {onToggleSpeaking && (
          <button
            type="button"
            className="expand-btn"
            aria-label={speakingEnabled ? "Mute spoken output" : "Unmute spoken output"}
            title={speakingEnabled ? "Stop speaking / Mute" : "Enable speaking"}
            onClick={() => {
              if (speakingEnabled) onSilence?.();
              onToggleSpeaking();
            }}
          >
            {speakingEnabled ? <Volume2 size={16} /> : <VolumeX size={16} />}
          </button>
        )}
        <button
          type="button"
          className="expand-btn"
          aria-label={expanded ? "Exit full camera" : "Expand to full camera"}
          title={expanded ? "Exit full camera (Esc)" : "Expand to full camera"}
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
        </button>
      </div>
      <AnimatePresence mode="wait">
        {words.length > 0 && (
          <motion.div
            key={caption}
            className="stage-caption"
            role="status"
            aria-live="polite"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 6 }}
            transition={{ duration: 0.16 }}
          >
            {words.map((w, idx) => (
              <span
                key={`${idx}-${w}`}
                className={`cap-word${idx === words.length - 1 ? " active" : ""}`}
                data-final={captionFinal ? "true" : "false"}
              >
                {w}
              </span>
            ))}
          </motion.div>
        )}
      </AnimatePresence>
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

function paint(canvas: HTMLCanvasElement, videoW: number, videoH: number, frame: Points | null): void {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(1, Math.round(rect.width));
  const cssH = Math.max(1, Math.round(rect.height));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);
  if (!frame) return;

  // Match the exact <video> object-fit: cover box so landmarks stay pixel-locked with zero letterbox bars.
  const scale = Math.max(cssW / videoW, cssH / videoH);
  const drawW = videoW * scale;
  const drawH = videoH * scale;
  const ox = (cssW - drawW) / 2;
  const oy = (cssH - drawH) / 2;
  const xy = ([x, y]: Point): Point => [ox + (1 - x) * drawW, oy + y * drawH];

  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  const strokeEdges = (points: Point[], edges: readonly (readonly [number, number])[]) => {
    ctx.beginPath();
    for (const [a, b] of edges) {
      const p = points[a], q = points[b];
      if (!p || !q) continue;
      ctx.moveTo(...xy(p));
      ctx.lineTo(...xy(q));
    }
    ctx.stroke();
  };

  const drawLayer = (
    points: Point[],
    edges: readonly (readonly [number, number])[],
    lineColor: string,
    dotColor: string,
    lineWidth: number,
    dotRadius: number,
    highlightTips = false,
  ) => {
    if (!points.length) return;
    if (edges.length) {
      ctx.strokeStyle = "rgba(18, 16, 14, 0.48)";
      ctx.lineWidth = lineWidth + 1.8;
      strokeEdges(points, edges);
      ctx.strokeStyle = lineColor;
      ctx.lineWidth = lineWidth;
      strokeEdges(points, edges);
    }
    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      if (!pt) continue;
      const [px, py] = xy(pt);
      const tip = highlightTips && FINGERTIPS.has(i);
      const r = tip ? dotRadius + 1.15 : dotRadius;
      ctx.beginPath();
      ctx.arc(px, py, r + 1.1, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(18, 16, 14, 0.62)";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = tip ? "#ffffff" : dotColor;
      ctx.fill();
      if (tip) {
        ctx.beginPath();
        ctx.arc(px, py, r * 0.48, 0, Math.PI * 2);
        ctx.fillStyle = dotColor;
        ctx.fill();
      }
    }
  };

  drawLayer(frame.pose, BODY, "rgba(255, 255, 255, 0.58)", "rgba(255, 255, 255, 0.88)", 1.5, 2.3);
  drawLayer(frame.face, FACE, "rgba(210, 242, 222, 0.58)", "rgba(226, 248, 234, 0.96)", 1.05, 1.55);
  drawLayer(frame.leftHand, BONES, "rgba(143, 176, 255, 0.92)", "#8fb0ff", 1.75, 2.6, true);
  drawLayer(frame.rightHand, BONES, "rgba(255, 154, 107, 0.92)", "#ff9a6b", 1.75, 2.6, true);
}
