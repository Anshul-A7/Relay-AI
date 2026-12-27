"use client";
import { Camera } from "lucide-react";
import { useEffect, useRef, type RefObject } from "react";

import type { Hint, Point } from "@/lib/protocol";
import { RIBBON, type SessionState } from "@/lib/session";

const HINTS: Record<Hint, string> = {
  ok: "Framing looks good", no_person: "Step into view", too_dark: "Add more light", too_far: "Move closer",
  too_close: "Move back a little", shoulders_hidden: "Show both shoulders", hands_cut_off: "Keep hands inside the picture",
};
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]] as const;
// indices into the server's 15-point upper-body list
const BODY = [[7, 8], [7, 9], [9, 11], [8, 10], [10, 12], [7, 13], [8, 14], [13, 14]] as const;

export default function Stage({ state, videoRef }: { state: SessionState; videoRef: RefObject<HTMLVideoElement | null> }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const live = state.connection === "live" || state.connection === "paused" || state.connection === "reconnecting";

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    const video = videoRef.current;
    if (!canvas || !ctx) return;
    canvas.width = video?.videoWidth || 640;
    canvas.height = video?.videoHeight || 480;
    if (!state.points) return;
    const xy = ([x, y]: Point): Point => [(1 - x) * canvas.width, y * canvas.height]; // mirrored like the preview
    const draw = (points: Point[], edges: readonly (readonly [number, number])[], colour: string, dot: number) => {
      ctx.strokeStyle = ctx.fillStyle = colour;
      ctx.lineWidth = Math.max(2, canvas.width / 260);
      for (const [a, b] of edges) {
        const p = points[a], q = points[b];
        if (!p || !q) continue;
        ctx.beginPath(); ctx.moveTo(...xy(p)); ctx.lineTo(...xy(q)); ctx.stroke();
      }
      for (const p of points) { ctx.beginPath(); ctx.arc(...xy(p), dot, 0, 7); ctx.fill(); }
    };
    draw(state.points.pose, BODY, "rgba(234,237,248,0.55)", 2);
    draw(state.points.face, [], "rgba(95,208,196,0.9)", 1.6);
    draw(state.points.leftHand, BONES, "#93a0ff", 3);
    draw(state.points.rightHand, BONES, "#ffbd45", 3);
  }, [state.points, videoRef]);

  return (
    <div className="stage">
      <div className="screen">
        <video ref={videoRef} playsInline muted aria-label="Your camera, mirrored" />
        <canvas ref={canvasRef} aria-hidden="true" />
        {!live && (
          <div className="idle">
            <Camera size={40} aria-hidden="true" />
            <p>Press Start signing. Keep your face, shoulders and both hands in view.</p>
          </div>
        )}
        {live && state.hint && <div className="hint" role="status">{HINTS[state.hint]}</div>}
      </div>
      <div className="ribbon" role="img" aria-label={state.signing ? "Signing detected" : "Waiting for signing"}>
        {Array.from({ length: RIBBON }, (_, i) => (
          <i key={i} className={state.ribbon[state.ribbon.length - RIBBON + i] ? "on" : ""} />
        ))}
      </div>
      <div className="legend">
        <span><b style={{ background: "#93a0ff" }} />Left hand</span>
        <span><b style={{ background: "#ffbd45" }} />Right hand</span>
        <span><b style={{ background: "#5fd0c4" }} />Face and signing activity</span>
        {state.connection === "live" && (
          <span style={{ marginLeft: "auto" }}>
            {Math.round(state.roundTripMs)} ms round trip, {Math.round(state.perceiveMs)} ms vision
          </span>
        )}
      </div>
    </div>
  );
}
