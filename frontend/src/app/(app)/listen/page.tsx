"use client";
import { Mic, Square, Trash2 } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useRef, useState } from "react";

import { PageHead } from "@/components/ui";
import { remember } from "@/lib/store";
import { useMic } from "@/lib/use-mic";

type Result = { isFinal: boolean; 0: { transcript: string } };
type Recognition = {
  lang: string; continuous: boolean; interimResults: boolean;
  onresult: (e: { resultIndex: number; results: ArrayLike<Result> }) => void;
  onerror: (e: { error: string }) => void; onend: () => void; start(): void; abort(): void;
};
type Ctor = new () => Recognition;
const ctor = () => {
  const w = window as unknown as { SpeechRecognition?: Ctor; webkitSpeechRecognition?: Ctor };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition;
};

export default function Listen() {
  const mic = useMic();
  const [supported, setSupported] = useState(true);
  const [lines, setLines] = useState<string[]>([]);
  const [interim, setInterim] = useState("");
  const [error, setError] = useState("");
  const [device, setDevice] = useState("");
  const rec = useRef<Recognition | null>(null);
  const wanted = useRef(false);
  const on = mic.status === "on" || mic.status === "asking";

  useEffect(() => { setSupported(Boolean(ctor())); return () => { wanted.current = false; rec.current?.abort(); }; }, []);

  const stop = () => { wanted.current = false; rec.current?.abort(); mic.stop(); setInterim(""); };
  const start = () => {
    setError("");
    void mic.start(device); // the meter shows that the mic works, with or without captions
    const C = ctor();
    if (!C) return;
    const r = new C();
    Object.assign(r, { lang: "en-IN", continuous: true, interimResults: true });
    r.onresult = (e) => {
      let pending = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const result = e.results[i]!;
        const text = result[0].transcript.trim();
        if (result.isFinal) { setLines((l) => [...l, text]); remember(text, "heard"); } else pending += `${text} `;
      }
      setInterim(pending);
    };
    r.onerror = (e) => {
      if (e.error === "no-speech" || e.error === "aborted") return;
      wanted.current = false;
      setError(e.error === "network" ? "The mic works, but your browser’s caption service can’t be reached. Check the internet connection."
        : e.error === "not-allowed" ? "Allow the microphone in the address bar, then tap again." : `Captions stopped: ${e.error}`);
    };
    r.onend = () => { if (wanted.current) r.start(); };
    rec.current = r;
    wanted.current = true;
    r.start();
  };

  const status = { off: "Mic off", asking: "Allow the microphone", on: mic.level > 0.08 ? "Hearing sound" : "Listening",
    blocked: "Mic blocked", missing: "No mic found" }[mic.status];

  return (
    <div className="listen">
      <PageHead title={on ? "Listening" : "Tap to listen"} />
      <div className="mic-wrap">
        {on && <motion.i className="mic-halo" animate={{ scale: 1.08 + mic.level * 0.75, opacity: 0.25 + mic.level * 0.6 }} transition={{ type: "spring", bounce: 0, duration: 0.18 }} />}
        <button className={`mic ${on ? "on" : ""}`} aria-label={on ? "Stop listening" : "Start listening"} onClick={on ? stop : start}>
          {on ? <Square size={36} /> : <Mic size={48} />}
        </button>
      </div>
      <span className={`status ${mic.status === "on" ? "active" : mic.status === "off" ? "" : "warn"}`} role="status">{status}</span>
      <canvas ref={mic.canvasRef} width={720} height={64} className="scope wide" role="img" aria-label="Microphone level" />
      {mic.status === "on" && <p className="muted" style={{ fontSize: 13 }}>{mic.label}</p>}
      {mic.devices.length > 1 && (
        <select aria-label="Microphone" style={{ maxWidth: 360 }} value={device}
          onChange={(e) => { setDevice(e.target.value); if (on) void mic.start(e.target.value); }}>
          <option value="">Default microphone</option>
          {mic.devices.map((d) => <option key={d.deviceId} value={d.deviceId}>{d.label}</option>)}
        </select>
      )}
      {mic.status === "blocked" && <p className="notice" role="alert">Click the camera or lock icon in the address bar, allow the microphone, then tap again.</p>}
      {!supported && <p className="notice">This browser can show your mic but can’t caption speech. Use Chrome or Edge.</p>}
      {error && <p className="notice" role="alert">{error}</p>}
      <div className="captions" aria-live="polite">
        {lines.map((line, i) => <motion.p key={i} initial={{ opacity: 0, y: 16 }} animate={{ opacity: i === lines.length - 1 ? 1 : 0.5, y: 0 }}>{line}</motion.p>)}
        {interim && <p className="muted">{interim}</p>}
        {!lines.length && !interim && <p className="muted">Their words appear here.</p>}
      </div>
      {lines.length > 0 && <button className="btn" onClick={() => setLines([])}><Trash2 size={17} />Clear</button>}
      <p className="muted" style={{ fontSize: 13 }}>Captions use your browser’s speech service.</p>
    </div>
  );
}
