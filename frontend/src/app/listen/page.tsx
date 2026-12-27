"use client";
import { Mic, Square, Trash2 } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useRef, useState } from "react";

import { PageHead } from "@/components/ui";
import { remember } from "@/lib/store";

type Result = { isFinal: boolean; 0: { transcript: string } };
type Recognition = {
  lang: string; continuous: boolean; interimResults: boolean;
  onresult: (e: { resultIndex: number; results: ArrayLike<Result> }) => void;
  onerror: (e: { error: string }) => void; onend: () => void; start(): void; abort(): void;
};
type Ctor = new () => Recognition;

export default function Listen() {
  const [supported, setSupported] = useState(true);
  const [on, setOn] = useState(false);
  const [lines, setLines] = useState<string[]>([]);
  const [interim, setInterim] = useState("");
  const [error, setError] = useState("");
  const rec = useRef<Recognition | null>(null);
  const wanted = useRef(false);

  const ctor = () => {
    const w = window as unknown as { SpeechRecognition?: Ctor; webkitSpeechRecognition?: Ctor };
    return w.SpeechRecognition ?? w.webkitSpeechRecognition;
  };
  useEffect(() => { setSupported(Boolean(ctor())); return () => { wanted.current = false; rec.current?.abort(); }; }, []);

  const stop = () => { wanted.current = false; rec.current?.abort(); setOn(false); setInterim(""); };
  const start = () => {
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
      if (e.error === "no-speech") return;
      wanted.current = false;
      setError(e.error === "not-allowed" ? "Allow the microphone in the address bar, then tap again."
        : `Listening stopped: ${e.error}`);
    };
    r.onend = () => { if (wanted.current) r.start(); else setOn(false); };
    rec.current = r;
    wanted.current = true;
    setError("");
    r.start();
    setOn(true);
  };

  return (
    <div className="listen">
      <PageHead title={on ? "Listening" : "Tap to listen"} />
      <button className={`mic ${on ? "on" : ""}`} disabled={!supported} aria-label={on ? "Stop listening" : "Start listening"} onClick={on ? stop : start}>
        {on && [0, 1, 2].map((i) => (
          <motion.i key={i} initial={{ scale: 1, opacity: 0.7 }} animate={{ scale: 2, opacity: 0 }} transition={{ duration: 2.1, delay: i * 0.7, repeat: Infinity, ease: "easeOut" }} />
        ))}
        {on ? <Square size={34} /> : <Mic size={44} />}
      </button>
      {!supported && <p className="notice">This browser can’t caption speech. Try Chrome or Edge.</p>}
      {error && <p className="notice" role="alert">{error}</p>}
      <div className="captions" aria-live="polite">
        {lines.map((line, i) => <motion.p key={i} initial={{ opacity: 0, y: 16 }} animate={{ opacity: i === lines.length - 1 ? 1 : 0.5, y: 0 }}>{line}</motion.p>)}
        {interim && <p className="muted">{interim}</p>}
        {!lines.length && !interim && <p className="muted">Their words appear here.</p>}
      </div>
      {lines.length > 0 && <button className="btn" onClick={() => setLines([])}><Trash2 size={17} />Clear</button>}
      <p className="muted" style={{ fontSize: 13 }}>Your browser’s speech service processes the audio.</p>
    </div>
  );
}
