"use client";
import { Mic, MicOff, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { PageHead } from "@/components/Shell";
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
      setError(e.error === "not-allowed" ? "Microphone access was blocked. Allow it in the address bar."
        : `Speech recognition stopped: ${e.error}`);
    };
    r.onend = () => { if (wanted.current) r.start(); else setOn(false); };
    rec.current = r;
    wanted.current = true;
    setError("");
    r.start();
    setOn(true);
  };

  return (
    <>
      <PageHead title="Listen">Turn a hearing partner&apos;s speech into large captions. This is separate from sign interpretation.</PageHead>
      <p className="note">Your browser&apos;s speech service does the recognition and may send audio to the browser maker.</p>
      {!supported && <p className="note bad">This browser has no speech recognition. Try Chrome or Edge.</p>}
      {error && <p className="note bad" role="alert">{error}</p>}
      <div className="row" style={{ marginBottom: 16 }}>
        {on ? <button className="btn danger" onClick={stop}><MicOff size={18} />Stop listening</button>
          : <button className="btn primary" disabled={!supported} onClick={start}><Mic size={18} />Start listening</button>}
        <button className="btn" disabled={!lines.length} onClick={() => setLines([])}><Trash2 size={18} />Clear</button>
        {on && <span className="chip signing" role="status">Microphone is on</span>}
      </div>
      <div className="panel captions" aria-live="polite">
        {lines.map((line, i) => <p key={i}>{line}</p>)}
        {interim && <p className="muted">{interim}</p>}
        {!lines.length && !interim && <p className="muted">Captions appear here.</p>}
      </div>
    </>
  );
}
