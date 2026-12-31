"use client";
/** Live Caption Studio (other half of two-way Relay conversation): hearing person speaks -> Deaf signer reads large live captions. */
import { ArrowRight, Check, Copy, Download, Hand, Mic, Square, Trash2 } from "lucide-react";
import { motion } from "motion/react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import { PageHead, Segmented } from "@/components/ui";
import { remember } from "@/lib/store";
import { useMic } from "@/lib/use-mic";

type Result = { isFinal: boolean; 0: { transcript: string } };
type Recognition = {
  lang: string; continuous: boolean; interimResults: boolean;
  onresult: (e: { resultIndex: number; results: ArrayLike<Result> }) => void;
  onerror: (e: { error: string }) => void; onend: () => void; start(): void; abort(): void;
};
type Ctor = new () => Recognition;
type Line = { id: number; text: string; at: string };

const LANGS = [
  { code: "en-IN", label: "English (India)" },
  { code: "hi-IN", label: "Hindi (India)" },
  { code: "en-US", label: "English (US)" },
  { code: "en-GB", label: "English (UK)" },
] as const;

const SIZES = { normal: 22, large: 32, stage: 42 } as const;

const ctor = () => {
  const w = window as unknown as { SpeechRecognition?: Ctor; webkitSpeechRecognition?: Ctor };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition;
};

export default function Listen() {
  const mic = useMic();
  const [supported, setSupported] = useState(true);
  const [lines, setLines] = useState<Line[]>([]);
  const [interim, setInterim] = useState("");
  const [error, setError] = useState("");
  const [device, setDevice] = useState("");
  const [lang, setLang] = useState<string>("en-IN");
  const [size, setSize] = useState<keyof typeof SIZES>("large");
  const [copied, setCopied] = useState(false);

  const rec = useRef<Recognition | null>(null);
  const wanted = useRef(false);
  const seq = useRef(1);
  const endRef = useRef<HTMLDivElement>(null);
  const on = mic.status === "on" || mic.status === "asking";

  useEffect(() => {
    setSupported(Boolean(ctor()));
    return () => { wanted.current = false; rec.current?.abort(); };
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [lines, interim]);

  const stop = () => {
    wanted.current = false;
    rec.current?.abort();
    mic.stop();
    setInterim("");
  };

  const start = () => {
    setError("");
    void mic.start(device);
    const C = ctor();
    if (!C) return;
    const r = new C();
    Object.assign(r, { lang, continuous: true, interimResults: true });
    r.onresult = (e) => {
      let pending = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const result = e.results[i]!;
        const text = result[0].transcript.trim();
        if (result.isFinal && text) {
          const at = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
          setLines((l) => [...l, { id: seq.current++, text, at }]);
          remember(text, "heard");
        } else {
          pending += `${text} `;
        }
      }
      setInterim(pending.trim());
    };
    r.onerror = (e) => {
      if (e.error === "no-speech" || e.error === "aborted") return;
      wanted.current = false;
      setError(
        e.error === "network"
          ? "Microphone is active, but your browser’s speech caption service cannot be reached. Check internet."
          : e.error === "not-allowed"
            ? "Allow microphone access in the browser address bar, then start again."
            : `Captions stopped: ${e.error}`,
      );
    };
    r.onend = () => { if (wanted.current) r.start(); };
    rec.current = r;
    wanted.current = true;
    r.start();
  };

  const switchLang = (next: string) => {
    setLang(next);
    if (on) {
      rec.current?.abort();
      wanted.current = false;
      window.setTimeout(() => {
        const C = ctor();
        if (!C) return;
        const r = new C();
        Object.assign(r, { lang: next, continuous: true, interimResults: true });
        r.onresult = rec.current!.onresult;
        r.onerror = rec.current!.onerror;
        r.onend = () => { if (wanted.current) r.start(); };
        rec.current = r;
        wanted.current = true;
        r.start();
      }, 150);
    }
  };

  const copyAll = async () => {
    const text = lines.map((l) => `[${l.at}] ${l.text}`).join("\n");
    await navigator.clipboard?.writeText(text);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const exportTxt = () => {
    const text = lines.map((l) => `[${l.at}] ${l.text}`).join("\n");
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `relay-captions-${new Date().toISOString().slice(0, 10)}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const statusText = {
    off: "Mic off",
    asking: "Allow the microphone",
    on: mic.level > 0.08 ? "Hearing speech" : "Listening",
    blocked: "Mic blocked",
    missing: "No mic found",
  }[mic.status];

  return (
    <div className="listen-studio">
      <PageHead
        title="Live Captions"
        note="The other half of a two-way conversation: when someone speaks, Deaf signers read large real-time captions here—and can send any line straight to Sign Studio."
      >
        <Link href="/interpret/" className="btn small">
          <Hand size={15} aria-hidden="true" />
          Switch to Interpret
        </Link>
      </PageHead>

      <div className="listen-grid">
        {/* LEFT: MIC CONTROL & PREFERENCES */}
        <section className="ss-card listen-control-card" aria-label="Microphone controls">
          <div className="mic-wrap small-wrap">
            {on && (
              <motion.i
                className="mic-halo"
                animate={{ scale: 1.06 + mic.level * 0.65, opacity: 0.25 + mic.level * 0.6 }}
                transition={{ type: "spring", bounce: 0, duration: 0.16 }}
              />
            )}
            <button
              type="button"
              className={`mic ${on ? "on" : ""}`}
              aria-label={on ? "Stop listening" : "Start listening"}
              onClick={on ? stop : start}
            >
              {on ? <Square size={32} /> : <Mic size={42} />}
            </button>
          </div>

          <span className={`status ${mic.status === "on" ? "active" : mic.status === "off" ? "" : "warn"}`} role="status">
            {statusText}
          </span>

          <canvas ref={mic.canvasRef} width={420} height={54} className="scope" role="img" aria-label="Microphone level" />
          {mic.status === "on" && mic.label && <p className="muted" style={{ fontSize: 12.5 }}>{mic.label}</p>}

          <div className="listen-opts">
            <label className="field">
              Language
              <select aria-label="Caption language" value={lang} onChange={(e) => switchLang(e.target.value)}>
                {LANGS.map((l) => <option key={l.code} value={l.code}>{l.label}</option>)}
              </select>
            </label>

            {mic.devices.length > 1 && (
              <label className="field">
                Microphone
                <select
                  aria-label="Microphone"
                  value={device}
                  onChange={(e) => { setDevice(e.target.value); if (on) void mic.start(e.target.value); }}
                >
                  <option value="">Default microphone</option>
                  {mic.devices.map((d) => <option key={d.deviceId} value={d.deviceId}>{d.label}</option>)}
                </select>
              </label>
            )}

            <div className="field">
              <span>Caption size</span>
              <Segmented label="Caption size" options={["normal", "large", "stage"] as const} value={size} onChange={setSize} />
            </div>
          </div>

          {mic.status === "blocked" && (
            <p className="notice" role="alert">Click the lock/mic icon in your address bar, allow the microphone, then tap again.</p>
          )}
          {!supported && (
            <p className="notice">This browser shows the mic meter but doesn’t support live captions. Use Chrome or Edge.</p>
          )}
          {error && <p className="notice" role="alert">{error}</p>}

          <p className="muted" style={{ fontSize: 12 }}>
            Uses your browser’s speech recognition service. Captions stay local in this tab unless History is enabled.
          </p>
        </section>

        {/* RIGHT: LARGE READABLE LIVE CAPTION STREAM */}
        <section className="ss-card listen-feed-card" aria-label="Live captions">
          <div className="ss-section-head">
            <div className="ss-section-label">
              <h2>Caption feed</h2>
              {lines.length > 0 && <span className="status">{lines.length} line{lines.length === 1 ? "" : "s"}</span>}
            </div>
            {lines.length > 0 && (
              <div className="row">
                <button type="button" className="btn small" onClick={() => void copyAll()}>
                  {copied ? <Check size={14} style={{ color: "var(--sage)" }} /> : <Copy size={14} />}
                  {copied ? "Copied" : "Copy"}
                </button>
                <button type="button" className="btn small" onClick={exportTxt}>
                  <Download size={14} />Export
                </button>
                <button type="button" className="btn small danger" onClick={() => { setLines([]); setInterim(""); }}>
                  <Trash2 size={14} />Clear
                </button>
              </div>
            )}
          </div>

          <div className="caption-stream" aria-live="polite" style={{ ["--cap-size" as string]: `${SIZES[size]}px` }}>
            {!lines.length && !interim ? (
              <div className="caption-empty">
                <Mic size={26} strokeWidth={1.5} aria-hidden="true" />
                <h3>Waiting for speech</h3>
                <p className="muted">Tap the microphone on the left. Spoken words appear here in large serif type—click any line to open it in Sign Studio.</p>
              </div>
            ) : (
              <>
                {lines.map((line, i) => (
                  <motion.article
                    key={line.id}
                    className={`caption-line ${i === lines.length - 1 ? "latest" : ""}`}
                    initial={{ opacity: 0, y: 12 }}
                    animate={{ opacity: 1, y: 0 }}
                  >
                    <p className="caption-text">{line.text}</p>
                    <div className="caption-meta">
                      <time>{line.at}</time>
                      <Link href={`/phrases/?q=${encodeURIComponent(line.text)}`} className="caption-sign-link">
                        Open in Sign Studio <ArrowRight size={13} aria-hidden="true" />
                      </Link>
                    </div>
                  </motion.article>
                ))}
                {interim && (
                  <div className="caption-line interim">
                    <p className="caption-text">{interim}</p>
                  </div>
                )}
              </>
            )}
            <div ref={endRef} />
          </div>
        </section>
      </div>
    </div>
  );
}
