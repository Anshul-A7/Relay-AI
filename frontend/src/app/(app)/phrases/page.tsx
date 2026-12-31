"use client";
/** Text & Speech -> Sign Language Studio: clean 3-section layout (Input, Playback Stage, Quick Phrases). */
import { ArrowRight, CheckCircle2, CircleAlert, Hand, Mic, Pause, Play, Plus, RotateCcw, SkipBack, SkipForward, Square, Trash2, Video, Volume2 } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { PageHead } from "@/components/ui";
import { getToken } from "@/lib/auth";
import { savePhrasesCloud } from "@/lib/cloud";
import { speak } from "@/lib/speech";
import { api, defaults, remember, serverBase, useStored } from "@/lib/store";

type SignClip = { source: "include" | "recording"; url: string; label: string };
type SignCatalog = { demoSigns: string[]; phrases: Record<string, string>; clips: Record<string, SignClip[]> };
type Token = { text: string; kind: "sign" | "missing"; clip?: SignClip };

function cleanWords(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9\s']/g, " ").replace(/\s+/g, " ").trim();
}

function toSignSequence(input: string, catalog: SignCatalog | null): Token[] {
  const cleaned = cleanWords(input);
  if (!cleaned) return [];
  const clips = catalog?.clips ?? {};
  const known = new Set<string>([...(catalog?.demoSigns ?? []), ...Object.keys(clips)]);

  for (const [glossSeq, english] of Object.entries(catalog?.phrases ?? {})) {
    if (cleanWords(english) === cleaned) {
      const words = glossSeq.split(" ").filter(Boolean);
      const out: Token[] = [];
      let i = 0;
      while (i < words.length) {
        let matched = false;
        for (let len = Math.min(3, words.length - i); len >= 1; len--) {
          const phrase = words.slice(i, i + len).join(" ");
          if (known.has(phrase)) {
            out.push({ text: phrase, kind: "sign", clip: clips[phrase]?.[0] });
            i += len;
            matched = true;
            break;
          }
        }
        if (!matched) {
          out.push({ text: words[i]!, kind: known.has(words[i]!) ? "sign" : "missing", clip: clips[words[i]!]?.[0] });
          i += 1;
        }
      }
      return out;
    }
  }

  const words = cleaned.split(" ");
  const out: Token[] = [];
  let i = 0;
  while (i < words.length) {
    let matched = false;
    for (let len = Math.min(3, words.length - i); len >= 1; len--) {
      const candidate = words.slice(i, i + len).join(" ");
      if (known.has(candidate)) {
        out.push({ text: candidate, kind: "sign", clip: clips[candidate]?.[0] });
        i += len;
        matched = true;
        break;
      }
    }
    if (!matched) {
      out.push({ text: words[i]!, kind: "missing" });
      i += 1;
    }
  }
  return out;
}

type SpeechRec = {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((e: { results: ArrayLike<{ 0: { transcript: string } }> }) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
};

export default function PhrasesPage() {
  const [phrases, setPhrases] = useStored("phrases");
  const [catalog, setCatalog] = useState<SignCatalog | null>(null);
  const [query, setQuery] = useState("");
  const [activeInput, setActiveInput] = useState("");
  const [tokens, setTokens] = useState<Token[]>([]);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(1);
  const [listening, setListening] = useState(false);
  const [micNote, setMicNote] = useState("");
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [videoSrc, setVideoSrc] = useState<string>("");

  const videoRef = useRef<HTMLVideoElement>(null);
  const recRef = useRef<SpeechRec | null>(null);

  useEffect(() => {
    api<SignCatalog>("/api/signs")
      .then((data) => {
        setCatalog(data);
        const preset = new URLSearchParams(window.location.search).get("q");
        if (preset && preset.trim()) {
          const text = preset.trim();
          setQuery(text);
          setActiveInput(text);
          setTokens(toSignSequence(text, data));
          setIndex(0);
        }
      })
      .catch(() => setCatalog({ demoSigns: [], phrases: {}, clips: {} }));
  }, []);

  const current = tokens[index] ?? null;
  const playableCount = useMemo(() => tokens.filter((t) => t.clip).length, [tokens]);

  useEffect(() => {
    let revoked: string | null = null;
    let cancelled = false;
    const clip = current?.clip;
    if (!clip) {
      setVideoSrc("");
      return;
    }
    const fullUrl = `${serverBase()}${clip.url}`;
    if (clip.source === "include") {
      setVideoSrc(fullUrl);
      return;
    }
    void (async () => {
      try {
        const jwt = await getToken();
        const res = await fetch(fullUrl, { headers: jwt ? { authorization: `Bearer ${jwt}` } : {} });
        if (!res.ok || cancelled) return setVideoSrc("");
        const blob = await res.blob();
        if (cancelled) return;
        revoked = URL.createObjectURL(blob);
        setVideoSrc(revoked);
      } catch {
        if (!cancelled) setVideoSrc("");
      }
    })();
    return () => {
      cancelled = true;
      if (revoked) URL.revokeObjectURL(revoked);
    };
  }, [current]);

  const translate = useCallback(
    (text: string) => {
      const trimmed = text.trim();
      if (!trimmed) return;
      const seq = toSignSequence(trimmed, catalog);
      setActiveInput(trimmed);
      setTokens(seq);
      setIndex(0);
      setPlaying(seq.some((t) => t.clip));
      remember(trimmed, "typed");
    },
    [catalog],
  );

  useEffect(() => {
    const v = videoRef.current;
    if (!v || !videoSrc) return;
    v.playbackRate = rate;
    if (playing) void v.play().catch(() => setPlaying(false));
    else v.pause();
  }, [videoSrc, playing, rate]);

  useEffect(() => {
    if (!playing || !current || current.clip) return;
    const t = window.setTimeout(() => {
      if (index + 1 < tokens.length) setIndex(index + 1);
      else setPlaying(false);
    }, 1050);
    return () => window.clearTimeout(t);
  }, [playing, current, index, tokens.length]);

  const toggleMic = () => {
    if (listening) {
      recRef.current?.stop();
      setListening(false);
      return;
    }
    const w = window as unknown as { SpeechRecognition?: new () => SpeechRec; webkitSpeechRecognition?: new () => SpeechRec };
    const Ctor = w.SpeechRecognition ?? w.webkitSpeechRecognition;
    if (!Ctor) {
      setMicNote("Voice input needs Chrome or Edge.");
      return;
    }
    setMicNote("");
    const rec = new Ctor();
    rec.lang = "en-IN";
    rec.interimResults = true;
    rec.continuous = false;
    let latest = "";
    rec.onresult = (event) => {
      latest = Array.from(event.results, (r) => r[0].transcript).join(" ").trim();
      setQuery(latest);
    };
    rec.onerror = () => {
      setListening(false);
      setMicNote("Microphone permission was blocked or no speech was detected.");
    };
    rec.onend = () => {
      setListening(false);
      if (latest) translate(latest);
    };
    recRef.current = rec;
    setListening(true);
    rec.start();
  };

  useEffect(() => () => { recRef.current?.stop(); }, []);

  return (
    <div className="sign-studio">
      <PageHead title="Phrases" note="Type or speak to play a sign sequence, or tap a quick phrase." />

      {/* 01: TYPE OR SPEAK */}
      <section className="ss-card ss-input-section" aria-labelledby="ss-input-h">
        <div className="ss-section-label">
          <span className="ss-step">01</span>
          <h2 id="ss-input-h">Type or speak</h2>
        </div>

        <form
          className="sign-input-card"
          onSubmit={(e) => {
            e.preventDefault();
            translate(query);
          }}
        >
          <input
            aria-label="Type a sentence to convert into sign language"
            placeholder="Type a word or sentence…"
            value={query}
            maxLength={240}
            onChange={(e) => setQuery(e.target.value)}
          />
          <button
            type="button"
            className={`icon mic-inline ${listening ? "on" : ""}`}
            aria-label={listening ? "Stop voice input" : "Speak sentence into microphone"}
            title={listening ? "Stop listening" : "Speak into mic"}
            onClick={toggleMic}
          >
            {listening ? <Square size={16} /> : <Mic size={19} />}
          </button>
          <button type="submit" className="btn clay" disabled={!query.trim()}>
            <Hand size={17} aria-hidden="true" />
            Show signs
          </button>
        </form>

        {micNote && <p className="notice" role="status">{micNote}</p>}
        {listening && <p className="notice good" role="status">Listening… speak clearly, then pause to convert.</p>}
      </section>

      {/* 02: VIDEO STAGE + SEQUENCE BREAKDOWN */}
      <section className="ss-card ss-stage-section" aria-labelledby="ss-stage-h">
        <div className="ss-section-head">
          <div className="ss-section-label">
            <span className="ss-step">02</span>
            <h2 id="ss-stage-h">Sign playback</h2>
          </div>
          {tokens.length > 0 && (
            <span className={`status ${playableCount === tokens.length ? "good" : ""}`}>
              {playableCount}/{tokens.length} clip{tokens.length === 1 ? "" : "s"}
            </span>
          )}
        </div>

        <div className="ss-stage-grid">
          <div className="ss-player-col">
            <div className="sign-viewport">
              <AnimatePresence mode="wait">
                {!tokens.length ? (
                  <motion.div
                    key="idle-stage"
                    className="sign-stage-empty"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                  >
                    <div className="reticle" aria-hidden="true">
                      <span className="r-corner tl" /><span className="r-corner tr" />
                      <span className="r-corner bl" /><span className="r-corner br" />
                      <Video size={26} strokeWidth={1.5} />
                    </div>
                    <h3>Ready</h3>
                    <p className="muted">Enter or speak above to preview the sign sequence here.</p>
                  </motion.div>
                ) : current?.clip && videoSrc ? (
                  <motion.div
                    key={`${current.text}-${index}`}
                    className="sign-video-wrap"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                  >
                    <video
                      ref={videoRef}
                      src={videoSrc}
                      playsInline
                      controls={false}
                      muted
                      onEnded={() => {
                        if (index + 1 < tokens.length) setIndex(index + 1);
                        else setPlaying(false);
                      }}
                    />
                    <span className="sign-vid-badge">
                      {current.text.toUpperCase()} · {current.clip.source === "recording" ? "Recorded" : "INCLUDE"}
                    </span>
                  </motion.div>
                ) : (
                  <motion.div
                    key={`missing-${current?.text}-${index}`}
                    className="sign-missing"
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -8 }}
                  >
                    <Video size={26} strokeWidth={1.5} aria-hidden="true" />
                    <h3>No clip for “{current?.text}”</h3>
                    <Link href="/record/" className="btn small clay">
                      Record in Teach Relay
                      <ArrowRight size={14} aria-hidden="true" />
                    </Link>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>

            {tokens.length > 0 && (
              <div className="sign-controls">
                <div className="row">
                  <button type="button" className="icon" aria-label="Previous sign" disabled={index === 0} onClick={() => setIndex(Math.max(0, index - 1))}>
                    <SkipBack size={16} />
                  </button>
                  <button
                    type="button"
                    className="btn primary small"
                    onClick={() => {
                      if (!playing && index === tokens.length - 1) setIndex(0);
                      setPlaying(!playing);
                    }}
                  >
                    {playing ? <Pause size={15} /> : <Play size={15} />}
                    {playing ? "Pause" : "Play"}
                  </button>
                  <button type="button" className="icon" aria-label="Next sign" disabled={index >= tokens.length - 1} onClick={() => setIndex(Math.min(tokens.length - 1, index + 1))}>
                    <SkipForward size={16} />
                  </button>
                </div>
                <label className="speed-pick">
                  Speed
                  <select value={rate} onChange={(e) => setRate(Number(e.target.value))}>
                    <option value={0.5}>0.5×</option>
                    <option value={0.75}>0.75×</option>
                    <option value={1}>1×</option>
                    <option value={1.25}>1.25×</option>
                  </select>
                </label>
              </div>
            )}
          </div>

          <aside className="ss-seq-col" aria-label="Sequence breakdown">
            <div className="ss-seq-head">
              <strong>Sequence</strong>
              {activeInput && <span className="muted" style={{ fontSize: 13 }}>“{activeInput}”</span>}
            </div>
            {!tokens.length ? (
              <p className="muted ss-seq-empty">Matched signs appear here in order.</p>
            ) : (
              <ol className="ss-seq-list">
                {tokens.map((t, i) => (
                  <li key={`${t.text}-${i}`}>
                    <button
                      type="button"
                      className={`ss-seq-item ${i === index ? "active" : ""}`}
                      onClick={() => setIndex(i)}
                    >
                      <span className="ss-seq-num">{i + 1}</span>
                      <span className="ss-seq-text">
                        <strong>{t.text}</strong>
                        <small>{t.clip ? "Video ready" : "No clip"}</small>
                      </span>
                      {t.clip ? (
                        <CheckCircle2 size={17} className="ss-ok" aria-label="Video ready" />
                      ) : (
                        <CircleAlert size={17} className="ss-warn" aria-label="No clip" />
                      )}
                    </button>
                  </li>
                ))}
              </ol>
            )}
          </aside>
        </div>
      </section>

      {/* 03: QUICK PHRASES (COMPLETELY SEPARATE) */}
      <section className="ss-card ss-saved-card" aria-labelledby="ss-saved-h">
        <div className="ss-section-head">
          <div className="ss-section-label">
            <span className="ss-step">03</span>
            <h2 id="ss-saved-h">Quick phrases</h2>
          </div>
          <div className="row">
            {editing && (
              <button type="button" className="btn small" onClick={() => { setPhrases(defaults.phrases); void savePhrasesCloud(defaults.phrases); }}>
                <RotateCcw size={14} />Reset defaults
              </button>
            )}
            <button type="button" className="btn small" onClick={() => setEditing(!editing)}>
              {editing ? "Done" : "Edit"}
            </button>
          </div>
        </div>

        <div className="qp-grid">
          {phrases.map((p) => (
            <div key={p} className="qp-item">
              <button
                type="button"
                className="qp-main"
                onClick={() => {
                  if (editing) {
                    const next = phrases.filter((x) => x !== p);
                    setPhrases(next);
                    void savePhrasesCloud(next);
                    return;
                  }
                  setQuery(p);
                  translate(p);
                  window.scrollTo({ top: 0, behavior: "smooth" });
                }}
              >
                <span>{p}</span>
                {editing ? <Trash2 size={16} style={{ color: "var(--danger)" }} aria-label="Delete" /> : <Hand size={16} aria-hidden="true" />}
              </button>
              {!editing && (
                <button
                  type="button"
                  className="icon bare"
                  aria-label={`Speak "${p}"`}
                  title="Speak aloud"
                  onClick={() => {
                    speak(p);
                    remember(p, "typed");
                  }}
                >
                  <Volume2 size={16} />
                </button>
              )}
            </div>
          ))}
        </div>

        <form
          className="composer"
          style={{ marginTop: 8 }}
          onSubmit={(e) => {
            e.preventDefault();
            const text = draft.trim();
            if (text && !phrases.includes(text)) {
              const next = [...phrases, text];
              setPhrases(next);
              void savePhrasesCloud(next);
            }
            setDraft("");
          }}
        >
          <input aria-label="New phrase" placeholder="Add a quick phrase…" value={draft} maxLength={200} onChange={(e) => setDraft(e.target.value)} />
          <button className="icon" aria-label="Add" disabled={!draft.trim()}><Plus size={19} /></button>
        </form>
      </section>
    </div>
  );
}
