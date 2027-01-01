"use client";
import { ArrowUp, Check, Pause, Play, Square, Trash2, VolumeX } from "lucide-react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import Stage from "@/components/Stage";
import Transcript from "@/components/Transcript";
import { speakable } from "@/lib/session";
import { speak, stopSpeaking } from "@/lib/speech";
import { api, remember, useStored } from "@/lib/store";
import { useInterpreter } from "@/lib/use-interpreter";

type ModelOpt = { id: string; displayName: string; tag: string; installed: boolean; active: boolean; labelCount?: number };

export default function Interpret() {
  const { state, dispatch, videoRef, start, stop, control } = useInterpreter();
  const [settings, setSettings] = useStored("settings");
  const [typed, setTyped] = useState("");
  const [models, setModels] = useState<ModelOpt[]>([]);
  const [switching, setSwitching] = useState(false);
  const [showCaptions, setShowCaptions] = useState(true);
  const handled = useRef(new Set<string>());
  const running = state.connection !== "idle" && state.connection !== "error";

  useEffect(() => {
    api<{ activeId: string; models: ModelOpt[] }>("/api/models")
      .then((res) => setModels(res.models.filter((m) => m.installed)))
      .catch(() => {});
  }, []);

  const selectModel = async (id: string) => {
    if (switching) return;
    setSwitching(true);
    try {
      await api("/api/model/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id }),
      });
      setModels((prev) => prev.map((m) => ({ ...m, active: m.id === id })));
    } catch {
      // ignore transient error; user can also switch in /model/
    } finally {
      setSwitching(false);
    }
  };

  useEffect(() => {
    for (const e of state.entries) {
      const id = `${e.key}:${e.text}`;
      if (!speakable(e) || handled.current.has(id)) continue;
      handled.current.add(id);
      remember(e.text, e.state === "typed" ? "typed" : "signed");
      if (settings.autoSpeak || e.state === "typed") speak(e.text);
    }
  }, [state.entries, settings.autoSpeak]);

  const [status, tone] = {
    idle: ["Camera off", ""], connecting: ["Connecting", "warn"], reconnecting: ["Reconnecting", "warn"],
    live: state.hint === null ? ["Starting", "warn"] : state.signing ? ["Signing", "active"] : ["Watching", "good"], paused: ["Paused", "warn"], error: ["Stopped", "warn"],
  }[state.connection] as [string, string];

  const latestCaption = [...state.entries].reverse().find((e) => e.text.trim() && (e.state === "final" || e.state === "provisional" || e.state === "typed"));

  return (
    <>
      <h1 className="sr">Interpret</h1>
      {state.error && <p className="notice" role="alert" style={{ marginBottom: 10 }}>{state.error}</p>}
      <div className="studio">
        <Stage
          state={state}
          videoRef={videoRef}
          status={status}
          tone={tone}
          caption={latestCaption?.text}
          captionFinal={latestCaption?.state === "final" || latestCaption?.state === "typed"}
          showCaptions={showCaptions}
          onToggleCaptions={() => setShowCaptions((v) => !v)}
          speakingEnabled={settings.autoSpeak}
          onToggleSpeaking={() => setSettings({ ...settings, autoSpeak: !settings.autoSpeak })}
          onSilence={stopSpeaking}
        >
          {!running ? (
            <button className="btn clay big" onClick={() => void start()}><Play size={19} />Start signing</button>
          ) : (
            <>
              {state.connection === "paused"
                ? <button className="btn" onClick={() => control("resume")}><Play size={18} />Resume</button>
                : <button className="btn" disabled={state.connection !== "live"} onClick={() => control("pause")}><Pause size={18} />Pause</button>}
              <button className="btn primary" disabled={!state.signing && !state.entries.some((e) => e.state === "provisional")} onClick={() => control("done")}><Check size={18} />Done</button>
              <button className="btn danger" onClick={() => { stopSpeaking(); stop(); }}><Square size={16} />Stop</button>
            </>
          )}
        </Stage>
        <section className="talk" aria-labelledby="t">
          <div className="bar">
            <h2 id="t">Conversation</h2>
            <button className="icon" aria-label="Silence" title="Silence" onClick={stopSpeaking}><VolumeX size={18} /></button>
            <button className="icon" aria-label="Clear" title="Clear" disabled={!state.entries.length} onClick={() => dispatch({ type: "clear" })}><Trash2 size={18} /></button>
          </div>
          {models.length > 1 && (
            <div className="row" style={{ gap: 6, marginBottom: 10, flexWrap: "wrap", alignItems: "center" }} aria-label="Active sign model">
              <span className="muted" style={{ fontSize: "0.78rem", marginRight: 2 }}>Relay Sign-1</span>
              {models.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  disabled={switching}
                  onClick={() => void selectModel(opt.id)}
                  className={opt.active ? "status good" : "status"}
                  style={{
                    cursor: switching ? "wait" : "pointer",
                    border: opt.active ? "1px solid currentColor" : "1px solid rgba(0,0,0,0.12)",
                    background: opt.active ? undefined : "transparent",
                    fontSize: "0.76rem",
                    padding: "4px 10px",
                  }}
                >
                  {opt.tag}{opt.labelCount ? ` · ${opt.labelCount}` : ""}
                </button>
              ))}
            </div>
          )}
          {state.model === false && <p className="notice"><span>Tracking only. No sign model yet.</span><Link href="/model/">Set up</Link></p>}
          <Transcript entries={state.entries} dispatch={dispatch} />
          <form className="composer" onSubmit={(ev) => { ev.preventDefault();
            if (typed.trim()) dispatch({ type: "typed", text: typed.trim(), now: Date.now() }); setTyped(""); }}>
            <input aria-label="Type something to say" placeholder="Or type it" value={typed} maxLength={300} onChange={(e) => setTyped(e.target.value)} />
            <button className="icon" aria-label="Say it" title="Say it" disabled={!typed.trim()}><ArrowUp size={19} /></button>
          </form>
        </section>
      </div>
    </>
  );
}
