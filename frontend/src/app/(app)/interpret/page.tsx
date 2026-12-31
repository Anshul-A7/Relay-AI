"use client";
import { ArrowUp, Check, Pause, Play, Square, Trash2, VolumeX } from "lucide-react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import Stage from "@/components/Stage";
import Transcript from "@/components/Transcript";
import { speakable } from "@/lib/session";
import { speak, stopSpeaking } from "@/lib/speech";
import { remember, useStored } from "@/lib/store";
import { useInterpreter } from "@/lib/use-interpreter";

export default function Interpret() {
  const { state, dispatch, videoRef, start, stop, control } = useInterpreter();
  const [settings] = useStored("settings");
  const [typed, setTyped] = useState("");
  const handled = useRef(new Set<string>());
  const running = state.connection !== "idle" && state.connection !== "error";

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

  return (
    <>
      <h1 className="sr">Interpret</h1>
      {state.error && <p className="notice" role="alert" style={{ marginBottom: 10 }}>{state.error}</p>}
      <div className="studio">
        <Stage state={state} videoRef={videoRef} status={status} tone={tone}>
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
