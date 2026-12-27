"use client";
import { CheckCheck, Keyboard, Pause, Play, Square, Trash2, Volume2, VolumeX } from "lucide-react";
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

  const chip = { idle: "Camera off", connecting: "Connecting…", live: state.signing ? "Signing" : "Watching",
    paused: "Paused", reconnecting: "Reconnecting. Not interpreting.", error: "Stopped" }[state.connection];

  return (
    <>
      <div className="compact"><h1>Interpret</h1><p className="muted">Camera frames go to the interpreter server while a session runs.</p></div>
      {state.error && <p className="note bad" role="alert">{state.error}</p>}
      {state.model === false && (
        <p className="note">No trained sign model on this server, so signing is tracked but not translated. <Link href="/model/">Details</Link></p>
      )}
      <div className="workspace">
        <div>
          <div className="controls">
            {!running ? (
              <button className="btn primary" onClick={() => void start()}><Play size={18} />Start signing</button>
            ) : (
              <>
                {state.connection === "paused"
                  ? <button className="btn primary" onClick={() => control("resume")}><Play size={18} />Resume</button>
                  : <button className="btn" disabled={state.connection !== "live"} onClick={() => control("pause")}><Pause size={18} />Pause</button>}
                <button className="btn primary" disabled={!state.signing} onClick={() => control("done")}><CheckCheck size={18} />Done</button>
                <button className="btn danger" onClick={() => { stopSpeaking(); stop(); }}><Square size={18} />Stop</button>
              </>
            )}
            <span className={`chip ${state.signing ? "signing" : state.connection === "error" ? "bad" : ""}`} role="status">{chip}</span>
          </div>
          <Stage state={state} videoRef={videoRef} />
        </div>
        <section className="panel stack" aria-labelledby="t">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <h2 id="t" style={{ margin: 0 }}>Conversation</h2>
            <div className="row">
              <button className="btn small" onClick={stopSpeaking}><VolumeX size={16} />Silence</button>
              <button className="btn small" disabled={!state.entries.length} onClick={() => dispatch({ type: "clear" })}><Trash2 size={16} />Clear</button>
            </div>
          </div>
          <Transcript entries={state.entries} dispatch={dispatch} />
          <form className="row" style={{ flexWrap: "nowrap" }} onSubmit={(ev) => { ev.preventDefault();
            if (typed.trim()) dispatch({ type: "typed", text: typed.trim(), now: Date.now() }); setTyped(""); }}>
            <Keyboard size={20} aria-hidden="true" />
            <input aria-label="Type something to say" placeholder="Or type what you want to say" value={typed} maxLength={300} onChange={(e) => setTyped(e.target.value)} />
            <button className="btn primary" disabled={!typed.trim()}><Volume2 size={18} />Say it</button>
          </form>
        </section>
      </div>
    </>
  );
}
