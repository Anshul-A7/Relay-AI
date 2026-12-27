"use client";
import { Check, Pencil, Volume2, X } from "lucide-react";
import Link from "next/link";
import { useState, type Dispatch } from "react";

import { speakable, type Action, type Entry } from "@/lib/session";
import { speak } from "@/lib/speech";

function Line({ entry: e, dispatch }: { entry: Entry; dispatch: Dispatch<Action> }) {
  const [draft, setDraft] = useState<string | null>(null);
  if (e.state === "capturing" || e.state === "interpreting")
    return <li className="line pending">{e.state === "capturing" ? "Watching you sign…" : "Interpreting…"}</li>;

  const unavailable = e.status === "unavailable";
  const needsCheck = e.state === "final" && e.status === "uncertain";
  const label = e.state === "typed" ? "Typed" : e.state === "confirmed" ? "Confirmed by you"
    : e.state === "provisional" ? "Still checking" : needsCheck ? "Not sure. Please check."
    : e.kind === "signs" ? "Recognised signs, not a translated sentence" : "Translated";

  return (
    <li className={`line ${e.state === "provisional" || needsCheck ? "pending" : ""} ${e.state === "discarded" ? "discarded" : ""}`}>
      {unavailable && !e.text ? (
        <p>A phrase of {(e.durationMs / 1000).toFixed(1)} s was captured but not interpreted, because no trained
          sign model is installed. <Link href="/model/">How to add one</Link></p>
      ) : draft !== null ? (
        <form className="stack" onSubmit={(ev) => { ev.preventDefault();
          if (draft.trim()) dispatch({ type: "edit", key: e.key, text: draft.trim() }); setDraft(null); }}>
          <input autoFocus aria-label="Corrected text" value={draft} maxLength={300} onChange={(ev) => setDraft(ev.target.value)} />
          <div className="row">
            <button className="btn small primary">Save correction</button>
            <button type="button" className="btn small" onClick={() => setDraft(null)}>Cancel</button>
          </div>
        </form>
      ) : (
        <p className="words">{e.text || "Nothing recognised"}</p>
      )}
      <div className="meta">
        {!unavailable && <span>{label}</span>}
        {e.confidence > 0 && <span>confidence {Math.round(e.confidence * 100)}%</span>}
        {e.latencyMs > 0 && <span>{Math.round(e.latencyMs)} ms</span>}
      </div>
      {draft === null && e.state !== "discarded" && e.state !== "provisional" && (
        <div className="row">
          {speakable(e) && <button className="btn small" onClick={() => speak(e.text)}><Volume2 size={16} />Speak</button>}
          {needsCheck && e.text && (
            <button className="btn small primary" onClick={() => dispatch({ type: "confirm", key: e.key })}>
              <Check size={16} />That&apos;s right</button>
          )}
          {e.state !== "typed" && (
            <button className="btn small" onClick={() => setDraft(e.text)}>
              <Pencil size={16} />{e.text ? "Edit" : "Type what was meant"}</button>
          )}
          <button className="btn small danger" onClick={() => dispatch({ type: "discard", key: e.key })}><X size={16} />Discard</button>
        </div>
      )}
    </li>
  );
}

export default function Transcript({ entries, dispatch }: { entries: Entry[]; dispatch: Dispatch<Action> }) {
  if (!entries.length)
    return (
      <div className="empty">
        <h3>Nothing said yet</h3>
        <p>Signed phrases appear here. A short pause ends a phrase, or press Done.</p>
      </div>
    );
  return (
    <ul className="transcript" aria-live="polite" style={{ listStyle: "none", margin: 0 }}>
      {[...entries].reverse().map((e) => <Line key={e.key} entry={e} dispatch={dispatch} />)}
    </ul>
  );
}
