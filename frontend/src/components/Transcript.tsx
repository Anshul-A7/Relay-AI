"use client";
import { Check, Pencil, Volume2, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import Link from "next/link";
import { useEffect, useRef, useState, type Dispatch } from "react";

import { Wave } from "@/components/ui";
import { speakable, type Action, type Entry } from "@/lib/session";
import { speak, useSpeaking } from "@/lib/speech";

const enter = { layout: true, initial: { opacity: 0, y: 18, scale: 0.97 }, animate: { opacity: 1, y: 0, scale: 1 },
  exit: { opacity: 0, scale: 0.95 }, transition: { type: "spring" as const, bounce: 0.25, duration: 0.5 } };

function Line({ entry: e, dispatch }: { entry: Entry; dispatch: Dispatch<Action> }) {
  const [draft, setDraft] = useState<string | null>(null);
  const speaking = useSpeaking() === e.text && e.text !== "";
  if (e.state === "capturing" || e.state === "interpreting")
    return (
      <motion.li {...enter} className="line">
        <span className="dots" aria-hidden="true"><i /><i /><i /></span>{e.state === "capturing" ? "Watching" : "Reading your signs"}
      </motion.li>
    );

  const check = e.state === "final" && e.status === "uncertain";
  const note = e.state === "provisional" ? "Still reading" : check ? "Is this right?"
    : e.kind === "phrasebook" ? "Phrase-book suggestion (not learned translation)"
    : e.kind === "signs" ? "Signs, not a full sentence" : "";
  return (
    <motion.li {...enter} className={`line ${e.state === "typed" ? "typed" : ""} ${check ? "check" : ""} ${e.state === "discarded" ? "discarded" : ""}`}>
      {e.status === "unavailable" && !e.text && draft === null ? (
        <p>Got {(e.durationMs / 1000).toFixed(1)} s of signing. Relay has no sign model yet. <Link href="/model/">Set one up</Link></p>
      ) : draft !== null ? (
        <form className="row" onSubmit={(ev) => { ev.preventDefault();
          if (draft.trim()) dispatch({ type: "edit", key: e.key, text: draft.trim() }); setDraft(null); }}>
          <input autoFocus aria-label="Corrected text" value={draft} maxLength={300} onChange={(ev) => setDraft(ev.target.value)} />
          <button className="btn small primary">Save</button>
          <button type="button" className="btn small" onClick={() => setDraft(null)}>Cancel</button>
        </form>
      ) : (
        <p className="words">{e.text || "Didn’t catch that"}</p>
      )}
      {(note || speaking) && <div className="meta">{speaking && <Wave />}{note}{check && ` (${Math.round(e.confidence * 100)}% sure)`}</div>}
      {draft === null && e.state !== "discarded" && e.state !== "provisional" && (
        <div className="row" style={{ marginTop: 10 }}>
          {speakable(e) && <button className="btn small" onClick={() => speak(e.text)}><Volume2 size={15} />Say again</button>}
          {check && e.text && <button className="btn small primary" onClick={() => dispatch({ type: "confirm", key: e.key })}><Check size={15} />Yes</button>}
          {e.state !== "typed" && <button className="btn small" onClick={() => setDraft(e.text)}><Pencil size={15} />{e.text ? "Fix" : "Type it"}</button>}
          {e.state !== "typed" && <button className="btn small" aria-label="Discard" onClick={() => dispatch({ type: "discard", key: e.key })}><X size={15} /></button>}
        </div>
      )}
    </motion.li>
  );
}

export default function Transcript({ entries, dispatch }: { entries: Entry[]; dispatch: Dispatch<Action> }) {
  const feed = useRef<HTMLUListElement>(null);
  useEffect(() => { if (feed.current) feed.current.scrollTop = 0; }, [entries.length]); // newest is first
  return (
    <ul ref={feed} className="feed" aria-live="polite">
      {!entries.length && <li className="empty"><h3>Your words appear here.</h3><p>Pause briefly to finish a sentence.</p></li>}
      <AnimatePresence initial={false}>
        {[...entries].reverse().map((e) => <Line key={e.key} entry={e} dispatch={dispatch} />)}
      </AnimatePresence>
    </ul>
  );
}
