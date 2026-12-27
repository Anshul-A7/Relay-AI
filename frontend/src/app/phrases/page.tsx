"use client";
import { Pencil, Plus, RotateCcw, Trash2, Volume2 } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useState } from "react";

import SpotlightCard from "@/components/bits/SpotlightCard";
import { PageHead, Wave } from "@/components/ui";
import { speak, useSpeaking } from "@/lib/speech";
import { defaults, remember, useStored } from "@/lib/store";

export default function Phrases() {
  const [phrases, setPhrases] = useStored("phrases");
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [failed, setFailed] = useState(false);
  const speaking = useSpeaking();
  return (
    <>
      <PageHead title="Tap to say it">
        {editing && <button className="btn" onClick={() => setPhrases(defaults.phrases)}><RotateCcw size={17} />Restore</button>}
        <button className="btn" onClick={() => setEditing(!editing)}><Pencil size={17} />{editing ? "Finish" : "Edit"}</button>
      </PageHead>
      {failed && <p className="notice" role="alert" style={{ marginBottom: 16 }}>This browser can’t speak text.</p>}
      <div className="tiles">
        <AnimatePresence>
          {phrases.map((p, i) => (
            <motion.div key={p} layout initial={{ opacity: 0, scale: 0.92 }} animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.8 }} whileTap={{ scale: 0.96 }} transition={{ delay: i * 0.03 }}>
              <SpotlightCard theme="light" spotlightColor="#c2603b" intensity={0.3}>
                <button className="tile" onClick={() => {
                  if (editing) return setPhrases(phrases.filter((x) => x !== p));
                  setFailed(!speak(p));
                  remember(p, "typed");
                }}>
                  <span>{p}</span>
                  {editing ? <Trash2 size={20} aria-label="Delete" style={{ color: "var(--danger)" }} />
                    : speaking === p ? <Wave /> : <Volume2 size={20} aria-hidden="true" />}
                </button>
              </SpotlightCard>
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
      <form className="composer narrow" style={{ marginTop: 32 }} onSubmit={(e) => { e.preventDefault();
        const text = draft.trim(); if (text && !phrases.includes(text)) setPhrases([...phrases, text]); setDraft(""); }}>
        <input aria-label="New phrase" placeholder="Add your own" value={draft} maxLength={200} onChange={(e) => setDraft(e.target.value)} />
        <button className="icon" aria-label="Add" disabled={!draft.trim()}><Plus size={19} /></button>
      </form>
    </>
  );
}
