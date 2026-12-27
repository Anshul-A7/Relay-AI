"use client";
import { Pencil, Plus, RotateCcw, Trash2 } from "lucide-react";
import { useState } from "react";

import { PageHead } from "@/components/Shell";
import { speak } from "@/lib/speech";
import { defaults, remember, useStored } from "@/lib/store";

export default function Phrases() {
  const [phrases, setPhrases] = useStored("phrases");
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [said, setSaid] = useState("");
  return (
    <>
      <PageHead title="Phrases">Tap a phrase to say it aloud. Works without the camera or the server.</PageHead>
      <p className="chip" role="status" style={{ marginBottom: 16 }}>{said ? `Said: ${said}` : "Ready"}</p>
      <div className="cards">
        {phrases.map((p, i) => (
          <button key={`${p}-${i}`} className={`btn phrase ${editing ? "danger" : ""}`} onClick={() => {
            if (editing) return setPhrases(phrases.filter((_, j) => j !== i));
            setSaid(speak(p) ? p : "speech is not available in this browser");
            remember(p, "typed");
          }}>
            {editing && <Trash2 size={18} aria-label="Delete" />}{p}
          </button>
        ))}
        {!phrases.length && <p className="muted">No phrases. Add one below.</p>}
      </div>
      <form className="row" style={{ marginTop: 22, flexWrap: "nowrap" }} onSubmit={(e) => { e.preventDefault();
        if (draft.trim()) setPhrases([...phrases, draft.trim()]); setDraft(""); }}>
        <input aria-label="New phrase" placeholder="Add a phrase you use often" value={draft} maxLength={200} onChange={(e) => setDraft(e.target.value)} />
        <button className="btn primary" disabled={!draft.trim()}><Plus size={18} />Add</button>
      </form>
      <div className="row" style={{ marginTop: 14 }}>
        <button className="btn" onClick={() => setEditing(!editing)}><Pencil size={18} />{editing ? "Finish editing" : "Remove phrases"}</button>
        {editing && <button className="btn" onClick={() => setPhrases(defaults.phrases)}><RotateCcw size={18} />Restore defaults</button>}
      </div>
    </>
  );
}
