"use client";
import { Download, Trash2, Volume2 } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { PageHead } from "@/components/Shell";
import { speak } from "@/lib/speech";
import { useStored } from "@/lib/store";

const SOURCE = { signed: "Signed", typed: "Typed", heard: "Heard" } as const;

export default function HistoryPage() {
  const [history, setHistory] = useStored("history");
  const [settings, setSettings] = useStored("settings");
  const [confirming, setConfirming] = useState(false);

  const exportText = () => {
    const body = history.map((h) => `${new Date(h.at).toISOString()}\t${SOURCE[h.source]}\t${h.text}`).join("\n");
    const url = URL.createObjectURL(new Blob([body], { type: "text/plain" }));
    Object.assign(document.createElement("a"), { href: url, download: "conversation.txt" }).click();
    URL.revokeObjectURL(url);
  };

  return (
    <>
      <PageHead title="History">Kept only in this browser, and only while saving is on.</PageHead>
      <div className="row" style={{ marginBottom: 18 }}>
        <label className="check">
          <input type="checkbox" checked={settings.saveHistory} onChange={(e) => setSettings({ ...settings, saveHistory: e.target.checked })} />
          Save conversation text
        </label>
        <span style={{ flex: 1 }} />
        <button className="btn" disabled={!history.length} onClick={exportText}><Download size={18} />Export</button>
        {confirming
          ? <><button className="btn danger" onClick={() => { setHistory([]); setConfirming(false); }}>Delete all {history.length}</button>
              <button className="btn" onClick={() => setConfirming(false)}>Keep</button></>
          : <button className="btn danger" disabled={!history.length} onClick={() => setConfirming(true)}><Trash2 size={18} />Delete</button>}
      </div>
      {!history.length ? (
        <div className="panel empty"><h3>No saved conversation</h3>
          <p>Turn saving on, then <Link href="/interpret/">start interpreting</Link>.</p></div>
      ) : (
        <div className="panel scroll">
          <table className="table">
            <thead><tr><th>Time</th><th>From</th><th>Text</th><th><span className="muted">Replay</span></th></tr></thead>
            <tbody>{[...history].reverse().map((h, i) => (
              <tr key={`${h.at}-${i}`}><td>{new Date(h.at).toLocaleString()}</td><td>{SOURCE[h.source]}</td><td>{h.text}</td>
                <td><button className="btn small" aria-label={`Speak: ${h.text}`} onClick={() => speak(h.text)}><Volume2 size={16} /></button></td></tr>
            ))}</tbody>
          </table>
        </div>
      )}
    </>
  );
}
