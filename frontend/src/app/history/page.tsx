"use client";
import { Download, Trash2, Volume2 } from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";

import { PageHead, Switch } from "@/components/ui";
import { speak } from "@/lib/speech";
import { useStored } from "@/lib/store";

const SOURCE = { signed: "Signed", typed: "Typed", heard: "Heard" } as const;

export default function HistoryPage() {
  const [history, setHistory] = useStored("history");
  const [settings, setSettings] = useStored("settings");
  const [confirming, setConfirming] = useState(false);
  const newest = [...history].reverse();
  const day = (at: number) => new Date(at).toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long" });

  const exportText = () => {
    const body = history.map((h) => `${new Date(h.at).toISOString()}\t${SOURCE[h.source]}\t${h.text}`).join("\n");
    const url = URL.createObjectURL(new Blob([body], { type: "text/plain" }));
    Object.assign(document.createElement("a"), { href: url, download: "relay-conversation.txt" }).click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="narrow">
      <PageHead title="History" note="Stays in this browser.">
        <Switch label="Save" checked={settings.saveHistory} onChange={(saveHistory) => setSettings({ ...settings, saveHistory })} />
      </PageHead>
      {!history.length ? (
        <div className="empty card"><h3>Nothing saved yet.</h3><p>{settings.saveHistory ? "Your next conversation will land here." : "Switch Save on to keep conversations."}</p></div>
      ) : (
        <>
          {newest.map((h, i) => (
            <div key={`${h.at}-${i}`}>
              {(i === 0 || day(newest[i - 1]!.at) !== day(h.at)) && <h2 className="day">{day(h.at)}</h2>}
              <motion.div className="entry" initial={{ opacity: 0, x: -14 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: Math.min(i, 12) * 0.04 }}>
                <time>{new Date(h.at).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}</time>
                <p>{h.text}<small>{SOURCE[h.source]}</small></p>
                <button className="icon" aria-label={`Say again: ${h.text}`} onClick={() => speak(h.text)}><Volume2 size={17} /></button>
              </motion.div>
            </div>
          ))}
          <div className="row" style={{ marginTop: 24 }}>
            <button className="btn" onClick={exportText}><Download size={17} />Export</button>
            {confirming
              ? <><button className="btn danger" onClick={() => { setHistory([]); setConfirming(false); }}>Delete all {history.length}</button>
                  <button className="btn" onClick={() => setConfirming(false)}>Keep</button></>
              : <button className="btn danger" onClick={() => setConfirming(true)}><Trash2 size={17} />Delete</button>}
          </div>
        </>
      )}
    </div>
  );
}
