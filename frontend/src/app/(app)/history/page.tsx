"use client";
/** Conversation History: auto-saved locally per account, filterable by source, per-entry delete & export. */
import { Download, Trash2, Volume2, X } from "lucide-react";
import { motion } from "motion/react";
import { useState, useSyncExternalStore } from "react";

import { PageHead, Segmented, Switch } from "@/components/ui";
import { clearHistoryCloud, deleteHistoryItemCloud, getSyncState, subscribeSyncState } from "@/lib/cloud";
import { speak } from "@/lib/speech";
import { useStored } from "@/lib/store";

const SOURCE = { signed: "Signed", typed: "Typed", heard: "Heard" } as const;
type Filter = "all" | keyof typeof SOURCE;

export default function HistoryPage() {
  const [history, setHistory] = useStored("history");
  const [settings, setSettings] = useStored("settings");
  const [filter, setFilter] = useState<Filter>("all");
  const [confirming, setConfirming] = useState(false);
  const syncState = useSyncExternalStore(subscribeSyncState, getSyncState, () => "local" as const);

  const visible = [...history]
    .map((item, rawIdx) => ({ ...item, rawIdx }))
    .reverse()
    .filter((item) => filter === "all" || item.source === filter);

  const day = (at: number) =>
    new Date(at).toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long" });

  const exportText = () => {
    const body = history.map((h) => `${new Date(h.at).toISOString()}\t${SOURCE[h.source]}\t${h.text}`).join("\n");
    const url = URL.createObjectURL(new Blob([body], { type: "text/plain" }));
    Object.assign(document.createElement("a"), { href: url, download: "relay-conversation.txt" }).click();
    URL.revokeObjectURL(url);
  };

  const removeOne = (rawIdx: number) => {
    const target = history[rawIdx];
    setHistory(history.filter((_, i) => i !== rawIdx));
    if (target) void deleteHistoryItemCloud(target);
  };

  return (
    <div className="narrow">
      <PageHead
        title="History"
        note={
          !settings.saveHistory
            ? "Saving is paused."
            : syncState === "synced"
              ? "Synced automatically to your account."
              : "Saving automatically in this browser."
        }
      >
        <Switch
          label="Save"
          checked={settings.saveHistory}
          onChange={(saveHistory) => setSettings({ ...settings, saveHistory })}
        />
      </PageHead>

      {history.length > 0 && (
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 18 }}>
          <Segmented
            label="Filter history"
            options={["all", "signed", "typed", "heard"] as const}
            value={filter}
            onChange={setFilter}
          />
          <div className="row">
            <button type="button" className="btn small" onClick={exportText}>
              <Download size={15} />Export
            </button>
            {confirming ? (
              <>
                <button type="button" className="btn small danger" onClick={() => { setHistory([]); void clearHistoryCloud(); setConfirming(false); }}>
                  Delete all {history.length}
                </button>
                <button type="button" className="btn small" onClick={() => setConfirming(false)}>Keep</button>
              </>
            ) : (
              <button type="button" className="btn small danger" onClick={() => setConfirming(true)}>
                <Trash2 size={15} />Clear all
              </button>
            )}
          </div>
        </div>
      )}

      {!history.length ? (
        <div className="empty card">
          <h3>Nothing saved yet.</h3>
          <p>
            {settings.saveHistory
              ? "Signed phrases, typed/spoken lines in Phrases, and captions from Listen will appear here automatically."
              : "Switch Save on to start recording conversations."}
          </p>
        </div>
      ) : !visible.length ? (
        <div className="empty card">
          <h3>No {filter} entries.</h3>
          <p>Try another filter above.</p>
        </div>
      ) : (
        visible.map((h, i) => (
          <div key={`${h.at}-${h.rawIdx}`}>
            {(i === 0 || day(visible[i - 1]!.at) !== day(h.at)) && <h2 className="day">{day(h.at)}</h2>}
            <motion.div
              className="entry"
              initial={{ opacity: 0, x: -12 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: Math.min(i, 10) * 0.03 }}
            >
              <time>{new Date(h.at).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}</time>
              <p>
                {h.text}
                <small>{SOURCE[h.source]}</small>
              </p>
              <div className="row" style={{ gap: 4 }}>
                <button type="button" className="icon bare" aria-label={`Say again: ${h.text}`} onClick={() => speak(h.text)}>
                  <Volume2 size={16} />
                </button>
                <button type="button" className="icon bare" aria-label={`Delete "${h.text}"`} onClick={() => removeOne(h.rawIdx)}>
                  <X size={16} />
                </button>
              </div>
            </motion.div>
          </div>
        ))
      )}
    </div>
  );
}
