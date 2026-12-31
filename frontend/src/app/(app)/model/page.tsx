"use client";
import { BookOpen, RefreshCw } from "lucide-react";
import { motion } from "motion/react";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

import { PageHead } from "@/components/ui";
import { api } from "@/lib/store";

type Health = { perception: boolean; model: boolean; sessions: number; recording: boolean };
type Model = {
  installed: boolean; reason?: string; name?: string; version?: string; lane?: string; device?: string;
  capabilities?: string[]; threshold?: number; labels?: string[];
  metrics?: Record<string, Record<string, number>>; evaluation?: { signer_independent: boolean; signerReviewed: boolean };
};

export default function ModelPage() {
  const [data, setData] = useState<{ health: Health; model: Model } | null>(null);
  const [error, setError] = useState("");
  const load = useCallback(() => {
    setError("");
    Promise.all([api<Health>("/api/health"), api<Model>("/api/model")])
      .then(([health, model]) => setData({ health, model }))
      .catch(() => { setData(null); setError("Can’t reach the server. Start it, then refresh."); });
  }, []);
  useEffect(load, [load]);
  const m = data?.model;
  const cards = data && m ? [
    { name: "Camera tracking", value: data.health.perception ? "Ready" : "Missing", good: data.health.perception },
    { name: "Sign model", value: m.installed ? `${m.name} ${m.version}` : "Not yet", good: m.installed },
    { name: "Teaching", value: data.health.recording ? "On" : "Off", good: data.health.recording },
  ] : [];
  return (
    <>
      <PageHead title="Model">
        <div className="row">
          <Link href="/docs/#benchmarks" className="btn"><BookOpen size={16} />Docs &amp; benchmarks</Link>
          <button className="btn" onClick={load}><RefreshCw size={17} />Refresh</button>
        </div>
      </PageHead>
      {error && <p className="notice" role="alert">{error}</p>}
      {!data && !error && <p role="status">Checking</p>}
      <div className="stats">
        {cards.map((c, i) => (
          <motion.div key={c.name} className="card" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.08, type: "spring", bounce: 0.3 }}>
            <span className={`status ${c.good ? "good" : "warn"}`}>{c.name}</span>
            <h2 style={{ marginTop: 20, marginBottom: 0 }}>{c.value}</h2>
          </motion.div>
        ))}
      </div>
      {m?.installed && (
        <div className="card">
          <h2>{m.capabilities?.includes("translation") ? "Translates sentences" : "Recognises single signs"}</h2>
          <p className="muted">{m.evaluation?.signer_independent ? "Tested on new signers." : "Not tested on new signers."} {m.evaluation?.signerReviewed ? "Reviewed by Deaf signers." : "Deaf signer review pending."}</p>
          {Object.entries(m.metrics ?? {}).map(([split, values]) => (
            <div key={split} style={{ marginTop: 20 }}><h3>{split} results</h3><table className="table"><tbody>
              {Object.entries(values).map(([k, v]) => <tr key={k}><th>{k.replaceAll("_", " ")}</th><td>{Number(v.toFixed(3))}</td></tr>)}
            </tbody></table></div>
          ))}
          <h3 style={{ marginTop: 20 }}>{m.labels?.length ?? 0} signs</h3><p>{m.labels?.join(", ")}</p>
        </div>
      )}
      {m && !m.installed && (
        <div className="narrow">
          <h2 style={{ marginBottom: 16 }}>Model pending</h2>
          <p className="muted" style={{ marginBottom: 18 }}>
            No trained sign model is active yet. Once training and verification finish, live accuracy metrics,
            abstention threshold, and vocabulary details will appear here automatically.
          </p>
          <Link href="/docs/#benchmarks" className="btn primary">View documentation &amp; benchmarks</Link>
        </div>
      )}
    </>
  );
}
