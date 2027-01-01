"use client";
import { BookOpen, Check, Loader2, RefreshCw } from "lucide-react";
import { motion } from "motion/react";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

import { PageHead } from "@/components/ui";
import { api } from "@/lib/store";

type Health = { perception: boolean; model: boolean; sessions: number; recording: boolean };
type Model = {
  installed: boolean; id?: string; displayName?: string; tag?: string;
  reason?: string; name?: string; version?: string; lane?: string; device?: string;
  capabilities?: string[]; threshold?: number; labels?: string[];
  metrics?: Record<string, Record<string, number>>; evaluation?: { signer_independent: boolean; signerReviewed: boolean };
};
type ModelOption = {
  id: string;
  displayName: string;
  tag: string;
  description: string;
  installed: boolean;
  active: boolean;
  name?: string;
  version?: string;
  parameters?: number;
  labelCount?: number;
  metrics?: Record<string, Record<string, number>>;
};

export default function ModelPage() {
  const [data, setData] = useState<{ health: Health; model: Model; options: ModelOption[] } | null>(null);
  const [switching, setSwitching] = useState<string | null>(null);
  const [error, setError] = useState("");

  const load = useCallback(() => {
    setError("");
    Promise.all([
      api<Health>("/api/health"),
      api<Model>("/api/model"),
      api<{ activeId: string; models: ModelOption[] }>("/api/models").catch(() => ({ activeId: "", models: [] })),
    ])
      .then(([health, model, list]) => setData({ health, model, options: list.models }))
      .catch(() => { setData(null); setError("Can’t reach the server. Start it, then refresh."); });
  }, []);

  useEffect(load, [load]);

  const switchTo = async (id: string) => {
    setError("");
    setSwitching(id);
    try {
      await api<Model>("/api/model/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id }),
      });
      load();
    } catch {
      setError("Could not switch model. Please try again.");
    } finally {
      setSwitching(null);
    }
  };

  const m = data?.model;
  const activeTitle = m?.installed
    ? `${m.displayName ?? m.name}${m.tag ? ` · ${m.tag}` : ""}`
    : "Not yet";
  const cards = data && m ? [
    { name: "Camera tracking", value: data.health.perception ? "Ready" : "Missing", good: data.health.perception },
    { name: "Active model", value: activeTitle, good: m.installed },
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

      {data && data.options.length > 0 && (
        <div style={{ marginBottom: 24 }}>
          <h3 style={{ marginBottom: 12 }}>Switch model</h3>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 16 }}>
            {data.options.map((opt) => {
              const test = opt.metrics?.test;
              const isExp = opt.tag.toLowerCase() === "experimental";
              return (
                <div
                  key={opt.id}
                  className="card"
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    justifyContent: "space-between",
                    gap: 14,
                    border: opt.active ? "1.5px solid var(--clay, #b85d3b)" : undefined,
                  }}
                >
                  <div>
                    <div className="row" style={{ justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                      <h2 style={{ margin: 0, fontSize: "1.25rem" }}>{opt.displayName}</h2>
                      <span className={`status ${isExp ? "warn" : "good"}`}>{opt.tag}</span>
                    </div>
                    <p className="muted" style={{ marginTop: 8, marginBottom: 10, fontSize: "0.92rem" }}>
                      {opt.description}
                    </p>
                    {opt.installed && (
                      <p style={{ margin: 0, fontSize: "0.88rem" }}>
                        <strong>{opt.labelCount}</strong> signs
                        {opt.parameters ? <> · <strong>{(opt.parameters / 1e6).toFixed(1)}M</strong> params</> : null}
                        {typeof test?.isolated_top1 === "number" ? (
                          <> · Test top-1 <strong>{(test.isolated_top1 * 100).toFixed(1)}%</strong></>
                        ) : null}
                      </p>
                    )}
                  </div>
                  <div className="row" style={{ justifyContent: "flex-end" }}>
                    {opt.active ? (
                      <span className="status good" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                        <Check size={14} /> Active
                      </span>
                    ) : (
                      <button
                        className="btn primary"
                        disabled={!opt.installed || switching !== null}
                        onClick={() => void switchTo(opt.id)}
                      >
                        {switching === opt.id ? <><Loader2 size={15} className="spin" /> Switching…</> : `Use ${opt.tag}`}
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {m?.installed && (
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <h2 style={{ margin: 0 }}>
              {m.capabilities?.includes("translation") ? "Translates sentences" : "Recognises single signs"}
            </h2>
            {m.tag && <span className={`status ${m.tag.toLowerCase() === "experimental" ? "warn" : "good"}`}>{m.displayName ?? "Relay Sign-1"} · {m.tag}</span>}
          </div>
          <p className="muted" style={{ marginTop: 8 }}>
            {m.evaluation?.signer_independent ? "Tested on new signers." : "Not tested on new signers."} {m.evaluation?.signerReviewed ? "Reviewed by Deaf signers." : "Deaf signer review pending."}
            {m.device ? ` Running on ${m.device.toUpperCase()}.` : ""}
          </p>
          {Object.entries(m.metrics ?? {}).map(([split, values]) => (
            <div key={split} style={{ marginTop: 20 }}><h3>{split} results</h3><table className="table"><tbody>
              {Object.entries(values).map(([k, v]) => (
                <tr key={k}>
                  <th>{k.replaceAll("_", " ")}</th>
                  <td>{k === "samples" ? v : `${(v * 100).toFixed(1)}%`}</td>
                </tr>
              ))}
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
