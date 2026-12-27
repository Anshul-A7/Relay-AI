"use client";
import { RefreshCw } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { PageHead } from "@/components/Shell";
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
      .catch(() => { setData(null); setError("Cannot reach the interpreter server. Start it, then refresh."); });
  }, []);
  useEffect(load, [load]);
  const m = data?.model;
  return (
    <>
      <PageHead title="Sign model">What this server can actually do right now.</PageHead>
      <button className="btn" onClick={load} style={{ marginBottom: 16 }}><RefreshCw size={18} />Refresh</button>
      {error && <p className="note bad" role="alert">{error}</p>}
      {!data && !error && <p role="status">Checking the server…</p>}
      {data && m && (
        <div className="two">
          <div className="panel">
            <h2>Server</h2>
            <table className="table"><tbody>
              <tr><th>Vision tracking</th><td>{data.health.perception ? "Ready" : "Model file missing"}</td></tr>
              <tr><th>Sign model</th><td>{m.installed ? `${m.name} ${m.version}` : "Not installed"}</td></tr>
              <tr><th>Active sessions</th><td>{data.health.sessions}</td></tr>
              <tr><th>Recording tool</th><td>{data.health.recording ? "On" : "Off"}</td></tr>
              {m.installed && <>
                <tr><th>Can produce</th><td>{m.capabilities?.includes("translation") ? "English sentences" : "Recognised signs only"}</td></tr>
                <tr><th>Device</th><td>{m.device}</td></tr>
                <tr><th>Data lane</th><td>{m.lane}</td></tr>
                <tr><th>Unseen signers tested</th><td>{m.evaluation?.signer_independent ? "Yes" : "No, so do not expect it to work for new people"}</td></tr>
                <tr><th>Deaf signer review</th><td>{m.evaluation?.signerReviewed ? "Done" : "Pending"}</td></tr>
              </>}
            </tbody></table>
            {!m.installed && <p className="note" style={{ marginTop: 14 }}>{m.reason}</p>}
          </div>
          <div className="panel">
            {m.installed ? <>
              <h2>Measured results</h2>
              {Object.entries(m.metrics ?? {}).map(([split, values]) => (
                <div key={split}><h3>{split} split</h3><table className="table"><tbody>
                  {Object.entries(values).map(([k, v]) => <tr key={k}><th>{k.replaceAll("_", " ")}</th><td>{Number(v.toFixed(3))}</td></tr>)}
                </tbody></table></div>
              ))}
              <h3>Vocabulary: {m.labels?.length ?? 0} signs</h3>
              <p>{m.labels?.join(", ")}</p>
            </> : <>
              <h2>Train and install one</h2>
              <p>Run these in the project folder on a machine with an NVIDIA GPU, or open the notebook in <code>ml/notebooks</code> on Colab or Kaggle.</p>
              <pre>{`TRAIN.bat

# or step by step
python -m islml prepare-include --categories Greetings Pronouns --yes
python -m islml extract --manifest data/include/manifest.jsonl
python -m islml train --manifest data/include/manifest.jsonl
python -m islml package --checkpoint models/runs/run1/best.pt --manifest data/include/manifest.jsonl`}</pre>
              <p>Then restart the server. INCLUDE holds single signs; sentence translation also needs iSign.</p>
            </>}
          </div>
        </div>
      )}
    </>
  );
}
