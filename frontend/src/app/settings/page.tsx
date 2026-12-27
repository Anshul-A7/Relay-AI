"use client";
import Link from "next/link";
import { useEffect, useState } from "react";

import { PageHead, Segmented, Switch } from "@/components/ui";
import { speak } from "@/lib/speech";
import { api, defaults, useStored, type Settings } from "@/lib/store";

export default function SettingsPage() {
  const [s, set] = useStored("settings");
  const [, setHistory] = useStored("history");
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);
  const [server, setServer] = useState("");
  const update = <K extends keyof Settings>(k: K, v: Settings[K]) => set({ ...s, [k]: v });

  useEffect(() => {
    const load = () => setVoices(typeof speechSynthesis === "undefined" ? [] : speechSynthesis.getVoices().filter((v) => v.lang.startsWith("en")));
    load();
    globalThis.speechSynthesis?.addEventListener("voiceschanged", load);
    void navigator.mediaDevices?.enumerateDevices().then((d) => setCameras(d.filter((x) => x.kind === "videoinput" && x.deviceId)));
    return () => globalThis.speechSynthesis?.removeEventListener("voiceschanged", load);
  }, []);

  return (
    <div className="narrow">
      <PageHead title="Settings" />
      <section className="group"><h2>Voice</h2><div>
        <label className="field">English voice
          <select value={s.voice} onChange={(e) => update("voice", e.target.value)}>
            <option value="">Device default</option>
            {voices.map((v) => <option key={v.voiceURI} value={v.voiceURI}>{v.name} ({v.lang})</option>)}
          </select>
        </label>
        <label className="field">Speed {s.rate.toFixed(1)}×
          <input type="range" min={0.6} max={1.6} step={0.1} value={s.rate} onChange={(e) => update("rate", Number(e.target.value))} />
        </label>
        <Switch label="Speak sure results by themselves" checked={s.autoSpeak} onChange={(v) => update("autoSpeak", v)} />
        <button className="btn" style={{ justifySelf: "start" }} onClick={() => speak("This is how Relay sounds.")}>Hear it</button>
      </div></section>
      <section className="group"><h2>Look</h2><div>
        <Segmented label="Theme" options={["light", "dark", "system"] as const} value={s.theme} onChange={(v) => update("theme", v)} />
        <label className="field">Text size
          <input type="range" min={20} max={40} step={2} value={s.textSize} onChange={(e) => update("textSize", Number(e.target.value))} />
        </label>
        <p style={{ fontFamily: "var(--serif)", fontSize: s.textSize }}>Nice to meet you.</p>
      </div></section>
      <section className="group"><h2>Camera</h2><div>
        <label className="field">Camera
          <select value={s.camera} onChange={(e) => update("camera", e.target.value)}>
            <option value="">Front camera</option>
            {cameras.map((c, i) => <option key={c.deviceId} value={c.deviceId}>{c.label || `Camera ${i + 1}`}</option>)}
          </select>
        </label>
        <label className="field">Frames per second: {s.fps}
          <input type="range" min={8} max={20} step={1} value={s.fps} onChange={(e) => update("fps", Number(e.target.value))} />
        </label>
      </div></section>
      <section className="group"><h2>Advanced</h2><div>
        <details><summary>Server connection</summary><div style={{ display: "grid", gap: 16 }}>
          <label className="field">Address, if not this website
            <input type="url" placeholder="https://" value={s.serverUrl} onChange={(e) => update("serverUrl", e.target.value)} />
          </label>
          <label className="field">Access code
            <input type="password" autoComplete="off" value={s.accessCode} onChange={(e) => update("accessCode", e.target.value)} />
          </label>
          <button className="btn" style={{ justifySelf: "start" }} onClick={() => { setServer("Checking");
            api<{ model: boolean }>("/api/health").then((h) => setServer(h.model ? "Connected." : "Connected. No sign model yet."))
              .catch(() => setServer("Can’t reach that server.")); }}>Test</button>
          {server && <p role="status">{server}</p>}
        </div></details>
        <button className="btn danger" style={{ justifySelf: "start" }} onClick={() => { setHistory([]); set(defaults.settings); }}>Reset and delete history</button>
      </div></section>
      <nav className="row" aria-label="More pages" style={{ borderTop: "1px solid var(--line)", paddingTop: 24 }}>
        {[["record", "Teach Relay"], ["model", "Model"], ["about", "About"], ["privacy", "Privacy"]].map(([page, label]) => (
          <Link key={page} className="btn small" href={`/${page}/`}>{label}</Link>
        ))}
      </nav>
    </div>
  );
}
