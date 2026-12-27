"use client";
import Link from "next/link";
import { useEffect, useState } from "react";

import { PageHead } from "@/components/Shell";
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
    <>
      <PageHead title="Settings">Saved in this browser.</PageHead>
      <nav className="row more" aria-label="More pages">
        {["record", "model", "about", "privacy"].map((page) => (
          <Link key={page} className="btn small" href={`/${page}/`} style={{ textTransform: "capitalize" }}>{page}</Link>
        ))}
      </nav>
      <div className="two">
        <div className="panel stack">
          <h2>Voice</h2>
          <label className="field">English voice
            <select value={s.voice} onChange={(e) => update("voice", e.target.value)}>
              <option value="">Device default</option>
              {voices.map((v) => <option key={v.voiceURI} value={v.voiceURI}>{v.name} ({v.lang})</option>)}
            </select>
          </label>
          <label className="field">Speed {s.rate.toFixed(1)}×
            <input type="range" min={0.6} max={1.6} step={0.1} value={s.rate} onChange={(e) => update("rate", Number(e.target.value))} />
          </label>
          <label className="check"><input type="checkbox" checked={s.autoSpeak} onChange={(e) => update("autoSpeak", e.target.checked)} />
            <span>Speak confident results automatically. Uncertain ones always wait for you.</span></label>
          <button className="btn" onClick={() => speak("This is how your interpreter will sound.")}>Test voice</button>
        </div>
        <div className="panel stack">
          <h2>Display</h2>
          <label className="field">Theme
            <select value={s.theme} onChange={(e) => update("theme", e.target.value as Settings["theme"])}>
              <option value="system">Match device</option><option value="light">Light</option><option value="dark">Dark</option>
            </select>
          </label>
          <label className="field">Transcript size {s.textSize}px
            <input type="range" min={20} max={40} step={2} value={s.textSize} onChange={(e) => update("textSize", Number(e.target.value))} />
          </label>
          <h2>Camera</h2>
          <label className="field">Camera <small>Names appear after you allow camera access once.</small>
            <select value={s.camera} onChange={(e) => update("camera", e.target.value)}>
              <option value="">Front camera</option>
              {cameras.map((c, i) => <option key={c.deviceId} value={c.deviceId}>{c.label || `Camera ${i + 1}`}</option>)}
            </select>
          </label>
          <label className="field">Frames per second {s.fps} <small>Lower it on a slow connection.</small>
            <input type="range" min={8} max={20} step={1} value={s.fps} onChange={(e) => update("fps", Number(e.target.value))} />
          </label>
        </div>
        <div className="panel stack">
          <h2>Server</h2>
          <label className="field">Interpreter server address <small>Leave empty to use this website&apos;s own server.</small>
            <input type="url" placeholder="https://interpreter.example.org" value={s.serverUrl} onChange={(e) => update("serverUrl", e.target.value)} />
          </label>
          <label className="field">Access code <small>Only if the server owner set one.</small>
            <input type="password" autoComplete="off" value={s.accessCode} onChange={(e) => update("accessCode", e.target.value)} />
          </label>
          <button className="btn" onClick={() => { setServer("Checking…");
            api<{ model: boolean }>("/api/health").then((h) => setServer(`Connected. Sign model ${h.model ? "installed" : "not installed"}.`))
              .catch(() => setServer("Cannot reach that server.")); }}>Test connection</button>
          {server && <p role="status">{server}</p>}
        </div>
        <div className="panel stack">
          <h2>Your data</h2>
          <p>Removes saved history and returns settings to their defaults. Your phrases stay.</p>
          <button className="btn danger" onClick={() => { setHistory([]); set(defaults.settings); }}>Reset settings and delete history</button>
        </div>
      </div>
    </>
  );
}
