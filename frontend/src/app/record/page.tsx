"use client";
import { Circle, Square, Trash2, Upload } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { PageHead } from "@/components/Shell";
import { api, read } from "@/lib/store";

type Item = { id: string; text: string; signer: string };

export default function Record() {
  const video = useRef<HTMLVideoElement>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const [consent, setConsent] = useState(false);
  const [text, setText] = useState("");
  const [signer, setSigner] = useState("");
  const [gloss, setGloss] = useState("");
  const [clip, setClip] = useState<Blob | null>(null);
  const [recording, setRecording] = useState(false);
  const [items, setItems] = useState<Item[]>([]);
  const [message, setMessage] = useState("");

  const release = useCallback(() => {
    const stream = video.current?.srcObject;
    if (stream instanceof MediaStream) stream.getTracks().forEach((t) => t.stop());
    if (video.current) video.current.srcObject = null;
  }, []);
  const refresh = useCallback(() => { api<Item[]>("/api/recordings").then(setItems).catch((e: Error) => setMessage(e.message)); }, []);
  useEffect(() => { refresh(); return () => { if (recorder.current?.state === "recording") recorder.current.stop(); release(); }; }, [refresh, release]);

  const begin = async () => {
    try {
      const { camera } = read("settings");
      const stream = await navigator.mediaDevices.getUserMedia({ video: camera ? { deviceId: { exact: camera } } : { width: 640, height: 480 } });
      if (!video.current) return stream.getTracks().forEach((t) => t.stop());
      video.current.srcObject = stream;
      await video.current.play();
      const chunks: Blob[] = [];
      const r = new MediaRecorder(stream);
      r.ondataavailable = (e) => chunks.push(e.data);
      r.onstop = () => { setClip(new Blob(chunks, { type: r.mimeType })); setRecording(false); release(); };
      recorder.current = r;
      r.start();
      window.setTimeout(() => { if (r.state === "recording") r.stop(); }, 12_000);
      setClip(null); setRecording(true); setMessage("");
    } catch { setMessage("Camera could not start. Check permission."); }
  };

  const save = async () => {
    if (!clip) return;
    const query = new URLSearchParams({ consent: "true", text, signer, gloss });
    try {
      await api(`/api/recordings?${query}`, { method: "POST", body: clip, headers: { "content-type": "video/webm" } });
      setClip(null); setText(""); setGloss(""); setMessage("Saved."); refresh();
    } catch (e) { setMessage((e as Error).message); }
  };

  return (
    <>
      <PageHead title="Record training clips">Build your own sentence data. Clips are stored on the interpreter server.</PageHead>
      {message && <p className="note" role="status">{message}</p>}
      <div className="two">
        <div className="stack">
          <div className="stage"><div className="screen">
            <video ref={video} muted playsInline aria-label="Recording preview" />
            {!recording && <div className="idle"><p>{clip ? "Clip ready to save." : "Up to 12 seconds per clip."}</p></div>}
          </div></div>
          <div className="row">
            {recording ? <button className="btn danger" onClick={() => recorder.current?.stop()}><Square size={18} />Stop recording</button>
              : <button className="btn primary" disabled={!consent} onClick={() => void begin()}><Circle size={18} />Record</button>}
            <button className="btn" disabled={!clip || !consent || !text.trim() || !signer.trim()} onClick={() => void save()}><Upload size={18} />Save clip</button>
          </div>
        </div>
        <div className="panel stack">
          <label className="check"><input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
            <span>I am an adult, this video shows me, and I agree to it being stored and used to train a research model. I can delete it here.</span></label>
          <label className="field">English meaning<input value={text} maxLength={500} onChange={(e) => setText(e.target.value)} placeholder="Where is the hospital?" /></label>
          <label className="field">Signer code <small>Same code every time you record, never your name.</small>
            <input value={signer} maxLength={40} onChange={(e) => setSigner(e.target.value)} placeholder="s01" /></label>
          <label className="field">Signs in order, optional <small>Space separated, if you know them.</small>
            <input value={gloss} maxLength={500} onChange={(e) => setGloss(e.target.value)} placeholder="hospital where" /></label>
        </div>
      </div>
      <section className="panel scroll">
        <h2>Saved clips: {items.length}</h2>
        <table className="table"><tbody>{items.map((i) => (
          <tr key={i.id}><td>{i.text}</td><td>{i.signer}</td><td><button className="btn small danger" aria-label={`Delete ${i.text}`}
            onClick={() => void api(`/api/recordings/${i.id}`, { method: "DELETE" }).then(refresh)}><Trash2 size={16} /></button></td></tr>
        ))}</tbody></table>
      </section>
    </>
  );
}
