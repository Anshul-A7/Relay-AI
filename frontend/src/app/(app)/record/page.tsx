"use client";
import { HelpCircle, Trash2, Upload } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";

import { PageHead, Switch } from "@/components/ui";
import { deleteCloudRecording, listCloudRecordings, uploadCloudRecording, type CloudRecording } from "@/lib/cloud";
import { api, read } from "@/lib/store";

type Item = { id: string; text: string; signer: string; storagePath?: string; source?: "cloud" | "local" };

function HelpTip({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  return (
    <span
      style={{ position: "relative", display: "inline-flex", alignItems: "center", marginLeft: 6, verticalAlign: "middle" }}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        aria-label={text}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onClick={(e) => { e.preventDefault(); setOpen((v) => !v); }}
        style={{
          border: "none", background: "transparent", padding: 0, cursor: "help",
          display: "inline-flex", color: "var(--muted, #6b655e)", lineHeight: 1,
        }}
      >
        <HelpCircle size={15} />
      </button>
      {open && (
        <span
          role="tooltip"
          style={{
            position: "absolute", bottom: "calc(100% + 8px)", left: "50%", transform: "translateX(-50%)",
            width: 240, padding: "9px 11px", borderRadius: 10,
            background: "#161513", color: "#faf7f2", fontSize: 12.5, fontWeight: 400, lineHeight: 1.45,
            boxShadow: "0 10px 28px rgba(0,0,0,0.18)", zIndex: 30, pointerEvents: "none",
          }}
        >
          {text}
        </span>
      )}
    </span>
  );
}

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
  const refresh = useCallback(() => {
    void Promise.all([
      api<Item[]>("/api/recordings").catch(() => null),
      listCloudRecordings(),
    ]).then(([localItems, cloudItems]) => {
      const merged: Item[] = [];
      const seen = new Set<string>();
      for (const c of (cloudItems ?? []) as CloudRecording[]) {
        merged.push({ id: c.id, text: c.text, signer: c.signer, storagePath: c.storagePath, source: "cloud" });
        seen.add(c.id);
      }
      for (const l of localItems ?? []) {
        if (!seen.has(l.id)) merged.push({ ...l, source: "local" });
      }
      setItems(merged);
    });
  }, []);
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
    const [localOk, cloudSaved] = await Promise.all([
      api(`/api/recordings?${query}`, { method: "POST", body: clip, headers: { "content-type": "video/webm" } })
        .then(() => true)
        .catch(() => false),
      uploadCloudRecording(clip, text, signer, gloss),
    ]);
    if (localOk || cloudSaved) {
      setClip(null); setText(""); setGloss("");
      setMessage(cloudSaved && localOk ? "Saved locally and to your account." : cloudSaved ? "Saved to your account." : "Saved locally.");
      refresh();
    } else {
      setMessage("Could not save clip right now. Check connection or Supabase schema setup.");
    }
  };

  return (
    <>
      <PageHead title="Teach Relay" note="Record a sentence, then tell Relay what it means." />
      {message && <p className="notice" role="status" style={{ marginBottom: 16 }}>{message}</p>}
      <div className="split">
        <div style={{ display: "grid", gap: 16, justifyItems: "center" }}>
          <div className="stage" style={{ width: "100%" }}>
            <video ref={video} muted playsInline aria-label="Recording preview" />
            {!recording && <div className="idle"><h2>{clip ? "Got it." : "Your turn."}</h2><p className="muted">{clip ? "Add the meaning, then save." : "Up to 12 seconds."}</p></div>}
            {recording && <motion.div className="progress" initial={{ width: 0 }} animate={{ width: "100%" }} transition={{ duration: 12, ease: "linear" }} />}
          </div>
          <button className={`shutter ${recording ? "on" : ""}`} disabled={!consent} aria-label={recording ? "Stop recording" : "Record"}
            onClick={() => (recording ? recorder.current?.stop() : void begin())}><i /></button>
        </div>
        <div className="card" style={{ display: "grid", gap: 18 }}>
          <Switch label="I’m an adult, this is me, and Relay may store this clip and train on it." checked={consent} onChange={setConsent} />
          <label className="field">
            <span>
              English meaning
              <HelpTip text="Write the plain English word or sentence you signed — for example: 'Hello' or 'I am a university student.'" />
            </span>
            <input value={text} maxLength={500} onChange={(e) => setText(e.target.value)} placeholder="Where is the hospital?" />
          </label>
          <label className="field">
            <span>
              Signer code
              <HelpTip text="A short anonymous ID for the person on camera (use s01 for yourself, s02 for a friend). Do not type your real name — it keeps your clips private and tracks accuracy per person." />
            </span>
            <input value={signer} maxLength={40} onChange={(e) => setSigner(e.target.value)} placeholder="s01, not your name" />
          </label>
          <label className="field">
            <span>
              Sign name
              <HelpTip text="The exact lowercase label from the vocabulary (for example: 'i', 'hello', 'thank you', 'university'). If you signed multiple words in one clip, separate them with commas." />
            </span>
            <input value={gloss} maxLength={500} onChange={(e) => setGloss(e.target.value)} placeholder="thank you" />
          </label>
          <button className="btn primary" disabled={!clip || !consent || !text.trim() || !signer.trim()} onClick={() => void save()}><Upload size={17} />Save clip</button>
        </div>
      </div>
      <section style={{ marginTop: 40 }}>
        <h2>Saved clips: {items.length}</h2>
        <AnimatePresence>
          {items.map((i) => (
            <motion.div key={i.id} className="entry" layout initial={{ opacity: 0, x: -14 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: 30 }}>
              <time>{i.signer}</time><p>{i.text}</p>
              <button className="icon" aria-label={`Delete ${i.text}`} onClick={() => {
                const tasks: Promise<unknown>[] = [];
                if (i.source === "cloud") tasks.push(deleteCloudRecording(i.id, i.storagePath));
                else tasks.push(api(`/api/recordings/${i.id}`, { method: "DELETE" }).catch(() => null));
                void Promise.all(tasks).then(refresh);
              }}><Trash2 size={17} /></button>
            </motion.div>
          ))}
        </AnimatePresence>
      </section>
    </>
  );
}
