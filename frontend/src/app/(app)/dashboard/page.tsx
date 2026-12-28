"use client";
import { ArrowRight, Camera, Ear, Hand, MessagesSquare, Mic, Server, Sparkles, Volume2 } from "lucide-react";
import { motion } from "motion/react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import { useAuth } from "@/lib/auth";
import { speak } from "@/lib/speech";
import { api, useStored } from "@/lib/store";
import { useMic } from "@/lib/use-mic";

type Health = { perception: boolean; model: boolean; recording: boolean };
const rise = (i: number) => ({ initial: { opacity: 0, y: 18 }, animate: { opacity: 1, y: 0 }, transition: { delay: i * 0.06, type: "spring" as const, bounce: 0.25 } });

function Check({ icon: Icon, name, state, good, action, onAction, children }: {
  icon: typeof Mic; name: string; state: string; good: boolean | null; action?: string; onAction?: () => void; children?: React.ReactNode;
}) {
  return (
    <div className="check">
      <Icon size={20} aria-hidden="true" />
      <div><h3>{name}</h3><p className={`status ${good === null ? "" : good ? "good" : "warn"}`}>{state}</p></div>
      {action && <button className="btn small" onClick={onAction}>{action}</button>}
      {children}
    </div>
  );
}

export default function Dashboard() {
  const { user } = useAuth();
  const [phrases] = useStored("phrases");
  const [history] = useStored("history");
  const [health, setHealth] = useState<Health | null | undefined>(undefined);
  const [camera, setCamera] = useState<"idle" | "on" | "ok" | "failed">("idle");
  const [voice, setVoice] = useState<boolean | null>(null);
  const video = useRef<HTMLVideoElement>(null);
  const mic = useMic();

  useEffect(() => { api<Health>("/api/health").then(setHealth).catch(() => setHealth(null)); }, []);
  const stopCamera = () => {
    const stream = video.current?.srcObject;
    if (stream instanceof MediaStream) stream.getTracks().forEach((t) => t.stop());
    if (video.current) video.current.srcObject = null;
  };
  useEffect(() => stopCamera, []);

  const testCamera = async () => {
    if (camera === "on") { stopCamera(); return setCamera("ok"); }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      if (!video.current) return stream.getTracks().forEach((t) => t.stop());
      video.current.srcObject = stream;
      await video.current.play();
      setCamera("on");
    } catch { setCamera("failed"); }
  };

  const name = user?.email?.split("@")[0];
  return (
    <>
      <div className="head"><div><h1>{name ? `Hello, ${name}.` : "Hello."}</h1><p>What would you like to do?</p></div></div>
      <div className="launch">
        {[
          { href: "/interpret/", icon: Hand, title: "Start signing", text: "Camera to text and speech.", main: true },
          { href: "/listen/", icon: Ear, title: "Listen", text: "Caption what they say." },
          { href: "/phrases/", icon: MessagesSquare, title: "Phrases", text: `${phrases.length} ready to say.` },
        ].map(({ href, icon: Icon, title, text, main }, i) => (
          <motion.div key={href} {...rise(i)} whileHover={{ y: -4 }}>
            <Link href={href} className={`launch-card ${main ? "main" : ""}`}>
              <Icon size={30} aria-hidden="true" /><h2>{title}</h2><p>{text}</p><ArrowRight size={20} className="go" aria-hidden="true" />
            </Link>
          </motion.div>
        ))}
      </div>
      <div className="dash">
        <motion.section className="card" {...rise(3)}>
          <h2>System check</h2>
          <Check icon={Server} name="Server" good={health === undefined ? null : health !== null}
            state={health === undefined ? "Checking" : health ? "Connected" : "Not reachable"} />
          <Check icon={Camera} name="Camera" good={camera === "idle" ? null : camera !== "failed"}
            state={{ idle: "Not tested", on: "Showing", ok: "Works", failed: "Blocked or missing" }[camera]}
            action={camera === "on" ? "Stop" : "Test"} onAction={() => void testCamera()}>
            <video ref={video} muted playsInline className={camera === "on" ? "preview" : "sr"} aria-label="Camera test" />
          </Check>
          <Check icon={Mic} name="Microphone" good={mic.status === "off" || mic.status === "asking" ? null : mic.status === "on"}
            state={{ off: "Not tested", asking: "Waiting for permission", on: mic.level > 0.08 ? "Hearing you" : "Say something", blocked: "Blocked", missing: "Not found" }[mic.status]}
            action={mic.status === "on" ? "Stop" : "Test"} onAction={() => (mic.status === "on" ? mic.stop() : void mic.start())}>
            <canvas ref={mic.canvasRef} width={320} height={44} className={`scope ${mic.status === "on" ? "" : "sr"}`} aria-hidden="true" />
          </Check>
          <Check icon={Volume2} name="Voice" good={voice} state={voice === null ? "Not tested" : voice ? "Played a sample" : "No speech in this browser"}
            action="Test" onAction={() => setVoice(speak("Relay is ready."))} />
          <Check icon={Sparkles} name="Sign model" good={health ? health.model : null}
            state={health ? (health.model ? "Installed" : "Not yet. Signs aren’t translated") : "Unknown"} />
        </motion.section>
        <motion.section className="card" {...rise(4)}>
          <h2>Recent</h2>
          {history.length === 0 && <p className="muted">Turn on saving in <Link href="/history/">History</Link> to see conversations here.</p>}
          {[...history].reverse().slice(0, 5).map((h, i) => (
            <div className="recent" key={`${h.at}-${i}`}><p>{h.text}</p>
              <button className="icon" aria-label={`Say again: ${h.text}`} onClick={() => speak(h.text)}><Volume2 size={16} /></button></div>
          ))}
        </motion.section>
      </div>
    </>
  );
}
