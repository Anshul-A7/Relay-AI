"use client";
import { ArrowRight, Ear, Hand, MessagesSquare, Mic, Square, Video, Volume2 } from "lucide-react";
import { motion } from "motion/react";
import Link from "next/link";
import { useEffect, useState } from "react";

import Magnet from "@/components/bits/Magnet";
import SpotlightCard from "@/components/bits/SpotlightCard";
import Story from "@/components/Story";
import { Wave } from "@/components/ui";
import { speak, useSpeaking } from "@/lib/speech";
import { api } from "@/lib/store";
import { useMic } from "@/lib/use-mic";

const SAY = ["Nice to meet you.", "Can you write that down?", "Thank you."];
const FEATURES = [
  { icon: Hand, title: "Interpret", text: "Live tracking of both hands, face and posture, with a transcript you can correct." },
  { icon: Ear, title: "Listen", text: "Their speech, captioned large, with a mic you can see working." },
  { icon: MessagesSquare, title: "Phrases", text: "Everyday sentences, said in one tap." },
  { icon: Video, title: "Teach Relay", text: "Record your own signs and their meaning." },
];
const inView = { initial: { opacity: 0, y: 40 }, whileInView: { opacity: 1, y: 0 }, viewport: { once: true, margin: "-80px" },
  transition: { type: "spring" as const, bounce: 0.2, duration: 0.8 } };

export default function Landing() {
  const speaking = useSpeaking();
  const mic = useMic();
  const [model, setModel] = useState<boolean | null>(null);
  useEffect(() => { api<{ model: boolean }>("/api/health").then((h) => setModel(h.model)).catch(() => setModel(null)); }, []);

  return (
    <>
      <Story />
      <section className="band">
        <motion.h2 className="display" {...inView}>Try it before you sign up.</motion.h2>
        <div className="try">
          <motion.div className="card" {...inView}>
            <h3>Tap, and hear it</h3>
            {SAY.map((p) => (
              <button key={p} className="say" onClick={() => speak(p)}><span>{p}</span>{speaking === p ? <Wave /> : <Volume2 size={18} aria-hidden="true" />}</button>
            ))}
          </motion.div>
          <motion.div className="card mic-demo" {...inView}>
            <h3>See your mic</h3>
            <button className={`mic small ${mic.status === "on" ? "on" : ""}`} aria-label={mic.status === "on" ? "Stop microphone" : "Test microphone"}
              onClick={() => (mic.status === "on" ? mic.stop() : void mic.start())}>
              {mic.status === "on" ? <Square size={24} /> : <Mic size={30} />}
            </button>
            <canvas ref={mic.canvasRef} width={360} height={60} className="scope wide" role="img" aria-label="Microphone level" />
            <p className="muted" role="status">{{ off: "Tap the mic", asking: "Allow the microphone", on: "Say something", blocked: "Blocked in the address bar", missing: "No mic found" }[mic.status]}</p>
          </motion.div>
        </div>
      </section>
      <section className="band">
        <div className="features">
          {FEATURES.map(({ icon: Icon, title, text }, i) => (
            <motion.div key={title} {...inView} transition={{ ...inView.transition, delay: i * 0.08 }}>
              <SpotlightCard theme="light" spotlightColor="#c2603b" intensity={0.3}>
                <Icon size={28} aria-hidden="true" /><h3>{title}</h3><p>{text}</p>
              </SpotlightCard>
            </motion.div>
          ))}
        </div>
      </section>
      <motion.section className="closing" {...inView}>
        <h2 className="display">Say it your way.</h2>
        <Magnet padding={60} magnetStrength={4}>
          <Link href="/dashboard/" className="btn clay big">Open Relay<ArrowRight size={19} aria-hidden="true" /></Link>
        </Magnet>
        {model === false && <p className="muted">This server has no sign model yet. Captions, phrases and tracking work; translation doesn’t.</p>}
      </motion.section>
    </>
  );
}
