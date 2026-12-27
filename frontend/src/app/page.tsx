"use client";
import { ArrowRight, Ear, Hand, MessagesSquare, Video } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import Link from "next/link";
import { useEffect, useState } from "react";

import Magnet from "@/components/bits/Magnet";
import SplitText from "@/components/bits/SplitText";
import SpotlightCard from "@/components/bits/SpotlightCard";
import LivingHands from "@/components/LivingHands";
import { api } from "@/lib/store";

const SAID = ["Nice to meet you.", "Thank you.", "Good morning.", "Where is the library?", "See you soon."];
const DOORS = [
  { href: "/listen/", icon: Ear, title: "Listen", text: "Read what they say, in large type." },
  { href: "/phrases/", icon: MessagesSquare, title: "Phrases", text: "Say the everyday things in one tap." },
  { href: "/record/", icon: Video, title: "Teach Relay", text: "Record your own signs." },
];

export default function Home() {
  const [pose, setPose] = useState(0);
  const [model, setModel] = useState<boolean | null>(null);
  useEffect(() => { api<{ model: boolean }>("/api/health").then((h) => setModel(h.model)).catch(() => setModel(null)); }, []);

  return (
    <>
      <div className="hero">
        <div>
          <SplitText tag="h1" text="Your hands, heard." splitType="words" trigger="load" textAlign="left" delay={110} duration={0.9} effect="rise" />
          <p className="lead">Sign to your camera. Relay turns Indian Sign Language into English and says it aloud.</p>
          <div className="row">
            <Magnet padding={50} magnetStrength={5}>
              <Link href="/interpret/" className="btn clay big"><Hand size={20} aria-hidden="true" />Start signing</Link>
            </Magnet>
            <Link href="/phrases/" className="btn big">Just speak<ArrowRight size={18} aria-hidden="true" /></Link>
          </div>
          {model !== null && (
            <p className={`status ${model ? "good" : "warn"}`}>{model ? "Ready to translate" : "Tracking works. Translation needs a model."}</p>
          )}
        </div>
        <figure className="living" style={{ margin: 0 }} aria-label="Illustration of two moving hands turning into words">
          <small>Illustration</small>
          <LivingHands onPose={setPose} />
          <div className="said" aria-hidden="true">
            <AnimatePresence mode="wait">
              <motion.span key={pose} initial={{ opacity: 0, y: 14, filter: "blur(6px)" }} animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
                exit={{ opacity: 0, y: -14, filter: "blur(6px)" }} transition={{ duration: 0.35 }}>{SAID[pose % SAID.length]}</motion.span>
            </AnimatePresence>
          </div>
        </figure>
      </div>
      <div className="trio">
        {DOORS.map(({ href, icon: Icon, title, text }) => (
          <Link key={href} href={href}>
            <SpotlightCard theme="light" spotlightColor="#c2603b" intensity={0.3}>
              <Icon size={26} aria-hidden="true" /><h3>{title}</h3><p>{text}</p>
            </SpotlightCard>
          </Link>
        ))}
      </div>
    </>
  );
}
