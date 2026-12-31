"use client";
/** Relay Dashboard: username greeting, 3 primary workspace launchers, live Model & Recordings status, Recent history. */
import { ArrowRight, Ear, Hand, Layers, MessagesSquare, Video, Volume2 } from "lucide-react";
import { motion } from "motion/react";
import Link from "next/link";
import { useEffect, useState } from "react";

import { useAuth } from "@/lib/auth";
import { speak } from "@/lib/speech";
import { api, useStored } from "@/lib/store";

type ModelInfo = { installed: boolean; name?: string; version?: string; labels?: string[]; device?: string; reason?: string };
type RecordingItem = { id: string; text: string; signer: string; gloss: string[] | null };
type SignsInfo = { demoSigns: string[]; clips: Record<string, unknown[]> };

const rise = (i: number) => ({
  initial: { opacity: 0, y: 18 },
  animate: { opacity: 1, y: 0 },
  transition: { delay: i * 0.06, type: "spring" as const, bounce: 0.2 },
});

export default function Dashboard() {
  const { user } = useAuth();
  const [phrases] = useStored("phrases");
  const [history] = useStored("history");
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [recordings, setRecordings] = useState<RecordingItem[] | null>(null);
  const [signs, setSigns] = useState<SignsInfo | null>(null);

  useEffect(() => {
    api<ModelInfo>("/api/model").then(setModel).catch(() => setModel(null));
    api<SignsInfo>("/api/signs").then(setSigns).catch(() => setSigns(null));
    api<RecordingItem[]>("/api/recordings").then(setRecordings).catch(() => setRecordings(null));
  }, []);

  const meta = (user?.user_metadata ?? {}) as Record<string, unknown>;
  const displayName =
    (typeof meta.full_name === "string" && meta.full_name.trim()) ||
    (typeof meta.name === "string" && meta.name.trim()) ||
    user?.email?.split("@")[0] ||
    "";

  const clipCount = signs ? Object.keys(signs.clips).length : 0;

  return (
    <>
      <div className="head">
        <div>
          <h1>{displayName ? `Hello, ${displayName}.` : "Hello."}</h1>
          <p>What would you like to do?</p>
        </div>
      </div>

      <div className="launch">
        {[
          { href: "/interpret/", icon: Hand, title: "Start signing", text: "Camera to English text.", main: true },
          { href: "/listen/", icon: Ear, title: "Listen", text: "Live captions from speech." },
          {
            href: "/phrases/",
            icon: MessagesSquare,
            title: "Phrases",
            text: `${phrases.length} saved · text & speech to sign.`,
          },
        ].map(({ href, icon: Icon, title, text, main }, i) => (
          <motion.div key={href} {...rise(i)} whileHover={{ y: -4 }}>
            <Link href={href} className={`launch-card ${main ? "main" : ""}`}>
              <Icon size={30} aria-hidden="true" />
              <h2>{title}</h2>
              <p>{text}</p>
              <ArrowRight size={20} className="go" aria-hidden="true" />
            </Link>
          </motion.div>
        ))}
      </div>

      <div className="dash">
        <motion.section className="card" {...rise(3)}>
          <div className="ss-section-head" style={{ marginBottom: 8 }}>
            <h2 style={{ margin: 0 }}>Model &amp; Recordings</h2>
            <Link href="/record/" className="btn small">
              <Video size={14} aria-hidden="true" />
              Teach Relay
            </Link>
          </div>

          <div className="detail-row">
            <span className="row" style={{ gap: 8 }}>
              <Layers size={16} aria-hidden="true" />
              Sign model
            </span>
            {model === null ? (
              <span className="status">Loading</span>
            ) : model.installed ? (
              <Link href="/model/" className="status good" style={{ textDecoration: "none" }}>
                {model.name} ({model.labels?.length ?? 0} signs · {model.device})
              </Link>
            ) : (
              <Link href="/model/" className="status warn" style={{ textDecoration: "none" }}>
                Not trained yet
              </Link>
            )}
          </div>

          <div className="detail-row">
            <span className="row" style={{ gap: 8 }}>
              <Video size={16} aria-hidden="true" />
              Your recordings
            </span>
            <strong>{recordings === null ? "—" : recordings.length}</strong>
          </div>

          <div className="detail-row">
            <span className="row" style={{ gap: 8 }}>
              <Hand size={16} aria-hidden="true" />
              Sign clips ready
            </span>
            <strong>
              {signs === null ? "—" : `${clipCount} / ${signs.demoSigns.length}`}
            </strong>
          </div>

          {recordings && recordings.length > 0 && (
            <div style={{ marginTop: 12 }}>
              {[...recordings].reverse().slice(0, 3).map((rec) => (
                <div className="recent" key={rec.id} style={{ fontSize: 16 }}>
                  <span>{rec.text}</span>
                  <small className="muted">{rec.signer}</small>
                </div>
              ))}
            </div>
          )}

          {recordings && recordings.length === 0 && (
            <p className="muted" style={{ fontSize: 14, marginTop: 14 }}>
              No clips recorded on your account yet. Open <Link href="/record/">Teach Relay</Link> to record your signs for training and playback.
            </p>
          )}
        </motion.section>

        <motion.section className="card" {...rise(4)}>
          <h2>Recent</h2>
          {history.length === 0 && (
            <p className="muted">
              Turn on saving in <Link href="/history/">History</Link> to see conversations here.
            </p>
          )}
          {[...history].reverse().slice(0, 5).map((h, i) => (
            <div className="recent" key={`${h.at}-${i}`}>
              <p>{h.text}</p>
              <button className="icon" aria-label={`Say again: ${h.text}`} onClick={() => speak(h.text)}>
                <Volume2 size={16} />
              </button>
            </div>
          ))}
        </motion.section>
      </div>
    </>
  );
}
