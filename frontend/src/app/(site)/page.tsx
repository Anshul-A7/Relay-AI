"use client";
/** Relay landing page: asymmetric editorial hero, GSAP pipeline scroll, vetted real photography, honest scope. */
import { Activity, ArrowDown, ArrowRight, ArrowUp, Cpu, Hand, Layers, ShieldCheck, Video } from "lucide-react";
import { AnimatePresence, motion, useScroll, useSpring, useTransform } from "motion/react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";

import Magnet from "@/components/bits/Magnet";
import SpotlightCard from "@/components/bits/SpotlightCard";
import Story from "@/components/Story";
import { useAuth } from "@/lib/auth";
import { api } from "@/lib/store";

type HealthState = { ok: boolean; model: boolean; perception: boolean } | null;
type LiveModel = { installed: boolean; metrics?: Record<string, Record<string, number>>; labels?: string[]; threshold?: number } | null;

const PRESETS = [
  { name: "tiny", mode: "RGB + KP", dim: "64 / 4h / 2L", params: "1.25M", note: "Pipeline verification" },
  { name: "lite", mode: "KP only", dim: "256 / 4h / 6L", params: "10.4M", note: "Compact landmark model", active: true },
  { name: "base", mode: "RGB + KP", dim: "384 / 6h / 8L", params: "65.8M", note: "Full multi-cue (2+1)D CNN" },
  { name: "large", mode: "RGB + KP", dim: "768 / 12h / 14L", params: "346M", note: "High-capacity research" },
] as const;

const heroContainer = {
  hidden: { opacity: 0 },
  show: { opacity: 1, transition: { staggerChildren: 0.05, delayChildren: 0.02 } },
};

const heroItem = {
  hidden: { opacity: 0, y: 16 },
  show: { opacity: 1, y: 0, transition: { type: "spring" as const, stiffness: 320, damping: 28 } },
};

const reveal = {
  initial: { opacity: 0, y: 32 },
  whileInView: { opacity: 1, y: 0 },
  viewport: { once: true, margin: "-60px" },
  transition: { type: "spring" as const, stiffness: 230, damping: 26 },
};

export default function Landing() {
  const router = useRouter();
  const { status } = useAuth();
  const [health, setHealth] = useState<HealthState>(null);
  const [modelInfo, setModelInfo] = useState<LiveModel>(null);
  const [showTop, setShowTop] = useState(false);

  const heroRef = useRef<HTMLElement>(null);
  const { scrollYProgress, scrollY } = useScroll();
  const smoothProgress = useSpring(scrollYProgress, { stiffness: 180, damping: 28, restDelta: 0.001 });
  const { scrollYProgress: heroProgress } = useScroll({ target: heroRef, offset: ["start start", "end start"] });
  const heroPhotoY = useTransform(heroProgress, [0, 1], [0, 42]);
  const heroFloatY = useTransform(heroProgress, [0, 1], [0, -24]);

  // Returning signed-in users go straight to their workspace until they explicitly sign out.
  useEffect(() => {
    if (status === "in") router.replace("/dashboard/");
  }, [status, router]);

  useEffect(() => {
    api<{ status: string; model: boolean; perception: boolean }>("/api/health")
      .then((h) => setHealth({ ok: h.status === "ok", model: h.model, perception: h.perception }))
      .catch(() => setHealth(null));
    api<{ installed: boolean; metrics?: Record<string, Record<string, number>>; labels?: string[]; threshold?: number }>("/api/model")
      .then((m) => setModelInfo(m))
      .catch(() => setModelInfo(null));
  }, []);

  useEffect(() => scrollY.on("change", (v) => setShowTop(v > 420)), [scrollY]);

  if (status === "in") return <div className="boot" role="status">Opening Relay</div>;

  // Logged-out users must authenticate before entering workspace routes.
  const gate = (target: string) => `/login/?next=${encodeURIComponent(target)}`;
  const liveTop1 = modelInfo?.installed
    ? (modelInfo.metrics?.test?.isolated_top1 ?? modelInfo.metrics?.val?.isolated_top1 ?? null)
    : null;
  const liveTop5 = modelInfo?.installed
    ? (modelInfo.metrics?.test?.isolated_top5 ?? modelInfo.metrics?.val?.isolated_top5 ?? null)
    : null;

  const statusTone = health?.model ? "good" : health?.ok ? "warn" : "";
  const statusText = health?.model
    ? "System online · sign model ready"
    : health?.ok
      ? "System online · tracking ready · model pending training"
      : "Status unavailable · preview mode";

  return (
    <div className="landing-page">
      <motion.div className="scroll-progress" style={{ scaleX: smoothProgress }} aria-hidden="true" />
      <AnimatePresence>
        {showTop && (
          <motion.button
            type="button"
            className="move-top"
            aria-label="Back to top"
            initial={{ opacity: 0, y: 18, scale: 0.85 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 18, scale: 0.85 }}
            onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}
          >
            <ArrowUp size={18} aria-hidden="true" />
          </motion.button>
        )}
      </AnimatePresence>

      {/* HERO — Asymmetric Editorial Split with Vetted Real Photography */}
      <section ref={heroRef} className="hero-shell">
        <div className="hero-grid-bg" aria-hidden="true" />
        <div className="hero-inner">
          <motion.div className="hero-copy" variants={heroContainer} initial="hidden" animate="show">
            <motion.div variants={heroItem} className={`status hero-status ${statusTone}`} role="status">
              {statusText}
            </motion.div>

            <motion.h1 variants={heroItem} className="hero-title">
              Relay, built<br />
              <span className="hero-accent">for signers.</span>
            </motion.h1>

            <motion.blockquote variants={heroItem} className="hero-quote">
              “Every handshape carries meaning. Every pause shapes the sentence. Relay reads Indian Sign
              Language the way it is actually signed—hands, posture, and expression together.”
            </motion.blockquote>

            <motion.div variants={heroItem} className="row hero-cta">
              <Magnet padding={40} magnetStrength={4}>
                <Link href={gate("/interpret/")} className="btn clay big">
                  <Hand size={19} aria-hidden="true" />
                  Start signing
                </Link>
              </Magnet>
              <a href="#how-it-works" className="btn big">
                How it works
                <ArrowDown size={17} aria-hidden="true" />
              </a>
            </motion.div>

            <motion.p variants={heroItem} className="hero-footnote">
              Privacy-first ISL recognition powered by landmark geometry. Dedicated voice API coming next.
            </motion.p>
          </motion.div>

          {/* Editorial photography frame + crisp floating spec ribbon */}
          <motion.div
            className="hero-media"
            initial={{ opacity: 0, y: 28, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            transition={{ type: "spring", stiffness: 190, damping: 24, delay: 0.14 }}
          >
            <div className="hero-photo-frame" style={{ overflow: "hidden" }}>
              <motion.img
                src="/images/signing-interpreter.jpg"
                alt="Smiling young Indian woman raising both hands in a clear sign-language gesture inside a warm sunlit studio."
                width={1280}
                height={853}
                className="hero-photo"
                style={{ y: heroPhotoY, scale: 1.06 }}
              />
              <div className="hero-photo-scrim" aria-hidden="true" />
              <div className="hero-photo-caption">
                <span className="cap-kicker">Schema isl-mc-v1 · PROTOCOL v1</span>
                <strong>Both hands, posture &amp; face read together.</strong>
              </div>
            </div>

            <motion.div
              className="hero-float-card"
              style={{ y: heroFloatY }}
              initial={{ opacity: 0, y: 18 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.42, type: "spring", stiffness: 220, damping: 24 }}
            >
              <div className="hf-item">
                <span>Landmarks</span>
                <strong>81 × 4</strong>
              </div>
              <i className="hf-sep" aria-hidden="true" />
              <div className="hf-item">
                <span>Model (lite)</span>
                <strong>10.4M</strong>
              </div>
              <i className="hf-sep" aria-hidden="true" />
              <div className="hf-item">
                <span>Dataset</span>
                <strong>263 signs</strong>
              </div>
            </motion.div>
          </motion.div>
        </div>
      </section>

      {/* GSAP SCROLL-LINKED PIPELINE */}
      <div id="how-it-works">
        <Story />
      </div>

      {/* EDITORIAL PHOTO BAND — Camera Capture & Model Focus */}
      <section className="band editorial-band" aria-labelledby="capture-heading">
        <motion.div {...reveal} className="editorial-card">
          <div className="editorial-photo-wrap">
            <img
              src="/images/studio-laptop.jpg"
              alt="Minimalist desk setup in natural daylight representing Relay webcam capture and signing sessions."
              width={1280}
              height={853}
              className="editorial-photo"
              loading="lazy"
            />
          </div>
          <div className="editorial-copy">
            <p className="eyebrow-tag">Built for Real Hardware</p>
            <h2 id="capture-heading" className="display left small-display">
              One webcam.<br />Built for everyday use.
            </h2>
            <p className="muted">
              Record consented takes directly from your browser in <strong>Teach Relay</strong>. Every video is
              processed with the exact same MediaPipe Holistic feature pipeline used during live recognition,
              so training and inference never drift apart.
            </p>
            <ul className="editorial-list">
              <li><ShieldCheck size={16} aria-hidden="true" /><span>SHA-256 weight verification at startup</span></li>
              <li><ShieldCheck size={16} aria-hidden="true" /><span>Validation-only confidence threshold (FA target ≤ 0.05)</span></li>
              <li><ShieldCheck size={16} aria-hidden="true" /><span>Custom recordings weighted 3× during demo fine-tuning</span></li>
            </ul>
            <div className="row" style={{ marginTop: 8 }}>
              <Link href={gate("/record/")} className="btn primary">
                <Video size={16} aria-hidden="true" />
                Open Teach Relay
              </Link>
              <Link href="/docs/" className="btn">Read docs</Link>
            </div>
          </div>
        </motion.div>
      </section>

      {/* MODEL PRESETS & HONEST SCOPE WITH ARCHITECTURAL PHOTO */}
      <section className="band model-band" aria-labelledby="presets-heading">
        <div className="model-split">
          <motion.div {...reveal} className="model-copy">
            <p className="eyebrow-tag">Model Engineering</p>
            <h2 id="presets-heading" className="display left">
              Compact, honest,<br />and reproducible.
            </h2>
            <p className="muted model-desc">
              Relay defines four presets in one shared PyTorch architecture. Production inference runs on the{" "}
              <code>lite</code> landmark-only Conformer (10.4M parameters), enabling fast real-time recognition
              of both the 263-sign base vocabulary and the 30-sign everyday demo model using FP16 precision.
            </p>
            <div className="honesty-note">
              <Cpu size={18} aria-hidden="true" />
              <div>
                <strong>Scope transparency</strong>
                <p>
                  Isolated-sign recognition over a closed vocabulary with rule-based sentence composition—not
                  open-domain continuous translation. Voice synthesis moves to a dedicated API after model
                  training is complete.
                </p>
              </div>
            </div>
          </motion.div>

          <motion.div {...reveal} className="preset-stack">
            <div className="preset-photo-strip">
              <img
                src="/images/architecture-study.jpg"
                alt="Monochrome architectural geometry study reflecting Relay's structured multi-cue model design."
                width={1024}
                height={683}
                className="preset-banner-img"
                loading="lazy"
              />
              <div className="preset-banner-overlay">
                <span>SignModel(ModelConfig)</span>
                <strong>Random init · zero downloaded sign weights</strong>
              </div>
            </div>

            <div className="preset-card">
              <div className="preset-head">
                <span>Preset</span>
                <span>Streams</span>
                <span>Width</span>
                <span className="right">Params</span>
              </div>
              {PRESETS.map((p) => (
                <div key={p.name} className={`preset-row ${"active" in p && p.active ? "active" : ""}`}>
                  <div>
                    <strong>{p.name}</strong>
                    <small>{p.note}</small>
                  </div>
                  <span className="mono-cell">{p.mode}</span>
                  <span className="mono-cell">{p.dim}</span>
                  <strong className="mono-cell right">{p.params}</strong>
                </div>
              ))}
            </div>
          </motion.div>
        </div>
      </section>

      {/* BENCHMARKS — Real Published References + Live Relay Status */}
      <section id="benchmarks" className="band" aria-labelledby="bench-heading">
        <motion.div {...reveal} className="arch-head compact">
          <div>
            <p className="eyebrow-tag">Benchmarks &amp; Transparency</p>
            <h2 id="bench-heading" className="display left">Measured honestly.<br />Never fabricated.</h2>
          </div>
          <p className="arch-lead">
            Published ISL literature baselines alongside Relay’s live evaluation slot—populated automatically the
            moment trained weights are verified.
          </p>
        </motion.div>

        <div className="bench-grid">
          <motion.div {...reveal} className="bench-card">
            <div className="bench-head">
              <h3>Published reference baselines</h3>
              <span className="status">External literature</span>
            </div>
            <div className="bench-rows">
              <div className="bench-row">
                <div className="bench-row-top">
                  <strong>INCLUDE-50 (Isolated · 50 signs)</strong>
                  <span>94.5% top-1</span>
                </div>
                <div className="bench-track">
                  <motion.div className="bench-fill sage" initial={{ scaleX: 0 }} whileInView={{ scaleX: 0.945 }} viewport={{ once: true }} transition={{ duration: 0.9, ease: [0.22, 1, 0.36, 1] }} />
                </div>
                <small>IIT Madras &amp; AI4Bharat — pretrained video networks on official non-signer-disjoint split.</small>
              </div>
              <div className="bench-row">
                <div className="bench-row-top">
                  <strong>INCLUDE-263 (Isolated · 263 signs)</strong>
                  <span>85.6% top-1</span>
                </div>
                <div className="bench-track">
                  <motion.div className="bench-fill blue" initial={{ scaleX: 0 }} whileInView={{ scaleX: 0.856 }} viewport={{ once: true }} transition={{ duration: 0.9, delay: 0.1, ease: [0.22, 1, 0.36, 1] }} />
                </div>
                <small>Full everyday lexicon reference; studio recordings before webcam adaptation.</small>
              </div>
              <div className="bench-row">
                <div className="bench-row-top">
                  <strong>iSign (Continuous · 118k sentence clips)</strong>
                  <span>≤ 1.5 BLEU-4</span>
                </div>
                <div className="bench-track">
                  <motion.div className="bench-fill clay" initial={{ scaleX: 0 }} whileInView={{ scaleX: 0.04 }} viewport={{ once: true }} transition={{ duration: 0.9, delay: 0.2, ease: [0.22, 1, 0.36, 1] }} />
                </div>
                <small>IIT Kanpur baselines — shows why Relay prioritizes honest isolated-sign recognition + composition.</small>
              </div>
            </div>
          </motion.div>

          <motion.div {...reveal} transition={{ ...reveal.transition, delay: 0.08 }} className="bench-card featured">
            <div className="bench-head">
              <h3>Relay <span className="hero-accent">lite</span> (10.4M)</h3>
              <span className={`status ${modelInfo?.installed ? "good" : "warn"}`}>
                {modelInfo?.installed ? "Live evaluation" : "Training pending"}
              </span>
            </div>
            <div className="bench-live-stats">
              <div className="bench-stat">
                <span>Top-1 accuracy</span>
                <strong>{liveTop1 !== null ? `${(liveTop1 * 100).toFixed(1)}%` : "Pending"}</strong>
                <small>{modelInfo?.installed ? "Measured on held-out split" : "Populates after training"}</small>
              </div>
              <div className="bench-stat">
                <span>Top-5 accuracy</span>
                <strong>{liveTop5 !== null ? `${(liveTop5 * 100).toFixed(1)}%` : "Pending"}</strong>
                <small>{modelInfo?.installed ? "Measured on held-out split" : "Populates after training"}</small>
              </div>
              <div className="bench-stat">
                <span>Feature schema</span>
                <strong>81 × 4</strong>
                <small>isl-mc-v1 · 653 dims/frame</small>
              </div>
              <div className="bench-stat">
                <span>False-accept cap</span>
                <strong>≤ 5.0%</strong>
                <small>Validation-only threshold</small>
              </div>
            </div>
            {!modelInfo?.installed && (
              <div className="bench-row">
                <div className="bench-row-top">
                  <strong>Pipeline training status</strong>
                  <span>Awaiting weights</span>
                </div>
                <div className="bench-track"><div className="bench-fill pending" /></div>
                <small>
                  Real accuracy scores are never fabricated. Once training finishes and weights pass SHA-256
                  verification, measured numbers appear here and inside <Link href="/docs/#benchmarks">Docs</Link>.
                </small>
              </div>
            )}
            <Link href="/docs/#benchmarks" className="btn small" style={{ justifySelf: "start" }}>
              <Activity size={15} aria-hidden="true" />
              View benchmark details
            </Link>
          </motion.div>
        </div>
      </section>

      {/* CORE WORKSPACE ACTIONS — Focused on Model & Recognition */}
      <section className="band" aria-labelledby="workflow-heading">
        <motion.div {...reveal} className="arch-head compact">
          <div>
            <p className="eyebrow-tag">Primary Workspace</p>
            <h2 id="workflow-heading" className="display left">Focus where it counts.</h2>
          </div>
          <p className="arch-lead">
            Live tracking, consented recording for model fine-tuning, and verified model inspection.
          </p>
        </motion.div>

        <div className="workflow-grid">
          <motion.div {...reveal} transition={{ ...reveal.transition, delay: 0.04 }}>
            <SpotlightCard theme="light" spotlightColor="#b4532f" intensity={0.22}>
              <Link href={gate("/interpret/")} className="wf-card">
                <Hand size={26} aria-hidden="true" />
                <h3>Interpret</h3>
                <p>
                  Live camera session with MediaPipe Holistic skeleton overlay, framing
                  hints, pause segmentation, and honest confidence states.
                </p>
                <span className="wf-link">
                  Open interpreter <ArrowRight size={16} aria-hidden="true" />
                </span>
              </Link>
            </SpotlightCard>
          </motion.div>

          <motion.div {...reveal} transition={{ ...reveal.transition, delay: 0.1 }}>
            <SpotlightCard theme="light" spotlightColor="#3f63a8" intensity={0.22}>
              <Link href={gate("/record/")} className="wf-card">
                <Video size={26} aria-hidden="true" />
                <h3>Teach Relay</h3>
                <p>
                  Record consented webcam takes of your demo signs. Custom clips are extracted with the same
                  pipeline and weighted 3× during demo model fine-tuning.
                </p>
                <span className="wf-link">
                  Record training clips <ArrowRight size={16} aria-hidden="true" />
                </span>
              </Link>
            </SpotlightCard>
          </motion.div>

          <motion.div {...reveal} transition={{ ...reveal.transition, delay: 0.16 }}>
            <SpotlightCard theme="light" spotlightColor="#3c7453" intensity={0.22}>
              <Link href={gate("/model/")} className="wf-card">
                <Layers size={26} aria-hidden="true" />
                <h3>Model Inspector</h3>
                <p>
                  Check installed weights, SHA-256 integrity, feature schema compatibility, validation
                  threshold, and evaluation metrics straight from the service.
                </p>
                <span className="wf-link">
                  Inspect model <ArrowRight size={16} aria-hidden="true" />
                </span>
              </Link>
            </SpotlightCard>
          </motion.div>
        </div>
      </section>

      {/* CLOSING CTA */}
      <motion.section className="closing" {...reveal}>
        <p className="eyebrow-tag">Relay · Indian Sign Language</p>
        <h2 className="display">Built for signing.<br />Trained on truth.</h2>
        <div className="row" style={{ justifyContent: "center" }}>
          <Magnet padding={50} magnetStrength={4}>
            <Link href="/signup/" className="btn clay big">
              Create free account
              <ArrowRight size={19} aria-hidden="true" />
            </Link>
          </Magnet>
          <Link href="/docs/" className="btn big">
            Read documentation
          </Link>
        </div>
        {health?.model === false && (
          <p className="muted closing-note">
            Model training is currently in progress. Sign in to explore camera tracking, Live Captions, and documentation.
          </p>
        )}
      </motion.section>
    </div>
  );
}
