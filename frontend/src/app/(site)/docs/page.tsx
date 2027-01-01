"use client";
/** Public, user-facing documentation for Relay: system overview, how to use, model architecture, live benchmarks, privacy, and site map. */
import {
  Activity,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  Compass,
  Cpu,
  Database,
  ExternalLink,
  Layers,
  Lock,
  Maximize2,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

import { useAuth } from "@/lib/auth";
import { api } from "@/lib/store";

type Health = {
  status: string;
  perception: boolean;
  model: boolean;
  sessions: number;
  protocol: number;
  recording: boolean;
};

type ModelInfo = {
  installed: boolean;
  reason?: string;
  name?: string;
  version?: string;
  featureSchema?: string;
  mode?: string;
  capabilities?: string[];
  threshold?: number;
  labels?: string[];
  metrics?: Record<string, Record<string, number>>;
  evaluation?: { signer_independent?: boolean; signerReviewed?: boolean };
};

const SECTIONS = [
  { id: "overview", num: "01", label: "Overview & scope", icon: BookOpen },
  { id: "how-to-use", num: "02", label: "Using Relay", icon: Sparkles },
  { id: "architecture", num: "03", label: "System architecture", icon: Layers },
  { id: "data", num: "04", label: "Data & landmarks", icon: Database },
  { id: "models", num: "05", label: "Model & training", icon: Cpu },
  { id: "benchmarks", num: "06", label: "Benchmarks & status", icon: Activity },
  { id: "privacy", num: "07", label: "Privacy & safety", icon: ShieldCheck },
  { id: "sitemap", num: "08", label: "Site map & FAQ", icon: Compass },
] as const;

const PUBLIC_MAP = [
  { href: "/", title: "Home (Landing)", desc: "Product overview, model transparency, and sign-in entry. Returning signed-in users go directly to their workspace." },
  { href: "/docs/", title: "Documentation", desc: "This guide: how Relay works, architecture diagrams, benchmarks, privacy, and usage tips." },
  { href: "/about/", title: "About", desc: "Project mission, current capabilities, cautions, and open-data credits." },
  { href: "/privacy/", title: "Privacy", desc: "Plain-language overview of camera, recording, and session privacy." },
  { href: "/login/", title: "Sign in", desc: "Email/password or Google sign-in with password recovery." },
  { href: "/signup/", title: "Create account", desc: "Register with your name, email confirmation, or Google." },
  { href: "/sitemap.xml", title: "XML Sitemap", desc: "Machine-readable sitemap for search engines and indexing.", external: true },
] as const;

const APP_MAP = [
  { href: "/dashboard/", title: "Workspace Home", desc: "Quick launchers for signing, live captions, phrases, and live model status." },
  { href: "/interpret/", title: "Interpret", desc: "Live webcam Indian Sign Language recognition with sentence composition and speech." },
  { href: "/listen/", title: "Live Captions", desc: "Real-time spoken-to-text captions for two-way conversations with large readable type." },
  { href: "/phrases/", title: "Phrases (Sign Studio)", desc: "Type or speak phrases to preview matching sign sequences and save quick phrases." },
  { href: "/record/", title: "Teach Relay", desc: "Consent-gated webcam clip recording to adapt Relay to your signing style." },
  { href: "/model/", title: "Model Inspector", desc: "View the active model’s capabilities, verified evaluation scores, and vocabulary." },
  { href: "/history/", title: "History", desc: "Filterable log of signed, typed, and heard lines stored on your device." },
  { href: "/account/", title: "Account", desc: "Manage your name, avatar/icon, password, session details, and sign out." },
  { href: "/settings/", title: "Settings", desc: "Theme, camera, speech, and history privacy preferences." },
] as const;

function DiagramFigure({
  src,
  alt,
  caption,
  onOpen,
}: {
  src: string;
  alt: string;
  caption: string;
  onOpen: (item: { src: string; alt: string; caption: string }) => void;
}) {
  return (
    <figure className="docs-figure">
      <button type="button" className="docs-figure-btn" onClick={() => onOpen({ src, alt, caption })} aria-label={`Enlarge diagram: ${alt}`}>
        <img src={src} alt={alt} loading="lazy" />
        <span className="docs-zoom-pill">
          <Maximize2 size={13} aria-hidden="true" />
          Enlarge
        </span>
      </button>
      <figcaption>{caption}</figcaption>
    </figure>
  );
}

export default function DocsPage() {
  const { status } = useAuth();
  const loggedIn = status === "in";
  const [active, setActive] = useState<string>("overview");
  const [health, setHealth] = useState<Health | null>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [loadingTelemetry, setLoadingTelemetry] = useState(true);
  const [lightbox, setLightbox] = useState<{ src: string; alt: string; caption: string } | null>(null);

  // Never route logged-out users directly into protected workspace pages.
  const gate = (target: string) => (loggedIn ? target : `/login/?next=${encodeURIComponent(target)}`);

  const loadTelemetry = useCallback(() => {
    setLoadingTelemetry(true);
    Promise.all([api<Health>("/api/health"), api<ModelInfo>("/api/model")])
      .then(([h, m]) => {
        setHealth(h);
        setModel(m);
      })
      .catch(() => {
        setHealth(null);
        setModel(null);
      })
      .finally(() => setLoadingTelemetry(false));
  }, []);

  useEffect(() => {
    loadTelemetry();
  }, [loadTelemetry]);

  useEffect(() => {
    const els = SECTIONS.map((s) => document.getElementById(s.id)).filter((e): e is HTMLElement => Boolean(e));
    if (!els.length) return;
    const obs = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible[0]?.target.id) setActive(visible[0].target.id);
      },
      { rootMargin: "-18% 0px -65% 0px", threshold: 0 },
    );
    els.forEach((el) => obs.observe(el));
    return () => obs.disconnect();
  }, []);

  useEffect(() => {
    if (!lightbox) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLightbox(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightbox]);

  return (
    <div className="docs-root">
      {/* HERO */}
      <section className="docs-hero">
        <div className="docs-hero-inner">
          <div className="docs-hero-meta">
            <span className="docs-eyebrow">Documentation</span>
            <span className="docs-pill">Schema: isl-mc-v1</span>
            <span className="docs-pill">Protocol v1</span>
            <span className={`docs-pill ${health?.status === "ok" ? "good" : ""}`}>
              {health?.status === "ok" ? "Service online" : "Reference view"}
            </span>
          </div>
          <h1>Relay system guide</h1>
          <p className="docs-lead">
            Everything you need to understand and use Relay: how Indian Sign Language recognition works,
            how to sign for accurate results, the datasets and neural architecture behind the system,
            published benchmarks, live model status, privacy protections, and the complete site map.
          </p>
          <div className="row" style={{ marginTop: 6 }}>
            <a href="#benchmarks" className="btn primary">
              <Activity size={16} aria-hidden="true" />
              Benchmarks &amp; status
            </a>
            <a href="#how-to-use" className="btn">
              <BookOpen size={16} aria-hidden="true" />
              How to use Relay
            </a>
            {loggedIn ? (
              <Link href="/dashboard/" className="btn">
                Open workspace
                <ArrowRight size={15} aria-hidden="true" />
              </Link>
            ) : (
              <Link href="/login/" className="btn">
                Sign in
                <ArrowRight size={15} aria-hidden="true" />
              </Link>
            )}
          </div>
        </div>
      </section>

      {/* MOBILE JUMP BAR (scrollbar hidden cleanly) */}
      <nav className="docs-mobile-toc" aria-label="Documentation sections">
        {SECTIONS.map((s) => (
          <a key={s.id} href={`#${s.id}`} className={active === s.id ? "active" : ""}>
            {s.num} {s.label}
          </a>
        ))}
      </nav>

      {/* SHELL */}
      <div className="docs-shell">
        <aside className="docs-toc" aria-label="Table of contents">
          <p className="docs-toc-title">On this page</p>
          {SECTIONS.map(({ id, num, label, icon: Icon }) => (
            <a key={id} href={`#${id}`} className={`docs-toc-link ${active === id ? "active" : ""}`}>
              <Icon size={15} aria-hidden="true" />
              <span className="docs-toc-num">{num}</span>
              <span>{label}</span>
            </a>
          ))}
          <hr />
          <div className="docs-toc-foot">
            <strong>Workspace</strong>
            {loggedIn ? (
              <>
                <Link href="/interpret/">Live Interpret <ExternalLink size={12} aria-hidden="true" /></Link>
                <Link href="/model/">Model Inspector <ExternalLink size={12} aria-hidden="true" /></Link>
                <Link href="/record/">Teach Relay <ExternalLink size={12} aria-hidden="true" /></Link>
              </>
            ) : (
              <>
                <Link href="/login/">Sign in to access <ExternalLink size={12} aria-hidden="true" /></Link>
                <Link href="/signup/">Create account <ExternalLink size={12} aria-hidden="true" /></Link>
              </>
            )}
          </div>
        </aside>

        <article className="docs-content">
          {/* 01 OVERVIEW */}
          <section id="overview" className="docs-section">
            <div className="docs-sec-head">
              <span className="ss-step">01</span>
              <h2>Overview &amp; honest capabilities</h2>
            </div>
            <p className="docs-p">
              Relay is an Indian Sign Language (ISL) communication platform designed to make everyday signed
              conversations readable and speakable in real time. Rather than pretending to solve unrestricted
              continuous translation, Relay focuses on <strong>accurate isolated-sign recognition over a defined
              vocabulary, paired with rule-based sentence composition</strong>.
            </p>
            <div className="docs-two-col">
              <div className="docs-card tone-good">
                <h3><CheckCircle2 size={18} aria-hidden="true" /> What Relay supports</h3>
                <ul>
                  <li>Real-time tracking of 81 hand, face, and upper-body landmarks through your webcam.</li>
                  <li>Recognition of the 30 everyday demo signs (or the 262-sign lexical research vocabulary; CTC head has 263 outputs including 1 blank token).</li>
                  <li>Natural English output for common phrases, plus honest word-joining for other combinations.</li>
                  <li>Automatic abstention when confidence is low, instead of guessing wrong words.</li>
                  <li>Two-way conversations via <strong>Live Captions</strong> and <strong>Phrases</strong>.</li>
                  <li>Custom adaptation through consented recordings in <strong>Teach Relay</strong>.</li>
                </ul>
              </div>
              <div className="docs-card tone-warn">
                <h3><ShieldAlert size={18} aria-hidden="true" /> Important limitations</h3>
                <ul>
                  <li>Not open-domain continuous ISL translation across arbitrary unpaused sentences.</li>
                  <li>Pause briefly (~0.9 s or lower your hands) between signs; pause 2.5 s to finish a sentence.</li>
                  <li>Signs can vary across regions; Deaf signer review is still pending.</li>
                  <li>Not intended for emergencies, medical diagnosis, or safety-critical communication.</li>
                  <li>Only trained signs can be recognized — unfamiliar gestures trigger an honest retry prompt.</li>
                </ul>
              </div>
            </div>
          </section>

          {/* 02 HOW TO USE */}
          <section id="how-to-use" className="docs-section">
            <div className="docs-sec-head">
              <span className="ss-step">02</span>
              <h2>How to use Relay</h2>
            </div>
            <p className="docs-p">
              Every Relay workspace feature is designed to be simple on both desktop and mobile browsers.
              Create an account (or sign in with Google) once — your session stays active until you sign out.
            </p>
            <div className="docs-stage-grid">
              <div className="docs-stage-card">
                <span className="docs-stage-kicker">Step 1 · Interpret</span>
                <h3>Sign to text &amp; speech</h3>
                <p>
                  Sit with bright front lighting and your head, shoulders, and both hands clearly visible.
                  Perform one sign, pause briefly (~0.9 s) or lower your hands, then sign the next. Common
                  phrases such as <em>“how are you”</em> and <em>“good morning”</em> count as a single sign.
                  Pause 2.5 s (or tap <strong>Done</strong>) to finish the sentence.
                </p>
              </div>
              <div className="docs-stage-card">
                <span className="docs-stage-kicker">Step 2 · Live Captions</span>
                <h3>Speech to readable captions</h3>
                <p>
                  The other half of a two-way conversation. A hearing speaker talks into the microphone and
                  large real-time captions appear instantly in English (India / US / UK) or Hindi (India).
                  Switch text size between Normal, Large, and Stage, copy or export the transcript, or open
                  any line straight in <strong>Phrases</strong>.
                </p>
              </div>
              <div className="docs-stage-card">
                <span className="docs-stage-kicker">Step 3 · Phrases</span>
                <h3>Type or speak to sign</h3>
                <p>
                  Enter a phrase or speak into the microphone to break it into a sign sequence and preview
                  matching video clips at 0.5×–1.25× speed. Save your favorite everyday lines inside
                  <strong> Quick phrases</strong> for one-tap reuse.
                </p>
              </div>
              <div className="docs-stage-card">
                <span className="docs-stage-kicker">Step 4 · Teach Relay</span>
                <h3>Adapt to your signing</h3>
                <p>
                  Opt in with the consent toggle, record short takes (up to 12 s) using an anonymous signer
                  code, and label each clip with its English meaning and sign name. Your recordings are
                  weighted <strong>3×</strong> stronger during fine-tuning so Relay learns your camera angle and pace.
                </p>
              </div>
            </div>
          </section>

          {/* 03 ARCHITECTURE */}
          <section id="architecture" className="docs-section">
            <div className="docs-sec-head">
              <span className="ss-step">03</span>
              <h2>End-to-end system architecture</h2>
            </div>
            <p className="docs-p">
              Relay processes every webcam frame through a clean, deterministic pipeline: video capture in the
              browser, real-time landmark tracking, automatic pause detection, neural classification, and honest
              phrase-book sentence composition.
            </p>
            <DiagramFigure
              src="/diagrams/01-streaming-architecture.png"
              alt="Relay end-to-end streaming architecture diagram"
              caption="Figure 1 — Real-time streaming flow from camera capture through landmark extraction, motion segmentation, neural inference, and sentence composition."
              onOpen={setLightbox}
            />
            <div className="scroll">
              <table className="table docs-table">
                <thead>
                  <tr><th>Stage</th><th>Role</th><th>What it produces</th></tr>
                </thead>
                <tbody>
                  <tr><th>Web application</th><td>Responsive interface for desktop and mobile browsers</td><td>Camera frames, Live Captions, Sign Studio, History, and account controls.</td></tr>
                  <tr><th>Identity &amp; access</th><td>Email confirmation &amp; Google sign-in with persistent sessions</td><td>Protected workspace access and ownership-scoped recordings.</td></tr>
                  <tr><th>Landmark tracker</th><td>MediaPipe Holistic geometry extraction</td><td>81 structured 3D points per frame (hands, face, upper body).</td></tr>
                  <tr><th>Motion segmenter</th><td>Pause and resting-hand boundary detection</td><td>Clean start/end windows separating individual signs and sentences.</td></tr>
                  <tr><th>Recognition model</th><td>Neural sequence classifier with confidence gate</td><td>Top sign candidates, confidence score, and abstention when unsure.</td></tr>
                  <tr><th>Sentence composer</th><td>Phrase-book matching + fallback word joining</td><td>Readable English sentence, optional speech, and history entry.</td></tr>
                </tbody>
              </table>
            </div>
          </section>

          {/* 04 DATA & LANDMARKS */}
          <section id="data" className="docs-section">
            <div className="docs-sec-head">
              <span className="ss-step">04</span>
              <h2>Datasets &amp; landmark tracking (<code>isl-mc-v1</code>)</h2>
            </div>
            <p className="docs-p">
              Relay learns from <strong>INCLUDE</strong> (Indian Lexicon Sign Language Dataset by IIT Madras &amp;
              AI4Bharat, licensed CC BY 4.0) containing 4,287 videos across the published INCLUDE-263 dataset (262 lexical labels extracted in our processed manifest) performed by
              experienced Deaf signers. Instead of feeding raw faces or room backgrounds to the recognition model,
              Relay represents every frame strictly as normalized body, hand, and facial landmarks.
            </p>
            <div className="scroll">
              <table className="table docs-table">
                <thead>
                  <tr><th>Dataset</th><th>Scale</th><th>Access</th><th>Why selected or excluded</th></tr>
                </thead>
                <tbody>
                  <tr><th>INCLUDE</th><td>4,287 videos · 262 extracted labels (published INCLUDE-263)</td><td>CC BY 4.0</td><td><strong>Selected.</strong> Enough examples per sign to learn reliable isolated-sign classification.</td></tr>
                  <tr><th>Teach Relay</th><td>Consented user recordings (≤ 12 s)</td><td>Private per account</td><td><strong>Adaptation layer.</strong> Weighted 3× stronger when fine-tuning the demo vocabulary.</td></tr>
                  <tr><th>CISLR</th><td>4,765 words (~1.5 clips/sign)</td><td>Research dataset</td><td>Not used: too few clips per sign for reliable isolated-sign training.</td></tr>
                  <tr><th>iSign</th><td>118,000+ sentence videos</td><td>Gated research-only</td><td>Not used here: requires large clusters and published baselines score ≤ 1.5 BLEU-4.</td></tr>
                </tbody>
              </table>
            </div>
            <DiagramFigure
              src="/diagrams/03-feature-schema.png"
              alt="Relay isl-mc-v1 feature schema diagram"
              caption="Figure 2 — Feature schema isl-mc-v1: 81 landmarks × 4 values (x, y, z, visibility) normalized to shoulder width, plus frame-to-frame motion velocity and presence masks (653 numbers per frame)."
              onOpen={setLightbox}
            />
            <div className="docs-callout">
              <Lock size={17} aria-hidden="true" />
              <div>
                <strong>Respecting sign language grammar during training</strong>
                <p>
                  Augmentations only apply meaning-preserving variation: light speed changes, slight camera shift,
                  small rotation, minor scale differences, and sensor noise. <strong>Signs are never horizontally
                  mirrored</strong> because switching left and right hands changes meaning in ISL.
                </p>
              </div>
            </div>
          </section>

          {/* 05 MODEL & TRAINING */}
          <section id="models" className="docs-section">
            <div className="docs-sec-head">
              <span className="ss-step">05</span>
              <h2>Model architecture &amp; training process</h2>
            </div>
            <p className="docs-p">
              Relay’s neural network is trained from scratch with no third-party sign weights downloaded.
              Four scalable configurations share the same design — from a compact 10.4M-parameter landmark model
              for fast real-time recognition up to high-capacity multi-cue research architectures.
            </p>
            <DiagramFigure
              src="/diagrams/02-model-architecture.png"
              alt="Relay neural model architecture diagram"
              caption="Figure 3 — Multi-cue neural architecture. The active lightweight preset processes the 653-dim landmark sequence through a convolutional stem and a 6-layer Conformer encoder."
              onOpen={setLightbox}
            />
            <div className="scroll">
              <table className="table docs-table">
                <thead>
                  <tr><th>Preset</th><th>Input modality</th><th>Architecture size</th><th>Parameters</th><th>Deployment tier</th></tr>
                </thead>
                <tbody>
                  <tr><th>tiny</th><td>Video + Landmarks</td><td>dim 64 · 2 Conformer layers</td><td>~1.25M</td><td>Internal verification</td></tr>
                  <tr className="docs-row-active"><th>lite <span>Active</span></th><td>Landmarks only</td><td>dim 256 · 4 heads · 6 Conformer layers</td><td><strong>10.4M</strong></td><td><strong>Standard real-time inference</strong></td></tr>
                  <tr><th>base</th><td>Video + Landmarks</td><td>dim 384 · 6 heads · 8 Conformer + decoder</td><td>~65.8M</td><td>Multi-GPU sentence research</td></tr>
                  <tr><th>large</th><td>Video + Landmarks</td><td>dim 768 · 12 heads · 14 Conformer + decoder</td><td>~346M</td><td>Cluster-scale research</td></tr>
                </tbody>
              </table>
            </div>
            <DiagramFigure
              src="/diagrams/04-training-pipeline.png"
              alt="Relay four-stage training pipeline diagram"
              caption="Figure 4 — Four-stage training pipeline: landmark extraction, self-supervised warm-up + supervised learning, validation calibration, and focused demo fine-tuning."
              onOpen={setLightbox}
            />
            <div className="docs-stage-grid">
              <div className="docs-stage-card">
                <span className="docs-stage-kicker">Stage 1</span>
                <h3>Landmark extraction</h3>
                <p>Every INCLUDE video (and any consented Teach Relay clip) is converted into normalized 81-point movement sequences so training focuses purely on signing motion.</p>
              </div>
              <div className="docs-stage-card">
                <span className="docs-stage-kicker">Stage 2</span>
                <h3>Clean supervised training (FP32)</h3>
                <p>Trains the 6-layer Conformer directly on the 262 INCLUDE sign labels in full FP32 precision (AdamW, cosine decay, label smoothing 0.05, and a light CTC loss term) with meaning-preserving augmentation. An earlier warm-up + FP16 trial collapsed during fine-tuning and was replaced with this verified recipe.</p>
              </div>
              <div className="docs-stage-card">
                <span className="docs-stage-kicker">Stage 3</span>
                <h3>Held-out test scoring &amp; verification</h3>
                <p>Selects checkpoints strictly by validation accuracy, evaluates once on the official held-out test split (709 clips for Lite, 100 clips for Experimental), and seals every weight file with a SHA-256 checksum.</p>
              </div>
              <div className="docs-stage-card">
                <span className="docs-stage-kicker">Stage 4</span>
                <h3>Relay Sign-1 · Experimental specialization</h3>
                <p>Transfers the trained 262-sign backbone into the focused 30-sign everyday vocabulary (<code>Experimental</code>), and lets you switch live between <strong>Experimental (30 signs)</strong> and <strong>Lite (262 signs)</strong> inside the app. Optional Teach Relay clips are weighted 3× stronger when fine-tuning.</p>
              </div>
            </div>
            <div className="docs-callout" style={{ marginTop: 18 }}>
              <CheckCircle2 size={17} aria-hidden="true" />
              <div>
                <strong>How Relay turns words like “i → university → student” into natural English</strong>
                <p>
                  The neural model recognizes <strong>individual signs</strong> — helper words such as <em>“am”</em>,
                  <em>“a”</em>, <em>“are”</em>, and <em>“my”</em> are not separate signs in the INCLUDE dataset
                  (and ISL itself omits most English linking verbs). After pausing between signs, Relay’s
                  phrase-book composer matches recognized sequences to natural English templates — for example,
                  <code>i university student</code> → <em>“I am a university student.”</em>,
                  <code>you friend</code> → <em>“You are my friend.”</em>, and
                  <code>mother doctor</code> → <em>“My mother is a doctor.”</em> — and joins unfamiliar combinations honestly as words.
                </p>
              </div>
            </div>
          </section>

          {/* 06 BENCHMARKS & LIVE STATUS */}
          <section id="benchmarks" className="docs-section">
            <div className="docs-sec-head">
              <span className="ss-step">06</span>
              <h2>Benchmarks &amp; live model status</h2>
              <button type="button" className="btn small" onClick={loadTelemetry} disabled={loadingTelemetry}>
                <RefreshCw size={14} aria-hidden="true" />
                Refresh
              </button>
            </div>
            <p className="docs-p">
              Relay clearly separates <strong>live measured system status</strong> from <strong>published external
              research baselines</strong>. Estimated or placeholder accuracy scores are never presented as Relay results.
            </p>

            <div className="docs-telemetry-grid">
              <div className="docs-metric-box">
                <span>Service status</span>
                <strong>{health?.status === "ok" ? "Online" : loadingTelemetry ? "Checking…" : "Offline"}</strong>
                <small>{health ? `Protocol v${health.protocol} · ${health.sessions} active session${health.sessions === 1 ? "" : "s"}` : "Live status unavailable"}</small>
              </div>
              <div className="docs-metric-box">
                <span>Motion tracking</span>
                <strong>{health ? (health.perception ? "Ready" : "Unavailable") : "—"}</strong>
                <small>81-landmark holistic model</small>
              </div>
              <div className="docs-metric-box">
                <span>Active sign model</span>
                <strong>{model?.installed ? `${model.name} ${model.version}` : "Training pending"}</strong>
                <small>{model?.installed ? `${model.labels?.length ?? 0} recognized signs` : "Will populate automatically when ready"}</small>
              </div>
              <div className="docs-metric-box">
                <span>Confidence threshold</span>
                <strong>{model?.installed && typeof model.threshold === "number" ? model.threshold.toFixed(3) : "—"}</strong>
                <small>Validation-calibrated (FA ≤ 5%)</small>
              </div>
            </div>

            {model?.installed ? (
              <div className="docs-card">
                <div className="docs-card-head">
                  <h3>Measured evaluation ({model.name} {model.version})</h3>
                  <span className={`status ${model.evaluation?.signer_independent ? "good" : "warn"}`}>
                    {model.evaluation?.signer_independent ? "Signer-independent" : "Official split (not signer-disjoint)"}
                  </span>
                </div>
                <p className="muted" style={{ fontSize: 14 }}>
                  {model.evaluation?.signerReviewed ? "Reviewed by Deaf signers." : "Deaf signer review pending."}
                </p>
                {Object.entries(model.metrics ?? {}).map(([split, values]) => (
                  <div key={split} style={{ marginTop: 16 }}>
                    <h4 className="docs-subhead">{split} split</h4>
                    <table className="table docs-table">
                      <tbody>
                        {Object.entries(values).map(([k, v]) => (
                          <tr key={k}>
                            <th>{k.replaceAll("_", " ")}</th>
                            <td className="mono-cell">{Number(v.toFixed(4))}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ))}
              </div>
            ) : (
              <div className="docs-card">
                <h3>Live evaluation results — pending</h3>
                <p className="muted" style={{ fontSize: 14.5 }}>
                  No trained sign model is active yet. As soon as training completes and the model is loaded,
                  verified validation and test accuracy metrics (top-1, top-5, and macro accuracy) will appear
                  here automatically.
                </p>
              </div>
            )}

            <div className="docs-card" style={{ marginTop: 14 }}>
              <div className="docs-card-head">
                <h3>Completed Relay Sign-1 results vs. published baselines</h3>
                <span className="status good">Verified on official held-out test splits</span>
              </div>
              <p className="muted" style={{ fontSize: 14, marginBottom: 12 }}>
                Both models were trained from random weights on 3,652 verified INCLUDE landmark clips (81 holistic
                points, 15 FPS, never mirrored). Because INCLUDE’s official split draws from the same studio signer
                pool, real-world accuracy on a brand-new webcam user is expected to be lower than these benchmark numbers.
              </p>
              <div className="scroll">
                <table className="table docs-table">
                  <thead>
                    <tr><th>Model / Benchmark</th><th>Task</th><th>Test Top-1</th><th>Test Top-5</th><th>Notes</th></tr>
                  </thead>
                  <tbody>
                    <tr className="docs-row-active">
                      <th>Relay Sign-1 · Lite <span>262 signs</span></th>
                      <td>Isolated sign (10.4M params)</td>
                      <td className="mono-cell"><strong>91.1%</strong></td>
                      <td className="mono-cell"><strong>97.6%</strong></td>
                      <td>Macro accuracy 91.2% on 709 held-out test clips (+5.5 pts over INCLUDE-263 baseline).</td>
                    </tr>
                    <tr className="docs-row-active">
                      <th>Relay Sign-1 · Experimental <span>30 signs</span></th>
                      <td>Everyday demo (10.3M params)</td>
                      <td className="mono-cell"><strong>91.0%</strong></td>
                      <td className="mono-cell"><strong>99.0%</strong></td>
                      <td>Macro accuracy 93.2% on 100 test clips; 24/30 signs hit 100% recall.</td>
                    </tr>
                    <tr>
                      <th>INCLUDE-50 (IIT Madras / AI4Bharat)</th>
                      <td>External baseline (50 signs)</td>
                      <td className="mono-cell">94.5%</td>
                      <td className="mono-cell">—</td>
                      <td>Published reference on studio video clips (non-signer-disjoint split).</td>
                    </tr>
                    <tr>
                      <th>INCLUDE-263 (IIT Madras / AI4Bharat)</th>
                      <td>External baseline (263 signs)</td>
                      <td className="mono-cell">85.6%</td>
                      <td className="mono-cell">—</td>
                      <td>Published full-lexicon reference.</td>
                    </tr>
                    <tr>
                      <th>iSign (IIT Kanpur)</th>
                      <td>Open continuous translation (118k clips)</td>
                      <td className="mono-cell">≤ 1.5 BLEU-4</td>
                      <td className="mono-cell">—</td>
                      <td>Shows why open-domain continuous ISL translation remains unsolved today.</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            <div className="docs-card" style={{ marginTop: 18 }}>
              <h3 style={{ marginBottom: 6 }}>Evaluation figures (real run logs &amp; test splits)</h3>
              <p className="muted" style={{ fontSize: 14, marginBottom: 18 }}>
                Click any chart to enlarge. Every curve, cell, bar, and confidence bin comes directly from the
                completed training run and held-out test inference — nothing is estimated or mocked.
              </p>

              <DiagramFigure
                src="/images/eval/eval_training_curves.png"
                alt="Training and validation curves for Relay Sign-1 Lite and Experimental"
                caption="Figure 5 — Training loss and validation accuracy. Lite (262 signs) climbs smoothly past the published INCLUDE-263 baseline (85.6%) around epoch 55 and stabilizes at 90.4% val top-1. Experimental (30 signs) reaches 100% val top-1 by epoch 20."
                onOpen={setLightbox}
              />

              <DiagramFigure
                src="/images/eval/eval_benchmark_comparison.png"
                alt="Benchmark comparison between Relay Sign-1 and published INCLUDE baselines"
                caption="Figure 6 — Side-by-side comparison on held-out test splits. Relay Sign-1 · Lite reaches 91.1% top-1 and 97.6% top-5 across 262 signs."
                onOpen={setLightbox}
              />

              <DiagramFigure
                src="/images/eval/eval_confusion_matrix.png"
                alt="30x30 normalized confusion matrix for Relay Sign-1 Experimental"
                caption="Figure 7 — Test confusion matrix for Relay Sign-1 · Experimental (30 signs, n=100). 24 of 30 signs achieve 100% recall. The 8 misses reflect visually similar ISL pairs: good evening ↔ good night (×2), i ↔ you (×2), university → good/today (×2), mother → you (×1), and friend → school (×1)."
                onOpen={setLightbox}
              />

              <DiagramFigure
                src="/images/eval/eval_confidence_calibration.png"
                alt="Confidence distribution histogram and risk-coverage curve"
                caption="Figure 8 — Confidence histogram (left) and risk-coverage curve (right). Most correct predictions sit near 0.90–1.00 confidence, while errors spread lower. Raising the confidence threshold trades small coverage for higher precision (~97% accuracy at ~84% coverage on Lite)."
                onOpen={setLightbox}
              />
            </div>
          </section>

          {/* 07 PRIVACY & SAFETY */}
          <section id="privacy" className="docs-section">
            <div className="docs-sec-head">
              <span className="ss-step">07</span>
              <h2>Privacy, security &amp; trust</h2>
            </div>
            <div className="docs-two-col">
              <div className="docs-card">
                <h3><ShieldCheck size={18} aria-hidden="true" /> Account &amp; data protection</h3>
                <ul>
                  <li>Authentication is powered by Supabase Auth (email verification + Google OAuth).</li>
                  <li>Your session remains signed in across browser restarts until you explicitly sign out.</li>
                  <li>Protected workspace pages require an active session and redirect signed-out visitors to Sign in.</li>
                  <li>Teach Relay clips require explicit adult consent and remain scoped to your account.</li>
                  <li>You can toggle or clear saved History anytime inside the app.</li>
                </ul>
              </div>
              <div className="docs-card">
                <h3><Lock size={18} aria-hidden="true" /> Model integrity &amp; honesty</h3>
                <ul>
                  <li>Every loaded model file is verified with a SHA-256 checksum before serving predictions.</li>
                  <li>Feature schema version checks prevent silent mismatches between training and live tracking.</li>
                  <li>Confidence abstention prevents fabricated guesses when a gesture is unclear or unknown.</li>
                  <li>Relay is assistive communication software — not certified for emergency or medical use.</li>
                </ul>
              </div>
            </div>
          </section>

          {/* 08 SITE MAP & FAQ */}
          <section id="sitemap" className="docs-section">
            <div className="docs-sec-head">
              <span className="ss-step">08</span>
              <h2>Site map &amp; troubleshooting</h2>
              <a href="/sitemap.xml" className="btn small">
                sitemap.xml
                <ExternalLink size={13} aria-hidden="true" />
              </a>
            </div>
            <div className="docs-two-col">
              <div className="docs-card">
                <h3><Compass size={18} aria-hidden="true" /> Public pages</h3>
                <ul className="docs-map-list">
                  {PUBLIC_MAP.map((item) => (
                    <li key={item.href}>
                      {"external" in item && item.external ? (
                        <a href={item.href}><strong>{item.title}</strong><span>{item.desc}</span></a>
                      ) : (
                        <Link href={item.href}><strong>{item.title}</strong><span>{item.desc}</span></Link>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
              <div className="docs-card">
                <h3><Lock size={18} aria-hidden="true" /> Workspace pages (sign-in required)</h3>
                <ul className="docs-map-list">
                  {APP_MAP.map((item) => (
                    <li key={item.href}>
                      <Link href={gate(item.href)}>
                        <strong>{item.title}</strong>
                        <span>{item.desc}</span>
                      </Link>
                    </li>
                  ))}
                </ul>
              </div>
            </div>

            <div className="docs-card">
              <h3><Wrench size={18} aria-hidden="true" /> Quick troubleshooting</h3>
              <dl className="docs-dl">
                <dt>Signs are blurring into one gesture</dt>
                <dd>Pause briefly (~0.9 s) or lower your hands between signs, then pause 2.5 s to finish the sentence.</dd>
                <dt>Relay keeps saying it isn’t sure</dt>
                <dd>Face a clear light source, keep your head, shoulders, and both hands inside the frame, and sign slightly slower.</dd>
                <dt>Microphone captions don’t start</dt>
                <dd>Live voice recognition requires Chrome or Edge with microphone permission allowed in the address bar.</dd>
                <dt>Sent back to Sign in when opening a workspace page</dt>
                <dd>Protected pages require an active account session. Sign in once and Relay remembers your session until you sign out.</dd>
              </dl>
            </div>
          </section>
        </article>
      </div>

      {/* LIGHTBOX */}
      {lightbox && (
        <div className="docs-lightbox" role="dialog" aria-modal="true" aria-label={lightbox.alt} onClick={() => setLightbox(null)}>
          <div className="docs-lightbox-inner" onClick={(e) => e.stopPropagation()}>
            <button type="button" className="icon docs-lightbox-close" aria-label="Close diagram" onClick={() => setLightbox(null)}>
              <X size={19} />
            </button>
            <img src={lightbox.src} alt={lightbox.alt} />
            <p>{lightbox.caption}</p>
          </div>
        </div>
      )}
    </div>
  );
}
