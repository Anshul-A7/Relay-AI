"use client";
/** GSAP ScrollTrigger pipeline narrative — pure editorial motion, no dot-hand canvas. */
import { useGSAP } from "@gsap/react";
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { useRef } from "react";

gsap.registerPlugin(useGSAP, ScrollTrigger);

const STAGES = [
  {
    num: "01",
    label: "Capture & Stream",
    title: "Unmirrored video over a bounded WebSocket.",
    copy: "The browser captures 640 px JPEG frames with a 16-byte binary header (<BBHId) and caps in-flight frames at 3. On slow links, Relay overwrites the single pending slot so lag never compounds.",
    meta: "WS /ws/interpret · max 512 KB · drop, never queue",
    tone: "blue",
  },
  {
    num: "02",
    label: "Holistic Perception",
    title: "81 normalised landmarks every frame.",
    copy: "MediaPipe Holistic extracts upper body, both hands, and 24 facial expression points on the server. Coordinates are shoulder-centred, shoulder-width-scaled, and clipped to [-8, 8] under schema isl-mc-v1.",
    meta: "15 pose + 21 L + 21 R + 24 face · 324 floats/frame",
    tone: "clay",
  },
  {
    num: "03",
    label: "Conformer Recognition",
    title: "Trained from scratch on Indian Sign Language.",
    copy: "A 10.4M-parameter landmark-only Conformer (lite preset) pretrains with masked-span reconstruction before supervised learning on INCLUDE (263 signs, CC BY 4.0) and fine-tuning on 30 demo signs.",
    meta: "lite: dim 256 · 6 layers · FP16 AMP · no fake weights",
    tone: "ink",
  },
  {
    num: "04",
    label: "Honest Composition",
    title: "Closed vocabulary first. Verified confidence.",
    copy: "Isolated signs pause-segment into sentences via config/sentences.json. If no model is installed—or confidence falls below the validation-calibrated threshold—Relay says so plainly.",
    meta: "FA target ≤ 0.05 · sha256 check · custom voice API next",
    tone: "sage",
  },
] as const;

export default function Story() {
  const scope = useRef<HTMLElement>(null);

  useGSAP(
    () => {
      if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

      gsap.fromTo(
        ".rail-fill",
        { scaleX: 0 },
        {
          scaleX: 1,
          ease: "none",
          scrollTrigger: {
            trigger: ".story-rail-wrap",
            start: "top 75%",
            end: "bottom 45%",
            scrub: 0.4,
          },
        },
      );

      gsap.from(".story-step", {
        y: 42,
        opacity: 0,
        duration: 0.75,
        stagger: 0.14,
        ease: "power3.out",
        clearProps: "transform",
        scrollTrigger: {
          trigger: ".story-grid",
          start: "top 80%",
          once: true,
        },
      });
    },
    { scope },
  );

  return (
    <section ref={scope} className="band story-band" aria-labelledby="pipeline-heading">
      <div className="arch-head">
        <div>
          <p className="eyebrow-tag">How Relay Works · End to End</p>
          <h2 id="pipeline-heading" className="display left">
            From webcam frame<br />to verified sign.
          </h2>
        </div>
        <p className="arch-lead">
          All vision and inference stay on the Python server—never hidden inside the browser, and never
          faked when weights aren’t installed yet.
        </p>
      </div>

      <div className="story-rail-wrap">
        <div className="story-rail" aria-hidden="true">
          <div className="rail-fill" />
        </div>
        <div className="story-grid">
          {STAGES.map((stage) => (
            <article key={stage.num} className={`story-step tone-${stage.tone}`}>
              <div className="step-top">
                <span className="step-num">{stage.num}</span>
                <span className="step-label">{stage.label}</span>
              </div>
              <h3>{stage.title}</h3>
              <p>{stage.copy}</p>
              <div className="step-meta">{stage.meta}</div>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
