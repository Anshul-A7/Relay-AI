"use client";
/** Scroll-driven particle scene: two hands -> a sentence -> a voice. */
import { useGSAP } from "@gsap/react";
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { ArrowDown, Hand } from "lucide-react";
import Link from "next/link";
import { useRef } from "react";

import { EDGES, points, POSES } from "@/components/LivingHands";

gsap.registerPlugin(useGSAP, ScrollTrigger);

type Dot = { sx: number; sy: number; hx: number; hy: number; tx: number; ty: number; u: number; v: number; delay: number; size: number; side: 0 | 1 };
const smooth = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** Sample pixel positions of a sentence drawn off screen. */
function textPoints(lines: string[], width: number, height: number, family: string): [number, number][] {
  const c = document.createElement("canvas");
  c.width = width; c.height = height;
  const g = c.getContext("2d", { willReadFrequently: true })!;
  const size = Math.min(width / 7.2, 130);
  g.font = `500 ${size}px ${family}`;
  g.textAlign = "center";
  g.textBaseline = "middle";
  lines.forEach((line, i) => g.fillText(line, width / 2, height * 0.56 + (i - (lines.length - 1) / 2) * size * 1.05));
  const data = g.getImageData(0, 0, width, height).data;
  const out: [number, number][] = [];
  for (let y = 0; y < height; y += 3) for (let x = 0; x < width; x += 3) if (data[(y * width + x) * 4 + 3]! > 128) out.push([x, y]);
  return out;
}

export default function Story() {
  const root = useRef<HTMLElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useGSAP(() => {
    const canvas = canvasRef.current!;
    const g = canvas.getContext("2d")!;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const panels = gsap.utils.toArray<HTMLElement>(".act", root.current);
    let dots: Dot[] = [];
    let width = 0, height = 0, progress = 0, raf = 0, visible = true;
    const pointer = { x: -999, y: -999 };
    const born = performance.now();

    const build = () => {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      width = canvas.clientWidth; height = canvas.clientHeight;
      canvas.width = width * ratio; canvas.height = height * ratio;
      g.setTransform(ratio, 0, 0, ratio, 0, 0);
      const narrow = width < 760;
      const count = narrow ? 750 : 1600;
      const scale = narrow ? width / 620 : Math.min(width / 1300, height / 620) * 1.35;
      const hands = [points(POSES[0]!), points(POSES[1]!)];
      const family = getComputedStyle(document.body).getPropertyValue("--serif") || "serif";
      const words = textPoints(width < 760 ? ["Nice to", "meet you."] : ["Nice to meet you."], Math.round(width), Math.round(height), family);
      dots = Array.from({ length: count }, (_, i) => {
        const side = (i % 2) as 0 | 1;
        const [a, b] = EDGES[Math.floor(Math.random() * EDGES.length)]!;
        const joint = Math.random() < 0.28; // gather some points on the joints
        const t = joint ? 0 : Math.random();
        const pa = hands[side]![a]!, pb = hands[side]![b]!;
        const jitter = () => (Math.random() - 0.5) * (joint ? 13 : 5);
        const x = mix(pa[0], pb[0], t) + jitter(), y = mix(pa[1], pb[1], t) + jitter();
        const cx = narrow ? width * (side ? 0.72 : 0.28) : width * (side ? 0.83 : 0.57);
        const cy = narrow ? height * 0.88 : height * 0.74;
        const word = words[Math.floor((i / count) * words.length)] ?? [width / 2, height / 2];
        return { sx: Math.random() * width, sy: Math.random() * height, hx: cx + (side ? -x : x) * scale, hy: cy + y * scale,
          tx: word[0], ty: word[1], u: Math.random(), v: Math.random() * 2 - 1, delay: Math.random() * 0.12, size: 1.2 + Math.random() * 1.6, side };
      });
    };

    const show = () => panels.forEach((panel, i) => {
      const centre = [0, 0.5, 1][i]!;
      const opacity = smooth(1 - (Math.abs(progress - centre) - 0.12) / 0.14);
      panel.style.opacity = String(opacity);
      panel.style.visibility = opacity < 0.02 ? "hidden" : "visible";
      panel.style.transform = `translateY(${(centre - progress) * 60}px)`;
    });

    const frame = (now: number) => {
      g.clearRect(0, 0, width, height);
      const style = getComputedStyle(canvas);
      const colours = [style.getPropertyValue("--left"), style.getPropertyValue("--right")];
      const ink = style.getPropertyValue("--ink");
      const intro = calm ? 1 : (now - born) / 1800;
      for (const d of dots) {
        const arrive = smooth(intro - d.delay * 2);
        const toWords = smooth((progress - 0.14 - d.delay) / 0.22);
        const toVoice = smooth((progress - 0.62 - d.delay) / 0.24);
        let x = mix(d.sx, d.hx, arrive), y = mix(d.sy, d.hy, arrive);
        x = mix(x, d.tx, toWords); y = mix(y, d.ty, toWords);
        if (toVoice > 0) {
          const envelope = Math.sin(d.u * Math.PI);
          const swing = Math.sin(d.u * 22 - (calm ? 0 : now / 260)) * envelope * height * 0.13;
          x = mix(x, d.u * width, toVoice);
          y = mix(y, height * 0.74 + swing * (0.55 + 0.45 * Math.abs(d.v)) * Math.sign(d.v) + d.v * 5, toVoice);
        }
        if (!calm) {
          const breathe = (1 - toWords) * 2;
          x += Math.sin(now / 700 + d.u * 40) * breathe; y += Math.cos(now / 800 + d.v * 40) * breathe;
          const dx = x - pointer.x, dy = y - pointer.y, near = Math.hypot(dx, dy);
          if (near < 90 && near > 0) { x += (dx / near) * (90 - near) * 0.45; y += (dy / near) * (90 - near) * 0.45; }
        }
        g.fillStyle = toWords > 0.6 && toVoice < 0.4 ? ink : colours[d.side]!;
        g.beginPath(); g.arc(x, y, d.size, 0, 6.3); g.fill();
      }
      if (visible && !calm) raf = requestAnimationFrame(frame);
    };

    const redraw = () => { show(); if (calm) frame(performance.now()); };
    const resize = () => { build(); redraw(); };
    void document.fonts.ready.then(() => { resize(); if (!calm) raf = requestAnimationFrame(frame); });
    const move = (e: PointerEvent) => { const r = canvas.getBoundingClientRect(); pointer.x = e.clientX - r.left; pointer.y = e.clientY - r.top; };
    window.addEventListener("pointermove", move);
    window.addEventListener("resize", resize);
    const seen = new IntersectionObserver(([entry]) => {
      const was = visible;
      visible = Boolean(entry?.isIntersecting);
      if (visible && !was && !calm) raf = requestAnimationFrame(frame);
    });
    seen.observe(root.current!);
    ScrollTrigger.create({ trigger: root.current, start: "top top", end: "bottom bottom",
      onUpdate: (self) => { progress = self.progress; redraw(); } });
    show();
    return () => { cancelAnimationFrame(raf); seen.disconnect(); window.removeEventListener("pointermove", move); window.removeEventListener("resize", resize); };
  }, { scope: root });

  return (
    <section ref={root} className="story">
      <div className="story-stick">
        <canvas ref={canvasRef} aria-hidden="true" />
        <div className="act hero-act">
          <h1>Your hands,<br />heard.</h1>
          <p>Sign to your camera. Relay turns Indian Sign Language into English and says it aloud.</p>
          <div className="row">
            <Link href="/interpret/" className="btn clay big"><Hand size={20} aria-hidden="true" />Start signing</Link>
            <span className="scroll-cue"><ArrowDown size={16} aria-hidden="true" />Scroll</span>
          </div>
        </div>
        <div className="act top-act"><h2>Signs become sentences.</h2><p>Hands, face and body are read together.</p></div>
        <div className="act top-act"><h2>Then they get a voice.</h2><p>Check the words, and Relay says them.</p></div>
      </div>
    </section>
  );
}
