"use client";
/** Vocaria-inspired editorial dark footer adapted to Relay AI's warm obsidian, cream serif, and clay palette. */
import { ArrowUpRight, CircleDot, Cpu, Sparkles } from "lucide-react";
import { motion, useInView } from "motion/react";
import Link from "next/link";
import { useRef } from "react";

import Logo from "@/components/Logo";
import { useAuth } from "@/lib/auth";

const CREDITS = [
  "INCLUDE (CC BY 4.0)",
  "MediaPipe Holistic",
  "PyTorch",
  "Conformer",
  "safetensors",
  "Next.js 16",
  "FastAPI",
  "Supabase Auth",
] as const;

export default function RelayFooter() {
  const { status } = useAuth();
  const loggedIn = status === "in";
  const gate = (target: string) => (loggedIn ? target : `/login/?next=${encodeURIComponent(target)}`);

  const heroRef = useRef<HTMLDivElement>(null);
  const gridRef = useRef<HTMLDivElement>(null);
  const wordmarkRef = useRef<HTMLDivElement>(null);
  const barRef = useRef<HTMLDivElement>(null);

  const heroInView = useInView(heroRef, { once: true, amount: 0.2 });
  const gridInView = useInView(gridRef, { once: true, amount: 0.15 });
  const wordmarkInView = useInView(wordmarkRef, { once: true, amount: 0.25 });
  const barInView = useInView(barRef, { once: true, amount: 0.4 });

  const cols = [
    {
      title: "Platform",
      items: [
        { name: "Overview", href: "/" },
        { name: "Documentation", href: "/docs/" },
        { name: "Benchmarks", href: "/docs/#benchmarks" },
        { name: "Site map", href: "/docs/#sitemap" },
      ],
    },
    {
      title: "Workspace",
      items: [
        { name: "Interpret", href: gate("/interpret/") },
        { name: "Live Captions", href: gate("/listen/") },
        { name: "Phrases", href: gate("/phrases/") },
        { name: "Teach Relay", href: gate("/record/") },
        { name: "Model Inspector", href: gate("/model/") },
      ],
    },
    {
      title: "Project",
      items: [
        { name: "GitHub", href: "https://github.com/Anshul-A7/Relay-AI", external: true },
        { name: "About", href: "/about/" },
        { name: "Privacy", href: "/privacy/" },
        { name: "sitemap.xml", href: "/sitemap.xml", external: true },
      ],
    },
  ];

  return (
    <footer className="vfoot">
      {/* Top statement + Vocaria pill links */}
      <div ref={heroRef} className="vfoot-top">
        <div className="vfoot-lead">
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={heroInView ? { opacity: 1, y: 0 } : {}}
            transition={{ duration: 0.5 }}
            className="vfoot-logo"
          >
            <Logo href={loggedIn ? "/dashboard/" : "/"} />
          </motion.div>
          <motion.h2
            initial={{ clipPath: "inset(0 100% 0 0)" }}
            animate={heroInView ? { clipPath: "inset(0 0% 0 0)" } : {}}
            transition={{ duration: 0.9, ease: [0.22, 1, 0.36, 1], delay: 0.12 }}
          >
            Indian Sign Language, read with honesty — hands, posture, and expression together from one calm platform.
          </motion.h2>
        </div>

        <div className="vfoot-pills">
          <motion.a
            href="https://anshul-portfolio.vercel.app/"
            target="_blank"
            rel="noopener noreferrer"
            initial={{ opacity: 0, x: 24 }}
            animate={heroInView ? { opacity: 1, x: 0 } : {}}
            transition={{ duration: 0.55, delay: 0.3 }}
            whileHover={{ scale: 1.02 }}
            whileTap={{ scale: 0.98 }}
            className="vfoot-pill-cta"
          >
            <span>VISIT PORTFOLIO</span>
            <ArrowUpRight size={16} aria-hidden="true" />
          </motion.a>
          <motion.a
            href="https://aexotrex.vercel.app/"
            target="_blank"
            rel="noopener noreferrer"
            initial={{ opacity: 0, x: 24 }}
            animate={heroInView ? { opacity: 1, x: 0 } : {}}
            transition={{ duration: 0.55, delay: 0.42 }}
            whileHover={{ scale: 1.02 }}
            whileTap={{ scale: 0.98 }}
            className="vfoot-pill-cta"
          >
            <span className="vfoot-pill-inline">
              <Sparkles size={14} aria-hidden="true" />
              AEXOTREX
            </span>
            <ArrowUpRight size={16} aria-hidden="true" />
          </motion.a>
        </div>
      </div>

      {/* Meta columns + open research credits */}
      <div ref={gridRef} className="vfoot-grid">
        {cols.map((col, colIdx) => (
          <motion.div
            key={col.title}
            initial={{ opacity: 0, y: 18 }}
            animate={gridInView ? { opacity: 1, y: 0 } : {}}
            transition={{ duration: 0.48, delay: 0.08 + colIdx * 0.08 }}
          >
            <div className="vfoot-col-title">{col.title}</div>
            <ul className="vfoot-links">
              {col.items.map((item) => (
                <li key={item.name}>
                  {"external" in item && item.external ? (
                    <a
                      href={item.href}
                      target={item.href.startsWith("http") ? "_blank" : undefined}
                      rel={item.href.startsWith("http") ? "noopener noreferrer" : undefined}
                    >
                      {item.name}
                    </a>
                  ) : (
                    <Link href={item.href}>{item.name}</Link>
                  )}
                </li>
              ))}
            </ul>
          </motion.div>
        ))}

        <motion.div
          className="vfoot-credits"
          initial={{ opacity: 0, y: 18 }}
          animate={gridInView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.5, delay: 0.32 }}
        >
          <div className="vfoot-col-title with-icon">
            <Cpu size={12} aria-hidden="true" />
            Powered by · open research credits
          </div>
          <div className="vfoot-credit-chips">
            {CREDITS.map((credit, i) => (
              <motion.span
                key={credit}
                initial={{ opacity: 0, scale: 0.92 }}
                animate={gridInView ? { opacity: 1, scale: 1 } : {}}
                transition={{ duration: 0.38, delay: 0.36 + i * 0.035 }}
                className="vfoot-chip"
              >
                <CircleDot size={9} aria-hidden="true" />
                {credit}
              </motion.span>
            ))}
          </div>
          <p className="vfoot-credit-note">
            Relay AI builds on open-source research and datasets. Not for emergencies, medical diagnosis, or
            safety-critical use. All trademarks and datasets belong to their respective authors.
          </p>
        </motion.div>
      </div>

      {/* Massive character-reveal wordmark */}
      <div ref={wordmarkRef} className="vfoot-wordmark-wrap" aria-hidden="true">
        <div className="vfoot-wordmark">
          {"Relay".split("").map((char, i) => (
            <motion.span
              key={i}
              initial={{ opacity: 0, y: 42 }}
              animate={wordmarkInView ? { opacity: 1, y: 0 } : {}}
              transition={{ duration: 0.52, delay: i * 0.065, ease: [0.22, 1, 0.36, 1] }}
            >
              {char}
            </motion.span>
          ))}
          <motion.span
            className="vfoot-dot"
            initial={{ opacity: 0, scale: 0 }}
            animate={wordmarkInView ? { opacity: 1, scale: 1 } : {}}
            transition={{ duration: 0.42, delay: 0.44, type: "spring", stiffness: 290 }}
          >
            .
          </motion.span>
        </div>
      </div>

      {/* Bottom metadata bar */}
      <div ref={barRef} className="vfoot-bar">
        <div className="vfoot-bar-inner">
          <motion.div
            initial={{ opacity: 0, x: -16 }}
            animate={barInView ? { opacity: 1, x: 0 } : {}}
            transition={{ duration: 0.45, delay: 0.08 }}
            className="vfoot-bar-left"
          >
            <span>© {new Date().getFullYear()} RELAY AI — BUILT FOR SIGNERS.</span>
            <Link href="/privacy/">Privacy</Link>
            <Link href="/about/">About</Link>
          </motion.div>
          <motion.span
            initial={{ opacity: 0 }}
            animate={barInView ? { opacity: 1 } : {}}
            transition={{ duration: 0.55, delay: 0.2 }}
          >
            INDIAN SIGN LANGUAGE · INCLUDE CC BY 4.0
          </motion.span>
          <motion.span
            initial={{ opacity: 0, x: 16 }}
            animate={barInView ? { opacity: 1, x: 0 } : {}}
            transition={{ duration: 0.45, delay: 0.28 }}
          >
            SCHEMA ISL-MC-V1 · PROTOCOL V1
          </motion.span>
        </div>
      </div>
    </footer>
  );
}
