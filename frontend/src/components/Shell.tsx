"use client";
import { Ear, Hand, History, MessagesSquare, Settings } from "lucide-react";
import { MotionConfig, motion } from "motion/react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, type ReactNode } from "react";

import { useStored } from "@/lib/store";

const PAGES = [
  { href: "/interpret/", label: "Interpret", icon: Hand },
  { href: "/listen/", label: "Listen", icon: Ear },
  { href: "/phrases/", label: "Phrases", icon: MessagesSquare },
  { href: "/history/", label: "History", icon: History },
];

/** Relay mark: something handed from one side to the other. */
export function Logo() {
  return (
    <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true" fill="none" strokeLinecap="round" strokeWidth="3">
      <path d="M5 17C5 8 14 4 20 9" stroke="var(--left)" />
      <path d="M23 11c0 9-9 13-15 8" stroke="var(--right)" />
      <circle cx="14" cy="14" r="3.2" fill="var(--ink)" />
    </svg>
  );
}

export default function Shell({ children }: { children: ReactNode }) {
  const path = usePathname();
  const [settings] = useStored("settings");
  useEffect(() => {
    document.documentElement.dataset.theme = settings.theme;
    document.documentElement.style.setProperty("--transcript", `${settings.textSize}px`);
  }, [settings.theme, settings.textSize]);
  const current = (href: string) => (path === href ? "page" : undefined);

  return (
    <MotionConfig reducedMotion="user">
      <a className="skip" href="#content">Skip to content</a>
      <header className="top">
        <nav aria-label="Main">
          <Link href="/" className="brand"><Logo />Relay</Link>
          <div className="pills">
            {PAGES.map(({ href, label }) => (
              <Link key={href} href={href} className="pill" aria-current={current(href)}>
                {path === href && <motion.i layoutId="nav" transition={{ type: "spring", bounce: 0.22, duration: 0.5 }} />}
                <span>{label}</span>
              </Link>
            ))}
          </div>
          <Link href="/settings/" className="icon" aria-label="Settings" aria-current={current("/settings/")}><Settings size={19} /></Link>
        </nav>
      </header>
      <main id="content">{children}</main>
      <footer>
        <span>Not for emergencies or medical use.</span>
        <Link href="/record/">Teach Relay</Link>
        <Link href="/model/">Model</Link>
        <Link href="/about/">About</Link>
        <Link href="/privacy/">Privacy</Link>
      </footer>
      <nav className="bottom" aria-label="Main">
        {[...PAGES, { href: "/settings/", label: "Settings", icon: Settings }].map(({ href, label, icon: Icon }) => (
          <Link key={href} href={href} aria-current={current(href)}><Icon size={21} aria-hidden="true" />{label}</Link>
        ))}
      </nav>
    </MotionConfig>
  );
}
