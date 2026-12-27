"use client";
import { BookOpen, Ear, Ellipsis, Hand, History, MessagesSquare, Settings, Video } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, type ReactNode } from "react";

import { useStored } from "@/lib/store";

const main = [
  { href: "/interpret/", label: "Interpret", icon: Hand },
  { href: "/listen/", label: "Listen", icon: Ear },
  { href: "/phrases/", label: "Phrases", icon: MessagesSquare },
  { href: "/history/", label: "History", icon: History },
];
const extra = [
  { href: "/record/", label: "Record", icon: Video },
  { href: "/model/", label: "Model", icon: BookOpen },
  { href: "/settings/", label: "Settings", icon: Settings },
];

export function Logo() {
  return (
    <svg width="30" height="30" viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="9" fill="#121834" />
      <path d="M7 22V12m4 10V8m4 14V11" stroke="#93a0ff" strokeWidth="2.6" strokeLinecap="round" />
      <path d="M18 22V11m4 11V8m4 14v-9" stroke="#ffbd45" strokeWidth="2.6" strokeLinecap="round" />
    </svg>
  );
}

export default function Shell({ children }: { children: ReactNode }) {
  const path = usePathname();
  const [settings] = useStored("settings");
  useEffect(() => {
    const root = document.documentElement;
    if (settings.theme === "system") delete root.dataset.theme;
    else root.dataset.theme = settings.theme;
    root.style.setProperty("--transcript", `${settings.textSize}px`);
  }, [settings.theme, settings.textSize]);

  const tab = ({ href, label, icon: Icon }: (typeof main)[number]) => (
    <Link key={href} href={href} className="tab" aria-current={path === href ? "page" : undefined}>
      <Icon size={20} aria-hidden="true" /> <span>{label}</span>
    </Link>
  );
  return (
    <>
      <a className="skip" href="#content">Skip to content</a>
      <header className="topbar">
        <nav aria-label="Main">
          <Link href="/" className="brand"><Logo /> ISL Interpreter</Link>
          {[...main, ...extra].map(tab)}
        </nav>
      </header>
      <main id="content">{children}</main>
      <nav className="bottombar" aria-label="Main">
        {main.map(tab)}
        {tab({ href: "/settings/", label: "More", icon: Ellipsis })}
      </nav>
      <footer>
        <div>
          <span>An assistive aid, not a certified interpreter. Do not rely on it for medical, legal or emergency use.</span>
          <Link href="/about/">About and limits</Link>
          <Link href="/privacy/">Privacy</Link>
          <Link href="/record/">Record</Link>
          <Link href="/model/">Model</Link>
        </div>
      </footer>
    </>
  );
}

export function PageHead({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="page-head"><h1>{title}</h1>{children ? <p>{children}</p> : null}</div>;
}
