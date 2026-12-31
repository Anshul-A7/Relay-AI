"use client";
import { BookOpen, Ear, Hand, History, LayoutGrid, LogOut, Menu, MessagesSquare, PanelLeft, Settings, Sparkles, User, Video, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState, type ReactNode } from "react";

import { AccountAvatar } from "@/components/AccountAvatar";
import Logo from "@/components/Logo";
import { supabase, useAuth } from "@/lib/auth";

const MAIN = [
  { href: "/dashboard/", label: "Home", icon: LayoutGrid },
  { href: "/interpret/", label: "Interpret", icon: Hand },
  { href: "/listen/", label: "Listen", icon: Ear },
  { href: "/phrases/", label: "Phrases", icon: MessagesSquare },
  { href: "/history/", label: "History", icon: History },
];
const MORE = [
  { href: "/record/", label: "Teach Relay", icon: Video },
  { href: "/model/", label: "Model", icon: Sparkles },
  { href: "/docs/", label: "Docs", icon: BookOpen },
  { href: "/account/", label: "Account", icon: User },
  { href: "/settings/", label: "Settings", icon: Settings },
];

export default function AppLayout({ children }: { children: ReactNode }) {
  const path = usePathname();
  const router = useRouter();
  const { status, user } = useAuth();
  const [collapsed, setCollapsed] = useState(false);
  const [drawer, setDrawer] = useState(false);

  useEffect(() => setDrawer(false), [path]);
  useEffect(() => {
    // Client-side convenience only; the server checks the token on every protected call.
    if (status === "out") router.replace(`/login/?next=${encodeURIComponent(path)}`);
  }, [status, path, router]);

  if (status === "loading" || status === "out") return <div className="boot" role="status">Opening Relay</div>;

  const item = ({ href, label, icon: Icon }: (typeof MAIN)[number]) => (
    <Link key={href} href={href} className="side-item" aria-current={path === href ? "page" : undefined} title={label}>
      {path === href && <motion.i layoutId="side" transition={{ type: "spring", bounce: 0.2, duration: 0.45 }} />}
      <Icon size={19} aria-hidden="true" /><span>{label}</span>
    </Link>
  );
  const signOut = () => void supabase()?.auth.signOut().then(() => router.replace("/"));
  const meta = (user?.user_metadata ?? {}) as Record<string, unknown>;
  const displayName = (typeof meta.full_name === "string" && meta.full_name.trim())
    || (typeof meta.name === "string" && meta.name.trim())
    || user?.email
    || "";
  const avatar = (typeof meta.avatar_url === "string" && meta.avatar_url)
    || (typeof meta.picture === "string" && meta.picture)
    || "";
  const account = user ? (
    <div className="account-dock">
      <Link href="/account/" className="account-link" aria-current={path === "/account/" ? "page" : undefined} title="Open account settings">
        <AccountAvatar avatar={avatar} label={displayName} size={36} />
        <span className="account-meta">
          <strong>{displayName}</strong>
          <small>View account</small>
        </span>
      </Link>
      <button className="btn-signout" aria-label="Sign out" title="Sign out" onClick={signOut}>
        <LogOut size={15} aria-hidden="true" />
        <span>Sign out</span>
      </button>
    </div>
  ) : (
    <div className="account"><b aria-hidden="true">G</b><span>Guest mode</span></div>
  );

  return (
    <div className={`shell ${collapsed ? "collapsed" : ""}`}>
      <a className="skip" href="#content">Skip to content</a>
      <aside className="side">
        <div className="side-top">
          <Logo href="/dashboard/" text={!collapsed} />
          <button className="icon bare" aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"} aria-expanded={!collapsed}
            onClick={() => setCollapsed(!collapsed)}><PanelLeft size={18} /></button>
        </div>
        <nav aria-label="Main">{MAIN.map(item)}<hr />{MORE.map(item)}</nav>
        {account}
      </aside>
      <header className="mobilebar">
        <Logo href="/dashboard/" />
        <button className="icon" aria-label="Menu" onClick={() => setDrawer(true)}><Menu size={19} /></button>
      </header>
      <AnimatePresence>
        {drawer && (
          <>
            <motion.button className="scrim" aria-label="Close menu" onClick={() => setDrawer(false)} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} />
            <motion.aside className="drawer" initial={{ x: "100%" }} animate={{ x: 0 }} exit={{ x: "100%" }} transition={{ type: "spring", bounce: 0.1, duration: 0.45 }}>
              <button className="icon" aria-label="Close" onClick={() => setDrawer(false)}><X size={19} /></button>
              <nav aria-label="Menu">{[...MAIN, ...MORE].map(item)}</nav>
              {account}
            </motion.aside>
          </>
        )}
      </AnimatePresence>
      <motion.main id="content" key={path} initial={{ opacity: 0 }} animate={{ opacity: 1 }}>{children}</motion.main>
      <nav className="bottom" aria-label="Quick">
        {MAIN.map(({ href, label, icon: Icon }) => (
          <Link key={href} href={href} aria-current={path === href ? "page" : undefined}><Icon size={21} aria-hidden="true" />{label}</Link>
        ))}
      </nav>
    </div>
  );
}
