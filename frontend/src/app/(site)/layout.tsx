"use client";
import { ArrowRight } from "lucide-react";
import Link from "next/link";
import type { ReactNode } from "react";

import Logo from "@/components/Logo";
import { useAuth } from "@/lib/auth";

export default function SiteLayout({ children }: { children: ReactNode }) {
  const { status } = useAuth();
  const loggedIn = status === "in";
  return (
    <>
      <header className="sitebar">
        <Logo href={loggedIn ? "/dashboard/" : "/"} />
        <nav aria-label="Account" className="row">
          <Link href="/docs/" className="btn small">Docs</Link>
          {!loggedIn && status !== "loading" && <Link href="/login/" className="btn small">Sign in</Link>}
          {status !== "loading" && (
            <Link href={loggedIn ? "/dashboard/" : "/signup/"} className="btn small primary">
              {loggedIn ? "Open Relay" : "Create account"}<ArrowRight size={15} aria-hidden="true" />
            </Link>
          )}
        </nav>
      </header>
      <main className="site">{children}</main>
      <footer className="sitefoot">
        <span>Not for emergencies or medical use.</span>
        <Link href="/docs/">Docs</Link>
        <Link href="/docs/#sitemap">Site map</Link>
        <a href="/sitemap.xml">sitemap.xml</a>
        <Link href="/about/">About</Link>
        <Link href="/privacy/">Privacy</Link>
      </footer>
    </>
  );
}
