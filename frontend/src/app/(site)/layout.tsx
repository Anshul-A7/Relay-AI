"use client";
import { ArrowRight } from "lucide-react";
import Link from "next/link";
import type { ReactNode } from "react";

import Logo from "@/components/Logo";
import { useAuth } from "@/lib/auth";

export default function SiteLayout({ children }: { children: ReactNode }) {
  const { status } = useAuth();
  const inside = status === "in" || status === "off";
  return (
    <>
      <header className="sitebar">
        <Logo />
        <nav aria-label="Account" className="row">
          {status === "out" && <Link href="/login/" className="btn small">Sign in</Link>}
          {status !== "loading" && (
            <Link href={inside ? "/dashboard/" : "/signup/"} className="btn small primary">
              {inside ? "Open Relay" : "Create account"}<ArrowRight size={15} aria-hidden="true" />
            </Link>
          )}
        </nav>
      </header>
      <main className="site">{children}</main>
      <footer className="sitefoot">
        <span>Not for emergencies or medical use.</span>
        <Link href="/about/">About</Link>
        <Link href="/privacy/">Privacy</Link>
      </footer>
    </>
  );
}
