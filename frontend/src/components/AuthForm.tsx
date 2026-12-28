"use client";
import { ArrowRight, Eye, EyeOff, Mail } from "lucide-react";
import { motion } from "motion/react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import LivingHands from "@/components/LivingHands";
import Logo from "@/components/Logo";
import { supabase, useAuth } from "@/lib/auth";

type Mode = "login" | "signup" | "reset";
const TITLE = { login: "Welcome back.", signup: "Make it yours.", reset: "Reset password." };

/** Only same-site paths, so a crafted link cannot send someone elsewhere after sign-in. */
function nextPath(): string {
  const next = new URLSearchParams(window.location.search).get("next");
  return next && /^\/(?!\/)[\w\-/]*$/.test(next) ? next : "/dashboard/";
}

export default function AuthForm({ mode }: { mode: Mode }) {
  const router = useRouter();
  const { status } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [show, setShow] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [done, setDone] = useState("");
  const [recovery, setRecovery] = useState(false);

  useEffect(() => { if (window.location.hash.includes("type=recovery")) setRecovery(true); }, []);
  useEffect(() => { if (status === "in" && mode !== "reset") router.replace(nextPath()); }, [status, mode, router]);

  const run = async (work: () => Promise<{ error: { message: string } | null }>, success = "") => {
    setBusy(true); setError(""); setDone("");
    const { error } = await work();
    setBusy(false);
    if (error) setError(error.message); else setDone(success);
  };

  const submit = (event: React.FormEvent) => {
    event.preventDefault();
    const auth = supabase()?.auth;
    if (!auth) return;
    if (mode === "login") void run(() => auth.signInWithPassword({ email, password }));
    else if (mode === "signup")
      void run(async () => {
        const result = await auth.signUp({ email, password, options: { emailRedirectTo: `${location.origin}/dashboard/` } });
        if (!result.error && !result.data.session) setDone("Check your email to confirm, then sign in.");
        return result;
      });
    else if (recovery)
      void run(async () => { const r = await auth.updateUser({ password }); if (!r.error) router.replace("/dashboard/"); return r; });
    else void run(() => auth.resetPasswordForEmail(email, { redirectTo: `${location.origin}/reset/` }), "If that account exists, a reset link is on its way.");
  };

  const magic = () => {
    const auth = supabase()?.auth;
    if (!auth) return;
    if (!email) return setError("Enter your email first.");
    void run(() => auth.signInWithOtp({ email, options: { shouldCreateUser: false, emailRedirectTo: `${location.origin}/dashboard/` } }),
      "Check your email for a sign-in link.");
  };

  const needsEmail = !(mode === "reset" && recovery);
  const needsPassword = mode !== "reset" || recovery;

  return (
    <div className="auth">
      <aside className="auth-art">
        <Logo />
        <div><LivingHands /><h2>Your hands, heard.</h2></div>
      </aside>
      <motion.section className="auth-panel" initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} transition={{ type: "spring", bounce: 0.2 }}>
        <h1>{mode === "reset" && recovery ? "New password." : TITLE[mode]}</h1>
        {status === "off" ? (
          <>
            <p className="muted">Accounts aren’t switched on for this server. Add <code>SUPABASE_URL</code> and <code>SUPABASE_PUBLISHABLE_KEY</code> to <code>.env</code>, then restart.</p>
            <Link href="/dashboard/" className="btn clay big">Continue as guest<ArrowRight size={17} /></Link>
          </>
        ) : (
          <form onSubmit={submit} className="stack">
            {needsEmail && <label className="field">Email<input type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} /></label>}
            {needsPassword && (
              <label className="field">Password
                <span className="password">
                  <input type={show ? "text" : "password"} required minLength={mode === "login" ? 1 : 8} value={password}
                    autoComplete={mode === "login" ? "current-password" : "new-password"} onChange={(e) => setPassword(e.target.value)} />
                  <button type="button" className="icon bare" aria-label={show ? "Hide password" : "Show password"} onClick={() => setShow(!show)}>
                    {show ? <EyeOff size={17} /> : <Eye size={17} />}</button>
                </span>
                {mode !== "login" && <small className="muted">At least 8 characters.</small>}
              </label>
            )}
            {error && <p className="notice" role="alert">{error}</p>}
            {done && <p className="notice good" role="status">{done}</p>}
            <button className="btn clay big" disabled={busy || status === "loading"}>
              {busy ? "One moment" : mode === "login" ? "Sign in" : mode === "signup" ? "Create account" : recovery ? "Save password" : "Send reset link"}
            </button>
            {mode === "login" && <button type="button" className="btn big" disabled={busy} onClick={magic}><Mail size={17} />Email me a link</button>}
          </form>
        )}
        <p className="auth-links">
          {mode === "login" ? <><Link href="/signup/">Create account</Link><Link href="/reset/">Forgot password?</Link></>
            : <Link href="/login/">{mode === "signup" ? "I already have an account" : "Back to sign in"}</Link>}
        </p>
      </motion.section>
    </div>
  );
}
