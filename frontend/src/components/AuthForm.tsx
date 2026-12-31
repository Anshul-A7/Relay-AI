"use client";
/** Relay Auth screen: Email/Password, Google OAuth, Forgot & Reset Password, unique MediaPipe-tracked imagery. */
import { ArrowRight, Eye, EyeOff } from "lucide-react";
import { motion } from "motion/react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import Logo from "@/components/Logo";
import { supabase, useAuth } from "@/lib/auth";

type Mode = "login" | "signup" | "reset";

const ART: Record<"login" | "signup" | "reset", { src: string; alt: string; kicker: string; headline: string; caption: string; pos: string }> = {
  login: {
    src: "/images/login-tracked.jpg",
    alt: "Sign language interpreter tracked in real time with Relay MediaPipe Holistic hand, face, and upper-body landmarks.",
    kicker: "MediaPipe Holistic · isl-mc-v1",
    headline: "Sign in to your studio.",
    caption: "Real handshape, facial grammar, and posture tracking on your local server.",
    pos: "18% 38%",
  },
  signup: {
    src: "/images/signup-tracked.jpg",
    alt: "Different sign language signer tracked with Relay MediaPipe Holistic keypoints for hands, face, and pose.",
    kicker: "Live Perception · 81 Landmarks",
    headline: "Built for your hands.",
    caption: "Keep your Teach Relay recordings and session history private to your account.",
    pos: "35% 22%",
  },
  reset: {
    src: "/images/login-tracked.jpg",
    alt: "Sign language interpreter tracked with Relay MediaPipe Holistic landmarks.",
    kicker: "Account Recovery",
    headline: "Get back to signing.",
    caption: "We will send a secure link straight to your inbox to pick a new password.",
    pos: "18% 38%",
  },
};

function GoogleMark() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
      <path fill="#4285F4" d="M23.52 12.27c0-.85-.08-1.68-.22-2.48H12v4.69h6.46a5.52 5.52 0 0 1-2.4 3.62v3h3.88c2.27-2.09 3.58-5.17 3.58-8.83Z" />
      <path fill="#34A853" d="M12 24c3.24 0 5.95-1.07 7.94-2.9l-3.88-3c-1.07.72-2.45 1.15-4.06 1.15-3.13 0-5.78-2.11-6.73-4.96H1.27v3.11A12 12 0 0 0 12 24Z" />
      <path fill="#FBBC05" d="M5.27 14.29A7.2 7.2 0 0 1 4.9 12c0-.8.14-1.57.37-2.29V6.6H1.27A12 12 0 0 0 0 12c0 1.94.46 3.77 1.27 5.4l4-3.11Z" />
      <path fill="#EA4335" d="M12 4.75c1.76 0 3.34.6 4.58 1.8l3.44-3.44A11.96 11.96 0 0 0 12 0 12 12 0 0 0 1.27 6.6l4 3.11c.95-2.85 3.6-4.96 6.73-4.96Z" />
    </svg>
  );
}

/** Only same-site paths, so a crafted link cannot send someone elsewhere after sign-in. */
function nextPath(): string {
  const next = new URLSearchParams(window.location.search).get("next");
  return next && /^\/(?!\/)[\w\-/]*$/.test(next) ? next : "/dashboard/";
}

export default function AuthForm({ mode }: { mode: Mode }) {
  const router = useRouter();
  const { status } = useAuth();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [show, setShow] = useState(false);
  const [busy, setBusy] = useState<"email" | "google" | null>(null);
  const [error, setError] = useState("");
  const [done, setDone] = useState("");
  const [recovery, setRecovery] = useState(false);

  const art = ART[mode];

  useEffect(() => {
    if (window.location.hash.includes("type=recovery")) setRecovery(true);
    const client = supabase();
    if (!client) return;
    const { data: sub } = client.auth.onAuthStateChange((event) => {
      if (event === "PASSWORD_RECOVERY") setRecovery(true);
    });
    return () => { sub.subscription.unsubscribe(); };
  }, []);

  useEffect(() => {
    if (status === "in" && mode !== "reset") router.replace(nextPath());
  }, [status, mode, router]);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    const auth = supabase()?.auth;
    if (!auth) return;
    setBusy("email");
    setError("");
    setDone("");
    if (mode === "login") {
      const { error: err } = await auth.signInWithPassword({ email, password });
      setBusy(null);
      if (err) setError(err.message);
    } else if (mode === "signup") {
      const fullName = name.trim();
      if (!fullName) {
        setBusy(null);
        setError("Please enter your name.");
        return;
      }
      const { data, error: err } = await auth.signUp({
        email,
        password,
        options: {
          data: { full_name: fullName },
          emailRedirectTo: `${location.origin}/dashboard/`,
        },
      });
      setBusy(null);
      if (err) {
        setError(err.message);
      } else if (!data.session) {
        setDone(`Confirmation email sent to ${email}. Click the button in your inbox to activate your Relay account.`);
      }
    } else if (recovery) {
      if (password !== confirmPassword) {
        setBusy(null);
        setError("Passwords do not match.");
        return;
      }
      const { error: err } = await auth.updateUser({ password });
      setBusy(null);
      if (err) setError(err.message);
      else router.replace("/dashboard/");
    } else {
      const { error: err } = await auth.resetPasswordForEmail(email, {
        redirectTo: `${location.origin}/reset/`,
      });
      setBusy(null);
      if (err) setError(err.message);
      else setDone("If that email belongs to a Relay account, a reset link is on its way.");
    }
  };

  const signInGoogle = async () => {
    const auth = supabase()?.auth;
    if (!auth) return;
    setBusy("google");
    setError("");
    const { error: err } = await auth.signInWithOAuth({
      provider: "google",
      options: { redirectTo: `${location.origin}${nextPath()}` },
    });
    if (err) {
      setBusy(null);
      setError(err.message);
    }
  };

  const needsEmail = !(mode === "reset" && recovery);
  const needsPassword = mode !== "reset" || recovery;

  return (
    <div className="auth">
      {/* Left full-bleed MediaPipe-tracked editorial panel */}
      <aside className="auth-art">
        <motion.img
          key={art.src}
          src={art.src}
          alt={art.alt}
          className="auth-bg-img"
          style={{ objectPosition: art.pos }}
          initial={{ opacity: 0.4, scale: 1.03 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.65, ease: [0.16, 1, 0.3, 1] }}
        />
        <div className="auth-bg-scrim" aria-hidden="true" />
        <div className="auth-art-top">
          <Link href="/" className="auth-logo-pill">
            <Logo />
          </Link>
          <span className="auth-kicker-pill">{art.kicker}</span>
        </div>
        <div className="auth-art-bottom">
          <div className="auth-legend" aria-label="Landmark colours">
            <span><i className="lg-left" />Left hand</span>
            <span><i className="lg-right" />Right hand</span>
            <span><i className="lg-face" />Face</span>
            <span><i className="lg-pose" />Pose</span>
          </div>
          <h2>{art.headline}</h2>
          <p>{art.caption}</p>
        </div>
      </aside>

      {/* Right crisp authentication form */}
      <main className="auth-side">
        <motion.section
          key={`${mode}-${recovery ? "rec" : "std"}`}
          className="auth-panel"
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ type: "spring", stiffness: 260, damping: 28 }}
        >
          <div className="auth-heading">
            <p className="eyebrow-tag" style={{ marginBottom: 8 }}>
              {mode === "login" ? "Welcome back" : mode === "signup" ? "Relay account" : recovery ? "New password" : "Password recovery"}
            </p>
            <h1>
              {mode === "login"
                ? "Sign in to Relay"
                : mode === "signup"
                  ? "Create your account"
                  : recovery
                    ? "Choose a new password"
                    : "Reset your password"}
            </h1>
            <p className="muted">
              {mode === "login"
                ? "Continue to live interpretation and your Teach Relay clips."
                : mode === "signup"
                  ? "Private recordings and history tied to your account."
                  : recovery
                    ? "Pick a strong password of at least 8 characters."
                    : "Enter your account email and we will send you a reset link."}
            </p>
          </div>

          {status === "off" ? (
            <div className="stack">
              <p className="notice">
                Accounts aren’t switched on yet. Add <code>SUPABASE_URL</code> and{" "}
                <code>SUPABASE_PUBLISHABLE_KEY</code> to <code>.env</code> and restart.
              </p>
              <Link href="/dashboard/" className="btn clay big">
                Continue as guest
                <ArrowRight size={17} aria-hidden="true" />
              </Link>
            </div>
          ) : (
            <div className="stack">
              {mode !== "reset" && (
                <>
                  <button
                    type="button"
                    className="btn-google"
                    disabled={busy !== null || status === "loading"}
                    onClick={() => void signInGoogle()}
                  >
                    <GoogleMark />
                    <span>{busy === "google" ? "Connecting to Google…" : "Continue with Google"}</span>
                  </button>

                  <div className="auth-divider" aria-hidden="true">
                    <i /><span>or</span><i />
                  </div>
                </>
              )}

              <form onSubmit={(e) => void submit(e)} className="stack">
                {mode === "signup" && (
                  <label className="field">
                    Full name
                    <input
                      type="text"
                      autoComplete="name"
                      placeholder="Your name"
                      required
                      maxLength={80}
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                    />
                  </label>
                )}

                {needsEmail && (
                  <label className="field">
                    Email
                    <input
                      type="email"
                      autoComplete="email"
                      placeholder="you@example.com"
                      required
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                    />
                  </label>
                )}

                {needsPassword && (
                  <label className="field">
                    <span className="field-row">
                      <span>{recovery ? "New password" : "Password"}</span>
                      {mode === "login" && (
                        <Link href="/reset/" className="field-link">Forgot password?</Link>
                      )}
                    </span>
                    <span className="password">
                      <input
                        type={show ? "text" : "password"}
                        placeholder={mode === "login" ? "Enter your password" : "Minimum 8 characters"}
                        required
                        minLength={mode === "login" ? 1 : 8}
                        value={password}
                        autoComplete={mode === "login" ? "current-password" : "new-password"}
                        onChange={(e) => setPassword(e.target.value)}
                      />
                      <button
                        type="button"
                        className="icon bare"
                        aria-label={show ? "Hide password" : "Show password"}
                        onClick={() => setShow(!show)}
                      >
                        {show ? <EyeOff size={17} /> : <Eye size={17} />}
                      </button>
                    </span>
                  </label>
                )}

                {mode === "reset" && recovery && (
                  <label className="field">
                    Confirm new password
                    <input
                      type={show ? "text" : "password"}
                      placeholder="Re-enter your new password"
                      required
                      minLength={8}
                      value={confirmPassword}
                      autoComplete="new-password"
                      onChange={(e) => setConfirmPassword(e.target.value)}
                    />
                  </label>
                )}

                {error && <p className="notice" role="alert">{error}</p>}
                {done && <p className="notice good" role="status">{done}</p>}

                <button
                  type="submit"
                  className="btn clay big auth-submit"
                  disabled={busy !== null || status === "loading"}
                >
                  {busy === "email"
                    ? "One moment…"
                    : mode === "login"
                      ? "Sign in"
                      : mode === "signup"
                        ? "Create account"
                        : recovery
                          ? "Save new password"
                          : "Send reset link"}
                  <ArrowRight size={17} aria-hidden="true" />
                </button>
              </form>
            </div>
          )}

          <p className="auth-switch">
            {mode === "login" ? (
              <>New to Relay? <Link href="/signup/">Create account</Link></>
            ) : mode === "signup" ? (
              <>Already have an account? <Link href="/login/">Sign in</Link></>
            ) : (
              <>Remembered your password? <Link href="/login/">Back to sign in</Link></>
            )}
          </p>
        </motion.section>
      </main>
    </div>
  );
}
