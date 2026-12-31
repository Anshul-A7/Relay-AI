"use client";
/** Dedicated Account page matching Settings layout: avatar/icon, name, account metadata, password change, sign out. */
import { Check, Copy, LogOut, Upload } from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";

import { AccountAvatar, ICON_PRESETS } from "@/components/AccountAvatar";
import { PageHead } from "@/components/ui";
import { supabase, useAuth } from "@/lib/auth";

/** Compress uploaded photo to a tiny 160x160 JPEG data URL stored in Supabase user_metadata. */
function compressImage(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Could not read that image."));
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => reject(new Error("Unsupported image format."));
      img.onload = () => {
        const size = 160;
        const canvas = document.createElement("canvas");
        canvas.width = size;
        canvas.height = size;
        const ctx = canvas.getContext("2d");
        if (!ctx) return reject(new Error("Canvas unavailable."));
        const min = Math.min(img.width, img.height);
        ctx.drawImage(img, (img.width - min) / 2, (img.height - min) / 2, min, min, 0, 0, size, size);
        resolve(canvas.toDataURL("image/jpeg", 0.82));
      };
      img.src = String(reader.result);
    };
    reader.readAsDataURL(file);
  });
}

export default function AccountPage() {
  const { user, status } = useAuth();
  const router = useRouter();
  const fileRef = useRef<HTMLInputElement>(null);

  const meta = (user?.user_metadata ?? {}) as Record<string, unknown>;
  const currentName =
    (typeof meta.full_name === "string" && meta.full_name.trim()) ||
    (typeof meta.name === "string" && meta.name.trim()) ||
    "";
  const currentAvatar =
    (typeof meta.avatar_url === "string" && meta.avatar_url) ||
    (typeof meta.picture === "string" && meta.picture) ||
    "";

  const [fullName, setFullName] = useState(currentName);
  const [avatar, setAvatar] = useState(currentAvatar);
  const [profileMsg, setProfileMsg] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [savingProfile, setSavingProfile] = useState(false);

  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [pwMsg, setPwMsg] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [savingPw, setSavingPw] = useState(false);

  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setFullName(currentName);
    setAvatar(currentAvatar);
  }, [currentName, currentAvatar]);

  const provider = String(user?.app_metadata?.provider ?? "email");
  const created = user?.created_at ? new Date(user.created_at).toLocaleDateString(undefined, { dateStyle: "medium" }) : "—";

  const saveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    const client = supabase();
    if (!client) return;
    const trimmed = fullName.trim();
    if (!trimmed) {
      setProfileMsg({ kind: "err", text: "Name cannot be empty." });
      return;
    }
    setSavingProfile(true);
    setProfileMsg(null);
    const { error } = await client.auth.updateUser({ data: { full_name: trimmed, avatar_url: avatar } });
    setSavingProfile(false);
    if (error) setProfileMsg({ kind: "err", text: error.message });
    else setProfileMsg({ kind: "ok", text: "Profile updated." });
  };

  const handleUpload = async (file?: File) => {
    if (!file) return;
    setProfileMsg(null);
    try {
      const dataUrl = await compressImage(file);
      setAvatar(dataUrl);
      const client = supabase();
      if (client) {
        setSavingProfile(true);
        const { error } = await client.auth.updateUser({ data: { full_name: fullName.trim() || currentName, avatar_url: dataUrl } });
        setSavingProfile(false);
        if (error) setProfileMsg({ kind: "err", text: error.message });
        else setProfileMsg({ kind: "ok", text: "Profile photo updated." });
      }
    } catch (err) {
      setProfileMsg({ kind: "err", text: err instanceof Error ? err.message : "Could not update photo." });
    }
  };

  const selectPreset = async (id: string) => {
    setAvatar(id);
    const client = supabase();
    if (!client) return;
    setSavingProfile(true);
    setProfileMsg(null);
    const { error } = await client.auth.updateUser({ data: { full_name: fullName.trim() || currentName, avatar_url: id } });
    setSavingProfile(false);
    if (error) setProfileMsg({ kind: "err", text: error.message });
    else setProfileMsg({ kind: "ok", text: "Profile icon updated." });
  };

  const changePassword = async (e: React.FormEvent) => {
    e.preventDefault();
    const client = supabase();
    if (!client) return;
    if (newPassword.length < 8) {
      setPwMsg({ kind: "err", text: "Password must be at least 8 characters." });
      return;
    }
    if (newPassword !== confirmPassword) {
      setPwMsg({ kind: "err", text: "Passwords do not match." });
      return;
    }
    setSavingPw(true);
    setPwMsg(null);
    const { error } = await client.auth.updateUser({ password: newPassword });
    setSavingPw(false);
    if (error) setPwMsg({ kind: "err", text: error.message });
    else {
      setNewPassword("");
      setConfirmPassword("");
      setPwMsg({ kind: "ok", text: "Password updated successfully." });
    }
  };

  const copyId = async () => {
    if (!user?.id) return;
    await navigator.clipboard?.writeText(user.id);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const signOut = () => void supabase()?.auth.signOut().then(() => router.replace("/"));

  return (
    <div className="narrow">
      <PageHead title="Account" note={user?.email ?? (status === "off" ? "Guest mode" : "")} />

      {status === "off" || !user ? (
        <section className="group">
          <h2>Guest mode</h2>
          <div>
            <p className="muted">Supabase accounts are not enabled on this server.</p>
          </div>
        </section>
      ) : (
        <>
          <section className="group">
            <h2>Profile</h2>
            <form onSubmit={(e) => void saveProfile(e)} style={{ display: "grid", gap: 20 }}>
              <div className="account-avatar-row">
                <AccountAvatar avatar={avatar} label={fullName || user.email || "?"} size={72} />
                <div className="account-avatar-actions">
                  <input
                    ref={fileRef}
                    type="file"
                    accept="image/*"
                    className="sr"
                    onChange={(e) => void handleUpload(e.target.files?.[0])}
                  />
                  <div className="row">
                    <button type="button" className="btn small" onClick={() => fileRef.current?.click()}>
                      <Upload size={15} aria-hidden="true" />
                      Upload photo
                    </button>
                    {avatar && (
                      <button type="button" className="btn small" onClick={() => void selectPreset("")}>
                        Use initial
                      </button>
                    )}
                  </div>
                  <div className="icon-picker" role="group" aria-label="Preset profile icons">
                    {ICON_PRESETS.map(({ id, label, bg, color, Icon }) => (
                      <button
                        key={id}
                        type="button"
                        title={label}
                        aria-label={label}
                        aria-pressed={avatar === id}
                        className={`icon-choice ${avatar === id ? "active" : ""}`}
                        style={{ background: bg, color }}
                        onClick={() => void selectPreset(id)}
                      >
                        <Icon size={17} strokeWidth={1.8} />
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <label className="field">
                Full name
                <input
                  type="text"
                  maxLength={80}
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Your name"
                  required
                />
              </label>

              {profileMsg && (
                <p className={`notice ${profileMsg.kind === "ok" ? "good" : ""}`} role="status">
                  {profileMsg.text}
                </p>
              )}

              <button type="submit" className="btn primary" style={{ justifySelf: "start" }} disabled={savingProfile}>
                {savingProfile ? "Saving…" : "Save profile"}
              </button>
            </form>
          </section>

          <section className="group">
            <h2>Details</h2>
            <div>
              <div className="detail-row">
                <span>Email</span>
                <strong>{user.email}</strong>
              </div>
              <div className="detail-row">
                <span>Sign-in method</span>
                <strong style={{ textTransform: "capitalize" }}>{provider}</strong>
              </div>
              <div className="detail-row">
                <span>Joined</span>
                <strong>{created}</strong>
              </div>
              <div className="detail-row">
                <span>Account ID</span>
                <span className="row" style={{ gap: 6 }}>
                  <code style={{ fontSize: 12 }}>{user.id.slice(0, 14)}…</code>
                  <button type="button" className="icon bare" aria-label="Copy account ID" onClick={() => void copyId()}>
                    {copied ? <Check size={15} style={{ color: "var(--sage)" }} /> : <Copy size={15} />}
                  </button>
                </span>
              </div>
            </div>
          </section>

          <section className="group">
            <h2>Password</h2>
            <form onSubmit={(e) => void changePassword(e)} style={{ display: "grid", gap: 16 }}>
              <label className="field">
                New password
                <input
                  type="password"
                  minLength={8}
                  autoComplete="new-password"
                  placeholder="Minimum 8 characters"
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  required
                />
              </label>
              <label className="field">
                Confirm new password
                <input
                  type="password"
                  minLength={8}
                  autoComplete="new-password"
                  placeholder="Re-enter new password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  required
                />
              </label>
              {pwMsg && (
                <p className={`notice ${pwMsg.kind === "ok" ? "good" : ""}`} role="status">
                  {pwMsg.text}
                </p>
              )}
              <button type="submit" className="btn" style={{ justifySelf: "start" }} disabled={savingPw}>
                {savingPw ? "Updating…" : "Change password"}
              </button>
            </form>
          </section>

          <section className="group">
            <h2>Session</h2>
            <div>
              <p className="muted" style={{ fontSize: 14.5 }}>
                Signing out clears your session on this browser. Your Teach Relay recordings stay safely linked to your account.
              </p>
              <button type="button" className="btn danger" style={{ justifySelf: "start" }} onClick={signOut}>
                <LogOut size={16} aria-hidden="true" />
                Sign out
              </button>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
