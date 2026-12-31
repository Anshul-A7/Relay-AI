"use client";
/** Shared profile avatar renderer (uploaded photo, preset Relay icon, or initial). */
import { Compass, Hand, Smile, Sparkles, Star, User } from "lucide-react";

export const ICON_PRESETS = [
  { id: "icon:hand:#b4532f", label: "Clay hand", bg: "#f8ebe4", color: "#b4532f", Icon: Hand },
  { id: "icon:sparkles:#3f63a8", label: "Slate sparkles", bg: "#eef2fa", color: "#3f63a8", Icon: Sparkles },
  { id: "icon:smile:#3c7453", label: "Sage smile", bg: "#e8f1eb", color: "#3c7453", Icon: Smile },
  { id: "icon:star:#8f631e", label: "Amber star", bg: "#f7f1e3", color: "#8f631e", Icon: Star },
  { id: "icon:compass:#1f1e1b", label: "Ink compass", bg: "#f2efe9", color: "#1f1e1b", Icon: Compass },
  { id: "icon:user:#6e6a62", label: "Stone user", bg: "#f2efe9", color: "#6e6a62", Icon: User },
] as const;

export function AccountAvatar({ avatar, label, size = 40 }: { avatar?: string; label: string; size?: number }) {
  const preset = ICON_PRESETS.find((p) => p.id === avatar);
  if (preset) {
    const { Icon } = preset;
    return (
      <span
        className="avatar-badge"
        style={{ width: size, height: size, background: preset.bg, color: preset.color }}
        aria-hidden="true"
      >
        <Icon size={Math.round(size * 0.48)} strokeWidth={1.8} />
      </span>
    );
  }
  if (avatar && (avatar.startsWith("data:image/") || avatar.startsWith("https://"))) {
    return (
      <img
        src={avatar}
        alt=""
        width={size}
        height={size}
        className="avatar-badge img"
        style={{ width: size, height: size }}
      />
    );
  }
  return (
    <span className="avatar-badge initial" style={{ width: size, height: size, fontSize: Math.round(size * 0.44) }} aria-hidden="true">
      {(label || "?")[0]?.toUpperCase()}
    </span>
  );
}
