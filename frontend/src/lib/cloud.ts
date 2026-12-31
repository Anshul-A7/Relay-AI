"use client";
/** Optional Supabase Postgres + Storage sync. Falls back seamlessly to localStorage if schema isn't applied yet. */
import { supabase } from "./auth";
import { read, write, type HistoryItem } from "./store";

export type CloudRecording = {
  id: string;
  text: string;
  signer: string;
  gloss: string[];
  storagePath?: string;
  source: "cloud" | "local";
};

type SyncState = "local" | "synced";
let syncState: SyncState = "local";
const syncListeners = new Set<() => void>();
const setSyncState = (next: SyncState) => {
  if (syncState === next) return;
  syncState = next;
  syncListeners.forEach((l) => l());
};
export const getSyncState = () => syncState;
export const subscribeSyncState = (l: () => void) => {
  syncListeners.add(l);
  return () => { syncListeners.delete(l); };
};

const BUCKET = "teach-clips";

function isMissingTable(error: { code?: string; message?: string } | null): boolean {
  if (!error) return false;
  return error.code === "42P01" || error.code === "PGRST205" || /relation .* does not exist/i.test(error.message ?? "");
}

async function currentUserId(): Promise<string | null> {
  const client = supabase();
  if (!client) return null;
  const { data } = await client.auth.getUser();
  return data.user?.id ?? null;
}

/** Pulls history & quick phrases from Supabase once on sign-in, uploading local items if cloud is empty. */
export async function hydrateFromCloud(): Promise<void> {
  const client = supabase();
  const userId = await currentUserId();
  if (!client || !userId) return setSyncState("local");

  try {
    const [hRes, pRes] = await Promise.all([
      client.from("history_items").select("at, text, source").eq("user_id", userId).order("at", { ascending: true }).limit(500),
      client.from("quick_phrases").select("text, position").eq("user_id", userId).order("position", { ascending: true }),
    ]);

    if (isMissingTable(hRes.error) || isMissingTable(pRes.error)) {
      return setSyncState("local");
    }
    if (hRes.error || pRes.error) return setSyncState("local");

    const remoteHistory = (hRes.data ?? []) as HistoryItem[];
    const localHistory = read("history");
    if (remoteHistory.length > 0) {
      write("history", remoteHistory);
    } else if (localHistory.length > 0) {
      await client.from("history_items").insert(
        localHistory.slice(-200).map((item) => ({ user_id: userId, at: item.at, text: item.text, source: item.source })),
      );
    }

    const remotePhrases = (pRes.data ?? []).map((r) => String(r.text));
    const localPhrases = read("phrases");
    if (remotePhrases.length > 0) {
      write("phrases", remotePhrases);
    } else if (localPhrases.length > 0) {
      await client.from("quick_phrases").upsert(
        localPhrases.map((text, position) => ({ user_id: userId, text, position })),
        { onConflict: "user_id,text" },
      );
    }

    setSyncState("synced");
  } catch {
    setSyncState("local");
  }
}

export async function pushHistoryItem(item: HistoryItem): Promise<void> {
  const client = supabase();
  const userId = await currentUserId();
  if (!client || !userId) return;
  try {
    const { error } = await client.from("history_items").insert({
      user_id: userId,
      at: item.at,
      text: item.text,
      source: item.source,
    });
    if (!error) setSyncState("synced");
  } catch { /* stay local */ }
}

export async function deleteHistoryItemCloud(item: HistoryItem): Promise<void> {
  const client = supabase();
  const userId = await currentUserId();
  if (!client || !userId) return;
  try {
    await client.from("history_items").delete().match({
      user_id: userId,
      at: item.at,
      text: item.text,
      source: item.source,
    });
  } catch { /* ignore */ }
}

export async function clearHistoryCloud(): Promise<void> {
  const client = supabase();
  const userId = await currentUserId();
  if (!client || !userId) return;
  try {
    await client.from("history_items").delete().eq("user_id", userId);
  } catch { /* ignore */ }
}

export async function savePhrasesCloud(phrases: string[]): Promise<void> {
  const client = supabase();
  const userId = await currentUserId();
  if (!client || !userId) return;
  try {
    const { error: delErr } = await client.from("quick_phrases").delete().eq("user_id", userId);
    if (isMissingTable(delErr) || delErr) return;
    if (phrases.length > 0) {
      await client.from("quick_phrases").insert(
        phrases.map((text, position) => ({ user_id: userId, text, position })),
      );
    }
    setSyncState("synced");
  } catch { /* stay local */ }
}

export async function listCloudRecordings(): Promise<CloudRecording[] | null> {
  const client = supabase();
  const userId = await currentUserId();
  if (!client || !userId) return null;
  try {
    const { data, error } = await client
      .from("recordings")
      .select("id, english_text, signer_code, gloss, storage_path")
      .eq("user_id", userId)
      .order("created_at", { ascending: false });
    if (isMissingTable(error) || error) return null;
    return (data ?? []).map((r) => ({
      id: String(r.id),
      text: String(r.english_text),
      signer: String(r.signer_code),
      gloss: Array.isArray(r.gloss) ? r.gloss.map(String) : [],
      storagePath: String(r.storage_path),
      source: "cloud" as const,
    }));
  } catch {
    return null;
  }
}

export async function uploadCloudRecording(
  clip: Blob,
  text: string,
  signer: string,
  glossRaw: string,
): Promise<CloudRecording | null> {
  const client = supabase();
  const userId = await currentUserId();
  if (!client || !userId) return null;
  const id = (globalThis.crypto?.randomUUID?.() ?? `${Date.now()}`).replaceAll("-", "").slice(0, 12);
  const contentType = clip.type.includes("mp4") ? "video/mp4" : "video/webm";
  const ext = contentType === "video/mp4" ? "mp4" : "webm";
  const storagePath = `${userId}/${id}.${ext}`;
  const gloss = glossRaw.split(",").map((g) => g.trim().toLowerCase()).filter(Boolean);

  try {
    const up = await client.storage.from(BUCKET).upload(storagePath, clip, { contentType, upsert: false });
    if (up.error) return null;
    const ins = await client.from("recordings").insert({
      id,
      user_id: userId,
      signer_code: signer.trim(),
      english_text: text.trim(),
      gloss,
      storage_path: storagePath,
      content_type: contentType,
      size_bytes: clip.size,
      consented: true,
    });
    if (ins.error) {
      await client.storage.from(BUCKET).remove([storagePath]);
      return null;
    }
    return { id, text: text.trim(), signer: signer.trim(), gloss, storagePath, source: "cloud" };
  } catch {
    return null;
  }
}

export async function deleteCloudRecording(id: string, storagePath?: string): Promise<boolean> {
  const client = supabase();
  const userId = await currentUserId();
  if (!client || !userId) return false;
  try {
    const del = await client.from("recordings").delete().match({ id, user_id: userId });
    if (del.error) return false;
    if (storagePath) await client.storage.from(BUCKET).remove([storagePath]);
    return true;
  } catch {
    return false;
  }
}
