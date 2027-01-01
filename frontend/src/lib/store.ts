"use client";
/** Small typed localStorage store. Falls back to memory if storage is blocked. */
import { useCallback, useSyncExternalStore } from "react";

export type Settings = {
  voice: string; rate: number; autoSpeak: boolean; textSize: number; theme: "system" | "light" | "dark";
  camera: string; fps: number; serverUrl: string; accessCode: string; saveHistory: boolean;
};
export type HistoryItem = { at: number; text: string; source: "signed" | "typed" | "heard" };

export const defaults = {
  settings: {
    voice: "", rate: 1, autoSpeak: false, textSize: 28, theme: "light", camera: "", fps: 15,
    serverUrl: process.env.NEXT_PUBLIC_ISL_SERVER ?? "", accessCode: "", saveHistory: true,
  } as Settings,
  phrases: [
    "Hello.",
    "Thank you.",
    "Yes.",
    "No.",
    "Please wait.",
    "I need help.",
  ],
  history: [] as HistoryItem[],
};
type Store = typeof defaults;

const cache = new Map<string, unknown>();
const listeners = new Set<() => void>();
let scope = "";
let tokenProvider: () => Promise<string | null> = async () => null;
let historyHook: ((item: HistoryItem) => void) | null = null;

/** History and phrases belong to the signed-in account; settings stay with the browser. */
export function setScope(userId: string): void {
  if (userId === scope) return;
  scope = userId;
  cache.clear();
  listeners.forEach((l) => l());
}
export const setTokenProvider = (provider: () => Promise<string | null>) => { tokenProvider = provider; };
export const setHistoryHook = (hook: ((item: HistoryItem) => void) | null) => { historyHook = hook; };
const storageKey = (key: keyof Store) => (key === "settings" || !scope ? `isl:${key}` : `isl:${scope}:${key}`);

export function read<K extends keyof Store>(key: K): Store[K] {
  if (!cache.has(key)) {
    let value: unknown = defaults[key];
    try {
      const raw = localStorage.getItem(storageKey(key));
      if (raw) {
        const parsed: unknown = JSON.parse(raw);
        value = Array.isArray(defaults[key])
          ? Array.isArray(parsed) ? parsed : defaults[key]
          : { ...(defaults[key] as object), ...(parsed as object) };
      }
    } catch { /* blocked or corrupt storage: use defaults */ }
    cache.set(key, value);
  }
  return cache.get(key) as Store[K];
}

export function write<K extends keyof Store>(key: K, value: Store[K]): void {
  cache.set(key, value);
  try { localStorage.setItem(storageKey(key), JSON.stringify(value)); } catch { /* keep in memory */ }
  listeners.forEach((l) => l());
}

const subscribe = (l: () => void) => { listeners.add(l); return () => { listeners.delete(l); }; };

export function useStored<K extends keyof Store>(key: K): [Store[K], (value: Store[K]) => void] {
  const value = useSyncExternalStore(subscribe, () => read(key), () => defaults[key]);
  const set = useCallback((next: Store[K]) => write(key, next), [key]);
  return [value, set];
}

export function remember(text: string, source: HistoryItem["source"]): void {
  const clean = text.trim();
  if (!clean || !read("settings").saveHistory) return;
  const list = read("history");
  const prev = list[list.length - 1];
  const now = Date.now();
  if (prev && prev.text === clean && prev.source === source && now - prev.at < 2000) return;
  const item: HistoryItem = { at: now, text: clean, source };
  write("history", [...list, item].slice(-500));
  historyHook?.(item);
}

export function serverBase(): string {
  return read("settings").serverUrl.trim().replace(/\/+$/, "");
}

export async function api<T>(path: string, init: RequestInit = {}, schema?: { parse: (v: unknown) => T }): Promise<T> {
  const code = read("settings").accessCode;
  const jwt = await tokenProvider();
  const url = `${serverBase()}${path}`;
  const headers = {
    ...init.headers,
    ...(code ? { "x-access-token": code } : {}),
    ...(jwt ? { authorization: `Bearer ${jwt}` } : {}),
  };
  let lastStatus = 0;
  for (let attempt = 0; attempt < 3; attempt++) {
    const response = await fetch(url, { ...init, headers });
    lastStatus = response.status;
    // Graceful Render Free cold-start handling (transient 502 / 503 / 504)
    if ((response.status === 502 || response.status === 503 || response.status === 504) && attempt < 2) {
      await new Promise((r) => setTimeout(r, 800 * (attempt + 1)));
      continue;
    }
    if (!response.ok) {
      const body = (await response.json().catch(() => ({}))) as { detail?: string };
      if (response.status === 502 || response.status === 503 || response.status === 504) {
        throw new Error("The interpreter server is waking up from sleep. Please try again in a few seconds.");
      }
      throw new Error(body.detail ?? `Server returned ${response.status}`);
    }
    const raw: unknown = await response.json();
    return schema ? schema.parse(raw) : (raw as T);
  }
  throw new Error(`Server temporarily unavailable (${lastStatus}). Please try again shortly.`);
}
