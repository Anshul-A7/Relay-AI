"use client";
/** Supabase session. Configuration comes from the server at run time (/api/config). */
import { createClient, type SupabaseClient, type User } from "@supabase/supabase-js";
import { useSyncExternalStore } from "react";

import { serverBase, setHistoryHook, setScope, setTokenProvider } from "./store";

export type AuthState = { status: "loading" | "off" | "out" | "in"; user: User | null };
type Config = { auth: boolean; supabaseUrl: string; supabaseKey: string };

const loading: AuthState = { status: "loading", user: null };
let state: AuthState = loading;
let client: SupabaseClient | null = null;
let started: Promise<void> | null = null;
const listeners = new Set<() => void>();

function set(next: AuthState): void {
  const prevId = state.user?.id ?? "";
  state = next;
  const nextId = next.user?.id ?? "";
  setScope(nextId);
  listeners.forEach((l) => l());
  if (next.status === "in" && nextId && nextId !== prevId) {
    void import("./cloud").then((m) => {
      setHistoryHook((item) => { void m.pushHistoryItem(item); });
      void m.hydrateFromCloud();
    });
  } else if (next.status !== "in") {
    setHistoryHook(null);
  }
}
const fromUser = (user: User | null | undefined): AuthState => (user ? { status: "in", user } : { status: "out", user: null });

function envConfig(): Config | null {
  const url = (process.env.NEXT_PUBLIC_SUPABASE_URL ?? "").trim();
  const key = (process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY ?? "").trim();
  return url && key ? { auth: true, supabaseUrl: url, supabaseKey: key } : null;
}

export function initAuth(): Promise<void> {
  started ??= (async () => {
    const startClient = (config: Config) => {
      client = createClient(config.supabaseUrl, config.supabaseKey, {
        auth: {
          persistSession: true,
          autoRefreshToken: true,
          detectSessionInUrl: true,
        },
      });
      client.auth.onAuthStateChange((_event, session) => set(fromUser(session?.user)));
      return client.auth.getSession().then(({ data }) => set(fromUser(data.session?.user)));
    };
    try {
      const res = await fetch(`${serverBase()}/api/config`);
      if (res.ok) {
        const config = (await res.json()) as Config;
        if (!config.auth) {
          const fallback = envConfig();
          return fallback ? startClient(fallback) : set({ status: "off", user: null });
        }
        return startClient(config);
      }
    } catch {
      // Backend unreachable or not deployed yet — fall back to public NEXT_PUBLIC_SUPABASE_* vars.
    }
    const fallback = envConfig();
    return fallback ? startClient(fallback) : set({ status: "off", user: null });
  })();
  return started;
}

export async function getToken(): Promise<string | null> {
  await initAuth();
  return client ? ((await client.auth.getSession()).data.session?.access_token ?? null) : null;
}
setTokenProvider(getToken);

export const supabase = () => client;
export const useAuth = () => useSyncExternalStore(
  (l) => { listeners.add(l); return () => { listeners.delete(l); }; }, () => state, () => loading);
