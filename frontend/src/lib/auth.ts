"use client";
/** Supabase session. Configuration comes from the server at run time (/api/config). */
import { createClient, type SupabaseClient, type User } from "@supabase/supabase-js";
import { useSyncExternalStore } from "react";

import { serverBase, setScope, setTokenProvider } from "./store";

export type AuthState = { status: "loading" | "off" | "out" | "in"; user: User | null };
type Config = { auth: boolean; supabaseUrl: string; supabaseKey: string };

const loading: AuthState = { status: "loading", user: null };
let state: AuthState = loading;
let client: SupabaseClient | null = null;
let started: Promise<void> | null = null;
const listeners = new Set<() => void>();

function set(next: AuthState): void {
  state = next;
  setScope(next.user?.id ?? "");
  listeners.forEach((l) => l());
}
const fromUser = (user: User | null | undefined): AuthState => (user ? { status: "in", user } : { status: "out", user: null });

export function initAuth(): Promise<void> {
  started ??= (async () => {
    try {
      const config = (await (await fetch(`${serverBase()}/api/config`)).json()) as Config;
      if (!config.auth) return set({ status: "off", user: null });
      client = createClient(config.supabaseUrl, config.supabaseKey, {
        auth: {
          persistSession: true,
          autoRefreshToken: true,
          detectSessionInUrl: true,
        },
      });
      client.auth.onAuthStateChange((_event, session) => set(fromUser(session?.user)));
      const { data } = await client.auth.getSession();
      set(fromUser(data.session?.user));
    } catch {
      set({ status: "off", user: null }); // server unreachable: it still enforces auth on every call
    }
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
