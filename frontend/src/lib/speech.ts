"use client";
import { useSyncExternalStore } from "react";

import { read } from "./store";

let speaking = "";
const listeners = new Set<() => void>();
const set = (value: string) => { speaking = value; listeners.forEach((l) => l()); };

/** The text currently being read aloud, or "". */
export const useSpeaking = () => useSyncExternalStore(
  (l) => { listeners.add(l); return () => { listeners.delete(l); }; }, () => speaking, () => "");

export function speak(text: string): boolean {
  if (typeof speechSynthesis === "undefined" || !text) return false;
  const { voice, rate } = read("settings");
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "en-IN";
  utterance.rate = rate;
  const chosen = speechSynthesis.getVoices().find((v) => v.voiceURI === voice);
  if (chosen) utterance.voice = chosen;
  utterance.onstart = () => set(text);
  utterance.onend = utterance.onerror = () => { if (speaking === text) set(""); };
  speechSynthesis.cancel();
  speechSynthesis.speak(utterance);
  return true;
}

export const stopSpeaking = () => { if (typeof speechSynthesis !== "undefined") speechSynthesis.cancel(); set(""); };
