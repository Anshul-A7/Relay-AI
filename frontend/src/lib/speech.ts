import { read } from "./store";

export function speak(text: string): boolean {
  if (typeof speechSynthesis === "undefined" || !text) return false;
  const { voice, rate } = read("settings");
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "en-IN";
  utterance.rate = rate;
  const chosen = speechSynthesis.getVoices().find((v) => v.voiceURI === voice);
  if (chosen) utterance.voice = chosen;
  speechSynthesis.cancel();
  speechSynthesis.speak(utterance);
  return true;
}

export const stopSpeaking = () => { if (typeof speechSynthesis !== "undefined") speechSynthesis.cancel(); };
