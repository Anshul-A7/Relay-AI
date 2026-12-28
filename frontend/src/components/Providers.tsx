"use client";
import { MotionConfig } from "motion/react";
import { useEffect, type ReactNode } from "react";

import { initAuth } from "@/lib/auth";
import { useStored } from "@/lib/store";

export default function Providers({ children }: { children: ReactNode }) {
  const [settings] = useStored("settings");
  useEffect(() => {
    document.documentElement.dataset.theme = settings.theme;
    document.documentElement.style.setProperty("--transcript", `${settings.textSize}px`);
  }, [settings.theme, settings.textSize]);
  useEffect(() => { void initAuth(); }, []);
  return <MotionConfig reducedMotion="user">{children}</MotionConfig>;
}
