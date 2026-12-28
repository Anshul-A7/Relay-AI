import "@fontsource-variable/instrument-sans";
import "@fontsource-variable/source-serif-4";
import "./globals.css";

import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";

import Providers from "@/components/Providers";

export const metadata: Metadata = {
  title: { default: "Relay", template: "%s | Relay" },
  description: "Sign to your camera. Relay turns Indian Sign Language into English text and speech.",
};
export const viewport: Viewport = { width: "device-width", initialScale: 1, viewportFit: "cover" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" data-theme="light" suppressHydrationWarning>
      <body><Providers>{children}</Providers></body>
    </html>
  );
}
