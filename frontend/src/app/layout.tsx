import "@fontsource-variable/atkinson-hyperlegible-next";
import "@fontsource-variable/bricolage-grotesque";
import "./globals.css";

import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";

import Shell from "@/components/Shell";

export const metadata: Metadata = {
  title: { default: "ISL Interpreter", template: "%s · ISL Interpreter" },
  description: "Indian Sign Language to English text and speech, interpreted by a remote server.",
};
export const viewport: Viewport = { width: "device-width", initialScale: 1, viewportFit: "cover" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body><Shell>{children}</Shell></body>
    </html>
  );
}
