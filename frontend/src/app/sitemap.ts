import type { MetadataRoute } from "next";

export const dynamic = "force-static";

const SITE_URL = process.env.NEXT_PUBLIC_SITE_URL ?? "https://relay-isl.app";

export default function sitemap(): MetadataRoute.Sitemap {
  const now = new Date();
  const routes = [
    { path: "/", priority: 1.0, changeFrequency: "weekly" as const },
    { path: "/docs/", priority: 0.9, changeFrequency: "weekly" as const },
    { path: "/about/", priority: 0.6, changeFrequency: "monthly" as const },
    { path: "/privacy/", priority: 0.5, changeFrequency: "monthly" as const },
    { path: "/login/", priority: 0.4, changeFrequency: "yearly" as const },
    { path: "/signup/", priority: 0.5, changeFrequency: "yearly" as const },
  ];
  return routes.map(({ path, priority, changeFrequency }) => ({
    url: `${SITE_URL}${path}`,
    lastModified: now,
    changeFrequency,
    priority,
  }));
}
