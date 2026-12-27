import type { NextConfig } from "next";

// Static export: FastAPI (or any static host) serves the files; no Node server in production.
const config: NextConfig = { output: "export", trailingSlash: true, images: { unoptimized: true } };
export default config;
