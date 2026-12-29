import type { NextConfig } from "next";

// A static site: it can be served from anywhere, also from a folder (GitHub Pages) by setting BASE_PATH.
const config: NextConfig = {
  output: "export",
  trailingSlash: true,
  basePath: process.env.BASE_PATH ?? "",
  images: { unoptimized: true },
  reactStrictMode: true,
  devIndicators: false,
};
export default config;
