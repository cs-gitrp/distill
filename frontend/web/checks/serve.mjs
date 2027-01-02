// Serves a built site as a static host does: node checks/serve.mjs [folder] [port]
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize, resolve, sep } from "node:path";

const root = resolve(process.argv[2] ?? "out");
const KINDS = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".json": "application/json", ".txt": "text/plain", ".jpg": "image/jpeg", ".webp": "image/webp", ".woff2": "font/woff2", ".mp4": "video/mp4" };

createServer(async (ask, answer) => {
  const path = decodeURIComponent(new URL(ask.url, "http://x").pathname);
  const file = normalize(join(root, path.endsWith("/") ? `${path}index.html` : path));
  const found = file.startsWith(root + sep) && (await readFile(file).catch(() => null));
  answer.writeHead(found ? 200 : 404, { "content-type": found ? (KINDS[extname(file)] ?? "application/octet-stream") : "text/html; charset=utf-8" });
  answer.end(found || (await readFile(join(root, "404.html")).catch(() => "not there")));
}).listen(Number(process.argv[3] ?? 3210), "127.0.0.1", () => console.log("serving", root));
