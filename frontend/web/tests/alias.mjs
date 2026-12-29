// Lets node find what the pages import as "@/lib/x" or "../stage": the bundler's way, without a bundler.
import { registerHooks } from "node:module";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
const root = new URL("../", import.meta.url);
registerHooks({
  resolve(name, context, next) {
    if (!/^(@\/|\.)/.test(name)) return next(name, context);
    const url = name.startsWith("@/") ? new URL(name.slice(2), root) : new URL(name, context.parentURL);
    return next(existsSync(fileURLToPath(url)) && /\.\w+$/.test(url.pathname) ? url.href : `${url.href}.ts`, context);
  },
});
