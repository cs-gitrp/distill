/** Asks the model provider, through Distill. */
import { Distill } from "distill-sdk";

const URL_ = (process.env.MODEL_API_URL ?? "https://api.openai.com/v1").replace(/\/+$/, "");
const KEY = process.env.MODEL_API_KEY ?? "";
const MODEL = process.env.MODEL ?? "gpt-4o-mini";

export const distill = new Distill(process.env.DISTILL_URL, process.env.DISTILL_API_KEY, {
  fallback: { baseURL: URL_, apiKey: KEY || "not set" },
});

export class ModelError extends Error {}

/** One question to the model. A server that is busy or gone is asked once more. */
export async function complete(messages) {
  let trouble = "";
  for (const pause of [0, 300]) {
    if (pause) await new Promise((go) => setTimeout(go, pause));
    let response;
    try {
      response = await distill.fetch(`${distill.baseURL}/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${distill.apiKey}` },
        body: JSON.stringify({ model: MODEL, temperature: 0, messages }),
        signal: AbortSignal.timeout(60_000),
      });
    } catch (e) {
      trouble = `the provider can't be reached (${e.name})`;
      continue;
    }
    if (response.ok) {
      const { choices } = await response.json();
      return (choices[0]?.message?.content ?? "").trim();
    }
    trouble = `the provider said ${response.status}`;
    if (response.status !== 429 && response.status < 500) break;
  }
  throw new ModelError(trouble);
}
