/** Asks the model provider, through Distill when there is one. */
import { Distill } from "distill-sdk";

const URL_ = (process.env.MODEL_API_URL ?? "https://api.openai.com/v1").replace(/\/+$/, "");
const KEY = process.env.MODEL_API_KEY ?? "";
const MODEL = process.env.MODEL ?? "gpt-4o-mini";

const { DISTILL_URL, DISTILL_API_KEY } = process.env;

const distill = DISTILL_URL
  ? new Distill(DISTILL_URL, DISTILL_API_KEY, { fallback: { baseURL: URL_, apiKey: KEY } })
  : undefined;

/** One piece of work for Distill, with all the calls that `work` makes. */
export const inRun = (task, about, work) => (distill ? distill.run(task, about, work) : work());

/** Throws when nobody said that it was deleted. */
export const forget = async (whom) => distill?.forget(whom);

export class ModelError extends Error {}

/** One question to the model. A server that is busy or gone is asked once more. */
export async function complete(messages) {
  let trouble = "";
  for (const pause of [0, 300]) {
    if (pause) await new Promise((go) => setTimeout(go, pause));
    let response;
    try {
      response = await (distill?.fetch ?? fetch)(`${distill?.baseURL ?? URL_}/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${distill ? DISTILL_API_KEY : KEY}` },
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
