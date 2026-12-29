/** Answers a question, looking things up as often as the model asks for it. */
import { Distill } from "distill-sdk";
import OpenAI from "openai";
import type { Answer } from "./store.ts";
import { TOOLS, use } from "./tools.ts";

const SYSTEM = "You help the customers of a lamp shop. Look orders and stock up before you say anything about them.";
const MODEL = process.env.MODEL ?? "gpt-4o-mini";
const MOST_STEPS = 4;

const provider = {
  baseURL: process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1",
  apiKey: process.env.OPENAI_API_KEY ?? "not set",
};
const { DISTILL_URL, DISTILL_API_KEY = "" } = process.env;

export const distill = DISTILL_URL ? new Distill(DISTILL_URL, DISTILL_API_KEY, { fallback: provider }) : undefined;

const openai = new OpenAI({
  ...(distill ? { baseURL: distill.baseURL, apiKey: DISTILL_API_KEY, fetch: distill.fetch } : provider),
  timeout: 60_000,
});

type Call = { id: string; type: "function"; function: { name: string; arguments: string } };

/** Gives every piece of text to `write` as it comes, and gives back the whole text. */
export async function answer(earlier: Answer[], question: string, write: (text: string) => void): Promise<string> {
  const messages: OpenAI.ChatCompletionMessageParam[] = [{ role: "system", content: SYSTEM }];
  for (const { question, text } of earlier.slice(-5)) {
    messages.push({ role: "user", content: question }, { role: "assistant", content: text });
  }
  messages.push({ role: "user", content: question });
  let whole = "";
  for (let step = 1; step <= MOST_STEPS; step++) {
    const stream = await openai.chat.completions.create({
      model: MODEL,
      messages,
      tools: TOOLS,
      tool_choice: step === MOST_STEPS ? "none" : "auto",
      stream: true,
    });
    let text = "";
    const calls: Call[] = [];
    for await (const chunk of stream) {
      const delta = chunk.choices[0]?.delta;
      if (delta?.content) {
        text += delta.content;
        write(delta.content);
      }
      for (const piece of delta?.tool_calls ?? []) {
        const call = (calls[piece.index] ??= { id: "", type: "function", function: { name: "", arguments: "" } });
        call.id ||= piece.id ?? "";
        call.function.name += piece.function?.name ?? "";
        call.function.arguments += piece.function?.arguments ?? "";
      }
    }
    whole += text;
    if (!calls.length) break;
    messages.push({ role: "assistant", content: text || null, tool_calls: calls });
    for (const { id, function: asked } of calls) {
      messages.push({ role: "tool", tool_call_id: id, content: use(asked.name, asked.arguments) });
    }
  }
  return whole;
}
