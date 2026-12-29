/** What the model can look up. */
import type OpenAI from "openai";

const ORDERS: Record<string, { item: string; status: string; day: string }> = {
  "5512": { item: "desk lamp", status: "shipped", day: "Thursday" },
  "5513": { item: "floor lamp", status: "waiting for payment", day: "unknown" },
  "5514": { item: "candle", status: "delivered", day: "last Monday" },
};
const STOCK: Record<string, number> = { "desk lamp": 14, "floor lamp": 0, candle: 230 };

function tool(name: string, description: string, argument: string): OpenAI.ChatCompletionTool {
  const parameters = { type: "object", properties: { [argument]: { type: "string" } }, required: [argument] };
  return { type: "function", function: { name, description, parameters } };
}

export const TOOLS = [
  tool("find_order", "What is in an order, and where it is", "number"),
  tool("check_stock", "How many of an item are in the shop", "item"),
];

/** The answer of a tool as the model reads it. A model can make up a tool or an argument, and is told so. */
export function use(name: string, written: string): string {
  let asked: Record<string, unknown>;
  try {
    asked = JSON.parse(written);
  } catch {
    return "Error: the arguments are no JSON";
  }
  if (name === "find_order") return JSON.stringify(ORDERS[String(asked.number)] ?? "There is no such order");
  if (name === "check_stock") return JSON.stringify({ left: STOCK[String(asked.item)] ?? 0 });
  return `Error: there is no tool ${name}`;
}
