import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { answer, distill } from "./assistant.ts";
import { answersOf, data, deleteAccount, newId, save } from "./store.ts";

class Wrong extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function read(request: IncomingMessage): Promise<Record<string, unknown>> {
  const pieces: Buffer[] = [];
  for await (const piece of request) pieces.push(piece as Buffer);
  try {
    return JSON.parse(Buffer.concat(pieces).toString() || "{}");
  } catch {
    throw new Wrong(400, "That is no JSON");
  }
}

function send(response: ServerResponse, status: number, body: unknown): void {
  response.writeHead(status, { "Content-Type": "application/json" }).end(JSON.stringify(body));
}

/** Deletes at Distill what was deleted here. What doesn't get through is tried again later. */
async function forgetDeleted(): Promise<boolean> {
  for (const id of [...(data.toForget ?? [])]) {
    try {
      await distill?.forget({ user: id });
    } catch (e) {
      console.error("a deleted account is still at Distill:", (e as Error).message);
      return false;
    }
    data.toForget = data.toForget?.filter((other) => other !== id);
    save();
  }
  return true;
}

async function ask(request: IncomingMessage, response: ServerResponse): Promise<void> {
  const body = await read(request);
  const account = String(body.account ?? "");
  const question = String(body.question ?? "").trim();
  const thread = String(body.thread ?? "") || newId("th");
  if (!data.accounts[account]) throw new Wrong(404, "No such account");
  const owner = data.threads[thread]?.account;
  if (owner ? owner !== account : body.thread) throw new Wrong(404, "No such thread");
  if (!question) throw new Wrong(400, "Ask something");
  const id = newId("ans");
  const line = (said: object) => response.write(`${JSON.stringify(said)}\n`);
  response.writeHead(200, { "Content-Type": "application/x-ndjson" });
  line({ type: "start", thread, answer: id });
  try {
    const work = () => answer(answersOf(thread), question, (text) => line({ type: "text", text }));
    let run: string | undefined;
    const about = { user: account, conversation: thread, sources: [] };
    const text = await (distill?.run("order question", about, (r) => {
      run = r.id;
      return work();
    }) ?? work());
    if (data.accounts[account]) {
      data.threads[thread] = { account };
      data.answers[id] = { id, thread, question, text, run };
      save();
    }
    line({ type: "done" });
  } catch (e) {
    console.error("no answer:", (e as Error).name);
    line({ type: "error", message: "The assistant can't answer right now" });
  }
  response.end();
}

async function route(request: IncomingMessage, response: ServerResponse): Promise<void> {
  const [, what = "", id = "", more] = (request.url ?? "/").split("?")[0]!.split("/");
  const asked = [request.method, what, id && ":id", more].filter(Boolean).join(" ");
  if (asked === "GET health") return send(response, 200, { ok: true });
  if (asked === "POST ask") return ask(request, response);
  if (asked === "POST accounts") {
    const account = newId("acc");
    data.accounts[account] = { name: String((await read(request)).name ?? "") };
    save();
    return send(response, 201, { id: account });
  }
  if (asked === "DELETE accounts :id") {
    if (!deleteAccount(id)) throw new Wrong(404, "No such account");
    const everywhere = await forgetDeleted();
    if (!everywhere) return send(response, 202, { deleted: true, note: "Copies of it follow" });
    return send(response, 200, { deleted: true });
  }
  if (asked === "GET threads :id" && data.threads[id]) return send(response, 200, answersOf(id));
  if (asked === "POST answers :id thumbs" && data.answers[id]) {
    data.answers[id].thumbs = (await read(request)).up ? "up" : "down";
    save();
    const { run, thumbs } = data.answers[id];
    if (run) distill?.outcome(run, { thumbs });
    return send(response, 200, { ok: true });
  }
  throw new Wrong(404, "Not found");
}

const server = createServer((request, response) => {
  route(request, response).catch((e: unknown) => {
    if (!(e instanceof Wrong)) console.error(e);
    const { status, message } = e instanceof Wrong ? e : { status: 500, message: "Something went wrong" };
    if (response.headersSent) response.end();
    else send(response, status, { error: message });
  });
});

setInterval(forgetDeleted, 60_000).unref();
void forgetDeleted();

server.listen(Number(process.env.PORT ?? 8000), "127.0.0.1", () => {
  const address = server.address();
  console.log(`listening on ${typeof address === "object" ? address?.port : address}`);
});
