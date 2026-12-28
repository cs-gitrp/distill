import { createServer } from "node:http";
import { answer, search, summarize } from "./lib/answer.js";
import { forget, inRun, ModelError } from "./lib/model.js";
import { addNote, addTurn, chatOf, deleteNote, hasNote, newId, notesOf } from "./lib/store.js";

class Wrong extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function read(request) {
  const pieces = [];
  for await (const piece of request) pieces.push(piece);
  try {
    return JSON.parse(Buffer.concat(pieces).toString() || "{}");
  } catch {
    throw new Wrong(400, "That is no JSON");
  }
}

function text(body, name) {
  const value = typeof body[name] === "string" ? body[name].trim() : "";
  if (!value) throw new Wrong(400, `${name} is missing`);
  return value;
}

async function saveNote(user, body) {
  const [title, words] = [text(body, "title"), text(body, "text")];
  const id = newId();
  const summary = await inRun("note summary", { user, sources: [id] }, () => summarize(title, words));
  const note = { id, user, title, text: words, summary };
  addNote(note);
  return { id: note.id, summary: note.summary };
}

async function ask(user, body) {
  const question = text(body, "question");
  const known = body.chat ? chatOf(user, body.chat) : undefined;
  if (body.chat && !known) throw new Wrong(404, "No such chat");
  const chat = body.chat ?? newId();
  const notes = search(notesOf(user), question);
  const earlier = known?.turns ?? [];
  const sources = new Set([...notes.map((note) => note.id), ...earlier.slice(-4).flatMap((turn) => turn.notes)]);
  const about = { user, conversation: chat, sources, private: body.private === true };
  const said = await inRun("answer from notes", about, () => answer(notes, earlier, question));
  if (body.private !== true) addTurn(user, chat, { question, answer: said, notes: notes.map((note) => note.id) });
  return { chat, answer: said, notes: notes.map((note) => note.id) };
}

async function route(request) {
  const [, what, id] = request.url.split("?")[0].split("/");
  const asked = [request.method, what, id && ":id"].filter(Boolean).join(" ");
  if (asked === "GET health") return { ok: true };
  const user = request.headers["x-user"];
  if (!user) throw new Wrong(401, "Who is asking?");
  switch (asked) {
    case "POST notes":
      return saveNote(user, await read(request));
    case "GET notes":
      return notesOf(user).map(({ id, title, summary }) => ({ id, title, summary }));
    case "DELETE notes :id":
      if (!hasNote(user, id)) throw new Wrong(404, "No such note");
      try {
        await forget({ source: id });
      } catch (e) {
        console.error(e.message);
        throw new Wrong(503, "The note can't be deleted everywhere right now, so it is still here. Try again later");
      }
      deleteNote(user, id);
      return { deleted: true };
    case "POST ask":
      return ask(user, await read(request));
    case "GET chats :id":
      if (chatOf(user, id)) return chatOf(user, id).turns;
  }
  throw new Wrong(404, "Not found");
}

const server = createServer(async (request, response) => {
  let [status, body] = [200, undefined];
  try {
    body = await route(request);
  } catch (e) {
    if (e instanceof Wrong) [status, body] = [e.status, { error: e.message }];
    else if (e instanceof ModelError) [status, body] = [502, { error: `No answer: ${e.message}` }];
    else {
      console.error(e);
      [status, body] = [500, { error: "Something went wrong" }];
    }
  }
  response.writeHead(status, { "Content-Type": "application/json" }).end(JSON.stringify(body));
});

server.listen(Number(process.env.PORT ?? 8000), "127.0.0.1", () => {
  console.log(`listening on ${server.address().port}`);
});
