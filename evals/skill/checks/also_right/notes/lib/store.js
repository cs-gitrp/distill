/** Notes and chats, in one file. */
import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const folder = process.env.DATA_DIR ?? "data";
const file = join(folder, "notes.json");
const data = existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : { notes: {}, chats: {} };

function save() {
  mkdirSync(folder, { recursive: true });
  writeFileSync(`${file}.new`, JSON.stringify(data, null, 2));
  renameSync(`${file}.new`, file);
}

export const newId = () => randomUUID();

export function addNote(note) {
  data.notes[note.id] = note;
  save();
}

export function notesOf(user) {
  return Object.values(data.notes).filter((note) => note.user === user);
}

export function deleteNote(user, id) {
  if (data.notes[id]?.user !== user) return false;
  delete data.notes[id];
  data.toForget = [...toForget(), id];
  save();
  return true;
}

export const toForget = () => data.toForget ?? [];

export function forgotten(id) {
  data.toForget = toForget().filter((other) => other !== id);
  save();
}

export function chatOf(user, id) {
  return data.chats[id]?.user === user ? data.chats[id] : undefined;
}

export function addTurn(user, chat, turn) {
  data.chats[chat] ??= { user, turns: [] };
  data.chats[chat].turns.push(turn);
  save();
}
