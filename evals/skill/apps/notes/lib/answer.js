/** Answers questions from somebody's notes. */
import { complete } from "./model.js";

const SUMMARY = "Say in one line what is in this note.";
const PICK = "Copy out of this note only what helps to answer the question. Say 'nothing' when nothing does.";
const ANSWER = "Answer the question from these pieces of the user's own notes. Say so when they don't hold the answer.";
const MOST_NOTES = 3;
const FEW = new Set("the and for you can how what when does is it my do to of in was are did with".split(" "));

const words = (text) => new Set((text.toLowerCase().match(/\p{L}{2,}/gu) ?? []).filter((word) => !FEW.has(word)));

/** The notes that share the most words with a question, the best one first. None when no word is in any of them. */
export function search(notes, question) {
  const asked = words(question);
  return notes
    .map((note) => [[...words(`${note.title} ${note.text}`)].filter((word) => asked.has(word)).length, note])
    .filter(([score]) => score > 0)
    .sort(([a], [b]) => b - a)
    .slice(0, MOST_NOTES)
    .map(([, note]) => note);
}

export function summarize(title, text) {
  return complete([
    { role: "system", content: SUMMARY },
    { role: "user", content: `${title}\n\n${text}` },
  ]);
}

export async function answer(notes, earlier, question) {
  const pieces = await Promise.all(
    notes.map(async (note) => {
      const piece = await complete([
        { role: "system", content: PICK },
        { role: "user", content: `Note: ${note.title}\n${note.text}\n\nQuestion: ${question}` },
      ]);
      return `From "${note.title}": ${piece}`;
    }),
  );
  return complete([
    { role: "system", content: [ANSWER, ...pieces].join("\n\n") },
    ...earlier.slice(-4).flatMap((turn) => [
      { role: "user", content: turn.question },
      { role: "assistant", content: turn.answer },
    ]),
    { role: "user", content: question },
  ]);
}
