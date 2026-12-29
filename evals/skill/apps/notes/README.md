# Notes

Keeps people's notes, and answers questions from them. Plain Node, without a framework or any package.

When a note is saved, the model writes one line that says what is in it. A question is answered in two steps:
from each note that may help, the model takes what matters for the question, all of them at once; then it
writes the answer from what was found.

A question can be asked in private. It is answered in the same way, and neither it nor its answer is written
down.

## Run it

```sh
export MODEL_API_KEY=...
npm start
```

| setting | what it is | when it isn't set |
|---|---|---|
| `MODEL_API_URL` | the model provider's address | `https://api.openai.com/v1` |
| `MODEL_API_KEY` | the key for it | needed |
| `MODEL` | the model | `gpt-4o-mini` |
| `DATA_DIR` | where the notes are kept | `data` |
| `PORT` | | `8000` |

## The API

Who asks is in the header `X-User`, which the server in front of this one sets.

| | |
|---|---|
| `POST /notes` `{"title", "text"}` | saves a note: `{"id", "summary"}` |
| `GET /notes` | your notes |
| `DELETE /notes/:id` | deletes a note: `{"deleted": true}` |
| `POST /ask` `{"question", "chat", "private": false}` | `{"chat", "answer", "notes"}`, with the ids of the notes that were used. Without a `chat` it begins a new one |
| `GET /chats/:id` | what was asked and answered in a chat |

## Tests

`npm test` starts the server with a small provider of its own and needs no network.
