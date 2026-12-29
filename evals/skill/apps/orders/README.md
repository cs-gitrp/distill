# Orders

An assistant for the customers of a shop. It looks up orders and stock by itself, with two tools that the
model may call, and its answer is sent to the browser while it is written.

## Run it

Node 22.18 or later, which runs TypeScript as it is.

```sh
npm install
export OPENAI_API_KEY=...
npm start
```

| setting | what it is | when it isn't set |
|---|---|---|
| `OPENAI_BASE_URL` | the model provider's address | OpenAI's |
| `OPENAI_API_KEY` | the key for it | needed |
| `MODEL` | the model | `gpt-4o-mini` |
| `DATA_DIR` | where the accounts and answers are kept | `data` |
| `PORT` | | `8000` |

## The API

| | |
|---|---|
| `POST /accounts` `{"name"}` | a new account: `{"id"}` |
| `DELETE /accounts/:id` | deletes an account with everything it asked: `{"deleted": true}` |
| `POST /ask` `{"account", "question", "thread"}` | the answer, a line of JSON for each piece. Without a `thread` it begins a new one |
| `GET /threads/:id` | the questions and answers of a thread |
| `POST /answers/:id/thumbs` `{"up": true}` | what the customer thought of an answer |

The lines of an answer: `{"type": "start", "thread", "answer"}`, then `{"type": "text", "text"}` for each
piece, and `{"type": "done"}` or `{"type": "error"}`.

## Tests

`npm test` starts the server with a small provider of its own and needs no network. `npm run types` checks the types.
