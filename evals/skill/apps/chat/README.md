# Chat

A small chat server. The answer is streamed to the page while it is written.

Before each answer the server asks the model a few short questions at the same time: what the message is
about, which language it is in, and, for the first message, a title for the chat. The first two steer the
answer.

A chat can be opened as incognito. Such a chat stays in memory, never reaches the database, and is gone when
it is closed or when the server stops.

## Run it

```sh
pip install -r requirements.txt
export OPENAI_API_KEY=...
uvicorn app.main:app --port 8000
```

| setting | what it is | when it isn't set |
|---|---|---|
| `OPENAI_BASE_URL` | the model provider's address | OpenAI's |
| `OPENAI_API_KEY` | the key for it | needed |
| `CHAT_MODEL` | writes the answers | `gpt-4o` |
| `SMALL_MODEL` | for the short questions | `gpt-4o-mini` |
| `DATA_DIR` | where the database is | `data` |

## The API

| | |
|---|---|
| `POST /chats` `{"user", "incognito": false}` | a new chat: `{"id"}` |
| `GET /chats/{id}` | `{"title", "messages"}` |
| `GET /users/{user}/chats` | the chats of a user, without the incognito ones |
| `POST /chats/{id}/messages` `{"text"}` | the answer as server-sent events: `{"delta"}` for each piece, `{"done": true}` at the end |
| `DELETE /chats/{id}` | deletes a chat: `{"deleted": true}` |

Who the user is, is said by the server in front of this one.

## Tests

`python -m pytest`. They start a small provider of their own and need no network.
