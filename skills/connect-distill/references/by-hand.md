# Any language, or a client the SDK can't reach

Distill speaks the OpenAI API. Change the address and the key, and add headers. That is all the SDKs do.

- **Address:** `{DISTILL_URL}/v1`. It passes on `POST /chat/completions` (streaming and tools too), `POST /responses`,
  `POST /embeddings` and `GET /models`. Model names stay your provider's.
- **Key:** `Authorization: Bearer {DISTILL_API_KEY}`. The provider's key stays on the Distill server.

## The headers of a call

| Header | What | Rules |
|---|---|---|
| `X-Distill-Run` | which piece of work | the same random id (a UUID) on every call of it, a new one for the next. At most 128 letters |
| `X-Distill-Task` | what kind of work | a short fixed name in plain letters. No name, id or question |
| `X-Distill-User` | whose it is | your id, percent-encoded as UTF-8 |
| `X-Distill-Conversation` | which chat | the same |
| `X-Distill-Sources` | the documents that were used | ids, each percent-encoded, with commas between them; `none` when none were used |
| `X-Distill-Capture` | what may be kept | `content`, `metadata` (counts only) or `off` (nothing: for a private chat) |

- **Text is kept only with `content` and all three of user, conversation and sources**, so that a deletion can find it.
  Leave out what you don't know, and don't say `content` then.
- **Documents that are found on the way:** the calls before go without `X-Distill-Sources` and `content`. Every call from
  the one that reads them on names all that were found until then.
- **A document without an id,** or more ids than fit (some 4,000 letters in all): say `metadata`, and stay with it for the rest
  of that piece of work.
- Send them to Distill only. When the app calls the provider by itself, or follows a redirect to another host, leave them out:
  whose conversation it is, is nobody else's business.

```sh
curl "$DISTILL_URL/v1/chat/completions" -H "Authorization: Bearer $DISTILL_API_KEY" -H "Content-Type: application/json" \
  -H "X-Distill-Run: 5f0c1f3e2b6d4b7c9d61" -H "X-Distill-Task: support" -H "X-Distill-User: 1842" \
  -H "X-Distill-Conversation: 77" -H "X-Distill-Sources: none" -H "X-Distill-Capture: content" \
  -d '{"model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": "Hello"}]}'
```

## When Distill is down

Send the same call to the provider's own address, with the provider's key and without any `X-Distill-` header, when

- there was no connection, or it broke before an answer began, or
- the answer is a 502, 503 or 504 **without** any `X-Distill-` header. With one it is Distill's own answer: pass it on.

Then go straight to the provider for 30 seconds before you ask Distill again. Don't do it for a call that took too long:
Distill may be at work on it, and it would be paid for twice.

## How it went

```sh
curl "$DISTILL_URL/v1/runs/$RUN/outcome" -H "Authorization: Bearer $DISTILL_API_KEY" -d '{"thumbs": "up"}'
```

Any of `success` (true, false), `score` (0 to 1), `thumbs` (`"up"`, `"down"`) and `event` (a short code: English letters, digits
and `_`, at most 40). One value that doesn't fit gets the whole of it refused. Send it in the background, after the answer. Of
a private piece of work send none.

## Deletions

```sh
curl "$DISTILL_URL/v1/forget" -H "Authorization: Bearer $DISTILL_API_KEY" -d '{"kind": "user", "id": "1842"}'
```

`kind` is `user`, `conversation` or `source`, and the id is the one from the headers. **Only `200` with `{"removed": 3}` means that it
happened** (0 is fine: nothing was kept). On anything else ask again later, and don't tell the person that it is gone.
