# A server to try it on

On this machine, for as long as you need it. It takes Python 3.12, [uv](https://docs.astral.sh/uv/) and about 1 GB of disk.
Ask first if that is too much for this machine. The code is public to be read, and using it needs its owner's word (its
`LICENSE`): whoever wants this app connected will know.

```sh
git clone --depth 1 https://github.com/cs-gitrp/distill /tmp/distill && cd /tmp/distill/backend
uv sync --package distill-control
uv run --no-sync python ../skills/connect-distill/scripts/local_server.py https://api.openai.com/v1 OPENAI_API_KEY
```

Give it the address and the **name** of the variable with the key that the app uses today. It prints three settings:
`DISTILL_URL` and `DISTILL_API_KEY` for the app, `DISTILL_READING_KEY` for `check.py --runs`. They are new at every start. Put
them into the environment of the terminal, not into a file of the repo.

- It keeps counts, tasks and outcomes, not text, and forgets everything when it stops. So `text` can't be tried here: check
  by reading that user, conversation and sources are passed.
- No key of a provider at hand? Let the app's tests or a small stand-in play the provider: any server that answers
  `POST /chat/completions` in OpenAI's form will do, and the key can be any word.
- Stop it when you are done.

A server for real use, with text and a place of its own, is set up by whoever runs Distill:
[deploy/](https://github.com/cs-gitrp/distill/tree/main/deploy).
