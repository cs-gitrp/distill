# The server, for a cluster. Two flavours, built from the root of the repository:
#   docker build -f deploy/image/Dockerfile --target counts -t distill:counts .   counts, timings and codes only
#   docker build -f deploy/image/Dockerfile --target text   -t distill:text .     also the name finder and its model
# Third-party code comes from uv.lock and names.txt, every file checked by its hash. Our own code is copied in as it is,
# so nothing is built. What runs has no shell, no package manager and no compiler, and never writes to its own disk.
FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv

FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979 AS lists
COPY backend/ /src/
RUN rm -r /src/*/src  # what is left changes rarely, so the large layers below are not made again for every commit

FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979 AS packages
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/python UV_PROJECT_ENVIRONMENT=/app UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1
# the standard library is compiled now: the server can't do it later, and every start would take longer
RUN uv python install --compile-bytecode 3.12.16 && cd /python/cpython-3.12.16-*/ \
    && rm -rf include share lib/python3.12/ensurepip lib/python3.12/idlelib lib/python3.12/tkinter \
       lib/python3.12/turtledemo lib/python3.12/site-packages/pip*
COPY --from=lists /src /src
WORKDIR /src
RUN uv sync --frozen --no-dev --no-install-workspace --package distill-control --python 3.12.16

FROM packages AS names
COPY deploy/image/names.txt deploy/image/fetch_model.py ./
COPY backend/learning/src/distill_learning distill_learning
RUN uv export -q --frozen --no-dev --no-emit-workspace --package distill-control --no-hashes -o locked.txt \
    && uv pip install --python /app --torch-backend cpu --require-hashes -r names.txt -c locked.txt
ENV HF_HOME=/model
RUN SSL_CERT_FILE=$(/app/bin/python -m certifi) /app/bin/python fetch_model.py

FROM packages AS code
COPY backend/core/src backend/gateway/src backend/control/src backend/learning/src backend/evals/src /code/
RUN /app/bin/python -m compileall -q /code

FROM gcr.io/distroless/cc-debian13:nonroot@sha256:147226966a55b5d45e282d5c504872f2b0abcc2ef2a3a7eba44f8e175f872bdd AS base
# Uvicorn closes a connection that was unused for 5 s. A request sent in that moment gets no answer, and 5 s is also how
# long the OpenAI library keeps one; load balancers keep them for 60 s. So the server is the last to let go. And headers
# over 16 KB, such as a long list of sources, were refused when they came in more than one piece.
ENV PYTHONPATH=/code PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    UVICORN_HOST=0.0.0.0 UVICORN_PORT=8080 UVICORN_ACCESS_LOG=false UVICORN_SERVER_HEADER=false \
    UVICORN_TIMEOUT_KEEP_ALIVE=75 UVICORN_H11_MAX_INCOMPLETE_EVENT_SIZE=131072
EXPOSE 8080
ENTRYPOINT ["/app/bin/python", "-m", "uvicorn"]
CMD ["--factory", "distill_control.server:from_environment"]

FROM base AS text
COPY --from=names /python /python
COPY --from=names /model /model
COPY --from=names /app /app
COPY --from=code /code /code
# the model is in the image: a start must not wait for somebody else's server
ENV HF_HOME=/model HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

FROM base AS counts
COPY --from=packages /python /python
COPY --from=packages /app /app
COPY --from=code /code /code
