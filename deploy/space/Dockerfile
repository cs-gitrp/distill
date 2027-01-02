# The prototype server on a free Hugging Face Space: gateway, stitcher, scrubber and trace store in one process.
# Without DISTILL_APPS nobody can call it: every request but /v1/health is refused.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.13.15 && useradd -m -u 1000 user
USER user
WORKDIR /home/user
ARG COMMIT=b3dd9faf4b9e19c3636704ff692664335bc836f3
RUN git clone -q https://github.com/cs-gitrp/distill && cd distill && git checkout -q $COMMIT \
    && cd backend && uv sync -q --frozen --no-dev
WORKDIR /home/user/distill/backend
EXPOSE 7860
CMD ["uv", "run", "--no-sync", "uvicorn", "--factory", "distill_control.server:from_environment", "--host", "0.0.0.0", "--port", "7860"]
