# LiteLLM gateway image. Keys are NOT baked in: they arrive at run time from `environment:` in docker-compose.yml.
# config.yaml IS copied in at build time: after editing it, run `docker compose up -d --build litellm`, not restart.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN pip install "litellm[proxy]==1.80.0" \
 && useradd --create-home --uid 10001 gateway
WORKDIR /gateway
COPY --chown=gateway:gateway config.yaml ./config.yaml
USER gateway

EXPOSE 4000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:4000/health/liveliness', timeout=4).status == 200 else 1)"
CMD ["litellm", "--config", "/gateway/config.yaml", "--host", "0.0.0.0", "--port", "4000", "--num_workers", "1"]
