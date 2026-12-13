FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE MANIFEST.in ./
COPY llm_cache_router ./llm_cache_router
RUN python -m pip wheel --no-cache-dir --wheel-dir=/wheels ".[gateway]"

FROM python:3.12-slim
COPY --from=build /wheels /wheels
RUN python -m pip install --no-cache-dir --no-index --find-links=/wheels "llm-cache-router[gateway]" && rm -rf /wheels
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["llm-cache-router","serve","--host","0.0.0.0","--config","/config/router.yaml"]
