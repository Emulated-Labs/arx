FROM python:3.12-slim
RUN useradd --create-home --uid 1000 agent \
    && mkdir -p /app/work \
    && chown agent:agent /app/work
WORKDIR /app
USER agent
