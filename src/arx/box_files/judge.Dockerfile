# The judge that runs next to the agent on a box. It grades by starting containers on the box's
# Docker (through the mounted socket), so it carries only a Docker client and the judge server.
FROM python:3.12-slim

ARG DOCKER_VERSION=27.5.1
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL "https://download.docker.com/linux/static/stable/$(uname -m)/docker-${DOCKER_VERSION}.tgz" \
       | tar -xz --strip-components=1 -C /usr/local/bin docker/docker

RUN pip install --no-cache-dir "fastapi==0.115.*" "uvicorn==0.30.*"

COPY arx /srv/arx
ENV PYTHONPATH=/srv PYTHONUNBUFFERED=1
CMD ["python", "-m", "arx.judge.box_main"]
