# The one image kjob runs inside the cluster: the status publisher, the fair-scheduler, its admission
# webhook and the gpu-reaper. Each workload picks its program with `command`; nothing is downloaded at start.
# Built and pushed only by .github/workflows/image.yml, from a commit that is already on GitHub.
# (deploy/Dockerfile is something else: it preinstalls the kjob commands into a Notebook image.)
FROM python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30

RUN pip install --no-cache-dir --only-binary=:all: "kubernetes==32.0.1"

COPY pyproject.toml /src/
COPY kjob /src/kjob
RUN pip install --no-cache-dir --no-deps /src && rm -rf /src

COPY fair-scheduler/controller /app/scheduler
COPY fair-scheduler/webhook /app/webhook
COPY gpu-reaper/controller /app/gpu-reaper

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
USER 65534:65534
