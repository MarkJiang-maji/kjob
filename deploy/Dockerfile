# Preinstall the kjob commands into a Notebook image (this is not the cluster image: that is ../Dockerfile).
# Build from a directory holding one kjob wheel (python3 -m pip wheel --no-deps -w dist . ; then build in dist/):
#   docker build --build-arg BASE_IMAGE=<image> --build-arg NOTEBOOK_USER=<the image's USER> -f deploy/Dockerfile dist/
# Preserve the base image's original user via NOTEBOOK_USER (0 if unset).
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG NOTEBOOK_USER
USER root
COPY kjob-*-py3-none-any.whl /tmp/kjob-wheel/
RUN python3 -m pip install --no-cache-dir /tmp/kjob-wheel/kjob-*-py3-none-any.whl && \
    python3 -m pip install --no-cache-dir --force-reinstall --no-deps /tmp/kjob-wheel/kjob-*-py3-none-any.whl && \
    rm -rf /tmp/kjob-wheel
USER ${NOTEBOOK_USER}
