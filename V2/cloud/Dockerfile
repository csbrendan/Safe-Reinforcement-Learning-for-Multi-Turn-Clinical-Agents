# Optional image for container hosts (e.g. RunPod pods): SkyRL env baked in, so a fresh pod skips the ~10-20 min
# uv sync. No weights, no repo, no secrets in the image: bootstrap.sh still clones the repo and pulls weights
# (with HF_TOKEN from the pod's env) onto the persistent volume.
#   docker build -t <registry>/v2-skyrl:6279604 -f V2/cloud/Dockerfile .  &&  docker push <registry>/v2-skyrl:6279604
FROM anyscale/ray:2.57.0-py312-cu130
ARG SKYRL_COMMIT=6279604
RUN curl -LsSf https://astral.sh/uv/0.9.4/install.sh | sh
ENV PATH=/home/ray/.local/bin:${PATH}
RUN sudo apt-get update -y && sudo apt-get install -y --no-install-recommends git rsync tmux openssh-server \
    && sudo rm -rf /var/lib/apt/lists/*
RUN git clone -q https://github.com/NovaSky-AI/SkyRL.git /opt/SkyRL && cd /opt/SkyRL && git checkout -q ${SKYRL_COMMIT} \
    && uv sync --extra fsdp && (.venv/bin/python -c "import s3fs" || uv pip install --python .venv/bin/python s3fs) \
    && uv pip install --python .venv/bin/python pytest
# bootstrap.sh expects $WORK/SkyRL; on the pod:  ln -s /opt/SkyRL $WORK/SkyRL
