#!/usr/bin/env bash
# One-time host setup for the containerised bot. Needs root: run it with sudo.
#   sudo ./scripts/setup_docker.sh
# Does two things:
#   1. adds the invoking user to the docker group (so `docker` works without sudo)
#   2. installs the NVIDIA container toolkit and registers it with the docker daemon,
#      which is what makes `--gpus` / the compose device reservation work.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "run with sudo: sudo ./scripts/setup_docker.sh" >&2
    exit 1
fi

TARGET_USER=${SUDO_USER:-${1:-}}
[ -n "$TARGET_USER" ] || { echo "cannot determine the target user; pass it: sudo ./scripts/setup_docker.sh <user>" >&2; exit 1; }

echo "== docker group for $TARGET_USER"
groupadd -f docker
usermod -aG docker "$TARGET_USER"

echo "== NVIDIA container toolkit"
if command -v nvidia-ctk >/dev/null; then
    echo "already installed"
else
    apt-get update
    apt-get install -y --no-install-recommends ca-certificates curl gnupg
    install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | gpg --dearmor -o /etc/apt/keyrings/nvidia-container-toolkit.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/etc/apt/keyrings/nvidia-container-toolkit.gpg] https://#' \
        > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get update
    apt-get install -y nvidia-container-toolkit
fi

nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

echo
echo "done. Log out and back in (or 'newgrp docker') so the group membership applies, then:"
echo "  docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi"
echo "  docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build"
