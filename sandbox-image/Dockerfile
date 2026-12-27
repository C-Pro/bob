FROM debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c

ARG GO_VERSION=1.27.5
ARG GO_SHA256=174b28eaedab04ef98bf14ee72d24122d14f66fcde618c76028b61d9f88fff91

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential pkg-config cmake ninja-build patch autoconf automake libtool \
      libssl-dev zlib1g-dev libffi-dev libsqlite3-dev libbz2-dev libreadline-dev liblzma-dev \
      bash git ca-certificates openssh-client \
      curl wget dnsutils netcat-openbsd iproute2 \
      jq ripgrep grep sed gawk coreutils findutils diffutils file tar gzip bzip2 xz-utils zip unzip procps less \
      python3 python3-venv python3-pip python3-dev \
 && curl -fsSL -o /tmp/go.tgz "https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz" \
 && echo "${GO_SHA256}  /tmp/go.tgz" | sha256sum -c - \
 && tar -C /usr/local -xzf /tmp/go.tgz \
 && rm -f /tmp/go.tgz \
 && find / -xdev -perm /6000 -type f -exec chmod a-s {} + 2>/dev/null || true \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/* /var/cache/apt/* /var/log/apt/* /var/log/dpkg.log /var/log/alternatives.log /root/.cache /tmp/*

RUN groupadd -g 10001 sandbox \
 && useradd -u 10001 -g 10001 -m -d /home/sandbox -s /bin/bash sandbox \
 && mkdir -p /workspace \
 && chown 10001:10001 /workspace

ENV HOME=/home/sandbox \
    TMPDIR=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    XDG_CONFIG_HOME=/tmp/.config \
    XDG_DATA_HOME=/workspace/.local/share \
    GOPATH=/workspace/.go \
    GOMODCACHE=/workspace/.go/pkg/mod \
    GOCACHE=/tmp/.cache/go-build \
    PIP_CACHE_DIR=/tmp/.cache/pip \
    PYTHONUSERBASE=/workspace/.local \
    PATH=/usr/local/go/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/workspace/.go/bin:/workspace/.local/bin

USER 10001:10001
WORKDIR /workspace
