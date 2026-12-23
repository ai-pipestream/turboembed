# The self-hosted runner for ci.yml's Linux lanes and the models-*
# training jobs, used when the repository variable TURBO_CI_LINUX names
# its labels. It carries the tools the workflows call that the hosted
# ubuntu-24.04 image has; rustup is installed by dtolnay/rust-toolchain at
# the start of each job. No docker socket is passed in, since the jobs run
# a pull request's code; a GPU is passed in when the runner is started
# (README.md). Each container takes one job (entrypoint.sh).
FROM ubuntu:24.04@sha256:68ee22004a9109b44973313b02ff7b1de250f1de0f5ecb628d73f579aaff33ac

ARG RUNNER_VERSION=2.338.1
ARG RUNNER_SHA256=08e9ccb3604d2462c24b5e33604dc30810296ca15cc65f23cffd4317eb144c37

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl gh git jq openssh-client pkg-config libssl-dev \
      unzip xz-utils zstd tini \
 && rm -rf /var/lib/apt/lists/*

# What the hosted image has that proto and backends-linux need, for the
# hosts named by TURBO_CI_LINUX_FULL (README.md): Python and zip for the
# client stubs (Gradle comes with clients/gradlew, #2478), the libraries
# Playwright's headless Chromium loads, and the CUDA toolkit and clang 20
# the CUDA and Level Zero checks build with.
# The jobs run without sudo, so ci.yml installs none of this when it finds
# it here. CUDA_PACKAGE matches ci.yml's (scripts/check-ci-lanes-test.sh).
ARG CUDA_PACKAGE=12-8
ARG CUDA_KEYRING_SHA256=d2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      python3 zip \
      libasound2t64 libatk-bridge2.0-0t64 libatk1.0-0t64 libatspi2.0-0t64 libcairo2 libcups2t64 \
      libdbus-1-3 libdrm2 libgbm1 libglib2.0-0t64 libnspr4 libnss3 libpango-1.0-0 libx11-6 \
      libxcb1 libxcomposite1 libxdamage1 libxext6 libxfixes3 libxkbcommon0 libxrandr2 \
      fonts-liberation clang-20 \
 && curl -fsSLO --retry 5 --retry-all-errors --retry-delay 5 \
      https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
 && echo "${CUDA_KEYRING_SHA256}  cuda-keyring_1.1-1_all.deb" | sha256sum -c - \
 && dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb \
 && apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cuda-nvcc-${CUDA_PACKAGE} cuda-cudart-dev-${CUDA_PACKAGE} cuda-cccl-${CUDA_PACKAGE} \
 && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1001 runner
USER runner
WORKDIR /home/runner/actions-runner
RUN curl -fsSL -o runner.tar.gz \
      "https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-linux-x64-${RUNNER_VERSION}.tar.gz" \
 && echo "${RUNNER_SHA256}  runner.tar.gz" | sha256sum -c - \
 && tar xzf runner.tar.gz && rm runner.tar.gz
USER root
RUN ./bin/installdependencies.sh && rm -rf /var/lib/apt/lists/*
USER runner

# Each job starts in a new container, so the toolchain is in the image;
# dtolnay/rust-toolchain then only updates it to the current stable.
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal \
      --component rustfmt,clippy --target aarch64-unknown-linux-gnu
ENV PATH=/home/runner/.cargo/bin:$PATH

COPY --chmod=755 entrypoint.sh /usr/local/bin/entrypoint.sh
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
