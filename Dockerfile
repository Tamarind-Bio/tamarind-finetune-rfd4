# syntax=docker/dockerfile:1
# RFD4-Proteina finetuning + adapter serving. The application layers follow the public upstream Dockerfile
# (RosettaCommons/RFD4-Proteina @ db115afc, BSD-3-Clause, `model` stage, RFD4_ACCELERATOR=cu13); the base-model bundle is baked in.
# Everything installs from public PyPI, the public PyTorch index and the public Hugging Face repo: the runtime has no network.
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

ARG RFD4_ACCELERATOR=cu13
# Minimum uv: 0.13.4 is the first release with the emSign CA fix (python.org announcement, Oct 20 2026).
ARG UV_MIN_VERSION=0.13.4
ARG RFD4_COMMIT=db115afc6ebd9e00157e22151dda3dea94b8f183

ENV DATA_PATH=/opt/rfd4/data_path \
    HF_HOME=/opt/rfd4/cache/huggingface \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONNOUSERSITE=1 \
    TMOL_DISABLE_WHEEL_FETCH=1 \
    TMOL_JIT_FALLBACK=0 \
    TMOL_USE_JIT=0

# build-essential: torch.compile (Inductor/Triton) compiles C++ and CUDA glue at run time. The lib* packages are runtime
# dependencies of OpenBabel. git: to fetch the pinned upstream source.
# Bootstrap trust (eMudhra/emSign CA incident, Oct 2026), as upstream: install the fixed pip from a hash-pinned URL.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates build-essential git libxrender1 libx11-6 libxext6 && \
    rm -rf /var/lib/apt/lists/* && \
    python -m pip install --no-cache-dir "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70" && \
    python -m pip install --no-cache-dir "uv>=${UV_MIN_VERSION}"

# The upstream source at the pinned commit (its configs, the CLI scripts and data/cath_label_mapping.pkl are used at run time).
RUN git clone https://github.com/RosettaCommons/RFD4-Proteina.git /opt/rfd4 && \
    cd /opt/rfd4 && git checkout "${RFD4_COMMIT}"
WORKDIR /opt/rfd4

# Dependencies first, from pyproject.toml alone. TMol and its operators must come from published wheels (never a source build).
# The certifi constraint is a floor so no resolution can install a copy that trusts the compromised CA.
RUN printf 'certifi>=2026.10.19\n' > /tmp/rfd4-constraints.txt && \
    case "${RFD4_ACCELERATOR}" in \
        cu13) set -- --extra all-cuda13 --torch-backend cu130 ;; \
        cu12) set -- --extra all-cuda12 --torch-backend cu126 ;; \
        cpu) set -- --torch-backend cpu ;; \
        *) echo "RFD4_ACCELERATOR must be one of: cu13, cu12, cpu" >&2; exit 2 ;; \
    esac && \
    uv pip install --system --no-cache --no-sources -c /tmp/rfd4-constraints.txt \
        --only-binary tmol,tmol-ops-cu12,tmol-ops-cu13 "$@" -r pyproject.toml && \
    rm -f /tmp/rfd4-constraints.txt

# The application itself.
RUN uv pip install --system --no-cache --no-sources --no-deps . && \
    python -m pip check

# The Tamarind SDK from the pinned commit of the public repo (PyPI 0.7.1 lacks tm.log_dataset). Installed after the upstream stack
# so that `pip check` says whether anything it pulls in conflicts with it.
RUN uv pip install --system --no-cache \
        https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz && \
    python -m pip check

# The base model for adapters: the released denoiser with its LoRA merged, and the autoencoder it was trained against (one bundle:
# `hf_ckpt_path` reads both from it), from the public nvidia/RFD4-Proteina repo at a pinned revision, sha256-checked. Outside /app.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('nvidia/RFD4-Proteina', revision='a06e2509c7033b010fc43614e9fd840303588502', allow_patterns=['config.json', 'model.safetensors'], local_dir='/opt/rfd4-bundle')" && \
    echo "5b549dd61adb2f6c6b5cb95bda13f40f5e31556b4e6c755edc0ca6f011c68fb0  /opt/rfd4-bundle/model.safetensors" | sha256sum -c - && \
    test "$(stat -c %s /opt/rfd4-bundle/model.safetensors)" = 1742660596

# Training resolves ${oc.env:DATA_PATH} even when the bundle supplies the weights, so the directory must exist.
RUN mkdir -p "${DATA_PATH}" /opt/rfd4/cache/huggingface

# Smoke test: imports, the TMol operators for the selected profile, Inductor, the CLIs and the LoRA export helper.
RUN TORCHINDUCTOR_CACHE_DIR=/tmp/rfd4-build-compile RFD4_ACCELERATOR="${RFD4_ACCELERATOR}" python -c \
        'import os; import torch, atomworks, rfproteina, tamarind; from rfproteina.utils.lora import save_lora_adapter; from openbabel import pybel; accelerator = os.environ["RFD4_ACCELERATOR"]; assert torch.__version__.endswith("+" + {"cu13": "cu130", "cu12": "cu126", "cpu": "cpu"}[accelerator]); assert pybel.readstring("smi", "CCO").OBMol.NumAtoms() == 3; x = torch.ones(8); torch.testing.assert_close(torch.compile(lambda t: t.sin() + 1, backend="inductor", fullgraph=True)(x), x.sin() + 1)' && \
    rm -rf /tmp/rfd4-build-compile && \
    rfd4-generate --help && rfd4-train --help

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

WORKDIR /app
COPY . /app
