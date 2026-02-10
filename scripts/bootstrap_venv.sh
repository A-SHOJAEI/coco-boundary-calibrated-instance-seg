#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
CACHE_DIR="${ROOT_DIR}/.cache"

PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${CACHE_DIR}"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  "${PYTHON_BIN}" -m venv --without-pip "${VENV_DIR}"
fi

# We intentionally do NOT rely on ensurepip being present (host may lack it).
# Use get-pip.py to bootstrap pip into the venv.
if [[ ! -x "${VENV_DIR}/bin/pip" ]]; then
  GET_PIP="${CACHE_DIR}/get-pip.py"
  if [[ ! -f "${GET_PIP}" ]]; then
    # Use the canonical bootstrap URL. We avoid pinning a checksum here because get-pip.py is a moving target.
    URL="https://bootstrap.pypa.io/get-pip.py"
    if command -v curl >/dev/null 2>&1; then
      curl -fsSL "${URL}" -o "${GET_PIP}"
    elif command -v wget >/dev/null 2>&1; then
      wget -qO "${GET_PIP}" "${URL}"
    else
      echo "ERROR: need curl or wget to download get-pip.py" >&2
      exit 1
    fi
  fi
  "${VENV_DIR}/bin/python" "${GET_PIP}" >/dev/null
fi

echo "Venv ready: ${VENV_DIR}"

