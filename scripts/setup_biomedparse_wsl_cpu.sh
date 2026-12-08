#!/usr/bin/env bash
set -euo pipefail

runtime=/opt/kidney-ct-biomedparse
workspace=$(pwd -P)
assets="$workspace/outputs/auto_local_cpu"
repo="$assets/BiomedParse"
ref=db5c10782dab2377db4f68bbc03f71c54572e51b
clip_ref=3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268
export CUDA_VISIBLE_DEVICES='' FORCE_CUDA=0 MAX_JOBS=1 DEBIAN_FRONTEND=noninteractive
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

if [[ ! -f configs/config.yaml || ! -f outputs/annotation_checkpoints/biomedparse_v1.pt ]]; then
    echo "Run from the repository containing the verified local checkpoint." >&2
    exit 1
fi
mkdir -p "$runtime" "$assets/clip_tokenizer"
if [[ ! -x "$runtime/venv/bin/python" ]]; then
    apt-get update
    apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential python3-venv libgl1 libglib2.0-0
    python3 -m venv "$runtime/bootstrap"
    "$runtime/bootstrap/bin/python" -m pip install uv
    "$runtime/bootstrap/bin/uv" venv --seed --python 3.11 "$runtime/venv"
fi
python="$runtime/venv/bin/python"

if [[ ! -d "$repo/.git" ]]; then
    git init "$repo"
    git -C "$repo" remote add origin https://github.com/microsoft/BiomedParse.git
fi
if ! git -C "$repo" cat-file -e "$ref^{commit}" 2>/dev/null; then
    git -C "$repo" fetch --depth 1 origin "$ref"
fi
if [[ "$(git -C "$repo" rev-parse --verify HEAD 2>/dev/null || true)" != "$ref" ]]; then
    git -C "$repo" checkout --detach "$ref"
fi

if ! "$python" -c 'import torch, torchvision; from detectron2 import _C; from mpi4py import MPI; import segment_anything' 2>/dev/null; then
    "$python" -m pip install wheel 'setuptools<70' ninja packaging
    "$python" -m pip install torch==2.6.0 torchvision==0.21.0 \
        --index-url https://download.pytorch.org/whl/cpu
    grep -vE '^(#|[[:space:]]*$|git\+|mpi4py==|deepspeed==)' \
        "$repo/assets/requirements/requirements.txt" > "$runtime/cpu_requirements.txt"
    "$python" -m pip install scipy==1.11.4 matplotlib==3.8.4 mpi4py-mpich==3.1.5 'click<8.1' \
        -r "$runtime/cpu_requirements.txt"
    "$python" -m pip install --no-build-isolation \
        'git+https://github.com/MaureenZOU/detectron2-xyz.git@42121d75e10d9f858f3a91b6a39f5722c02868f0'
    "$python" -m pip install \
        'git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf'
fi

for name in vocab.json merges.txt tokenizer_config.json special_tokens_map.json; do
    destination="$assets/clip_tokenizer/$name"
    if [[ ! -s "$destination" ]]; then
        curl --fail --location --silent --show-error --retry 2 \
            "https://huggingface.co/openai/clip-vit-base-patch32/resolve/$clip_ref/$name" \
            --output "$destination.tmp"
        mv "$destination.tmp" "$destination"
    fi
done

"$python" -c 'import torch; assert torch.version.cuda is None; from detectron2 import _C; from mpi4py import MPI; import segment_anything; print("Local CPU dependencies verified")'
