# BiomedParse v1 GPU trial handoff

The Windows CPU host was ruled out during preflight. The pinned v1 inference
and text embedding code call CUDA directly. The upstream requirements include
Detectron2-XYZ, a compiled Detectron2 fork, and Detectron2 has no official
Windows support. DeepSpeed and MPI also add native dependencies. No CPU inference
time was measured.

## Source and dependencies

- BiomedParse v1 source commit:
  db5c10782dab2377db4f68bbc03f71c54572e51b.
  [Source and upstream requirements](https://github.com/microsoft/BiomedParse/blob/db5c10782dab2377db4f68bbc03f71c54572e51b/assets/requirements/requirements.txt)
- GPU handoff: Linux, Python 3.11, CUDA GPU, compatible NVIDIA driver and CUDA
  build toolkit, Git, a C++ compiler, and Ninja. The notebook selects PyTorch
  2.3.1 and torchvision 0.18.1 from the CUDA 12.1 wheel index. It uses uv to
  create the environment. The Linux setup has not been executed on either service.
- Upstream pinned Python dependencies:
  Pillow 9.4.0, opencv-python 4.8.1.78, PyYAML 6.0.1, json-tricks 3.17.3,
  yacs 0.1.8, scikit-learn 1.3.1, pandas 2.0.3, timm 0.4.12, NumPy 1.26.4,
  einops 0.8.0, fvcore 0.1.5.post20221221, transformers 4.34.0,
  sentencepiece 0.1.99, ftfy 6.1.1, regex 2023.10.3, nltk 3.8.1, mpi4py 3.1.5,
  vision-datasets 0.2.2, Cython 3.0.2, pycocotools 2.0.7, diffdist 0.1,
  scikit-image 0.21.0, mup 1.0.0, accelerate 0.23.0, kornia 0.7.0,
  deepspeed 0.10.3, infinibatch 0.1.1, and open-clip-torch 2.26.1.
  Detectron2-XYZ is pinned to 42121d75e10d9f858f3a91b6a39f5722c02868f0.
- The trial additionally uses SciPy 1.11.4 and Matplotlib 3.8.4. The setup
  constrains Pydantic to below 2 and installs pip build helpers. The SAM source
  is pinned to dca509fe793f601edb92606367a655c15ac00fdf. Bring the existing
  ViT-B checkpoint separately.
- Tokenizer text files are taken from openai/clip-vit-base-patch32 revision
  3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268. The adapter uses the pinned v1
  CLIP path. It skips construction of the unused BiomedBERT branch so that the
  trial cannot fetch that separate checkpoint.

## Accept access and set the token privately

1. Sign in to [Hugging Face](https://huggingface.co/login) in a browser.
2. Open the [BiomedParse model page](https://huggingface.co/microsoft/BiomedParse),
   review and accept its gated terms, and wait until its file access is granted.
3. Open [Access Tokens](https://huggingface.co/settings/tokens). Create a
   fine-grained token with read access to gated repositories you can access.
4. On Colab or Kaggle, open the notebook, select a Linux GPU, and stage the
   supplied images-only ZIP and the existing SAM checkpoint at the stated
   paths. Read the install cell before enabling it. Supply the token through
   the masked notebook prompt, which sets HF_TOKEN only in the download child.
   For a local fetch, run these lines together from the repository root in
   PowerShell 7. The token is never passed as a command-line argument:

       $env:HF_TOKEN = Read-Host "Hugging Face read token" -MaskInput
       try {
           .venv-auto/Scripts/python.exe -B -m src.kidney_ct.biomedparse_v1 --output outputs/annotation_checkpoints/biomedparse_v1.pt
       } finally {
           Remove-Item Env:HF_TOKEN -ErrorAction SilentlyContinue
       }

The downloader fetches only the approved BiomedParse v1 checkpoint from the
pinned Hugging Face revision. It checks 1,803,167,371 bytes and SHA-256
66716517a59e5b8060dc87732a4d65fea1f699ecec3f6a8440749f3ea2b917dc before
publishing it. The adapter verifies again before attempting
torch.load with weights_only=True. A failure stops loading without relaxing
the setting. Compatibility of this actual checkpoint with weights-only
loading is unverified until the bytes are available.

The model receives the same supported prompt sweep on each image. M1 targets
kidney cyst and kidney tumor only. Stone runs through M2 and M3. The notebook
produces results only for the verified 30-image archive. Reported shares
measure proposal yield and no record is eligible for training approval.
