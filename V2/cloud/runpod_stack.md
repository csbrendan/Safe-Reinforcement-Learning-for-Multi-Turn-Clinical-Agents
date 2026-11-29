# RunPod training stack (as used 2026-11-29)

These values were captured from the running pod on 2026-11-29 ~14:20 PST, using `nvidia-smi`, `lscpu` and Python
package metadata. Use them to reproduce today's feasibility runs (`feasibility_2026-11-29.md`) exactly.

## Hardware

| Item | Value |
|---|---|
| Provider / tier | RunPod Secure Cloud, On-Demand (non-preemptible), EUR-IS-1 (Iceland) |
| GPUs | 4× NVIDIA H100 80GB HBM3 (SXM), compute capability 9.0 (Hopper), VBIOS 96.00.89.00.01 |
| GPU interconnect | NVLink, all-to-all `NV18` (18 links per pair; per-link bandwidth reported 26.6 GB/s) |
| NUMA | GPUs 0–1 on NUMA node 0, GPUs 2–3 on node 1 |
| CPU | 2× Intel Xeon Platinum 8470; 208 logical CPUs visible (88 given to Ray) |
| RAM | 2,015 GiB |
| Container disk | 200 GB overlay (local NVMe class: 4–10 GB/s measured) |
| Network volume | 500 GB at `/workspace` (MooseFS, ~177 MB/s read measured, **ignores chmod**) |
| Price | $17.59/hr pod, plus $35/month volume |

## System software

| Item | Version |
|---|---|
| OS | Ubuntu 24.04.5 LTS, kernel 6.8.0-149-generic (container) |
| NVIDIA driver | 595.112.07 (driver CUDA 13.2) |
| Base template | RunPod PyTorch 2.8 / CUDA 12.8.1. Unused: the SkyRL env ships its own torch and CUDA wheels |

## Python stack (SkyRL's own `uv` env at the pinned commit; Python 3.12.3)

| Package | Version |
|---|---|
| SkyRL | commit `6279604a` (2026-11-19), package `skyrl` 0.6.0.dev0, `skyrl-gym` 0.4.0 |
| PyTorch | 2.14.0+cu130 (CUDA 13.0, cuDNN 9.24.0) |
| NCCL | 2.30.7 (`nvidia-nccl-cu13`) |
| vLLM | 0.33.0 (V1 engine; attention backend FLASH_ATTN for MedGemma 4B and 27B) |
| FlashAttention | 2.8.3.post1 (SkyRL build `+cu.13.0.torch.2.14.fa4b28.skyrl1`) |
| FlashInfer | 0.7.2.post1 (JIT kernels need `ninja` on PATH) |
| Triton | 3.8.0 |
| Transformers | 5.16.1 |
| PEFT | 0.21.0 |
| Accelerate | 1.15.0 |
| Ray | 2.57.0 |
| huggingface_hub / safetensors / datasets | 1.32.0 / 0.8.0 / 5.0.1 |
| s3fs | 2026.6.0 |
| NumPy | 2.3.5 |

## Distributed training configuration

| Item | Value |
|---|---|
| Training backend | SkyRL `trainer.strategy=fsdp` (FSDP2 per the save path); LoRA r32 / α64 on all linear layers; lr 1e-5 |
| Placement | `colocate_all=true`. Policy (and the reference model when KL is on) on GPUs 0–2, data-parallel size 3 |
| Inference | 3 vLLM engines, TP=1, one per training GPU, sleep mode while training. `gpu_memory_utilization` 0.90, `max_model_len` 8192 (27B) |
| Weight sync | colocated CUDA IPC, LoRA adapter (`VLLM_ALLOW_RUNTIME_LORA_UPDATING`), NCCL backend config |
| Env model | Qwen3-8B on GPU 3 via a separate vLLM 0.33 OpenAI server (`V2/cloud/serve_aux.sh`), temperature 0.05, 200 tokens, thinking off |
| Policy weights | `google/medgemma-27b-text-it` (eos `[1, 106]`) and text-only MedGemma 4B (`framework.infra.prep_text_base`, eos patched to `[1, 106]`). Both use the training-only chat template from `V2/skyrl/patch_gemma_template.py` |

## Spark 2 (for the 4B baselines and offline diagnostics, for comparison)

- **Hardware and driver:** NVIDIA DGX Spark (GB10, aarch64, 128 GB unified memory), driver 580.159.03.
- **Python env:** `~/spark1/.venv`: torch 2.11.0+cu128, vLLM 0.20.1, transformers 5.8.0, PEFT 0.19.1, Ray 2.55.1. No
  flash_attn.
- **Implication for comparisons:** today's 4B (Spark) vs 27B (RunPod) baselines therefore ran on different serving
  stacks. See the caveats in `V2/agentclinic_runs/baseline_comparison.md`.
