# V2 on a non-Azure GPU cloud: provider choice and launch plan

*Drafted 2026-11-29. Status: plan only. No account created, nothing launched. Every step that costs money needs
Brendan's go-ahead.* Stock and prices were read from public pages and APIs between 17:08 and 17:12 UTC (09:08–09:12
PST) on 2026-11-29. Live stock changes by the hour, so check the console right before launching.

> **Update 2026-11-29 ~09:25 PST: what actually launched.** RunPod Secure Cloud, 4x H100 SXM, **EUR-IS-1 (Iceland)**,
> $17.59/hr, 500 GB network volume at `/workspace`, PyTorch 2.8 / CUDA 12.8.1 template, prepaid credits.
> - Use `WORK=/workspace` for every script. Docker inside the pod is not allowed, so skip the `Dockerfile`.
> - The container's CUDA version doesn't matter, but **the host driver must be >= 580**; `bootstrap.sh` checks this.
> - Iceland is fine for open data (AgentClinic-MedQA, SD-Bench synthetic). **No MIMIC there, ever**; use a US
>   region for that later. The network volume is region-locked, so it can't follow a pod to the US.
> - RunPod stops pods at a $0 balance. **Top up or enable auto-pay before bootstrapping.**

## 1. What's available today (dedicated on-demand only; spot and community excluded)

| Provider | Usable US stock seen today | On-demand $/GPU-hr | Signup | Access | Fit |
|---|---|---|---|---|---|
| **Lambda** | 8x A100 80GB SXM: available, Chicago + Dulles (seen via Shadeform). 2x H100: available. 4x and 8x H100: unavailable | A100 80GB 8x **$3.19** ($25.52/node-hr). H100 4x $4.69, 2x $4.79 | Credit card, $10 pre-auth, billed weekly in arrears. New-account limits not publicly visible | **Full VM, sudo, Docker preinstalled.** Persistent NFS filesystem (same region). No S3 seen | **Winner** |
| RunPod Secure | 4x A100 SXM: Low, US-MD-1 only. 4x H100 SXM: Low, US-CA-2 and US-NE-1. 4x H200: Low, US-NC-1. No 8x | A100 SXM $2.19, H100 SXM $4.39, H200 $5.29 | Prepaid card credits. $80/hr cap for new accounts. **Pods stop when the balance hits $0** | Docker container, not a VM; no Docker inside. /dev/shm size not published. Network volumes have an S3 API in 11 US data centers | Runner-up (cheapest real 4x) |
| Crusoe | 4x A100 80GB **PCIe**: available, Virginia | A100 PCIe $2.00, A100 SXM $2.30 (8x only, unavailable). H100 $3.90 (8x InfiniBand only) | Non-prepaid card. Per-project GPU quotas; increases via support, default values not published | VM with SSH, Kubernetes, Slurm. S3 may need support to enable | 3rd: cheap, but PCIe without NVLink and quota risk |
| Together | H200 and B200 "available", H100 "limited" (availability bands only) | H100 $3.99, **H200 $5.99** (8-GPU minimum = $47.92/hr) | Credits must cover a minimum period. If credits run out, the cluster is deleted after a 1-hour grace period | Kubernetes or Slurm, not a plain VM. Shared volumes | 4th: the only big H200 option, 2x Lambda's price, Kubernetes friction |
| Hyperbolic | 1x H100, US East | $3.49 | Not visible | VM, root | 5th: one GPU is too small (we need >= 2) |
| Nebius, DigitalOcean, Voltage Park | H100/H200 on-demand **unavailable** (via Shadeform) | — | — | — | Not today |
| Paperspace, Vultr | Single A100 or H100 only | $2.60–$5.99 | — | — | Too small |
| CoreWeave | Not publicly visible | 8x A100 $2.70, 8x H100 $6.16 | Sales | Kubernetes | Not today |

**Data-region flags for PhysioNet/MIMIC later:**
- **Hyperbolic:** its 8x H100 is in **Japan** (jp-east-1).
- **Nebius:** H100 is EU only (eu-north1).
- **Crusoe:** H200 is in **Iceland**.
- **Together:** regions are not stated per cluster.

Lambda, RunPod (US data centers) and Crusoe A100 (Virginia) are all US. None publishes a HIPAA BAA for self-serve
accounts. RunPod mentions "HIPAA programs"; Lambda and RunPod list SOC 2 Type II. Before any MIMIC data goes to
any of these, check the PhysioNet DUA's cloud terms. Until then, MIMIC stays off cloud boxes:
- `push.sh` excludes the `mimic/` and `nejm/` case folders.
- `bootstrap.sh` refuses to run if either folder is present.

## 2. Why Lambda 8x A100 80GB SXM

- **Stock:** the only multi-GPU A100/H100 node in the US that is shown as *available*, not "Low", today.
- **Access:** a real VM with sudo and Docker. Ray, vLLM and NCCL behave as they do on Spark, and there are no
  container limits on /dev/shm or Docker.
- **No interruption risk:** billed in arrears, so there is no prepaid balance that can stop the run mid-way.
- **Fits both models:** 80 GB SXM GPUs are enough for 4B now and for 27B LoRA FSDP later on the same node type
  (7 training GPUs plus 1 for aux models).
- **Costs:** 8 GPUs is more than 4B needs (about $25.52/hr, against about $8.76/hr for RunPod's 4x A100). You said
  cost is secondary, so it wins for reliability.
- **If Lambda can't launch when you try** (stock gone, or a new-account limit): fall back to RunPod Secure
  4x A100 SXM in US-MD-1, or 4x H100 in US-CA-2. The same scripts work with `WORK=/workspace`; build `Dockerfile`
  as the pod image.

## 3. Launch steps (Lambda) — each one needs your go-ahead

1. **Account:**
   - Sign up at lambda.ai (Cloud) and add a credit card; this triggers a $10 pre-auth hold.
   - Add an SSH public key. Generate a dedicated key on Spark 2: `ssh-keygen -t ed25519 -f ~/.ssh/lambda_v2`.
2. **Filesystem:** create a persistent filesystem (for example `v2-ckpts`) **in the region that shows
   8x A100 80GB stock** (us-midwest-1 Chicago, or us-east-1 Virginia).
   - Checkpoints and weights go here, so they survive a crash or instance termination.
   - Billed per GB-month; small at our sizes.
3. **Launch:** instance type *8x A100 (80 GB SXM4)* (API name `gpu_8x_a100_80gb_sxm4`; check it in the console),
   with the filesystem attached and the default Lambda Stack image.
4. **Push from Spark 2:** `HOST=ubuntu@<ip> WORK=/lambda/nfs/v2-ckpts bash V2/cloud/push.sh`.
5. **Bootstrap on the node**, in tmux, about 20–30 min:

   ```bash
   bash V2/cloud/hf_token.sh store     # once per volume: hidden prompt -> $WORK/.secrets/hf_token (700/600)
   WORK=/lambda/nfs/v2-ckpts bash bootstrap.sh
   ```

   `bootstrap.sh` comes from the repo or via scp. It checks the driver (**SkyRL's torch 2.14 / CUDA 13 needs driver
   >= 580**). If the Lambda Stack image ships an older driver, it stops there, and the fix is a driver upgrade plus a
   reboot, done by hand.
6. **Aux servers:** `tmux new -d -s aux V2/cloud/serve_aux.sh`. This serves Qwen3-8B plus the MedGemma reader on GPU 7.
7. **Smoke test:** `smoke_4b.sh` (next section), about 30–60 min.
8. **Stop for review** before the real run.

## 4. Pinned stack (matches the code we wrote against)

- **SkyRL** commit `6279604` (2026-11-19). This is the commit `tasks/v2_sdbench/skyrl_env.py` and `V2/skyrl/` were
  written against.
- **Libraries:** SkyRL's own `uv.lock` (`uv sync --extra fsdp`) provides **torch 2.14 (CUDA 13), vLLM 0.33.0,
  Ray 2.57.0**, plus s3fs/fsspec.
- **Not the Spark venv:** Spark's `~/spark1/.venv` (torch 2.11, vLLM 0.20.1, Ray 2.55.1) is the TRL path and isn't
  reused on the cloud box. SkyRL needs its own lock.
- **Models:** `google/medgemma-4b-it` is converted to text-only (`framework.infra.prep_text_base`) with eos `[1, 106]`,
  the same as Spark's `medgemma4b_text_v2stop`. Qwen3-8B serves as the aux model. Gated weights come via `HF_TOKEN`
  in the environment.
- **Files:**

  | File | Purpose |
  |---|---|
  | `bootstrap.sh` | Fresh-node setup |
  | `serve_aux.sh` | Aux model servers |
  | `smoke_4b.sh` | Smoke test plus resume test |
  | `push.sh` | Copies data from Spark 2 |
  | `Dockerfile` | Optional pod image with SkyRL baked in |
  | `../sdbench_configs/cloud_smoke_synthetic.json` | Smoke config with localhost URLs |

## 5. Checkpoints that survive a crash

SkyRL at this commit accepts `trainer.ckpt_path` as a local path or an `s3://` path; it uses fsspec/s3fs. With
`trainer.resume_mode=latest` it reads `latest_ckpt_global_step.txt` under `ckpt_path` and resumes from that step.
Settings:

```
trainer.ckpt_path=<path>  trainer.ckpt_interval=5  trainer.max_ckpts_to_keep=3  trainer.resume_mode=latest
```

- **Primary: the Lambda persistent filesystem** (`/lambda/nfs/v2-ckpts/ckpts/<run>`). It is fast and survives
  instance loss. Restarting the same command on a new instance in that region resumes the run.
- **Off-site copy: S3-compatible storage**, either set as `ckpt_path` directly or mirrored with `rclone sync` after
  each save. SkyRL builds its S3 client with no arguments, so a non-AWS endpoint comes from the environment, in
  `~/.secrets/cloud_s3.env` on the node (never in git):

  ```bash
  export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...
  export AWS_ENDPOINT_URL=https://<endpoint>  FSSPEC_S3_ENDPOINT_URL=https://<endpoint>   # R2 / B2 / RunPod S3
  ```

  Lambda offers no object storage, so the off-site copy needs a separate account (Cloudflare R2 has no egress
  fees; Backblaze B2 is cheap). **That's another signup; your call.**
- **Not yet verified:**
  - that s3fs honours `AWS_ENDPOINT_URL` at this version. The smoke test checks it.
  - how big a LoRA + FSDP checkpoint is (adapter plus optimizer only, or full shards). The smoke test measures it,
    and that decides whether S3 is practical for 27B.

## 6. Smoke test (MedGemma 4B, a few GRPO steps)

`CKPT=<path or s3://...> bash V2/cloud/smoke_4b.sh` runs MedGemma 4B LoRA r32 GRPO on SD-Bench's **5 public
synthetic cases** with arm C. Qwen3-8B (local) plays gatekeeper, judge and pricer: no Azure, no API spend, no MIMIC.
Same settings as `run_pilot_27b.sh`, apart from GPU count.

- **Phase 1:** 2 steps, checkpointing every step.
- **Phase 2:** the same command with 3 steps and `resume_mode=latest`. It must resume at step 2 and run 1 step.

**Pass if:**
- no OOM and no NCCL errors;
- KL and the loss move;
- `frac_reward_zero_std` is below 1;
- the stop tokens are honoured;
- phase 2 resumes at step 2.

This is plumbing only: Qwen3-8B as judge is unvalidated, and 5 cases isn't an experiment.

## 7. Cost

| Item | Lambda 8x A100 80GB ($25.52/hr) | RunPod 4x A100 SXM ($8.76/hr) | RunPod 4x H100 ($17.56/hr) | Together 8x H200 ($47.92/hr) |
|---|---|---|---|---|
| Bootstrap + smoke test (~2 h) | ~$51 | ~$18 | ~$35 | ~$96 |
| 12-hour run | **~$306** | ~$105 | ~$211 | ~$575 |
| Total for today, if a run is ready | **~$360** | ~$125 | ~$250 | ~$670 |

Storage (filesystem or volume, about 200 GB) is a few dollars a month. These are list prices; they exclude tax and
any idle time while we debug. A VM bills while it is running, idle or not.

## 8. Blocker: what the 12-hour run trains on

The cloud node can't run a real 12-hour training run today. That isn't a hardware problem:

- **SD-Bench:** its real cases are NEJM (licensed) or MIMIC (credentialing pending). Only the 5 synthetic cases are
  open, and 12 hours on 5 cases would just overfit.
- **AgentClinic-MedQA:**
  - There is no SkyRL env for it yet. `protocol.Episode` would need a step API and a reward: the outcome reward is
    the moderator's yes/no, and arm C's gathering credit is not defined here yet.
  - Its 215 cases are already used: 50 validation, **138 sealed test**, 27 leaky.
  - Training on AgentClinic would also **spend its role as the out-of-distribution test** (plan §5 and
    `V2/PLAN.md`: "If AgentClinic becomes the training simulator, it can't also be the OOD test").

A defensible way to train on MedQA-style cases today is to **generate new OSCE training cases** with AgentClinic's
own generator (`generate_cases/gen_medqa_tutorial.py`, using a local model). They would come from MedQA *train*
questions, disjoint from the 215, so the sealed test stays untouched. AgentClinic would then become in-distribution
for that run. That is a research-design decision for you.

**What can happen today:**
- Rent the node, bootstrap it, and run the smoke test (about $51).
- Meanwhile, build and CPU-test the AgentClinic SkyRL env plus the case generator on Spark.
- Then start the 12-hour arm-B/C run only once those are ready and you've approved the data choice.
