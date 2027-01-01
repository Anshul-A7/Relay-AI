# RMCII Accelerator Benchmark & Selection Record

**Date:** 2027-01-01  
**Local machine verified:** Windows 11, AMD Ryzen 7 7445HS (6c/12t), `15.27 GB` RAM, `NVIDIA GeForce RTX 3050 Laptop GPU` (`4,096 MiB` VRAM).

| Backend | Hardware | Memory Rule | Status | Notes |
|---|---|---|---|---|
| **Local RTX 3050** | 1× RTX 3050 Laptop (`4 GB`) | Single GPU | **Measured locally** | `v2` pilot (530 clips, 10 ep, `128f` cap): `11.6–13.4 ex/s`, `2,560 MB` VRAM, `425.1s`. Streaming chunk (`16f` @ `543×4`): see `RMCII_STREAMING_BENCHMARK.json`. **Not** suitable for full 232 GB multimodal training. |
| **Kaggle TPU v5e-8** | 8× TPU v5e (`16 GiB HBM` each) | `128 GiB` aggregate, **16 GiB/chip** | **Primary target — NOT yet executed remotely** | Requires live Kaggle session + `torch_xla_spmd` 300–500-step benchmark gate before full run. |
| **Kaggle GPU T4 ×2** | 2× NVIDIA T4 (`16 GB` each) | **16 GB/GPU** (DDP replicates) | **Native PyTorch fallback — NOT yet executed remotely** | FP16 + `GradScaler`, `12h` session cap, 4 CPU cores / ~29 GB RAM (monitor DataLoader bottleneck). |
| **Colab TPU v5e-1** | 1× TPU v5e (`16 GiB HBM`) | `16 GiB` single chip | **Compatibility dev — NOT yet executed remotely** | Single-chip XLA parity/save/resume test only. |
| **Colab T4** | 1× NVIDIA T4 (`16 GB`) | `16 GB` single GPU | **Portable CUDA fallback — NOT yet executed remotely** | Dynamic session limits; FP16 + `GradScaler`. |

**Honest notice:** No hosted Kaggle/Colab 300–500-step benchmark has been executed from this local session. Do not estimate guaranteed full-run wall-clock hours until the live 300–500-step benchmark runs on the selected hosted accelerator (`notebooks/rmcii_kaggle_colab_train.ipynb`).


## 4. Post-audit executable-backend correction

The current source snapshot does **not** yet implement the two hosted distributed backends listed above. `cuda_ddp` fails closed because process-group initialization and DDP gradient synchronization are missing. `torch_xla_spmd` fails closed because SPMD activation, mesh creation, and explicit tensor sharding are missing. Therefore the rows above are hardware targets only, not executable full-training selections. `hosted_full_train_enabled` is set to `false` and `--full` is rejected. Run the 300–500 optimizer-step comparison only after the respective backend implementations and tests exist.
