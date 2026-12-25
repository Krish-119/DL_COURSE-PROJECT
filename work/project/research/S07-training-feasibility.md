# S07 | Training and computational feasibility


## Research objective

Design a resumable scratch-training plan that protects the original model and uses measured throughput to decide how many matched runs free GPU resources can support.

## Verified literature

The released AASIST config uses batch 24, 100 epochs, Adam and cosine scheduling with initial LR 1e-4 and minimum 5e-6. Its script uses weighted cross-entropy with weights [0.1, 0.9] for [spoof, bona fide], optional evaluation during training, and an SWA path. PyTorch documents autocast and gradient scaling. Kaggle documents session storage and accelerators, and announced P100 retirement for September 2026. Its T4x2 option has 16 GB per device. Check the live account quota and available devices before reserving runs. [Config](https://github.com/clovaai/aasist/blob/main/config/AASIST.conf) · [Training code](https://github.com/clovaai/aasist/blob/main/main.py) · [PyTorch AMP](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html) · [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [Kaggle accelerator announcement](https://www.kaggle.com/product-announcements/735239)

## Technical findings

**Reference project recipe.** Use scratch initialization, weighted two-class CE, Adam with betas (0.9, 0.999), weight decay 1e-4, LR 1e-4 to 5e-6 with cosine decay stepped after optimizer updates, upstream dropout/BN, natural training mix, and no W or frequency masking for clean cells. Start with batch 24. Lock a common epoch cap, preferably 20, using the pilot budget. Select minimum development-selection EER, with earlier epoch breaking ties. The project uses the best single checkpoint, disabled upstream test-during-training and a smaller budget than the released reproduction setup. Log these differences explicitly.

**Pilot after S10.** Run CPU I/O/model contract checks and a scratch CUDA pilot. Measure 50 warmed-up batches plus a representative decode/validation segment, including time for model, decoding and checkpoint I/O. Compare FP32 with CUDA FP16 autocast and GradScaler, check finite losses and score ordering on a fixed development batch, record median sustained rate and VRAM peaks. Use one GPU first and maintain at least 15% measured VRAM headroom. If needed, lower microbatch to 12 or 8 with accumulation to effective batch 24. Distinct microbatches change BN behavior. Match them in B0 and M1. For exact effective weighted CE, sum weighted losses over microbatches and normalize over the total weight in the optimizer batch. Record dropped remainder policy, seeds and software.

**Storage and runtime model.** A crop cache needs about 6.56 GB for FP32 arrays of all 25,380 train examples at 64,600 samples each, and destroys random crop coverage if it stores one crop per file. Decode compressed inputs on demand. Kaggle states up to 20 GB of notebook output can be saved from its working directory. Keep data in permitted read-only inputs. A 297,866-weight FP32 export has about 1.19 MB of parameter data. Weights plus two FP32 Adam moment arrays are about 3.57 MB before buffers and serialization. Measure actual persisted files. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [ASVspoof 2019 plan](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf)

Let N=25,380 training examples, V be selection examples, R train and Q validation examples/s. Approximate hours per run as E × (N/R + V/Q)/3600 plus staging, scoring, queue and export overhead. Illustrative planning arithmetic uses V=12,000, Q=2R, E=20. These are scenarios requiring pilot substitution.

| Assumed train rate | Model hours per run | Six core runs with 25% reserve |
| --- | --- | --- |
| 50 clips/s | 3.49 h | 26.15 h |
| 100 clips/s | 1.74 h | 13.08 h |
| 200 clips/s | 0.87 h | 6.54 h |

## Existing limitations

No actual Kaggle account quota, runtime, device allocation, free disk or training speed was measured. FP16 can alter attention, normalization and convergence. Queue waits, augmentations and data staging can dominate runtime. Selecting an epoch cap or batching change after viewing a sealed test would invalidate confirmatory claims.

## Alternative approaches

AdamW decouples weight decay and is a reasonable second recipe. Unweighted CE or focal loss can be investigated after the core pair, with prevalence and calibration tracked. Balanced sampling changes gradient exposure and should not be layered onto weighted CE without its own control. Full 100 epochs and upstream SWA are useful reproduction extensions if compute remains.

## Computational feasibility

Budget one completed B0 and one matched M1 before optional ablations. Prefer three matched seeds (7, 17, 29), reserve wall-clock headroom for independent scoring and keep FP32 CPU inference available. When three pairs do not fit, execute one complete pair and label replication limited. If the full model repeatedly fails the pilot or cannot finish the reduced common schedule, use published AASIST-L after recording B0 attempts. Preserve every working export.

## Recommended decisions

Write new immutable checkpoint artifacts under run IDs, with unique epoch and update IDs, atomic publish and file hashes. Payload includes model, optimizer, scheduler, AMP scaler, progress, sampler state or deterministic replay position, Python/NumPy/Torch RNG state and environment/config fingerprints. Save at epoch boundaries, plus bounded timed resumable checkpoints if sessions are short. After an epoch checkpoint, copy it to verified durable private storage and test resume before relying on it. Use explicit artifact metadata to resolve latest and best.

## Unresolved questions

Measure current GPU and storage availability and determine legal data staging. Verify resume restores learning-rate state and batch ordering, and how much FP16 changes scores. Track a full train/dev pass before committing to the six-run estimate.

## Stage verdict

The compact model and single-device plan make the project feasible in principle. Budget and continuation are conditional on the measured pilot. Full training inherits the baseline-first and immutable checkpoint requirements.

## References

- Jung et al. (2022). AASIST, peer-reviewed ICASSP. [10.1109/ICASSP43922.2022.9747766](https://doi.org/10.1109/ICASSP43922.2022.9747766)
- Clova, official implementation. [Repository](https://github.com/clovaai/aasist)
- PyTorch, official documentation. [AMP](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html) · [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)
- Kaggle, official documentation. [GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage) · [Notebooks](https://www.kaggle.com/docs/notebooks)
- NVIDIA. [T4 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf)
