# Architecture Specification V2 (B0 vs M1 vs M2)

All models are trained **strictly from scratch** (zero pretrained encoders or detector weights). Upstream AASIST source is pinned at `a04c9863f63d44471dde8a6abcb3b082b07cd1d1` (`detector/upstream/AASIST.py`, `AASIST.conf`).

## Input / Output Contract
- **Input:** 1-D `float32` mono waveform at `16 kHz`, fixed length `64,600` samples (`4.0375 s`). Evaluation uses deterministic leading crop or repeat-padding; training uses seeded per-epoch random offset.
- **Output:** `(embedding, logits)` where `embedding` is `(B, 160)` and `logits` is `(B, 2)` in `[spoof, bona_fide]` order.
- **Scores:** AI margin = `logits[:, 0] - logits[:, 1]`; bona-fide margin = `logits[:, 1] - logits[:, 0]`.

## Architectural Comparison

| Component | B0 (Baseline) | M1 (V1 Intervention) | M2 (V2 Candidate, Untrained) |
| --- | --- | --- | --- |
| Source | `detector/model.py` (`UpstreamAASIST`) | `detector/model.py` (`BranchReadoutFusionAASIST`) | `v2/m2/model.py` (`GatedReadoutAASIST`) |
| Sinc-conv + encoder + GAT_S + GAT_T | Identical | Identical | Identical |
| Heterogeneous branches (`ST11/12`, `ST21/22`) | Identical | Identical | Identical |
| Branch fusion / readout | Componentwise `max(T1,T2)`, `max(S1,S2)`, `max(m1,m2)` → single 160-D readout | Separate 160-D readouts `r1, r2` → fixed `0.5 * (r1 + r2)` | Separate 160-D readouts `r1, r2` → `w*r1 + (1-w)*r2`, `w = sigmoid(Linear(320→1)([r1; r2]))` |
| Gate initialization | n/a | n/a | `ZeroInitializedLinear(320, 1)` (`weight=0, bias=0` → `w=0.5` exactly, zero RNG consumed) |
| Classifier | `Dropout` + `Linear(160, 2)` | `Dropout` + `Linear(160, 2)` | `Dropout` + `Linear(160, 2)` |
| Trainable parameters | `297,866` | `297,866` | `298,187` (computed: `+321` gate params) |
| Weight size | `1,267,445` bytes | `1,267,445` bytes | TBD (after training) |
| Training status | Complete (`seed=7`, ep 5 selected) | Complete (`seed=7`, ep 6 selected) | **Untrained** |

## Design Rationale
1. V1 showed strong attack-family disagreement between B0 (max-fusion) and M1 (equal averaging): M1 dropped FNR on A17 (`-16.08 pp`) and A19 (`-8.55 pp`) while regressing on A18 (`+9.38 pp`) and A12 (`+6.39 pp`).
2. Starting M2 at exact M1 equality (`w = 0.5`) isolates whether **input-dependent branch weighting** helps without changing the backbone, optimizer, data recipe, or random initialization of existing layers.
3. Augmentation (RawBoost), multi-segment inference, and multi-dataset training are deferred to separate controlled ablations.
