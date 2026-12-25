# Architecture specification | AASIST and branch readout fusion

## Scope and model interface

Implement after the S10 entry checks. B0 reuses the released AASIST topology and scratch initialization. M1 changes only the order and rule of the final graph branch fusion. Both take float32 mono audio at 16 kHz shaped B × 64,600 after deterministic validation preprocessing. Training uses seeded random long crops. Evaluation starts at sample zero. Repeat-pad short input exactly to 64,600 samples. Reject empty or nonfinite data. Accept an exactly sized crop without random sampling. For longer files draw the training offset inclusively from 0 through L−64,600 and record this upstream boundary correction. [Released source](https://github.com/clovaai/aasist/blob/main/models/AASIST.py) · [Data loading](https://github.com/clovaai/aasist/blob/main/data_utils.py)

## Tensor and parameter specification

| Component | Output or contract |
| --- | --- |
| Fixed sinc convolution | B × 70 × 64,472. Kernel 129 after odd rounding, stride 1, no padding, fixed mel-spaced ideal bandpass differences windowed by Hamming. |
| Abs and 3 × 3 max pool | B × 1 × 23 × 21,490, followed by batch norm and SELU. |
| Six residual encoder blocks | B × 64 × 23 × 29, with channels [32,32,64,64,64,64]. Two 2 × 3 convolutions with complementary frequency padding and temporal pool 3 per block. |
| Node construction | Absolute max across time gives B × 23 × 64 spectral nodes with additive learned positions. Absolute max across bands gives B × 29 × 64 time nodes. |
| Single-type GAT then pooling | Temperature 2. Spectral B × 11 × 64, time B × 20 × 64. Use sigmoid-linear node scores, gathered in descending top-k order after gating. |
| Two heterogeneous branches | Shared topology and independent learned weights. Each uses 64 → 32 heterogeneous graph attention, pools spectral 11 → 5 and temporal 20 → 10, then 32 → 32 attention and residual merge. Each master is B × 1 × 32. |
| Readout and head | B × 160, classifier dropout 0.5 and Linear(160, 2). Binary logits follow [spoof, bona fide]. |

Node pair attention uses elementwise multiplication, affine projection, tanh, learned scalar projection divided by temperature and softmax over source nodes. Heterogeneous layers use type projections and three assignments of relation weights: within temporal, within spectral and shared cross-type. Master uses separate attention and receives node summaries. Preserve the released temperature 100 for heterogeneous attention, input dropout 0.2 within graph layers, graph-pool dropout 0.3 and branch-output dropout 0.2. [Released model and config](https://github.com/clovaai/aasist/blob/main/config/AASIST.conf) · [Original paper](https://mm.kaist.ac.kr/pubs/pdfs/jung22c.pdf)

## Parameter count

| Parameter block | Expected trainable scalars |
| --- | ---: |
| First normalization and six residual blocks | 211,074 |
| Spectral positions | 1,472 |
| Two homogeneous graph layers | 25,344 |
| Six graph pools | 262 |
| Four heterogeneous graph layers and master vectors | 59,392 |
| Binary classifier | 322 |
| Total for either B0 or M1 | 297,866 |

## Fusion contract

For a branch output (T, S, m) after branch dropout, define the shared readout as concatenation of node-axis abs-maximum and signed mean on T, the same pair on S, and squeeze(m). Shape B × 160. Masters are branch-specific.

- B0 applies componentwise max(T1,T2), max(S1,S2), max(m1,m2), and computes one readout.
- M1 computes each branch's readout and averages the two vectors with fixed weights 0.5. Apply the identical final dropout and classifier. Keep type ordering, node selection, initialization, weighting and label map fixed.
- Use the same dataset and seeded parameter initialization policy for each pair. An optional permutation check on fusion alone should show M1 invariance to within-branch node ordering. Test signed, negative-only data to distinguish absolute maxima from signed maxima. A broader layer-level equality test should verify that all shared operations precede the fusion difference.

## Scores and artifacts

Emit both logits, raw AI margin z_spoof − z_bona, bona fide margin as its negative, and optional calibrated bona fide LLR. Report original z_bona for upstream historic scoring. In evaluation mode, identical file preprocessing and serialized CPU weights must yield consistent scores within a measured tolerance. Record variant, config, code and checkpoint SHA-256, preprocessing schema, seed, split manifest, calibration ID and metrics schema. Only trusted locally produced weights-only exports enter the demo.

## Acceptance checks

- Inspect dimensions for exact-size, shorter and longer valid files. Confirm malformed, empty and nonfinite data are rejected and test eval mode.
- Count trainable scalars and checkpoint buffers. Compare the original graph forward pass against a pinned upstream source on the same random initialization and synthetic input where possible.
- Check finite training gradients and evidence of optimization on a tiny scratch sanity set. Confirm the full B0 produced a working checkpoint with development data before M1 implementation.
- Verify score orientation against the official label convention and compare both logits for a fixed waveform on CPU reload.
- Require matching variant metadata when loading inference weights.
