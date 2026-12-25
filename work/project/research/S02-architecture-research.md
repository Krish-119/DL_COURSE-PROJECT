# S02 | Architecture research


## Research objective

Specify the original AASIST architecture closely enough to reproduce its behavior, audit its parameter count and make a controlled comparison with compact alternatives.

## Verified literature

The ICASSP paper defines AASIST and its ablations. The authors' released Python and configuration determine the reference behavior when implementation details differ from the prose. RawNetLite (2025) and the magnitude-first NDSS study (2026) supply current compact or fixed-feature alternatives. [Jung et al.](https://mm.kaist.ac.kr/pubs/pdfs/jung22c.pdf) · [Released model](https://github.com/clovaai/aasist/blob/main/models/AASIST.py) · [Di Pierno et al.](https://doi.org/10.1109/IJCNN64981.2025.11229087) · [Liu et al.](https://www.ndss-symposium.org/ndss-paper/rethinking-fake-speech-detection-a-generalized-framework-leveraging-spectrogram-magnitude/)

## Technical findings

**Frontend and encoder.** Input is mono 16 kHz, 64,600 samples or 4.0375 s. The code computes 70 Hamming-windowed bandpass filters from mel-spaced band edges. Each filter is the difference of two ideal low-pass sinc responses. Kernel length 128 in configuration becomes 129 in code. The filterbank is deterministic and adds zero learned parameters. Absolute value, 3 × 3 max pooling, batch normalization and SELU feed six residual convolution blocks with channel progression 1 → 32 → 32 → 64 → 64 → 64 → 64. Two 2 × 3 convolutions and a residual merge per block preserve frequency extent. Each block pools time by three. The resulting tensor is B × 64 × 23 × 29 for the released crop size. [Model code](https://github.com/clovaai/aasist/blob/main/models/AASIST.py) · [Configuration](https://github.com/clovaai/aasist/blob/main/config/AASIST.conf)

**Graph construction.** Take absolute maxima over time for 23 spectral nodes and over frequency for 29 temporal nodes, each 64-dimensional. Add learned positions only to the spectral nodes. For node vectors x_i and x_j, compute e_ij = wᵀ tanh(W(x_i ⊙ x_j) + b) / T and take softmax over source j. A learned transform of the weighted sum and a separate self projection are added, batch-normalized and passed through SELU. Sigmoid-gated top-k pooling selects 11 spectral and 20 temporal nodes. Graph attenders materialize pairwise features, so cost grows quadratically in node count. [Model code](https://github.com/clovaai/aasist/blob/main/models/AASIST.py)

**Heterogeneous attention and readout.** Two independent paths each use two heterogeneous layers. They project node types separately and use distinct edge weights for temporal-temporal, spectral-spectral and cross-type pairs. A master node receives a separate attention-weighted summary plus its self projection. The first heterogeneous layer maps 64 → 32, followed by 0.5 top-k pooling in each type. The second maps 32 → 32 and is added back to the pooled states. After path dropout, coordinatewise maximum fuses branches. Readout concatenates temporal and spectral absolute maxima and signed means plus the master vector, making 160 dimensions. Dropout and a linear layer produce logits indexed spoof=0, bona fide=1. [Model code](https://github.com/clovaai/aasist/blob/main/models/AASIST.py) · [Label code](https://github.com/clovaai/aasist/blob/main/data_utils.py)

**Parameter reconciliation.** Counting released weights and biases, including normalization affine values, yields 211,074 for the initial normalization and residual encoder, 1,472 for spectral positions, 25,344 in the two homogeneous layers, 262 for graph pooling, 59,392 for heterogeneous layers and master parameters, and 322 for the classifier. Sum: **297,866** trainable scalars by formula. Running normalization buffers and the deterministic filterbank are excluded. The paper labels the model 297k and its lightweight variant 85k. Verify the exact count programmatically after S10. [Model code](https://github.com/clovaai/aasist/blob/main/models/AASIST.py) · [Paper, Table 2](https://mm.kaist.ac.kr/pubs/pdfs/jung22c.pdf#page=4)

## Existing limitations

The early magnitude transform removes explicit waveform sign. Global absolute maxima can respond strongly to transient noise, while top-k selection can discard weak cues. Fixed preprocessing repeats short files and uses a starting crop at evaluation. Training crop code fails at exactly 64,600 samples and excludes the last legal offset for longer clips. Record a minimal boundary fix independently from architecture changes. [Data loader](https://github.com/clovaai/aasist/blob/main/data_utils.py)

## Alternative approaches

AASIST-L preserves the design in a smaller published configuration. RawNet2 and RawNetLite replace dense graph interaction with convolutional/recurrent processing. An LFCC CNN or magnitude-first model provides a fixed-feature control. RawNetLite's published pipeline combines several recipe changes, so its paper does not isolate the effect of the topology. AASIST4 uses pretrained features and different training data, making it contextual evidence. [RawNet2](https://ieeexplore.ieee.org/document/9414234) · [RawNetLite](https://doi.org/10.1109/IJCNN64981.2025.11229087) · [AASIST4](https://arxiv.org/abs/2612.23279)

## Computational feasibility

FP32 trainable values alone occupy about 1.14 MiB. Activations dominate memory. One 70 × 64,472 frontend map is about 17.2 MiB per example in FP32 before pooling or allocator overhead. Batch memory and runtime require a real device pilot.

## Recommended decisions

Pin upstream source and MIT notice. Keep the original filterbank, graph temperatures and readout in baseline B0. Confirm waveform length, feature shapes, counts, labels and score orientation locally. Maintain separate experiment identifiers for preprocessing, recipe, architecture and inference choices.

## Unresolved questions

How much GPU memory is available to the first Kaggle run? Can the full baseline match its published order of performance under the available budget? Are the two graph paths complementary on modern and compressed speech? These are implementation checks or experiments.

## Stage verdict

Use the released full AASIST as the reproduction anchor. Keep AASIST-L available for resource recovery after attempting and preserving the original baseline.

## References

- Jung et al. (2022). Peer-reviewed ICASSP. [10.1109/ICASSP43922.2022.9747766](https://doi.org/10.1109/ICASSP43922.2022.9747766)
- NAVER/Clova. Official code artifact. [Repository and MIT license](https://github.com/clovaai/aasist)
- Tak et al. (2021). RawNet2 anti-spoofing, peer-reviewed ICASSP. [IEEE record](https://ieeexplore.ieee.org/document/9414234)
- Di Pierno et al. (2025). RawNetLite, peer-reviewed IJCNN. [10.1109/IJCNN64981.2025.11229087](https://doi.org/10.1109/IJCNN64981.2025.11229087)
- Liu et al. (2026). Magnitude-based detection, peer-reviewed NDSS. [10.14722/ndss.2026.231024](https://www.ndss-symposium.org/ndss-paper/rethinking-fake-speech-detection-a-generalized-framework-leveraging-spectrogram-magnitude/)
- Borodin et al. (2026). AASIST4 preprint. [arXiv:2612.23279](https://arxiv.org/abs/2612.23279)
