# Project status

Target: 08:00 IST. Work started on 19 December 2026 at approximately 01:31 IST. The research reports remain under `research/`.

| Priority | Status | Evidence |
| --- | --- | --- |
| P0. Existing project and data | Reviewed | Located the [prior Kaggle audit](https://www.kaggle.com/code/arihantnarayanankar/deepfake-speech-detection-la-audit) with ASVspoof 2019 and the CPU CNN smoke artifacts. Reviewed the local coursework archive and project folders. The Hassan material could not be identified in the available files. |
| P1. Full B0 | Implemented | Official source pinned at `a04c9863f63d44471dde8a6abcb3b082b07cd1d1`. `detector/model.py` builds the full 297,866-parameter B0 and M1 variants. |
| P2. Compute and recovery | Feasibility and state restore verified | The B0 FP16 probe measured 28.39 clips/s and 3226 MiB reserved at batch 8 on the laptop RTX 3050. The Kaggle B0 job measured 34.36 clips/s and 4930 MiB reserved at microbatch 12. Both selected checkpoint states passed model, optimizer, scheduler, RNG and AMP restoration checks. Both original jobs completed uninterrupted. A separate resumed training epoch was outside this verification. |
| P3. B0 | Completed and verified locally | [Private committed B0 version](https://www.kaggle.com/code/arihantnarayanankar/audio-deepfake-detection-aasist-scratch?scriptVersionId=384730896) finished in 27m 37s. Local export `runs/b0-kaggle-384730896/b0-s7-e6` includes all six epochs, verified SHA-256 values and resume files. Selected epoch 5 recorded 6.39535% development-selection EER. Strict CPU reload, reproducible fixture logits and equality of exported and resume tensors passed. |
| P4. M1 | Training completed, export local | [Private matched M1 run](https://www.kaggle.com/code/arihantnarayanankar/audio-deepfake-detection-m1-scratch?scriptVersionId=384752375) finished all six epochs. Local export `runs/m1-kaggle-384752375/m1-s7-e6` preserves the epochs and matched train/select/cal manifests. Selected epoch 6 recorded 2.50533% development-selection EER. |
| P5. Evaluation | Completed (both suites verified) | [Private paired evaluation](https://www.kaggle.com/code/arihantnarayanankar/audio-deepfake-detection-frozen-evaluation?scriptVersionId=384850641) exported to `runs/eval-kaggle-384850641/eval-output` and staged at `output/benchmarks/official-asvspoof2019/`. Official 71,237-trial `bona-logit` EER: `B0` `9.80265%` (`min t-DCF 0.252890`) vs `M1` `6.70295%` (`min t-DCF 0.185776`); AI-margin EER: `B0` `9.43830%` vs `M1` `6.74135%`. Independent In-the-Wild (`1,200` trials, `54` groups): `B0` `37.17%` vs `M1` `43.50%` (delta `+6.33 pp`, 95% CI `[+2.46, +11.01]`; **retain B0 as default**). Single seed (`seed=7`). |
| P6–P7. Offline demo and package | Complete & verified | Reports complete (`output/final-academic-report.md`, `README.md`, `VERIFICATION.md`, `HANDOFF.md`, `output/checkpoint-verification.json`), `output/submission-package.zip` built and `testzip()`-verified, `launch-demo.cmd` (`--server.maxUploadSize 20`) verified in native browser by Sol (`LA_D_1047731.flac`: `B0` `P(AI)=0.040` `386.6 ms`, `M1` `P(AI)=0.015` `252.8 ms`). |

## Kaggle notebooks & calibration/eval gate

- **Implemented:** `BranchReadoutFusionAASIST` (M1/ML) in `detector/model.py` (297,866 parameters), integrated into `tools/kaggle_train.py` and `tools/package_kaggle.py`.
- **Generated private Kaggle notebooks:**
  1. `notebooks/m1-s7-e6.ipynb` — matched M1 training (seed 7, 6 epochs, 8192/2048, microbatch 12, accumulation 2). Completed as Kaggle version 384752375.
  2. `notebooks/eval-b0-m1-kaggle.ipynb` — **prioritized single-job combined notebook** (attach `awsaf49/asvpoof-2019-dataset`, `b0-s7-e6`, `m1-s7-e6` on GPU T4 x2): Gate 1 validates manifest SHA-256 parity and best checkpoint digests; Gate 2 scores `cal.csv` only, fits grouped OOF calibration (`B0-cal.json`, `M1-cal.json`), plots training curves, freezes hashes (`freeze.json`), and saves 1 ODC-By dev fixture; Gate 3 scores all 71,237 official 2019 LA eval trials across both GPUs and runs `tools.benchmark compare`. Independent local ITW stays sealed until calibration artifacts are copied locally and verified.
  3. Standalone split notebooks (`notebooks/calibrate-b0-m1.ipynb`, `notebooks/eval-official-asvspoof2019.ipynb`) also remain available if needed.

## Data and permissions

Local ASVspoof 2019 Logical Access staged from the [Edinburgh DataShare record](https://doi.org/10.7488/ds/2555). Existing Kaggle mirror attached to a separate private training draft. In-the-Wild is restricted to the independent evaluation role. No credentials or downloaded corpus bytes belong in the final package.
