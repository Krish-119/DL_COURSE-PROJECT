# V2 Empirical Failure Analysis — Summary & Supervisor Commands

**Date:** 19 December 2026  
**Scope:** Covers `v2/research/` analysis deliverables only (`Sol` owns all other `HANDOFF_V2/` documents and ZIP packaging).  
**Status:** Script and academic report written using file tools only (no shell commands or training executed in this session).

---

## 1. Deliverables

- **Failure analysis script:** [failure_analysis.py](file:///C:/Users/ariha/Documents/ChatGPT/dl/v2/research/failure_analysis.py) (pure Python standard library; reads saved V1 JSONs, score CSVs, calibration JSONs, and epoch metadata).
- **Academic report:** [final-academic-report-v2.md](file:///C:/Users/ariha/Documents/ChatGPT/dl/v2/research/final-academic-report-v2.md) (covers verified V1 historical results, empirical failure analysis, M2 zero-initialized convex gate design, reserved ASVspoof 5 / candidate WaveFake dataset plan, and measured facts vs. untested hypotheses).

---

## 2. Key Verified Findings (from Saved V1 Comparison & Metrics JSONs)

### Ranking vs. Operating-Threshold Shift (Historical Benchmarks)
| Dataset | Model | Ranking EER | Frozen AI-Margin Thr (`llr=0`) | Oracle EER Thr | Shift (`EER - Frozen`) | Frozen FPR (Human→AI) | Frozen FNR (AI→Human) | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ASVspoof 2019 LA Eval (`71,237`) | B0 | `9.44%` (official bona-logit `9.80%`) | `-1.298` | `-1.461` | `-0.164` | `7.57%` | `10.80%` | `0.0881` |
| ASVspoof 2019 LA Eval (`71,237`) | M1 | `6.74%` (official bona-logit `6.70%`) | `-1.174` | `-1.833` | `-0.660` | `3.54%` | `10.86%` | `0.1052` |
| In-the-Wild Audit (`1,200`) | B0 | `37.17%` `[32.23%, 42.50%]` | `-1.298` | `+1.966` | **`+3.264`** | **`96.50%`** | `0.83%` | `0.4607` |
| In-the-Wild Audit (`1,200`) | M1 | `43.50%` `[38.03%, 50.21%]` | `-1.174` | `+1.408` | **`+2.582`** | **`85.67%`** | `5.00%` | `0.3599` |

- **Ranking gap:** Even with an oracle threshold, M1 trails B0 on In-the-Wild by **`+6.33 pp`** (paired 54-group cluster bootstrap 95% CI `[+2.46 pp, +11.01 pp]`).
- **Threshold & calibration shift:** Development-calibrated thresholds transfer poorly to In-the-Wild (`ECE` rises from `0.0123`/`0.0191` on `dev-cal` to `0.4607`/`0.3599`), driving `96.50%` (B0) and `85.67%` (M1) human false-positive rates.
- **Generator-slice heterogeneity (ASVspoof 2019 LA Eval, `4,914` trials/attack):** M1 strongly improves **A17** (`-16.08 pp`, `56.45%` → `40.37%`) and **A19** (`-8.55 pp`, `26.98%` → `18.44%`), while regressing on **A18** (`+9.38 pp`, `32.13%` → `41.51%`), **A12** (`+6.39 pp`, `4.58%` → `10.97%`), and **A16** (`+3.03 pp`, `15.59%` → `18.62%`).
- **Causation boundary:** These observations alone cannot attribute the In-the-Wild regression to a specific generator, noise condition, windowing choice, or branch-fusion change; multi-seed replication and controlled M2 evaluation on reserved **ASVspoof 5** (Zenodo `14498691`, ODC Attribution v1.0) are required.

---

## 3. Exact Commands for Supervisor to Execute

```powershell
# 1. Run empirical failure analysis (pure stdlib; no venv/GPU required)
python v2/research/failure_analysis.py

# Expected outputs:
#   v2/research/failure_analysis_summary.json
#   v2/research/failure_analysis_summary.md

# 2. Optional: specify custom root/output directory
python v2/research/failure_analysis.py --root C:\Users\ariha\Documents\ChatGPT\dl --out-dir v2\research
```

### Packaging Exclusion Reminder (for Sol)
- Exclude `*.tar.gz` (including `HANDOFF_V2/asv5-protocols.tar.gz`, verified MD5 `865d0e894ea9f686f0f37e5ae3ae3616`), all `*.log` files (including `HANDOFF_V2/helium.log` and `delegation/*.log`), all corpus audio (`data/`, `*.wav`, `*.flac`, `*.mp3`, `*.part`), credentials, and secrets from all packages.
