# Environment & Hardware Reference

## Local Machine (Windows)
- **OS:** Windows (PowerShell 5.1)
- **Project Root:** `C:\Users\ariha\Documents\ChatGPT\dl`
- **Python (tested V1):** `3.13.2`
- **Vendored offline packages:** `runtime/packages/` (excluded from ZIPs; launcher uses it automatically when present).
- **Pinned `requirements.txt`:**
  - `torch==2.11.0`
  - `numpy==2.5.5`
  - `pandas==3.1.2`
  - `scipy==1.17.1`
  - `scikit-learn==1.9.0`
  - `matplotlib==3.9.3`
  - `soundfile==0.14.0`
  - `streamlit==1.68.0`
  - `pytest==9.2.0`
- **Local GPU:** RTX 3050 (V1 probe measured `28.39 clips/s`, `3,226 MiB` reserved at batch 8 FP16).
- **Local Free Disk:** `92.0 GB` measured during V2 setup (`HANDOFF_V2/SUPERVISOR.md`). Full ASVspoof 5 (`142.3 GB`) does not fit uncompressed locally alongside workspace files.

## Pure-Stdlib V2 Scripts (No Venv Required)
- `v2/research/failure_analysis.py` — uses only Python standard library (`argparse`, `csv`, `json`, `math`, `pathlib`).
- `v2.verify_release` — uses only Python standard library (`argparse`, `hashlib`, `json`, `pathlib`, `zipfile`).

## Cloud Compute (Kaggle)
- **Accelerator:** GPU T4 / T4 x2 (`15,360 MiB` physical VRAM per GPU).
- **Measured Throughput:** `B0` `33.97–34.36 clips/s`, `M1` `36.28 clips/s` at microbatch `12`, accumulation `2`, FP16 AMP, `4,886–4,930 MiB` peak reserved.
- **Runtime per 6-epoch run:** ~`25–28 min` training + setup.
- **Note:** Always run Kaggle notebooks **privately**. Do not include Kaggle API keys or browser sessions in any repo file or handoff ZIP.

## Offline Setup (Clean Environment)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
