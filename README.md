# Audio Deepfake Detection Lab

This repository contains the Audio Forensics Lab project and its research notebook.

## Main contents

- `work/project/` contains the detector source, trained B0, M1 and M2 models, evaluation reports and the local demo.
- `outputs/Notebook/` contains the complete Colab notebook, saved notebook results, graphs and the accompanying data archive.
- `M3-Research/` contains the research notes and architecture planning materials.

## Run the local demo

From the project directory, run:

```bash
bash work/serve.sh
```

Then open `http://127.0.0.1:8765/#demo` in a browser.

## Run the research notebook

Open `outputs/Notebook/Audio_Deepfake_Detection_Complete_Research_Notebook.ipynb` in Google Colab. Run all cells and upload `outputs/Notebook/Lab_Data.zip` when prompted. The notebook loads the saved model weights, analyses audio, compares B0, M1 and M2, and produces the evaluation metrics and curves.

The trained weights and evaluation artifacts in this repository are research outputs. The original source datasets may have their own redistribution terms.
