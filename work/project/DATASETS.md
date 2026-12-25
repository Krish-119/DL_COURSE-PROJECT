# Corpus sources and use

## ASVspoof 2019 Logical Access

- Official source: [University of Edinburgh DataShare, DOI 10.7488/ds/2555](https://doi.org/10.7488/ds/2555). This project uses LA only, with the official CM protocols. The database release is under Open Data Commons Attribution; retain the archive notices and source attribution.
- Cloud mount used by the existing audit and new scratch draft: [Kaggle ASVspoof 2019 Dataset](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset). The new draft preflight found 25,380 official training protocol rows and decoded a seeded sample from that split.
- Use train to fit detector parameters, speaker-disjoint parts of dev for checkpoint selection and calibration, and the official eval file for frozen scoring only. For a time-capped run, any subset must be declared and shared across architecture cells before final scores are viewed.

## In-the-Wild English

- Source: [Fraunhofer project](https://deepfake-demo.aisec.fraunhofer.de/in_the_wild), [author archive on Hugging Face](https://huggingface.co/datasets/mueller91/In-The-Wild). Use locally for the academic independent benchmark. Project page and mirror display different license labels, so keep the corpus private and use it only for noncommercial research under the stricter restriction.
- Keep all clips from each recorded public figure grouped for uncertainty analysis. Never tune weights or calibrator on this corpus. Audit filename mapping and labels before scoring. Generator IDs may be unavailable.

## Local archive preparation

Keep archives under the ignored `data/` folder. Completed ZIPs can be extracted with `python tools/extract_corpus.py data/LA.zip data/asvspoof2019` and `python tools/extract_corpus.py data/in-the-wild.zip data/in-the-wild`. An incomplete transfer ends in `.part`; do not point training at it. Existing extractions and trained checkpoints are preserved.

Do not include audio files or archive bytes in the submitted package. The benchmark protocols, attribution and a versioned index make the inputs reconstructible.
