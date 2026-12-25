# ASVspoof 5 comparison

Track 1 evaluation subset with 64 human and 64 synthetic clips from 64 speaker groups. Clean and Codec use saved scores from the same audio. Timing comes from separate runs.

All six modes predict AI when the raw score is zero or higher. Precision, recall and F1 average the two classes equally. EER uses the full score range. The original calibrated Clean and Codec study is separate.

|Model|Precision|Recall|F1|EER|Human flagged / 64|AI missed / 64|
|---|---:|---:|---:|---:|---:|---:|
|B0|66.47%|59.38%|54.47%|32.81%|47|5|
|M1|70.51%|62.50%|58.44%|25.00%|44|4|
|M1-3W|71.36%|61.72%|56.85%|29.69%|46|3|
|M2|66.99%|57.03%|49.65%|28.13%|52|3|
|M1-Clean|64.81%|57.81%|52.16%|31.25%|49|5|
|M1-Codec|68.65%|58.59%|52.14%|26.56%|50|3|

The sample was previously used in the Clean and Codec study. It is separate from training. These results do not establish performance on arbitrary new recordings.

The four newly scored modes are in report.json. The combined view in combined.json also includes archived Clean and Codec margins evaluated at zero via v3.combine_asv5. Their per-window offsets were unavailable. See each model folder for curves and trial scores.
