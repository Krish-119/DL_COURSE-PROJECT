exec(open('edit_m2.py', encoding='utf-8-sig').read().split('patch("detector')[0])
patch("project/v2/server.py",('metadata_file = folder / "report.json"', '''metadata_file = folder / "report.json"
        if key == "asv5-four" and (folder / "combined.json").is_file():
            metadata_file = folder / "combined.json"'''))
patch("project/v2/web/experiments.js",("All four modes use the same zero cutoff here.","All six modes use the same zero cutoff here."),('  const choices = dataset.training || dataset.id === "external-pilot" ? Object.keys(dataset.models ?? {}) : models;', '  const choices = Object.keys(dataset.models ?? {});'))
patch("project/START-V3.md",("Open **Experiments** for the clean-versus-codec", """Open **Audio Analysis** and upload a WAV, FLAC or compatible MP3. B0, M1 and M2 each give a decision. M2 uses its epoch 6 checkpoint and a fixed raw score cutoff of zero. It has no calibrated probability. Insufficient active signal gives an uncertain result. Demo Mode leads with B0 and shows all three under Technical details.

**Experiments** opens the [ASVspoof 5 comparison](v3/results/asv5-four/RESULTS.md) with M2 selected. Choose a model to see the confusion matrix, class metrics, ROC and precision-recall curves. Scroll down for training loss and development EER. All six modes use the same zero cutoff for this comparison. Live B0 and M1 use calibration and can give different decisions.

Use the dataset menu for the clean-versus-codec"""))
patch("build_share_bundle.py",("- [Final ASVspoof 5 report]", """- [ASVspoof 5 model comparison](v3/results/asv5-four/RESULTS.md) shows all six modes at a common cutoff. Open Audio Analysis for live B0, M1 and M2 predictions.
- [Calibrated ASVspoof 5 report]"""),("The screenshot in `docs/` shows that pilot in the dashboard.", "The screenshot in `docs/` shows the ASVspoof 5 comparison."),("MLAAD-Experiments.png","ASVspoof5-Experiments.png"))
