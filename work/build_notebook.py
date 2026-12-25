import json
from pathlib import Path
from textwrap import dedent

cells = []


def cell(kind, text):
    value = {"cell_type": kind, "metadata": {}, "source": dedent(text).strip().splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    cells.append(value)


cell("markdown", """
    # Audio deepfake detection experiments

    Run the first two sections to reproduce the reports from saved per-trial scores and epoch logs. The last two sections are opt-in. The external replay needs CPU and dataset access. The matched clean/codec training needs a Colab GPU and your own ASVspoof 2019 LA audio.
    """)
cell("code", """
    from pathlib import Path
    from zipfile import ZipFile
    import os, sys

    root = Path.cwd()
    if not (root / 'detector').is_dir():
        bundle = Path('/content/Audio-Deepfake-Lab.zip')  # Upload the project bundle here first.
        with ZipFile(bundle) as archive:
            archive.extractall('/content/audio-lab')
        root = Path('/content/audio-lab')
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    """)
cell("markdown", """
    ## Training loss and checkpoint selection

    The three original scratch-trained models used the same saved training, selection and calibration partitions. Highlighted markers identify the selected epochs. Calibration and external test rows are absent from this selection chart.
    """)
cell("code", """
    import matplotlib.pyplot as plt
    import pandas as pd
    from IPython.display import display
    from v2.experiment_evidence import experiment_evidence

    runs = experiment_evidence(root)['training_runs']
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout='tight')
    for model, run in runs.items():
        frame = pd.DataFrame(run['epochs']).set_index('epoch')
        for axis, field in zip(axes, ('train_loss', 'dev_eer')):
            line, = axis.plot(frame.index, frame[field], 'o-', label=model)
            selected = run['best_epoch']
            axis.scatter(selected, frame.loc[selected, field], s=85, color=line.get_color())
            axis.set_xlabel('Epoch')
    axes[0].set_ylabel('Training weighted cross-entropy')
    axes[1].set_ylabel('Development EER (fraction)')
    axes[0].legend()
    plt.show()
    """)
cell("markdown", """
    ## MLAAD-tiny English pilot

    Spoof is the positive class. Higher raw margin indicates more evidence for spoof. Classification metrics use the predeclared zero-margin diagnostic. EER and the curves sweep the threshold. Prompt-paired results come from 128 separate trial IDs across 64 generator categories. The 50:50 class balance reflects the pilot design.
    """)
cell("code", """
    from hashlib import file_digest
    import json
    from IPython.display import Image
    from sklearn.metrics import classification_report
    from detector.evaluate import evaluate_scores

    report_dir = root / 'v3/results/mlaad-pilot'
    report = json.loads((report_dir / 'report.json').read_text())
    summary, reports = [], {}
    for model in report['modes']:
        path = report_dir / model / 'scores.csv'
        saved = json.loads(path.with_name('metrics.json').read_text())
        with path.open('rb') as stream:
            assert file_digest(stream, 'sha256').hexdigest() == saved['scores_sha256']
        trials = pd.read_csv(path)
        threshold = report['thresholds'][model]
        stats = evaluate_scores(trials.label.tolist(), trials.ai_margin.tolist(), fallback_threshold_ai_margin=threshold)
        classes = classification_report(trials.label == 0, trials.ai_margin >= threshold,
                   labels=[False, True], target_names=['Bona fide', 'Spoof'], zero_division=0, output_dict=True)
        reports[model] = pd.DataFrame(classes).T
        summary.append({'Model':model, 'EER':stats['eer'], 'Accuracy':stats['binary']['accuracy'],
                        'Balanced accuracy':stats['binary']['balanced_accuracy'],
                        **classes['macro avg']})
    display(pd.DataFrame(summary).set_index('Model').round(4))
    MODEL = 'M1'  # Change to B0, M1-3W, or M2 and rerun.
    display(reports[MODEL].round(4))
    for chart in ('roc_curve', 'pr_curve', 'confusion_matrix', 'score_distribution'):
        display(Image(filename=str(report_dir / MODEL / f'{chart}.png'), width=520))
    """)
cell("markdown", """
    ## Optional CPU replay of the external pilot

    Downloads the selected research audio from its publisher and scores into a fresh directory. The supplied manifest determines the exact IDs. The replay writes a fresh local freeze because PyTorch version and thread count are part of the scoring record. Latencies depend on the machine.
    """)
cell("code", """
    import subprocess

    REPLAY = False
    if REPLAY:
        scratch = root / 'local-replay'
        scratch.mkdir(exist_ok=True)
        run = lambda mod, *args: subprocess.run([sys.executable, '-m', mod, *map(str, args)], check=True)
        manifest = report_dir / 'mlaad-pilot.csv'
        common = ['--manifest', manifest, '--freeze', scratch / 'freeze.json', '--name', report['name'],
                  '--provenance', report['provenance'], '--device', 'cpu']
        run('v3.evaluate', 'freeze', *common)
        run('v3.mlaad_pilot', manifest, '--download-to', scratch / 'audio')
        run('v3.evaluate', 'score', *common, '--data', scratch / 'audio', '--out', scratch / 'report')
    """)
cell("markdown", """
    ## Optional matched scratch training

    Mount or extract the ASVspoof 2019 Logical Access release and set `LA_ROOT` to the parent of the train and dev folders. Choose a GPU runtime. Use a persistent output path if you need to resume across sessions. Both arms share M1, seed, manifests and training budget. The codec arm applies a G.711 μ-law 8 kHz channel to a deterministic half-hash assignment on training only. Selection and calibration stay clean.
    """)
cell("code", """
    TRAIN = False
    LA_ROOT = Path('/content/LA')
    TRAIN_OUTPUT = Path('/content/matched-m1')
    if TRAIN:
        subprocess.run([sys.executable, '-m', 'v3.training.smoke', '--out', '/content/m1-smoke.json'], check=True)
        subprocess.run([sys.executable, '-m', 'v3.training.run', '--data', str(LA_ROOT),
                        '--out', str(TRAIN_OUTPUT)], check=True)
        display(json.loads((TRAIN_OUTPUT / 'comparison.json').read_text()))
    """)

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                           "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
target = Path(__file__).parent / "project/notebooks/Deepfake-Experiments-Colab.ipynb"
target.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
