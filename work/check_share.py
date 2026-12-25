import csv, json, hashlib, io, zipfile, tempfile, sys, os
from pathlib import Path
root = Path("../../outputs")
with tempfile.TemporaryDirectory() as tmp:
    with zipfile.ZipFile(root / "Audio-Deepfake-Lab-Share.zip") as z:
        assert not z.testzip()
        z.extractall(tmp)
    project = Path(tmp)/"Audio-Deepfake-Lab"
    sys.path.insert(0,str(project))
    os.chdir(project)
    from v2.server import Demo,ROOT
    assert ROOT == project
    demo = Demo()
    assert len(demo.models)==3
    data=demo.benchmarks()
    report=next(x for x in data['experiments']['external_runs'] if x['id']=='asv5-four')
    assert len(report['models'])==6
    assert len(report['comparison_curves'])==6
    assert len(data['experiments']['training_runs']['M2']['epochs'])==6
    for mode,m in report['models'].items():
        rows=list(csv.DictReader((project/'v3/results/asv5-four'/mode/'scores.csv').open()))
        assert len(rows)==128
        tp,tn,fp,fn=[sum((r['label']=='0')==label and (float(r['ai_margin'])>=0)==pred for r in rows) for label,pred in [(1,1),(0,0),(0,1),(1,0)]]
        b=m['binary']
        assert [tp,tn,fp,fn]==[b[k] for k in ['tp','tn','fp','fn']]
        assert abs(b['macro_f1']-(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)))<1e-8
        assert len(report['graphs'][mode])>=4
    result=demo.analyze((project/'demo-audio/AI-Voice-Ravi.wav').read_bytes(),'Ravi.wav')
    assert result['predictions'][2]['status']=='ready'
    print('Extracted package verified, all counts and F1 reproduced. M2:',result['predictions'][2]['label'])
    os.chdir(tmp)
