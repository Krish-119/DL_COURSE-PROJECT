from pathlib import Path
import json
import shutil
p=Path('work/project')
out=p/'v3/results/asv5-four'
m=json.loads((out/'M2/metrics.json').read_text())
state=p/'M2_CURRENT_STATUS.json'
s=json.loads(state.read_text(encoding='utf-8-sig'))
s.update(status='Six epochs completed. Live upload detector enabled. MLAAD-tiny and ASVspoof 5 pilots evaluated.',live_threshold=0.0,calibrated=False,asv5_report='v3/results/asv5-four/RESULTS.md',asv5_macro_f1=m['binary']['macro_f1'])
state.write_text(json.dumps(s,indent=2)+'\n')
shutil.copyfile(out/'RESULTS.md','outputs/ASVspoof5-All-Models.md')
