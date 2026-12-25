from markdown_it import MarkdownIt
from pathlib import Path
import json,html,zipfile
root=Path('../outputs/Notebook')
md=MarkdownIt('commonmark',{'html':False}).enable('table')
cells=json.loads(next(root.glob('*Executed.ipynb')).read_text())['cells']
def join(x): return ''.join(x)
body=[]
toc=[]
for i,c in enumerate(cells):
    src=join(c['source'])
    if c['cell_type']=='markdown':
        if src.startswith('## '):
            title=src.splitlines()[0][3:]
            toc.append(f'<a href="#s{i}">{html.escape(title)}</a>')
        body.append(f'<section id="s{i}">'+md.render(src)+'</section>')
    else:
        body.append('<details><summary>View Python code</summary><pre>'+html.escape(src)+'</pre></details>')
        for o in c['outputs']:
            data=o.get('data',{})
            if 'image/png' in data:body.append('<img alt="Notebook figure '+str(i)+'" src="data:image/png;base64,'+join(data['image/png'])+'">')
            elif 'text/html' in data:body.append('<div class="scroll">'+join(data['text/html'])+'</div>')
            elif 'text' in o:
                if o.get('name')=='stderr':print('warning',i,join(o['text'])[:130])
                body.append('<pre>'+html.escape(join(o['text']))+'</pre>')
            elif 'text/plain' in data:body.append('<pre>'+html.escape(join(data['text/plain']))+'</pre>')
page='''<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can we tell a human voice from generated speech?</title>
<style>
*{box-sizing:border-box}body{font:17px/1.6 system-ui;margin:0;background:#f5f7fb;color:#162e4a}main{margin:0 auto;max-width:1120px;padding:4% 5%;background:white}
h1{font-size:clamp(32px,5vw,58px);line-height:1.08;letter-spacing:-.045em;max-width:880px}h2{border-top:4px solid #007569;padding-top:25px;margin-top:75px;font-size:30px;line-height:1.25}h3{color:#006a60;margin-top:35px}
p,li{max-width:86ch}img{display:block;margin:25px auto;max-width:100%;height:auto}table{border-collapse:collapse;font-size:15px;width:100%;margin:14px 0}th,td{padding:8px 11px;border:1px solid #d7e1ec;vertical-align:top}thead{background:#183a59;color:white}tr:nth-child(even){background:#edf4f7}thead th{text-align:left}section,.scroll{overflow-x:auto}pre{font:14px/1.55 monospace;overflow:auto;padding:16px;background:#f0f5fa;border-left:3px solid #567192}summary{color:#325780;cursor:pointer;font-size:14px}nav{display:flex;flex-wrap:wrap;gap:6px;margin-top:22px}a{font-size:14px;color:#106859;text-decoration:none;background:#eef7f5;padding:6px 12px;border-radius:5px}a:hover{background:#d4ece4}
header{font-size:13px;letter-spacing:.11em;color:#166859;font-weight:700}details{margin:16px 0}audio{width:min(100%,540px)}@media print{nav,details{display:none}h2{break-before:page}img,table{break-inside:avoid}pre{white-space:pre-wrap}main{padding:0}}
</style><main><header>AUDIO FORENSICS LAB &nbsp; / &nbsp; SAVED NOTEBOOK OUTPUTS</header><p>Read this copy offline. For new predictions and downloads use the accompanying Colab notebook.</p><nav>'''+''.join(toc)+'</nav>'+''.join(body)+'</main></html>'
(root/'Open_First.html').write_text(page,encoding='utf8')
print(len(cells),page.count('<img'),page.count('<audio'))
(root/'START_HERE.txt').write_text("""Audio deepfake detection | Lab guide

1. Extract the outer Audio_Deepfake_Lab.zip once. Leave Lab_Data.zip zipped.
2. To study without running anything, open Open_First.html in Chrome.
3. For Google Colab, visit https://colab.research.google.com and choose File > Upload notebook.
   Select Audio_Deepfake_Detection_Complete_Research_Notebook.ipynb.
   Choose Runtime > Run all. When prompted select Lab_Data.zip.
4. In section 1, select Upload and rerun the cell for live predictions.
   The first example is a genuine recording that all three models misclassify.
   Use this to discuss false positives. To refresh the charts run from section 1 to the end.
5. For your own labelled group, enable evaluate_uploads in section 9.1.
   Choose human_01.wav, generated_01.wav etc. Use accurate labels and both classes.
6. In section 10, enable download_report to download your results.
   Example_Report.zip is an example from the default run.
   The Executed notebook includes all example answers. The plain notebook starts clean.

Local Jupyter option
Keep Lab_Data.zip alongside the notebook in your working directory.
Use a fresh Python environment with Jupyter, CPU PyTorch, numpy, scipy, pandas,
scikit-learn, matplotlib, soundfile and praat-parselmouth. Run the notebook with
that kernel. Edit form variables directly outside Colab. Local uploads take paths
separated by |. The report cell prints the temporary report location.

Scope
No training or changes to the demo are needed. Lab_Data.zip contains 128 ASVspoof 5
pilot clips plus code, model weights, original scores and training records.
The full training corpus is not part of this notebook. Respect source dataset terms
before redistributing any recordings, including those embedded in the saved example.
Only upload files to Colab if you have permission to process them there.
""",encoding='utf8')
with zipfile.ZipFile(root.parent/'Audio_Deepfake_Lab.zip','w',8) as z:
    for f in root.iterdir():
        if f.is_file(): z.write(f,'Audio_Deepfake_Lab/'+f.name)
with zipfile.ZipFile(root.parent/'Audio_Deepfake_Lab.zip') as z:
    assert z.testzip() is None
    print(z.namelist())
