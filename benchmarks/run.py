"""Recreate the synthetic evaluation; optionally download public human controls."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
import urllib.request
import numpy as np
from mlx_audio.stt import load
from cohere_context import generate
from cohere_context.server import configure_encoder, configure_alignment

D = Path(__file__).resolve().parent

def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())

def contains(text, term):
    return bool(term) and ' '+' '.join(words(term))+' ' in ' '+' '.join(words(text))+' '

def edit(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+(x!=y)))
        row = nxt
    return row[-1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='mlx-community/cohere-transcribe-2.0-nano-8bit')
    parser.add_argument('--human-controls', action='store_true')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    data = json.loads((D/'cases.json').read_text())
    rows = data['rows']
    if args.human_controls:
        url = 'https://datasets-server.huggingface.co/first-rows?dataset=openslr%2Flibrispeech_asr&config=clean&split=test'
        with urllib.request.urlopen(url, timeout=30) as response:
            human = json.load(response)['rows'][:8]
        for i, item in enumerate(human):
            row = item['row']
            rows.append(dict(dataset='holdout', voice='human', target='', ref=row['text'], file=f'real-{i}.wav', url=row['audio'][0]['src']))
    if args.limit:
        rows = rows[:args.limit]
    for row in rows:
        path = D/'audio'/row['dataset']/row['file']
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            if row['voice']=='human':
                with urllib.request.urlopen(row['url'], timeout=30) as r:
                    path.write_bytes(r.read())
            else:
                subprocess.run(['say','-v',row['voice'],'-r','180','-o',str(path),row['ref']],check=True)
        row['path'] = str(path)
    configure_encoder()
    configure_alignment()
    model = load(args.model)
    os.environ['COHERE_CONTEXT_PRESET'] = 'recall'
    os.environ.pop('COHERE_CONTEXT_TRAINING_COUNTS', None)
    os.environ['COHERE_CONTEXT_ENABLED'] = '1'
    os.environ['COHERE_CONTEXT_BIAS'] = '16'
    os.environ['COHERE_CONTEXT_BEAMS'] = '4'
    os.environ['COHERE_CONTEXT_START_GAP'] = '9'
    def infer(row, mode):
        os.environ['COHERE_CONTEXT_PROFILE'] = 'legacy' if mode=='legacy' else 'auto'
        start = time.perf_counter()
        out = generate(model,row['path'],hints=() if mode=='stock' else data['hints'][row['dataset']],language='en',transcript_mode='clean')
        return out.text,(time.perf_counter()-start)*1000
    modes=['stock','legacy','auto']
    for mode in modes:
        infer(rows[0],mode)
    results=[]
    for i,row in enumerate(rows):
        for mode in modes[i%3:]+modes[:i%3]:
            hyp,ms=infer(row,mode)
            results.append(dict({k:v for k,v in row.items() if k not in ('url','path')},mode=mode,hyp=hyp,ms=ms))
        if (i+1)%10==0: print('processed',i+1,'/',len(rows),flush=True)
    for group in ('original','fresh','all'):
        for mode in modes:
            subset=[r for r in results if r['mode']==mode and (group=='all' or (r['dataset']=='fresh')==(group=='fresh'))]
            if not subset:continue
            pos=[r for r in subset if r['target']]
            print(group,mode,dict(n=len(subset),hits=sum(contains(r['hyp'],r['target']) for r in pos),targets=len(pos),
              wer=100*sum(edit(words(r['ref']),words(r['hyp'])) for r in subset)/sum(len(words(r['ref'])) for r in subset),
              false=sum(any(contains(r['hyp'],h) and not contains(r['ref'],h) for h in data['hints'][r['dataset']]) for r in subset),
              p50=statistics.median(r['ms'] for r in subset),p95=float(np.percentile([r['ms'] for r in subset],95))),flush=True)
    (D/'results.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    main()
