"""Experimental contrastive span acceptance for a domain-adapted Cohere decoder.

Contextual search proposes edits; the same encoder memory and unmodified decoder
log probabilities provide evidence for acceptance. No extra model or API.
Opt-in only. Calibration is specific to the Skyrim epoch-1 adapter and +8 bias.
"""
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
import re
import shutil
import subprocess

WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)

def words(text):
    return list(WORD_RE.finditer(text))

def lex(text):
    return [m.group().lower() for m in words(text)]

@lru_cache(maxsize=1024)
def pattern(h):
    return re.compile(r"(?<!\w)"+re.escape(h)+r"(?!\w)",re.I)

def count(text,h):
    return sum(1 for _ in pattern(h).finditer(text))

def hintset(text,hints):
    return {h for h in hints if count(text,h)}

def overlap_hints(text, i, j, hints):
    """Recognize phrases crossing an edit boundary, including hyphenated names."""
    w=words(text)
    start=w[i].start() if i<len(w) else len(text)
    end=w[j-1].end() if j>i else start
    return {h for h in hints for m in pattern(h).finditer(text)
            if (m.start()<end and m.end()>start)
            or (i==j and m.start()<start<m.end())}

def sim(a,b):
    # Levenshtein similarity, not a subsequence ratio.
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):
            nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+(x!=y)))
        row=nxt
    return 1-row[-1]/max(len(a),len(b),1)

@lru_cache(maxsize=16384)
def phone(text):
    executable=shutil.which("espeak-ng") or ("/opt/homebrew/bin/espeak-ng" if Path("/opt/homebrew/bin/espeak-ng").is_file() else None)
    if not executable or not text:
        return ""
    try:
        result=subprocess.run([executable,"-q","--ipa=1","-v","en-us",text],capture_output=True,text=True,check=True,timeout=1)
        return "".join(c for c in result.stdout if c.isalpha() and c not in "ˈˌ")
    except (OSError,subprocess.SubprocessError):
        return ""

def phone_sim(a,b):
    x,y=phone(a),phone(b)
    return sim(x,y) if x and y else 0.

def token_lps(model,prompt,memory,valid,tokens):
    import mlx.core as mx
    import numpy as np
    seq=tokens+[model.config.eos_token_id]
    ids=mx.array([prompt+tokens]);cache=model.make_cache()
    logits=model.decode(ids,memory,valid,cache)[0,len(prompt)-1:len(prompt)-1+len(seq)].astype(mx.float32)
    lp=mx.take_along_axis(logits,mx.array(seq)[:,None],axis=1)[:,0]-mx.logsumexp(logits,axis=1)
    return np.array(lp,dtype=float)

def region(text,tokenizer,tokens,lp,i,j):
    if i==j:return []
    ws=words(text)
    start,end=ws[i].start(),ws[j-1].end()
    offsets=[0]+[len(tokenizer.decode(tokens[:q],skip_special_tokens=True)) for q in range(1,len(tokens)+1)]
    raw=tokenizer.decode(tokens,skip_special_tokens=True)
    shift=len(raw)-len(raw.lstrip())
    return [float(lp[q]) for q in range(len(tokens)) if offsets[q]<end+shift and offsets[q+1]>start+shift]

def features(a,b,tokenizer,ta,tb,la,lb,hints,known_terms):
    al,bl=lex(a),lex(b)
    out=[]
    for op,i,j,k,l in SequenceMatcher(None,al,bl,autojunk=False).get_opcodes():
        if op=="equal":continue
        x,y=" ".join(al[i:j])," ".join(bl[k:l])
        old=overlap_hints(a,i,j,hints)
        new=overlap_hints(b,k,l,hints)
        added=new-old
        removed=old-new
        aa=region(a,tokenizer,ta,la,i,j) if added else []
        bb=region(b,tokenizer,tb,lb,k,l) if added else []
        out.append(dict(i=i,j=j,k=k,l=l,a=al[i:j],b=bl[k:l],al=aa,bl=bb,
            add=sorted(added),remove=sorted(removed),loss=sum(aa)-sum(bb),
            sim=sim(x.replace(" ",""),y.replace(" ","")),
            phon=phone_sim(x,y) if added else 0.,
            known=bool(added) and all(h.casefold() in known_terms for h in added),
            repeat=any(count(b,h)>max(1,count(a,h)) for h in added),
            repeat_n=max([count(b[words(b)[k].start():words(b)[l-1].end()],h) for h in added if k<l]+[0]),
            extension=bool(x and len(x.split())==len(y.split())==1 and y.startswith(x) and len(y)>len(x))))
    return out

def unsupported_fusion(f):
    """Reject a strongly disfavored join of separately supported spoken words.

    Never applies to one-word name spelling alternatives. Scores are unmodified
    decoder log probabilities, not pure acoustic likelihoods. Calibrated only
    for the Skyrim adapter; this is a narrow optional structural guard.
    """
    return (bool(f["add"]) and not f["remove"] and len(f["a"]) >= 2
            and len(f["b"]) == 1 and "".join(f["a"]) == f["b"][0]
            and bool(f["al"]) and bool(f["bl"])
            and sum(f["al"]) >= -1.0 and f["loss"] >= 3.0)


def reject_edit(f, fusion=True):
    """Conservative limits in nats; distinct from contextual beam rewards."""
    if f["remove"]:
        return True
    if fusion and unsupported_fusion(f):
        return True
    if not f["add"]:
        return False
    x,y=" ".join(f["a"])," ".join(f["b"])
    loss=f["loss"];s=max(f["sim"],f["phon"])
    limit=.8 if f["known"] else 12.
    if s>=.6 and (f["sim"]>=.75 or f["phon"]>=.6):
        limit=max(limit,5.5 if f["known"] else 12.)
    if f["known"] and s>=.78 and len(y.replace(" ",""))>=6:
        limit=max(limit,12.)
    if sum(f["al"]) < -1.5:
        limit=max(limit,7.)
    if f["extension"] and not f["known"] and sum(f["al"])>-.8:
        limit=min(limit,2.5)
    if f["repeat"]:
        limit=min(limit,4.5)
    return loss>limit or (s<.3 and loss>1.4) or (not x and loss>1.) or f["repeat_n"]>1

def reconcile(a,b,edits, fusion=True):
    wa,wb=words(a),words(b);changes=[]
    for f in edits:
        if not reject_edit(f, fusion=fusion):continue
        i,j,k,l=[f[z] for z in ("i","j","k","l")]
        if k<l:start,end=wb[k].start(),wb[l-1].end()
        else:start=end=wb[k].start() if k<len(wb) else len(b)
        replacement=a[wa[i].start():wa[j-1].end()] if i<j else ""
        if k==l and replacement:replacement+=" "
        if i==j and k<l:
            while start>0 and b[start-1].isspace():start-=1
        changes.append((start,end,replacement))
    if not changes:return b
    for start,end,replacement in reversed(changes):
        b=b[:start]+replacement+b[end:]
    return re.sub(r" +([,.!?;:])",r"\1",re.sub(r" {2,}"," ",b)).strip()

def verify(model,prompt,memory,valid,budget,biased,hints,known_terms=frozenset(),fusion=True):
    from .decoder import decode_greedy
    tok=model._tokenizer
    plain=decode_greedy(model,prompt,memory,valid,budget)
    a,b=[tok.decode(t,skip_special_tokens=True).strip() for t in (plain,biased)]
    if lex(a)==lex(b):return biased
    # Most requests do not need teacher-forced rescoring.
    if not hintset(a,hints) and not hintset(b,hints):return biased
    # Only score actual lexical edits involving contextual terms.
    changed=False
    for op,i,j,k,l in SequenceMatcher(None,lex(a),lex(b),autojunk=False).get_opcodes():
        if op!="equal" and overlap_hints(a,i,j,hints)!=overlap_hints(b,k,l,hints):
            changed=True
            break
    if not changed:return biased
    la,lb=token_lps(model,prompt,memory,valid,plain),token_lps(model,prompt,memory,valid,biased)
    fs=features(a,b,tok,plain,biased,la,lb,hints,known_terms)
    text=reconcile(a,b,fs,fusion=fusion)
    if text==b:return biased
    if text==a:return plain
    result=tok.encode(text,add_special_tokens=False).ids
    # Never introduce special tokens or a new lexical interpretation when re-encoding.
    if len(result)>budget or lex(tok.decode(result,skip_special_tokens=True))!=lex(text):
        return plain
    return result
