"""Request-local lexical biasing for Cohere Nano, using its original MLX weights."""
import json
import re
import os
import math
import numpy as np
import mlx.core as mx

MAX_HINTS = 96
MAX_CONTEXT = 8192
LABEL = re.compile(r"^(?:names|proper nouns|hotwords|keywords|vocabulary|context|characters|locations|people|places|terms)(?:\s+(?:nearby|in the scene|and places))?\s*:\s*", re.I)
WORD = r"[^\W\d_]+(?:[-'’][^\W\d_]+)*"
STOP = set("The A An I We You He She They It This That These Those Please Here There Context Names Characters Locations Nearby Transcribe Audio Speech Following English Dialogue Speaker Player NPC NPCs".casefold().split())

def parse_hints(*values):
    out = {}
    for value in values:
        if not value:
            continue
        value = str(value)[:MAX_CONTEXT].strip()
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            decoded = None
        if isinstance(decoded, dict):
            decoded = [s for key in ("names","hotwords","keywords","context","vocabulary","characters","locations") for s in (decoded.get(key,[]) if isinstance(decoded.get(key),list) else [decoded.get(key,"")])]
        if isinstance(decoded,list):
            items = [x for x in decoded if isinstance(x,str)]
        else:
            items = []
            for line in re.split(r"[\n;]+",value):
                line = line.strip()
                explicit = bool(LABEL.match(line))
                line = LABEL.sub("",line)
                for part in re.split(r"[,|]+",line):
                    part = part.strip(" \t-•\"'")
                    if not part:
                        continue
                    if re.fullmatch(WORD+r"(?:\s+"+WORD+r"){0,3}",part) and (explicit or "," in line or len(part.split()) == 1 or all(w[0].isupper() for w in part.split())):
                        items.append(part)
                    else:
                        # Free prose: only capitalized lexical candidates, never instructions.
                        items.extend(re.findall(r"\b[A-Z][a-zÀ-ÖØ-öø-ÿ]+(?:[-'’][A-Za-z]+)*(?:\s+[A-Z][a-zÀ-ÖØ-öø-ÿ]+(?:[-'’][A-Za-z]+)*){0,2}\b",part))
        for item in items:
            item = item.strip(" \t.!?;:\"")
            words = item.split()
            while words and words[0].casefold() in STOP: words.pop(0)
            item = " ".join(words)
            if len(item)<3 or len(item)>80 or len(words)>5 or not re.fullmatch(WORD+r"(?:\s+"+WORD+r"){0,4}",item):
                continue
            out.setdefault(item.casefold(),item)
            if len(out)>=MAX_HINTS:
                return tuple(out.values())
    return tuple(out.values())

_boundary_cache = None
def boundary_ids(tokenizer,eos):
    global _boundary_cache
    if _boundary_cache is not None and _boundary_cache[0] is tokenizer and _boundary_cache[1]==eos:
        return _boundary_cache[2]
    result = np.array(sorted({eos} | {i for t,i in tokenizer.get_vocab().items() if t.startswith("▁") or (t and all(c in ".,!?;:…()[]\"“”" for c in t))}),dtype=np.int32)
    _boundary_cache=(tokenizer,eos,result)
    return result

class PhraseBias:
    """Potential shaping: unfinished prefixes refunded; terminal bonus requires a boundary."""
    def __init__(self, tokenizer, hints, eos, strength=10., start_gap=9., profile="legacy", training_counts=None, precision=False, fusion=False, adaptive=False):
        self.hints = tuple(hints)
        self.precision = precision
        self.fusion = fusion
        self.known_terms = frozenset(k for k,v in (training_counts or {}).items() if v>0)
        self.edges = {}
        self.potential = {}
        self.terminal = {}
        self.strength = strength
        self.start_gap = start_gap
        self.eos = eos
        self.profile = profile
        self.boundary = boundary_ids(tokenizer,eos)
        for name in self.hints:
            frac = min(1.,math.log1p((training_counts or {}).get(name.casefold(),0))/math.log(33)) if adaptive else 0.
            name_strength = 12 - 7*frac if adaptive else strength
            multi = len(name.split()) > 1
            for spelling in {name,name.lower(),name[:1].upper()+name[1:]}:
                ids=tuple(tokenizer.encode(spelling,add_special_tokens=False).ids)
                if not ids or len(ids)>24 or not (tokenizer.id_to_token(ids[0]) or "").startswith("▁"):
                    continue
                n=len(ids)
                phrase_strength=min(name_strength,10.) if multi else name_strength
                ramp, exponent=.5,1.
                if profile == "focused":
                    # More lookahead for paths that would otherwise be pruned early.
                    # A completed phrase still earns only its terminal reward.
                    ramp,exponent=.85,.5
                    if not multi:
                        phrase_strength += 2*max(0,min(2,n-3))
                elif profile == "crowded":
                    # Dense vocabulary: protect common/short confusables and
                    # reserve stronger lookahead for highly fragmented spellings.
                    if not multi:
                        if n>=5:
                            phrase_strength=name_strength+4+2*min(2,max(0,n-5))
                            ramp,exponent=.85,.5
                        else:
                            phrase_strength=max(0.,name_strength-2)
                if adaptive and not multi and phrase_strength >= name_strength:
                    phrase_strength = name_strength + (phrase_strength-name_strength)*(1-.65*frac)
                for j, token in enumerate(ids):
                    p=ids[:j]; q=ids[:j+1]
                    reward=phrase_strength if j+1==n else phrase_strength*ramp*((j+1)/n)**exponent
                    if adaptive and j+1!=n:
                        reward=min(phrase_strength*.98,reward)
                    self.potential[q]=max(reward,self.potential.get(q,0.))
                    self.edges.setdefault(p,set()).add(token)
                self.terminal[ids]=max(phrase_strength,self.terminal.get(ids,0.))
        self.lengths=sorted({len(p) for p in self.potential},reverse=True)
    def adjust(self, active, scores):
        old=max((self.potential[p] for p in active),default=0.)
        pending=max((self.terminal.get(p,0.) for p in active),default=0.)
        best=float(scores.max())
        roots={t for t in self.edges.get((),()) if scores[t]>=best-self.start_gap}
        choices={}
        for p in [()]+list(active):
            for t in self.edges.get(p,()):
                if not p and t not in roots: continue
                choices[t]=max(choices.get(t,0.),self.potential[p+(t,)])
        scores-=old
        if pending:
            scores[self.boundary]+=pending
        for t,v in choices.items():
            scores[t]+=v
        return roots
    def advance(self, active, token, roots):
        result={p+(token,) for p in active if token in self.edges.get(p,())}
        if token in roots:
            result.add((token,))
        return result
    def unfinished(self,active):
        return max((self.potential[p] for p in active),default=0.)

def decode_context(model, prompt, memory, valid, budget, bias, beams=4):
    """Batched MLX beam search with parent-indexed KV and cross-attention caches."""
    eos=model.config.eos_token_id
    cache=model.make_cache()
    ids=mx.array([prompt])
    rows=[[]]; states=[set()]; totals=np.zeros(1,dtype=np.float32); finished=[]
    for step in range(budget):
        logits=model.decode(ids,memory,valid,cache)[:,-1,:].astype(mx.float32)
        scores=np.array(logits-mx.logsumexp(logits,axis=-1,keepdims=True))
        roots=[bias.adjust(active,scores[i]) for i,active in enumerate(states)]
        scores+=totals[:,None]
        flat=scores.ravel(); k=min(len(flat),2*beams)
        top=np.argpartition(flat,-k)[-k:]
        top=top[np.argsort(flat[top])[::-1]]
        parents=[]; tokens=[]; next_rows=[]; next_scores=[]; next_states=[]
        for rank,idx in enumerate(top):
            parent,token=divmod(int(idx),scores.shape[1]); score=float(flat[idx])
            if token==eos:
                if rank<beams:
                    finished.append((score/max(1,len(rows[parent])+1),rows[parent]))
                continue
            if len(next_rows)<beams:
                parents.append(parent); tokens.append(token)
                next_rows.append(rows[parent]+[token]); next_scores.append(score)
                next_states.append(bias.advance(states[parent],token,roots[parent]))
        finished=sorted(finished,key=lambda x:x[0],reverse=True)[:beams]
        if not next_rows: break
        rows=next_rows; states=next_states; totals=np.asarray(next_scores,dtype=np.float32)
        if len(finished)>=beams and finished[0][0]>=max(totals)/(step+1):
            return finished[0][1]
        parent_idx=mx.array(parents,dtype=mx.int32)
        for state in cache:
            kv=state["self"]
            kv.keys=mx.take(kv.keys,parent_idx,axis=0)
            kv.values=mx.take(kv.values,parent_idx,axis=0)
            if state["cross"] is not None:
                state["cross"]=tuple(mx.take(x,parent_idx,axis=0) for x in state["cross"])
        memory=mx.take(memory,parent_idx,axis=0)
        valid=mx.take(valid,parent_idx,axis=0)
        ids=mx.array(tokens)[:,None]
    if finished: return finished[0][1]
    return max(zip(rows,totals,states),key=lambda rs:(rs[1]-bias.unfinished(rs[2]))/max(1,len(rs[0])))[0]

def context_profile(hints, setting=None):
    """Select a request-local bias policy; no reference text or name exceptions."""
    setting=setting or os.getenv("COHERE_CONTEXT_PROFILE","auto").lower()
    if setting in {"legacy","focused","crowded"}:
        return setting
    # 16/26 term benchmarks support focused; use crowded for larger lists.
    return "focused" if len({h.casefold() for h in hints})<=32 else "crowded"

def looks_repetitive(tokens):
    """Catch runaway decoder cycles rather than ordinary one-off repetitions."""
    # Match 5 identical cycles of up to 12 tokens. Ignore short ordinary repeats.
    for width in range(1,min(12,len(tokens)//5)+1):
        window=width*5
        for end in range(window,len(tokens)+1):
            part=tokens[end-width:end]
            if len(set(part))==1 and width>1:
                continue
            if tokens[end-window:end]==part*5:
                return True
    return False

def decode_greedy(model,prompt,memory,valid,budget):
    cache=model.make_cache()
    ids=mx.array([prompt])
    tokens=[]
    for _ in range(budget):
        nxt=mx.argmax(model.decode(ids,memory,valid,cache)[:,-1],axis=-1)
        token=int(nxt.item())
        if token==model.config.eos_token_id:break
        tokens.append(token);ids=nxt[:,None]
    return tokens

def safe_decode_context(model,prompt,memory,valid,budget,bias,beams,duration):
    if bias.profile=="legacy":
        return decode_context(model,prompt,memory,valid,budget,bias,beams)
    # At least 32 tokens, generous speech rate ceiling. No context-induced
    # 1024-token loops on short utterances; reuse encoder on the rare fallback.
    safe_budget=min(budget,max(32,math.ceil(duration*25)+16))
    tokens=decode_context(model,prompt,memory,valid,safe_budget,bias,beams)
    if looks_repetitive(tokens) or (safe_budget<budget and len(tokens)>=safe_budget):
        return decode_greedy(model,prompt,memory,valid,budget)
    if bias.precision:
        from .precision import verify
        return verify(model,prompt,memory,valid,safe_budget,tokens,bias.hints,
                      known_terms=bias.known_terms,fusion=bias.fusion)
    return tokens

def generate(model, audio, *, hints=(), preset=None, training_counts=None, **kwargs):
    from .presets import configuration
    p, enabled, strength, gap, profile, counts = configuration(preset, training_counts)
    if not hints or not enabled:
        return model.generate(audio,**kwargs)
    # Span verification and the frequency calibration have only been tested in English.
    if (p.precision or p.adaptive) and kwargs.get("language","en") != "en":
        raise ValueError("Precision and adaptive presets require language='en'")
    beams=max(2,min(8,int(os.getenv("COHERE_CONTEXT_BEAMS","4"))))
    bias=PhraseBias(model._tokenizer,hints,model.config.eos_token_id,strength,gap,
                    context_profile(hints,profile), training_counts=counts,
                    precision=p.precision, fusion=p.fusion, adaptive=p.adaptive)
    if not bias.edges: return model.generate(audio,**kwargs)
    from .generation import generate_context
    return generate_context(model,audio,bias=bias,beams=beams,**kwargs)
