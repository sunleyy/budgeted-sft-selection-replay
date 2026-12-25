"""B6 unified training and evaluation engine."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,time,random,math,statistics,sys
from collections import defaultdict
import numpy as np
import torch,transformers,peft
from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from protocol import ROOT,MODEL,REV,STAGES,SEEDS,Path,read,save,load,digest,select,prompt,encode
from scoring import score,adjudicate
from sampler import outcome
from protocol import STEPS,LR,BOUNDARIES,BRANCH_STEP,GROUPS,N
from importlib.metadata import version

def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()
def peak():
    return torch.cuda.max_memory_allocated()/2**30 if torch.cuda.is_available() else 0
def reset():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
def store(path,obj):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,path)
def restore(path):
    return torch.load(path,map_location='cpu',weights_only=True)
def lock(path,obj):
    if path.exists() and read(path)!=obj:
        raise ValueError(f'Configuration changed. Use the original settings or a fresh output directory: {path}')
    save(path,obj)
def init_adapter(model):
    cfg=LoraConfig(r=8,lora_alpha=16,lora_dropout=0,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM')
    model=get_peft_model(model,cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return model

@torch.inference_mode()
def generate(model,tok,rows,limit,sample=False):
    model.eval()
    inputs=tok([prompt(tok,r) for r in rows],return_tensors='pt',padding=True,
               add_special_tokens=False).to(model.device)
    opts=dict(temperature=0.7,top_p=0.95,top_k=0) if sample else dict(temperature=None,top_p=None,top_k=None)
    start=clock()
    ids=model.generate(**inputs,max_new_tokens=limit,do_sample=sample,pad_token_id=tok.eos_token_id,
                       use_cache=True,**opts)[:,inputs.input_ids.shape[1]:]
    elapsed=clock()-start
    stop=model.generation_config.eos_token_id
    stop=set(stop if isinstance(stop,list) else [stop])
    records=[]
    for row,y in zip(rows,ids.tolist()):
        last=next((i for i,v in enumerate(y) if v in stop),None)
        y=y if last is None else y[:last+1]
        text=tok.decode(y,skip_special_tokens=True)
        gold,pred,ok,valid=adjudicate(row['solution'],text)
        prefix=tok.decode(y[:512],skip_special_tokens=True)
        _,p512,c512=score(row['solution'],prefix) if len(y)>512 else (gold,pred,ok)
        records.append(dict(pred512=p512,correct512=c512,cut512=(last is None or last>=512) and len(y)>=512,id=row['id'],subject=row['type'],level=row['level'],reference_answer=gold,
          predicted_answer=pred,parse_valid=valid,output=text,correct=ok,truncated=last is None and len(y)>=limit,
          generated_tokens=len(y),amortized_seconds=elapsed/len(rows)))
    for r in records:r['outcome']=outcome(r)
    return records

def safe_generate(model,tok,rows,limit,sample=False):
    try:return generate(model,tok,rows,limit,sample)
    except torch.cuda.OutOfMemoryError:
        if len(rows)==1:raise
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    h=len(rows)//2
    print('OOM split',len(rows),flush=True)
    return safe_generate(model,tok,rows[:h],limit,sample)+safe_generate(model,tok,rows[h:],limit,sample)

@torch.inference_mode()
def monitor(model,tok,panel,batch,limit):
    model.eval()
    records=[]
    for i in range(0,len(panel),batch):
        records+=safe_generate(model,tok,panel[i:i+batch],limit)
    for row,record in zip(panel,records):
        x,y=encode(tok,row)
        start=y.index(next(v for v in y if v!=-100))
        logits=model(input_ids=torch.tensor([x[:-1]],device=model.device),use_cache=False).logits[0]
        total=0.
        for chunk in logits[start-1:].split(32):
            lp=chunk.float().log_softmax(-1)
            total+=float(-(lp.exp()*lp).sum())
        record['entropy_nats']=total/(len(x)-start)
    assert len(records)==70
    per_form=[statistics.mean(int(r['correct']) for r in q) for q in (records[:35],records[35:])]
    return dict(form_accuracy=per_form,dev_accuracy=statistics.mean(int(r['correct']) for r in records),
                entropy=statistics.mean(r['entropy_nats'] for r in records),
                length=statistics.mean(r['generated_tokens'] for r in records),records=records)

def install(model,state):
    if set(get_peft_model_state_dict(model))!=set(state):raise ValueError("adapter keys")
    assert not set_peft_model_state_dict(model,state).unexpected_keys
    assert all(torch.equal(v.detach().cpu(),state[k]) for k,v in get_peft_model_state_dict(model).items())

from policies import choose,CFG
def train(model,tok,lookup,pool,panel,out,batch,limit,method,seed):
    rows=[None]*sum(STAGES)
    chosen=[]
    policy=[]
    selection_seconds=0.
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=LR,weight_decay=.01)
    fp16=model.dtype==torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=fp16,init_scale=1024)
    statefile=out/'resume.pt'
    log,probes=[],[]
    if statefile.exists():
        state=restore(statefile)
        install(model,state['adapter'])
        optimizer.load_state_dict(state['opt'])
        scaler.load_state_dict(state['scaler'])
        log,probes=state['log'],state['probes']
        selection_seconds=state['selection']
        chosen,policy=state['chosen'],state['policy']
        rows[:len(chosen)]=[lookup[x['id']] for x in chosen]
        torch.set_rng_state(state['rng'])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(state['cuda'])
        save(out/'policy.json',policy)
        save(out/'selection.json',chosen)
        save(out/'steps.json',log)
        save(out/'monitor.json',probes)
        print('Resuming at',len(log),flush=True)
    def checkpoint():
        store(statefile,dict(adapter=get_peft_model_state_dict(model),opt=optimizer.state_dict(),
          scaler=scaler.state_dict(),log=log,probes=probes,selection=selection_seconds,chosen=chosen,policy=policy,rng=torch.get_rng_state(),
          cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None))
        save(out/'steps.json',log)
        save(out/'monitor.json',probes)
    def probe(n):
        reset()
        start=clock()
        report=monitor(model,tok,panel,batch,limit)
        probes.append(dict(samples=n,seconds=clock()-start,peak_gib=peak(),**report))
        print('Dev',n,report['dev_accuracy'],report['entropy'],flush=True)
        checkpoint()
    if not probes:
        probe(0)
    milestones=set(BOUNDARIES[1:])
    assert [r['samples'] for r in log]==[b for _,b in GROUPS[:len(log)]]
    assert [r['samples'] for r in probes]==[n for n in BOUNDARIES if n<=(log[-1]['samples'] if log else 0)]
    if method in ('M3','M5') and len(log) in (13,26):
        import shutil
        shutil.copyfile(statefile,out/f'branch_{len(log)}.pt')
    for i,end in GROUPS[len(log):]:
        if i==len(chosen):
            t=len(policy)
            assert i==sum(STAGES[:t]) and len(probes)==t+1
            now=clock()
            part,meta=choose(pool,method,seed,t,probes,chosen)
            chosen.extend(part)
            rows[i:i+len(part)]=[lookup[x['id']] for x in part]
            selection_seconds+=clock()-now
            policy.append(dict(stage=t+1,**meta))
            save(out/'policy.json',policy)
            save(out/'selection.json',chosen)
        step_lr=CFG["stage_lr"][len(policy)-1]
        for g in optimizer.param_groups:g["lr"]=step_lr
        model.train()
        reset()
        start=clock()
        group=rows[i:end]
        assert len(group)==end-i and end<=len(chosen)
        data=[encode(tok,r) for r in group]
        assert all(len(x)==chosen[i+j]['tokens']<=1024 for j,(x,y) in enumerate(data))
        # Overflow retries reuse identical examples, and never count a skipped optimizer update.
        for attempt in range(12):
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            for x,y in data:
                with torch.autocast('cuda',dtype=torch.float16,enabled=fp16):
                    loss=model(input_ids=torch.tensor([x],device=model.device),
                               labels=torch.tensor([y],device=model.device),use_cache=False).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss. Check precision.')
                losses.append(loss.detach())
                scaler.scale(loss/len(group)).backward()
            scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=not fp16)
            old=scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale()>=old:
                if not math.isfinite(float(norm)):
                    raise FloatingPointError('Nonfinite norm after step. Restore from last checkpoint.')
                break
        else:
            raise FloatingPointError('Repeated gradient overflow')
        n=i+len(group)
        elapsed=clock()-start
        log.append(dict(step=len(log)+1,lr=step_lr,stage=len(policy),group_size=len(group),samples=n,loss=float(torch.stack(losses).mean()),grad_norm=float(norm),
          tokens=sum(len(x) for x,y in data),supervised=sum(v!=-100 for x,y in data for v in y),
          seconds=elapsed,peak_gib=peak(),retries=attempt,
          budget_seconds=selection_seconds+sum(q['seconds'] for q in probes)+sum(q['seconds'] for q in log)+elapsed))
        # Small LoRA-only snapshots for retrospective, time-matched comparisons.
        snapshot=out/'snapshots'
        snapshot.mkdir(exist_ok=True)
        if n>BOUNDARIES[-2]:
            store(snapshot/f'step_{len(log):03}.pt',get_peft_model_state_dict(model))
        if n in milestones:
            probe(n)
            if n in (98,196) and method in ('M3','M5'):
                import shutil
                shutil.copyfile(statefile,out/f'branch_{len(log)}.pt')
        elif len(log)%8==0 or end+2 in milestones:
            checkpoint()
        if len(log)%8==0:
            print('step',len(log),'samples',n,'loss',log[-1]['loss'],flush=True)
    # LoRA state is already saved per step.
    save(out/'train.json',dict(steps=len(log),samples=len(rows),tokens=sum(r['tokens'] for r in log),
         supervised_tokens=sum(r['supervised'] for r in log),train_seconds=sum(r['seconds'] for r in log),
         selection_seconds=selection_seconds,monitor_seconds=sum(r['seconds'] for r in probes),
         budget_seconds=log[-1]['budget_seconds'],peak_gib=max(r['peak_gib'] for r in log+probes)))

def summarize(records,n):
    by_id=defaultdict(list)
    by_subject=defaultdict(list)
    for r in records:
        by_id[r['id']].append(int(r['correct']))
        by_subject[r['subject']].append(int(r['correct']))
    assert all(len(v)==n for v in by_id.values())
    result=dict(questions=len(by_id),outputs=len(records),n=n,
        truncation_rate=statistics.mean(int(r['truncated']) for r in records),
        missing_box_rate=statistics.mean(int(r['predicted_answer'] is None) for r in records),
        mean_tokens=statistics.mean(r['generated_tokens'] for r in records),
        generation_gpu_hours=sum(r['amortized_seconds'] for r in records)/3600,
        by_subject={k:statistics.mean(v) for k,v in by_subject.items()})
    for code in 'CWTF':result['outcome_'+code]=sum(outcome(r)==code for r in records)
    if n==1:
        result['accuracy']=statistics.mean(v[0] for v in by_id.values())
    else:
        for k in (1,2,3,4):
            if k<=n:
                result[f'pass@{k}']=statistics.mean(1-math.comb(n-sum(v),k)/math.comb(n,k) for v in by_id.values())
    return result

