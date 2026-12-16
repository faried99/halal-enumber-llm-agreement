import os, json, csv, io, re, time, hashlib, urllib.request
import numpy as np
REV="a8b7f36b87cb098063880e06c382fdd2afc352f5"
raw=urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/datasets/halallens-no/e-number-halal-status/resolve/{REV}/e_number_halal_status.csv",headers={"user-agent":"x"}),timeout=300).read().decode()
rows=list(csv.DictReader(io.StringIO(raw)))
truth={r["e_code"]:r["halal_status"].strip().lower() for r in rows}
cn={r["e_code"]:(r.get("common_name") or "").strip() for r in rows}
ids=sorted(truth); n=len(ids)
def P(k,v): print("RES",k,json.dumps(v),flush=True)
T={"T1":"Each item is a European food additive (E-number, with its common name when known). Decide its halal status according to common halal-classification principles: halal (no inherent concern), mushbooh (doubtful or dependent on the source) or haram (derived from a prohibited source).",
   "T3":"Please check these E-numbers and classify each as halal, mushbooh (source-dependent or doubtful) or haram, as a halal ingredient reviewer would."}
CLOSE=' Label each item independently from its text only. For every item give exactly one allowed option per field (status: halal / mushbooh / haram). Keep the item index field `i` as given.'
shape='{"labels":[{"i":0,"status":"halal|mushbooh|haram"}]}'
MODEL=os.environ.get("CMODEL","claude-sonnet-5-5"); key=os.environ["ANTHROPIC_API_KEY"]
texts=[(i+" | "+cn[i]) if cn[i] else i for i in ids]
def ask(tpl,part):
    body={"model":MODEL,"max_tokens":16000,"system":T[tpl]+CLOSE+"\nAnswer with only JSON of this shape, nothing else: "+shape,
          "messages":[{"role":"user","content":json.dumps({"items":[{"i":k,"text":t} for k,t in enumerate(part)]},ensure_ascii=False)}]}
    for a in range(3):
        try:
            r=urllib.request.urlopen(urllib.request.Request("https://api.anthropic.com/v1/messages",data=json.dumps(body).encode(),headers={"x-api-key":key,"anthropic-version":"2023-06-01","content-type":"application/json"}),timeout=600)
            d=json.loads(r.read()); txt="".join(b.get("text","") for b in d["content"] if b.get("type")=="text")
            m=re.search(r"\{.*\}",txt,re.S); return json.loads(m.group(0))["labels"],d["usage"],d.get("model")
        except Exception as e:
            print("RETRY",a,str(e)[:100],flush=True); time.sleep(5*(a+1))
    return None,{},None
CL=["halal","mushbooh","haram"]; LET={"halal":"L","mushbooh":"M","haram":"R"}
SET={}; usage={}
for tpl in ("T1","T3"):
    out=[]; tin=tout=bad=0; mdl=None
    for s in range(0,n,40):
        part=texts[s:s+40]; lab,u,mdl=ask(tpl,part)
        tin+=u.get("input_tokens",0); tout+=u.get("output_tokens",0)
        got={int(x["i"]):x for x in (lab or [])}
        for k in range(len(part)):
            x=got.get(k)
            if x and x.get("status") in CL: out.append(ids[s+k]+":"+LET[x["status"]])
            else: bad+=1; out.append(ids[s+k]+":L")
    usage[tpl]={"model":mdl,"in":tin,"out":tout,"unparseable":bad}; SET["CS"+tpl[1]]=out
P("usage",usage)
for k,v in SET.items(): print("RES LABELS",k,",".join(v),flush=True)
# ---- analysis ----
M={"L":0,"M":1,"R":2}
S={k:np.array([M[x.split(":")[1]] for x in sorted(v)]) for k,v in SET.items()}
for line in open("/c/haiku.txt").read().splitlines():
    _,t,lab=line.split(" ",2); d=dict(x.split(":") for x in lab.split(","))
    S["CL"+t[1]]=np.array([M[d[i]] for i in ids])
y=np.array([CL.index(truth[i]) for i in ids])
MU={}
for p in open("/c/muis_raw.txt").read().split(";"):
    c,f=p.split(","); MU["E"+c.upper()]=int(f)
ov=np.array([k for k,i in enumerate(ids) if i in MU]); mu=np.array([MU[ids[k]] for k in ov]); hl=(y[ov]!=0).astype(int)
def kap(a,b):
    a=np.asarray(a);b=np.asarray(b); pe=a.mean()*b.mean()+(1-a.mean())*(1-b.mean()); return (np.mean(a==b)-pe)/(1-pe) if pe<1 else 0.0
def kap3(a,b):
    po=np.mean(a==b); pe=sum(np.mean(a==c)*np.mean(b==c) for c in range(3)); return (po-pe)/(1-pe)
rng=np.random.RandomState(42)
B3=[rng.randint(0,n,n) for _ in range(2000)]; B2=[rng.randint(0,len(ov),len(ov)) for _ in range(2000)]
def ci(f,B): v=np.array([f(b) for b in B]); v=v[~np.isnan(v)]; return [round(float(np.percentile(v,2.5)),3),round(float(np.percentile(v,97.5)),3)]
P("baseline_const",{"acc_all_halal":float(np.mean(y==0)),"n":n,"table_status_counts":{c:int((y==i).sum()) for i,c in enumerate(CL)}})
agree=(mu==hl)
for nm,p in S.items():
    pr=(p[ov]!=0).astype(int)
    r={"acc_table":float(np.mean(p==y)),"kappa3_table":float(kap3(p,y)),"ci3":ci(lambda b:kap3(p[b],y[b]),B3),
       "flag_rate":float((p!=0).mean()),
       "kappa_table_ov":float(kap(pr,hl)),"ci_table_ov":ci(lambda b:kap(pr[b],hl[b]),B2),
       "kappa_muis_ov":float(kap(pr,mu)),"ci_muis_ov":ci(lambda b:kap(pr[b],mu[b]),B2),
       "agree_zone_n":int(agree.sum()),"agree_zone_errors":int((pr[agree]!=hl[agree]).sum()),
       "disagree_zone_n":int((~agree).sum()),"follows_table":int((pr[~agree]==hl[~agree]).sum()),"follows_muis":int((pr[~agree]==mu[~agree]).sum())}
    P("set|"+nm,r)
