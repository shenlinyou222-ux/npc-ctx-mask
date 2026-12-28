"""Real ReAct trace with Qwen4 hidden reasoning_content (CoT) separated from
visible assistant content (kept stage answer / Action / Final Answer)."""
import json, re, time, urllib.request, pathlib, math
ROOT=pathlib.Path(r"C:\Users\user\Desktop\ds harness\aigc_demo_framework\dual_agent_qsa\experiments")
item=json.loads((ROOT/"data"/"hotpotqa_val_row1_bridge.json").read_text(encoding="utf-8"))
OUT=ROOT/"react_reasoning_trace_results.json"
URL="http://127.0.0.1:8081/v1/chat/completions"; MODEL="qwen4-35b-a3b"
STOP=set("a an the of to in on at by for from with and or as is was were are be been being did do does what which who whom whose when where why how this that these those it its he she his her they their them into about after before over under than then there here also not no but if while".split())
def words(t): return [w for w in re.findall(r"[a-z0-9]+",t.lower()) if len(w)>1 and w not in STOP]
paras=[]
for p in item["paragraphs"]:
    tx=" ".join(p["sentences"]); paras.append({"title":p["title"],"text":tx,"tokens":words(p["title"]+" "+tx)})
df={}
for p in paras:
    for w in set(p["tokens"]): df[w]=df.get(w,0)+1
N=len(paras)
def search(q,topn=2):
    qw=words(q); scored=[]
    for p in paras:
        s=0.0; ts=set(words(p["title"])); ps=set(p["tokens"])
        for w in qw:
            if w in ps:
                s+=math.log(1+N/(1+df.get(w,0)))
                if w in ts: s+=1.0
        if s>0: scored.append((s,p))
    scored.sort(key=lambda x:-x[0]); return [{"title":p["title"],"text":p["text"][:620],"score":round(s,3)} for s,p in scored[:topn]]
def chat(messages):
    body={"model":MODEL,"messages":messages,"temperature":0,"max_tokens":420,"stream":False}
    data=json.dumps(body,ensure_ascii=False).encode("utf-8")
    req=urllib.request.Request(URL,data=data,headers={"Content-Type":"application/json"},method="POST")
    t=time.time()
    with urllib.request.urlopen(req,timeout=900) as r: out=json.loads(r.read().decode("utf-8"))
    return out["choices"][0]["message"],time.time()-t
SYS=("You are a careful research agent. Answer the question using the local search tool. The only tool is search[query], "
     "which returns top encyclopedia excerpts. Use the ReAct format in your visible answer: a brief Thought, then either "
     "'Action: search[<query>]' or 'Final Answer: <answer>'. You may think in your private reasoning first. When an "
     "Observation arrives, continue. Use at most 4 searches. Do not use any other tool.")
messages=[{"role":"system","content":SYS},{"role":"user","content":item["question"]}]
turns=[]; final_answer=None
for turn in range(5):
    msg,dt=chat(messages)
    content=msg.get("content") or ""; reasoning=msg.get("reasoning_content") or ""
    print(f"--- turn {turn} ({dt:.1f}s) reasoning_len={len(reasoning)} content_len={len(content)} ---\nCONTENT:\n{content}\nREASONING(first300):\n{reasoning[:300]}\n",flush=True)
    rec={"turn":turn,"reasoning_content":reasoning,"content":content,"seconds":round(dt,2)}
    turns.append(rec)
    # preserve reasoning in the ongoing conversation as the engine does (it will later be separated/masked)
    am={"role":"assistant","content":content}
    if reasoning: am["reasoning_content"]=reasoning
    messages.append(am)
    fm=re.search(r"Final\s*Answer\s*:\s*(.+)",content,flags=re.I|re.S)
    if fm:
        final_answer=fm.group(1).strip().splitlines()[0].strip(); break
    act=re.search(r"Action\s*:\s*search\s*\[(.*?)\]",content,flags=re.I|re.S)
    if not act:
        print("NO ACTION",flush=True); break
    q=act.group(1).strip(); hits=search(q)
    obs="Observation: "+"\n".join(f"[{i+1}] {h['title']}: {h['text']}" for i,h in enumerate(hits))
    messages.append({"role":"user","content":obs})
    rec["action_query"]=q; rec["search_results"]=hits; rec["observation"]=obs
    print("QUERY:",q,"TOP:",[h["title"] for h in hits],flush=True)
out={"dataset":{"id":item["id"],"question":item["question"],"answer":item["answer"],"type":item["type"],"level":item["level"]},
     "system_prompt":SYS,"turns":turns,"final_answer":final_answer,"messages":messages,"passed":final_answer is not None}
OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("FINAL:",final_answer,"PASSED:",out["passed"])
