"""Run a real multi-hop ReAct task with Qwen4 and a local search tool.

Task: HotpotQA validation row 1 (bridge):
  What government position was held by the woman who portrayed Corliss Archer
  in the film Kiss and Tell?
Corpus: the 10 real HotpotQA paragraphs for that question.
Tool: search[query] -> top-2 paragraphs by real lexical retrieval.
"""
import json, re, time, urllib.request, pathlib, math

ROOT = pathlib.Path(r"C:\Users\user\Desktop\ds harness\aigc_demo_framework\dual_agent_qsa\experiments")
DATA = ROOT / "data" / "hotpotqa_val_row1_bridge.json"
OUT = ROOT / "react_hotpot_trace_results.json"
URL = "http://127.0.0.1:8081/v1/chat/completions"
MODEL = "qwen4-35b-a3b"
item = json.loads(DATA.read_text(encoding="utf-8"))

STOP = set("a an the of to in on at by for from with and or as is was were are be been being did do does what which who whom whose when where why how this that these those it its he she his her they their them into about after before over under than then there here also not no but if while of did does did".split())

def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in STOP]

paras = []
for p in item["paragraphs"]:
    text = " ".join(p["sentences"])
    paras.append({"title": p["title"], "text": text, "tokens": words(p["title"] + " " + text)})
df = {}
for p in paras:
    for w in set(p["tokens"]): df[w] = df.get(w, 0) + 1
N = len(paras)
def search(query, topn=2):
    q = words(query)
    scored = []
    for p in paras:
        tf = p["tokens"]
        s = 0.0
        title_words = set(words(p["title"]))
        for w in q:
            if w in tf:
                s += math.log(1 + N / (1 + df.get(w, 0)))
                if w in title_words: s += 1.0
        if s > 0:
            scored.append((s, p))
    scored.sort(key=lambda x: -x[0])
    res = []
    for s, p in scored[:topn]:
        snippet = p["text"]
        if len(snippet) > 620: snippet = snippet[:620].rsplit(" ", 1)[0] + " ..."
        res.append({"title": p["title"], "text": snippet, "score": round(s, 3)})
    return res

def chat(messages, max_tokens=180):
    body = {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read().decode("utf-8"))
    return out["choices"][0]["message"].get("content", ""), time.time() - t

SYS = ("You are a careful research agent. Answer the question using the local search tool. "
       "The only tool is search[query], which returns the top encyclopedia excerpts. "
       "Use this exact ReAct format: each turn write one brief 'Thought: ...' line followed by "
       "'Action: search[<query>]'. When an Observation arrives, continue with another Thought/Action, "
       "or when you know the answer write 'Final Answer: <answer>'. "
       "Use at most 4 searches. Do not use any other tool. Keep each Thought to one short sentence.")
messages = [{"role": "system", "content": SYS}, {"role": "user", "content": item["question"]}]
steps = []
final_answer = None
for turn in range(5):
    text, dt = chat(messages)
    print(f"--- turn {turn} ({dt:.1f}s) ---\n{text}", flush=True)
    rec = {"turn": turn, "assistant": text, "seconds": round(dt, 2)}
    steps.append(rec)
    messages.append({"role": "assistant", "content": text})
    m = re.search(r"Final\s*Answer\s*:\s*(.+)", text, flags=re.I | re.S)
    if m:
        final_answer = m.group(1).strip().splitlines()[0].strip()
        break
    m = re.search(r"Action\s*:\s*search\s*\[(.*?)\]", text, flags=re.I | re.S)
    if not m:
        # allow Action: search(...) as a fallback
        m = re.search(r"Action\s*:\s*search\s*\((.*?)\)", text, flags=re.I | re.S)
    if not m:
        print("NO ACTION PARSED", flush=True)
        break
    query = m.group(1).strip()
    hits = search(query)
    obs = "Observation: " + "\n".join(f"[{i+1}] {h['title']}: {h['text']}" for i,h in enumerate(hits)) if hits else "Observation: no results"
    messages.append({"role": "user", "content": obs})
    rec["action_query"] = query
    rec["search_results"] = hits
    rec["observation"] = obs
    # parse Thought from the assistant text for later CoT masking
    tm = re.search(r"Thought\s*:\s*(.*?)(?=\n?\s*Action\s*:|$)", text, flags=re.I | re.S)
    rec["thought"] = tm.group(1).strip() if tm else ""
    print("QUERY:", query, "TOP:", [h["title"] for h in hits], flush=True)

out = {"dataset": {"source": item["source"], "id": item["id"], "question": item["question"], "answer": item["answer"], "type": item["type"], "level": item["level"]}, "system_prompt": SYS, "turns": steps, "final_answer": final_answer, "messages": messages, "passed": final_answer is not None}
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("FINAL:", final_answer, "PASSED:", out["passed"])
