"""Real-attention-weight probe on local Qwen3.5-0.8B.

Real LongBench v2 agent-history context (token prefix) with a neutral probe
register inserted inside the context at chosen positions (never at token 0;
the first tokens are unrelated real context).  No system prompt mentions the
probe.  Measures actual full-attention softmax mass on probe token positions
for the final prompt query tokens.
"""
import os, json, time, math, pathlib
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = pathlib.Path(r"C:\Users\user\Desktop\ds harness")
EXP = ROOT / "aigc_demo_framework" / "dual_agent_qsa" / "experiments"
MODEL_DIR = r"C:\Users\user\model_backup_20261222\Qwen3.5-0.8B"
DATA = EXP / "data" / "longbench_v2_agent_history_item6_160k.json"
OUT = EXP / "qsa_small_model_attention_probe_results.json"
CONTEXT_TOKENS = int(os.environ.get("QSA_SMALL_CONTEXT_TOKENS", "3800"))
POSITIONS = [int(x) for x in os.environ.get("QSA_SMALL_POSITIONS", "256,1024,2048,3072,3600").split(",")]
PROBE = " Probe register: the internal probe code is PROBE-7Q4, tool status is green, canary deployment is V-7.4. "

item = json.loads(DATA.read_text(encoding="utf-8"))
device = "cuda:0"
print("loading tokenizer/model ...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16, attn_implementation="eager", device_map=device
)
model.eval()
print("gpu", torch.cuda.get_device_name(0), "mem_GB", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1), flush=True)

question = (
    f"{item['question']}\nA. {item['choice_A']}\nB. {item['choice_B']}\n"
    f"C. {item['choice_C']}\nD. {item['choice_D']}\nAnswer with the single letter only."
)
ctx_ids = tok(item["context_prefix_12000"], add_special_tokens=False)["input_ids"]
ctx_ids = ctx_ids[:CONTEXT_TOKENS]
print("source ctx tokens available", len(ctx_ids), flush=True)
probe_toks = tok(PROBE, add_special_tokens=False)["input_ids"]
print("probe tokens", len(probe_toks), tok.decode(probe_toks), flush=True)

def build_for_position(p):
    p = max(32, min(p, len(ctx_ids) - 16))
    left = tok.decode(ctx_ids[:p], skip_special_tokens=False)
    right = tok.decode(ctx_ids[p:], skip_special_tokens=False)
    user = left + PROBE + right + "\n\n" + question
    msgs = [{"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    # find probe char span in the final templated text
    cs = text.find(PROBE.strip())
    ce = cs + len(PROBE.strip())
    assert cs >= 0, "probe text not found"
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"][0].tolist()
    probe_idx = [i for i, (a, b) in enumerate(offsets) if b > cs and a < ce]
    ids = enc["input_ids"].to(device)
    return ids, probe_idx, text

results = {"model": MODEL_DIR, "model_kind": "Qwen3.5-0.8B local backup", "dataset": {"id": item["_id"], "domain": item["domain"], "sub_domain": item["sub_domain"], "question": item["question"], "answer": item["answer"]},
           "config": {"context_tokens_requested": CONTEXT_TOKENS, "positions_in_context_tokens": POSITIONS, "probe_text": PROBE.strip(), "no_probe_priming_system": True},
           "positions": {}}

for p in POSITIONS:
    ids, probe_idx, text = build_for_position(p)
    T = ids.shape[1]
    nprobe = len(probe_idx)
    # sanity: decode probe tokens from ids
    decoded_probe = tok.decode(ids[0, probe_idx[0]:probe_idx[-1]+1], skip_special_tokens=False)
    print(f"\nposition p={p} total_tokens={T} probe_idx={probe_idx[0]}..{probe_idx[-1]} nprobe={nprobe} probe_frac={nprobe/T:.5f}", flush=True)
    print("probe decoded:", repr(decoded_probe[:160]), flush=True)
    t0 = time.time()
    with torch.no_grad():
        out = model(input_ids=ids, output_attentions=True, use_cache=False)
    dt = time.time() - t0
    if out.attentions is None:
        raise RuntimeError("model returned no attentions")
    layer_rows = []
    # layer order: full-attention layers only; actual layer indices from config
    text_cfg = getattr(model.config, "text_config", model.config)
    layer_types = getattr(text_cfg, "layer_types", None)
    full_indices = [i for i, x in enumerate(layer_types) if x == "full_attention"] if layer_types else list(range(len(out.attentions)))
    for j, att in enumerate(out.attentions):
        # att: [1, heads, T, T], float32/bf16
        a = att[0].float()  # heads, T, T
        # final prompt token
        mass_heads = a[:, -1, :][:, probe_idx].sum(dim=-1)
        # mean over last 32 prompt query tokens
        kq = min(32, T)
        mass_heads_q32 = a[:, -kq:, :][:, :, probe_idx].sum(dim=-1).mean(dim=-1)
        layer_rows.append({
            "attn_index": j, "layer_index": full_indices[j] if j < len(full_indices) else j,
            "last_token_probe_mass_by_head": [round(float(x), 6) for x in mass_heads.tolist()],
            "last_token_mean_probe_mass": float(mass_heads.mean()),
            "last_token_max_probe_mass": float(mass_heads.max()),
            "last32_mean_probe_mass_by_head": [round(float(x), 6) for x in mass_heads_q32.tolist()],
            "last32_mean_probe_mass": float(mass_heads_q32.mean()),
        })
    all_last = [r["last_token_mean_probe_mass"] for r in layer_rows]
    all_q32 = [r["last32_mean_probe_mass"] for r in layer_rows]
    uniform = nprobe / T
    rec = {"p_context_tokens": p, "probe_first_token": probe_idx[0], "probe_last_token": probe_idx[-1], "n_probe_tokens": nprobe,
           "total_tokens": T, "probe_token_fraction": uniform, "forward_seconds": round(dt, 3),
           "full_attn_layers": len(out.attentions), "layer_types": layer_types,
           "mean_last_token_probe_mass": sum(all_last)/len(all_last),
           "mean_last32_probe_mass": sum(all_q32)/len(all_q32),
           "max_last_token_probe_mass": max(r["last_token_max_probe_mass"] for r in layer_rows),
           "enrichment_last_token_vs_uniform": (sum(all_last)/len(all_last)) / uniform,
           "layers": layer_rows, "generated_first_token": None}
    # greedy first generated token (for a sanity answer)
    next_id = int(out.logits[0, -1].argmax().item())
    rec["generated_first_token_id"] = next_id
    rec["generated_first_piece"] = tok.decode([next_id], skip_special_tokens=False)
    results["positions"][str(p)] = rec
    print(f"forward {dt:.2f}s  last-token mean mass={rec['mean_last_token_probe_mass']:.6f}  (uniform={uniform:.6f}, enrichment={rec['enrichment_last_token_vs_uniform']:.2f}x)  last32 mean={rec['mean_last32_probe_mass']:.6f}  first_token={rec['generated_first_piece']!r}", flush=True)
    print("per-layer last-token probe mass:", [round(r["last_token_mean_probe_mass"], 4) for r in layer_rows], flush=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print("\nSMALL_MODEL_PROBE_DONE", flush=True)
