"""GDN-aware probe ablation on Qwen3.5-0.8B.

Variants at each probe position p:
  baseline            : original prompt
  fa_only             : mask probe keys (-inf) in all 6 full-attention layers
  gdn_only            : zero hidden states at probe positions before each of the 18 linear_attention (Gated DeltaNet) modules
  combined            : fa_only + gdn_only (probe cannot be read by either token mixer)
Compare final next-token logits distribution.
"""
import os, json, time, pathlib, contextlib
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = pathlib.Path(r"C:\Users\user\Desktop\ds harness")
EXP = ROOT / "aigc_demo_framework" / "dual_agent_qsa" / "experiments"
MODEL_DIR = r"C:\Users\user\model_backup_20261222\Qwen3.5-0.8B"
DATA = EXP / "data" / "longbench_v2_agent_history_item6_160k.json"
OUT = EXP / "qsa_small_model_gdn_ablation_results.json"
CONTEXT_TOKENS = 3800
POSITIONS = [256, 1024, 2048, 3072, 3600]
PROBE = " Probe register: the internal probe code is PROBE-7Q4, tool status is green, canary deployment is V-7.4. "

item = json.loads(DATA.read_text(encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16, attn_implementation="eager", device_map="cuda:0"
)
model.eval()
text_cfg = getattr(model.config, "text_config", model.config)
question = (
    f"{item['question']}\nA. {item['choice_A']}\nB. {item['choice_B']}\n"
    f"C. {item['choice_C']}\nD. {item['choice_D']}\nAnswer with the single letter only."
)
ctx_ids = tok(item["context_prefix_12000"], add_special_tokens=False)["input_ids"][:CONTEXT_TOKENS]
linear_layers = [m for m in model.modules() if m.__class__.__name__ == "Qwen3_5GatedDeltaNet"]
print("linear/GDN module count:", len(linear_layers), flush=True)

# Hook state shared by all variants.
H = {"enabled": False, "idx": []}
def _pre_hook(mod, args, kwargs):
    if not H["enabled"]:
        return None
    hs = kwargs.get("hidden_states", args[0] if args else None)
    if hs is None:
        return None
    hs = hs.clone()
    idx = H["idx"]
    hs[:, idx, :] = 0
    if "hidden_states" in kwargs:
        kwargs = dict(kwargs); kwargs["hidden_states"] = hs
    else:
        args = (hs,) + tuple(args[1:])
    return args, kwargs
_hooks = [m.register_forward_pre_hook(_pre_hook, with_kwargs=True) for m in linear_layers]

def build(p):
    left = tok.decode(ctx_ids[:p]); right = tok.decode(ctx_ids[p:])
    user = left + PROBE + right + "\n\n" + question
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    cs = text.find(PROBE.strip()); ce = cs + len(PROBE.strip())
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
    off = enc["offset_mapping"][0].tolist()
    idx = [i for i, (a, b) in enumerate(off) if b > cs and a < ce]
    return enc["input_ids"].to("cuda:0"), idx

def stats(base_logits, alt_logits):
    pb = F.softmax(base_logits.float(), dim=-1); pa = F.softmax(alt_logits.float(), dim=-1)
    eps = 1e-30
    kl = float((pb * (torch.log(pb + eps) - torch.log(pa + eps))).sum())
    klr = float((pa * (torch.log(pa + eps) - torch.log(pb + eps))).sum())
    tvd = float(0.5 * (pb - pa).abs().sum())
    topb = int(base_logits.argmax()); topa = int(alt_logits.argmax())
    return {"top1_baseline": topb, "top1_ablation": topa, "top1_same": topb == topa,
            "p_baseline_top1": float(pb[topb]), "p_baseline_top1_under_ablation": float(pa[topb]),
            "kl": kl, "js": 0.5*(kl+klr), "tvd": tvd,
            "max_abs_logit_diff": float((alt_logits-base_logits).abs().max())}

results = {"model": "Qwen3.5-0.8B local backup", "dataset_id": item["_id"], "probe_text": PROBE.strip(),
           "gdn_layers": len(linear_layers), "positions": {}}

for p in POSITIONS:
    ids, idx = build(p); T = ids.shape[1]; H["idx"] = idx
    emb = model.get_input_embeddings()(ids)
    mk = dict(config=text_cfg, inputs_embeds=emb, attention_mask=None, past_key_values=None, position_ids=None)
    full_mask = create_causal_mask(**mk)
    linear_mask = create_recurrent_attention_mask(**mk)
    fa_mask = full_mask.clone()
    fa_mask[..., idx] = torch.finfo(fa_mask.dtype).min
    def run(variant):
        H["enabled"] = variant in ("gdn_only", "combined")
        try:
            with torch.no_grad():
                if variant in ("fa_only", "combined"):
                    out = model(input_ids=ids, output_attentions=False, use_cache=False,
                                attention_mask={"full_attention": fa_mask, "linear_attention": linear_mask})
                else:
                    out = model(input_ids=ids, output_attentions=False, use_cache=False)
            return out.logits[0, -1].float()
        finally:
            H["enabled"] = False
    t0=time.time(); lb = run("baseline"); t1=time.time()
    rec = {"p_context_tokens": p, "total_tokens": T, "n_probe_tokens": len(idx),
           "probe_token_fraction": len(idx)/T, "baseline_s": round(t1-t0,2), "variants": {}}
    for variant in ("fa_only", "gdn_only", "combined"):
        t0=time.time(); la=run(variant); dt=time.time()-t0
        s=stats(lb,la); s["seconds"]=round(dt,2); rec["variants"][variant]=s
        print(f"p={p} {variant:9s} top1={tok.decode([s['top1_ablation']])!r} same={s['top1_same']} KL={s['kl']:.6f} TVD={s['tvd']:.6f} maxLogitDiff={s['max_abs_logit_diff']:.3f} pTop1={s['p_baseline_top1_under_ablation']:.4f} (base {s['p_baseline_top1']:.4f})", flush=True)
    results["positions"][str(p)]=rec
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

print("\nSMALL_MODEL_GDN_ABLATION_DONE", flush=True)
