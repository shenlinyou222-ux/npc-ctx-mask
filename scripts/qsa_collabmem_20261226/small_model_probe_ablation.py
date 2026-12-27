"""Ablation on Qwen3.5-0.8B: mask the probe tokens out of the softmax
attention mask of all full-attention layers, hold everything else identical,
and compare the final logits / next-token distribution.
"""
import os, json, time, pathlib
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = pathlib.Path(r"C:\Users\user\Desktop\ds harness")
EXP = ROOT / "aigc_demo_framework" / "dual_agent_qsa" / "experiments"
MODEL_DIR = r"C:\Users\user\model_backup_20261222\Qwen3.5-0.8B"
DATA = EXP / "data" / "longbench_v2_agent_history_item6_160k.json"
OUT = EXP / "qsa_small_model_attention_ablation_results.json"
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

def build(p):
    left = tok.decode(ctx_ids[:p]); right = tok.decode(ctx_ids[p:])
    user = left + PROBE + right + "\n\n" + question
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    cs = text.find(PROBE.strip()); ce = cs + len(PROBE.strip())
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
    off = enc["offset_mapping"][0].tolist()
    probe_idx = [i for i, (a, b) in enumerate(off) if b > cs and a < ce]
    return enc["input_ids"].to("cuda:0"), probe_idx

def softmax_np(x):
    return F.softmax(x.float(), dim=-1)

results = {"model": "Qwen3.5-0.8B local backup", "dataset_id": item["_id"],
           "probe_text": PROBE.strip(), "probe_tokens": None,
           "ablation": "set probe token key columns to -inf in causal full-attention mask for all 6 full-attention layers",
           "positions": {}}

for p in POSITIONS:
    ids, probe_idx = build(p)
    T = ids.shape[1]; nprobe = len(probe_idx)
    print(f"\n=== p={p} T={T} probe={probe_idx[0]}..{probe_idx[-1]} n={nprobe} ===", flush=True)
    # Build the same masks the model itself builds for this batch.
    emb = model.get_input_embeddings()(ids)
    mk = dict(config=text_cfg, inputs_embeds=emb, attention_mask=None, past_key_values=None, position_ids=None)
    full_mask = create_causal_mask(**mk)
    linear_mask = create_recurrent_attention_mask(**mk)
    print("mask shapes", None if full_mask is None else (tuple(full_mask.shape), str(full_mask.dtype)), None if linear_mask is None else tuple(linear_mask.shape), flush=True)
    abl_mask = full_mask.clone()
    # mask shape is [batch, 1, q, k] (additive).  Set probe key columns to dtype minimum.
    if abl_mask.dtype.is_floating_point:
        fillv = torch.finfo(abl_mask.dtype).min
    else:
        fillv = -torch.inf
    abl_mask[..., probe_idx] = fillv
    with torch.no_grad():
        t0=time.time()
        base = model(input_ids=ids, output_attentions=True, use_cache=False)
        t1=time.time()
        abl = model(input_ids=ids, output_attentions=True, use_cache=False,
                    attention_mask={"full_attention": abl_mask, "linear_attention": linear_mask})
        t2=time.time()
    lb = base.logits[0, -1].float(); la = abl.logits[0, -1].float()
    pb = F.softmax(lb, dim=-1); pa = F.softmax(la, dim=-1)
    eps=1e-30
    kl = float((pb * (torch.log(pb+eps) - torch.log(pa+eps))).sum())
    klrev = float((pa * (torch.log(pa+eps) - torch.log(pb+eps))).sum())
    tvd = float(0.5 * (pb-pa).abs().sum())
    js = 0.5*(kl+klrev)
    topb = int(lb.argmax()); topa = int(la.argmax())
    # verify attention mass on probe after ablation is zero in all layers
    last_abl_mass = []
    last_base_mass = []
    for j in range(len(base.attentions)):
        last_base_mass.append(float(base.attentions[j][0,:,-1,:][:,probe_idx].sum(-1).mean()))
        last_abl_mass.append(float(abl.attentions[j][0,:,-1,:][:,probe_idx].sum(-1).mean()))
    rec = {"p_context_tokens": p, "total_tokens": T, "n_probe_tokens": nprobe,
           "probe_token_fraction": nprobe/T,
           "base_forward_s": round(t1-t0,2), "ablation_forward_s": round(t2-t1,2),
           "baseline_top1_id": topb, "ablation_top1_id": topa,
           "baseline_top1_text": tok.decode([topb]), "ablation_top1_text": tok.decode([topa]),
           "top1_same": topb == topa,
           "prob_baseline_top1_under_ablation": float(pa[topb]),
           "prob_baseline_top1_under_baseline": float(pb[topb]),
           "prob_ablation_top1_under_ablation": float(pa[topa]),
           "max_abs_logit_diff": float((la-lb).abs().max()),
           "logit_diff_l2": float((la-lb).norm()),
           "kl_baseline_to_ablation": kl, "js_divergence": js, "tvd": tvd,
           "baseline_last_token_probe_mass_mean": sum(last_base_mass)/len(last_base_mass),
           "ablation_last_token_probe_mass_mean": sum(last_abl_mass)/len(last_abl_mass),
           "per_layer_base_probe_mass": last_base_mass,
           "per_layer_abl_probe_mass": last_abl_mass}
    results["positions"][str(p)] = rec
    print("baseline top1", repr(rec["baseline_top1_text"]), "ablation top1", repr(rec["ablation_top1_text"]), "same", rec["top1_same"], flush=True)
    print(f"KL={kl:.6f} JS={js:.6f} TVD={tvd:.6f} maxLogitDiff={rec['max_abs_logit_diff']:.4f} PbaselineTop1: {rec['prob_baseline_top1_under_baseline']:.4f} -> {rec['prob_baseline_top1_under_ablation']:.4f}", flush=True)
    print("base probe mass", [round(x,5) for x in last_base_mass], "abl probe mass", [round(x,7) for x in last_abl_mass], flush=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

print("\nSMALL_MODEL_ABLATION_DONE", flush=True)
