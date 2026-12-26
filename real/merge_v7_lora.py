"""Merges the LoRA adapter of ft_v7_ne into the GR00T N1.5 base and saves a full weight directory (2026-11-17), used as --base-model-path of the real-robot fine-tuning.
Usage: cd $GROOT_DIR && HF_HUB_OFFLINE=1 python $REAL_DIR/merge_v7_lora.py --base $MODELS/GR00T-N1.5-3B --adapter $GROOT_RUNS/ft_v7_ne/checkpoint-40000 --out $MODELS/GR00T-N1.5-3B-v7merged"""
import argparse, os, shutil, torch
from gr00t.model.gr00t_n1 import GR00T_N1_5
from peft import PeftModel
ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--adapter', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
model = GR00T_N1_5.from_pretrained(a.base, tune_llm=False, tune_visual=False, tune_projector=True, tune_diffusion_model=False, torch_dtype=torch.bfloat16)
n0 = sum(p.numel() for p in model.parameters()); print('base params', n0, flush=True)
pm = PeftModel.from_pretrained(model, a.adapter); print('adapter loaded:', pm.peft_config.keys(), flush=True)
merged = pm.merge_and_unload(); n1 = sum(p.numel() for p in merged.parameters()); print('merged params', n1, flush=True)
assert n1 == n0, 'param count changed after merge'
os.makedirs(a.out, exist_ok=True); merged.save_pretrained(a.out, safe_serialization=True)
for sub in ('experiment_cfg',):
    src = os.path.join(a.adapter, sub)
    if os.path.isdir(src): shutil.copytree(src, os.path.join(a.out, sub), dirs_exist_ok=True)
print('saved ->', a.out, os.listdir(a.out), flush=True)
