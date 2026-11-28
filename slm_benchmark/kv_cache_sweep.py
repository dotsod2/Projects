import gc
import time
import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO = "microsoft/Phi-3.5-mini-instruct"
CONTEXT_LENGTHS = [512, 2048, 4096, 8192, 16384]
TIERS = ["FP16", "INT8", "INT4_NF4"]

tokenizer = AutoTokenizer.from_pretrained(REPO)
base_ids = tokenizer.encode("Systems benchmarking of quantized transformers on consumer GPUs. " * 2000, add_special_tokens=False)

def load_tier(tier):
    if tier == "FP16":
        return AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float16, device_map="cuda").eval()
    elif tier == "INT8":
        return AutoModelForCausalLM.from_pretrained(REPO, quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="cuda").eval()
    else:
        cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        return AutoModelForCausalLM.from_pretrained(REPO, quantization_config=cfg, device_map="cuda").eval()

rows = []
for tier in TIERS:
    print(f"\n=== Context Sweep: {tier} ===")
    torch.cuda.empty_cache()
    gc.collect()
    model = load_tier(tier)

    for seq_len in CONTEXT_LENGTHS:
        input_ids = torch.tensor([base_ids[:seq_len]], device="cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model.generate(input_ids=input_ids, max_new_tokens=1, do_sample=False)
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"  seq_len={seq_len:5d} | Peak VRAM={peak_gb:.2f} GB | TTFT={ttft_ms:.1f} ms")
            rows.append({"Precision": tier, "Context_Tokens": seq_len, "Peak_VRAM_GB": round(peak_gb, 3), "TTFT_ms": round(ttft_ms, 2), "Status": "OK"})
        except torch.cuda.OutOfMemoryError:
            print(f"  seq_len={seq_len:5d} | OOM")
            rows.append({"Precision": tier, "Context_Tokens": seq_len, "Peak_VRAM_GB": None, "TTFT_ms": None, "Status": "OOM"})
            torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()
    gc.collect()

pd.DataFrame(rows).to_csv("kv_sweep_results.csv", index=False)
print("\nSaved kv_sweep_results.csv")