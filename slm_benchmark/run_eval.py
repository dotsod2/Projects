import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import lm_eval
from lm_eval.models.huggingface import HFLM

MODEL_ID = "microsoft/Phi-3.5-mini-instruct"
TASKS = ["wikitext", "arc_challenge"]

configs = {
    "eval_fp16.json": {
        "batch_size": 1,
        "kwargs": {"dtype": torch.float16, "device_map": "cuda:0"},
    },
    "eval_int8.json": {
        "batch_size": 4,
        "kwargs": {
            "quantization_config": BitsAndBytesConfig(load_in_8bit=True),
            "device_map": "cuda:0",
        },
    },
    "eval_int4.json": {
        "batch_size": 4,
        "kwargs": {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            ),
            "device_map": "cuda:0",
        },
    },
}

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

for out_file, cfg in configs.items():
    print(f"\n=== Running {out_file} ===")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **cfg["kwargs"])
    hf_lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=cfg["batch_size"],
        max_length=2048,
    )
    results = lm_eval.simple_evaluate(model=hf_lm, tasks=TASKS)

    with open(out_file, "w") as f:
        json.dump({"results": results["results"]}, f, indent=2)
    print(f"Saved {out_file}:", results["results"])

    del hf_lm, model
    torch.cuda.empty_cache()
