import json
import ollama
import evaluate
import matplotlib.pyplot as plt
from tqdm import tqdm
from datasets import load_dataset
from sacrebleu.metrics import BLEU, CHRF

# --- CONFIGURATION ---
MODEL_NAME = "qwen2.5:7b-instruct-q5_K_M"
DATASET_NAME = "beratcmn/tatoeba-tr-en"
SAMPLE_SIZE = 100
TEMPERATURES = [0.1, 0.7, 1.2]
FIXED_PARAMS = {"top_p": 0.95, "seed": 42, "num_predict": 128}

# 1. DYNAMICALLY LOAD DATASET INTO MEMORY
print(f"Downloading '{DATASET_NAME}' dataset...")
dataset = load_dataset(DATASET_NAME, split=f"train[:{SAMPLE_SIZE}]")

cols = dataset.column_names
en_col = next((c for c in cols if "en" in c.lower()), cols[1])
tr_col = next((c for c in cols if "tr" in c.lower() or "tur" in c.lower()), cols[0])

records = []
for idx, row in enumerate(dataset):
    records.append({
        "id": idx + 1,
        "en": str(row[en_col]).strip(),
        "tr": str(row[tr_col]).strip()
    })

sources = [item["en"] for item in records]
references = [item["tr"] for item in records]
print(f"{len(records)} sentence pairs loaded into memory.\n")

# 2. GENERATE TRANSLATIONS VIA LOCAL LLM (OLLAMA)
def translate_sentence(en_text, temp):
    prompt = (
        "Translate the following English sentence into natural Turkish. "
        "Output ONLY the Turkish translation. Do not add quotes, notes, or explanations.\n\n"
        f"English: {en_text}\n"
        "Turkish:"
    )
    response = ollama.generate(
        model=MODEL_NAME,
        prompt=prompt,
        options={
            "temperature": temp,
            **FIXED_PARAMS
        }
    )
    return response["response"].strip()

for temp in TEMPERATURES:
    key = f"T={temp}"
    for idx, en_text in enumerate(tqdm(sources, desc=f"{key:<6}", unit="sent", ncols=80)):
        records[idx][key] = translate_sentence(en_text, temp)

print()

# Save translations_output.json in structured format
output_data = {
    "model": MODEL_NAME,
    "fixed_params": FIXED_PARAMS,
    "data": records
}
with open("translations_output.json", "w", encoding="utf-8") as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)
print("'translations_output.json' saved.")

# 3. COMPUTE CORPUS-LEVEL METRICS
bleu_metric = BLEU()
chrf_metric = CHRF()
meteor_metric = evaluate.load("meteor")

scores_summary = {}

for temp in TEMPERATURES:
    key = f"T={temp}"
    preds = [item[key] for item in records]
    
    bleu_res = bleu_metric.corpus_score(preds, [references])
    chrf_res = chrf_metric.corpus_score(preds, [references])
    meteor_res = meteor_metric.compute(predictions=preds, references=references)

    scores_summary[key] = {
        "BLEU": round(bleu_res.score, 2),
        "chrF": round(chrf_res.score, 2),
        "METEOR": round(meteor_res["meteor"] * 100, 2)
    }

scores_output = {
    "scores": scores_summary,
    "signatures": {
        "BLEU": str(bleu_metric.get_signature()),
        "chrF": str(chrf_metric.get_signature())
    }
}

with open("evaluation_scores.json", "w", encoding="utf-8") as f:
    json.dump(scores_output, f, ensure_ascii=False, indent=2)
print("'evaluation_scores.json' saved.")

# 4. PLOT TEMPERATURE VS. METRIC SCORES
plt.figure(figsize=(9, 5))
for metric_name in ["BLEU", "chrF", "METEOR"]:
    y_values = [scores_summary[f"T={t}"][metric_name] for t in TEMPERATURES]
    plt.plot(TEMPERATURES, y_values, marker="o", linewidth=2.2, label=metric_name)

plt.title(f"Effect of Temperature on Translation Metrics ({MODEL_NAME})")
plt.xlabel("Temperature")
plt.ylabel("Corpus Score (0 - 100 Scale)")
plt.xticks(TEMPERATURES)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig("temperature_metrics.png", dpi=300)
print("'temperature_metrics.png' saved.")
plt.show()