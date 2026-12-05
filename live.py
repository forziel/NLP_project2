import json
import ollama
import evaluate
from sacrebleu import sentence_bleu, sentence_chrf
from sacrebleu.metrics import BLEU, CHRF

# --- CONFIGURATION ---
MODEL_NAME = "qwen2.5:7b-instruct-q5_K_M"
FIXED_PARAMS = {"top_p": 0.95, "seed": 42, "num_predict": 128}
TEMPS = [0.1, 1.2]

# Load pre-saved dataset records from translations_output.json
with open("translations_output.json", "r", encoding="utf-8") as f:
    saved_data = json.load(f)

records = saved_data["data"]

def translate_live(en_text, temp):
    prompt = (
        "Translate the following English sentence into natural Turkish. "
        # Output formatting constraint (removed during Section A1 ablation experiment to measure chatter impact)
        "Output ONLY the Turkish translation. Do not add quotes, notes, or explanations.\n\n"
        
        f"English: {en_text}\n"
        "Turkish:"
    )
    response = ollama.generate(
        model=MODEL_NAME,
        prompt=prompt,
        options={"temperature": temp, **FIXED_PARAMS}
    )
    return response["response"].strip()

# ==============================================================================
# TEST 1: SAME 5 SENTENCES AT 2 TEMPERATURES (LIVE TRANSLATION & METRICS)
# ==============================================================================
print("Running Test 1: 5 sentences at T=0.1 and T=1.2...")
sample_5 = records[:5]
refs_5 = [item["tr"] for item in sample_5]

bleu_metric = BLEU()
chrf_metric = CHRF()
meteor_metric = evaluate.load("meteor")

live_preds = {t: [] for t in TEMPS}
test1_sentences = []

for item in sample_5:
    entry = {
        "id": item["id"],
        "en": item["en"],
        "tr": item["tr"]
    }
    for t in TEMPS:
        pred = translate_live(item["en"], t)
        live_preds[t].append(pred)
        entry[f"T={t}"] = pred
    test1_sentences.append(entry)

test1_scores = {}
for t in TEMPS:
    b_score = bleu_metric.corpus_score(live_preds[t], [refs_5]).score
    c_score = chrf_metric.corpus_score(live_preds[t], [refs_5]).score
    m_score = meteor_metric.compute(predictions=live_preds[t], references=refs_5)["meteor"] * 100
    test1_scores[f"T={t}"] = {
        "BLEU": round(b_score, 2),
        "chrF": round(c_score, 2),
        "METEOR": round(m_score, 2)
    }

# ==============================================================================
# TEST 2: METRIC VS. HUMAN JUDGMENT DISAGREEMENT (ID 44)
# ==============================================================================
print("Running Test 2: Computing sentence-level metrics for ID 44...")
item_44 = next(item for item in records if item["id"] == 44)
pred_44 = item_44["T=0.1"]

test2_disagreement = {
    "id": item_44["id"],
    "en": item_44["en"],
    "tr": item_44["tr"],
    "T=0.1": pred_44,
    "BLEU": round(sentence_bleu(pred_44, [item_44["tr"]]).score, 2),
    "chrF": round(sentence_chrf(pred_44, [item_44["tr"]]).score, 2)
}

# ==============================================================================
# TEST 3: 3 UNSEEN SENTENCES NOT IN DATASET (INCLUDING IDIOM & TECHNICAL TERM)
# ==============================================================================
print("Running Test 3: 3 unseen sentences...")
unseen_sentences = [
    ("Everyday Sentence", "I forgot to charge my phone last night, so the battery is almost dead."),
    ("Technical Term", "The model suffers from catastrophic forgetting during supervised fine-tuning."),
    ("Idiom", "He finally bit the bullet and accepted the challenging job offer.")
]

test3_results = []
for category, en_sent in unseen_sentences:
    tr_out = translate_live(en_sent, temp=0.1)
    test3_results.append({
        "category": category,
        "en": en_sent,
        "T=0.1": tr_out
    })

# ==============================================================================
# SAVE LIVE DEMO RESULTS TO JSON
# ==============================================================================
demo_output = {
    "model": MODEL_NAME,
    "fixed_params": FIXED_PARAMS,
    "test_1_temperature_comparison": {
        "scores": test1_scores,
        "sentences": test1_sentences
    },
    "test_2_metric_disagreement": test2_disagreement,
    "test_3_unseen_sentences": test3_results
}

with open("live_result.json", "w", encoding="utf-8") as f:
    json.dump(demo_output, f, ensure_ascii=False, indent=2)

print("'live_result.json' saved successfully.")
