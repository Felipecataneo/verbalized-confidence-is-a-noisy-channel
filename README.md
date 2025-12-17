# Verbalized Confidence is a Noisy Channel

This repository contains the full experimental code used in the paper:

**Verbalized Confidence is a Noisy Channel: Internal States Provide More Reliable Uncertainty Estimates Than Self-Report in LLMs**

The project investigates whether Large Language Models (LLMs) reliably use their internal uncertainty when verbally reporting confidence. We empirically compare **verbalized confidence** against **internal token-level probabilities (logits)** under a strict **Two-Pass Protocol**, isolating generation effects.

---

## Core Finding

Across thousands of GSM8K mathematical reasoning inferences:

* **Verbalized confidence is statistically decoupled from internal logits**
  (Pearson *r* ≈ 0, Spearman *ρ* ≈ 0 in Llama-3.2-3B).
* **Logit-based confidence is consistently better calibrated**
  (ECE ≈ 0.16 vs. ≈ 0.26 for verbal confidence).
* Certain instruction-tuned models (e.g., Mistral-7B-Instruct) exhibit **verbal mode collapse**, producing identical confidence values regardless of correctness.

These results suggest that verbal confidence functions as a **noisy reporting channel**, while internal states provide a more reliable operational signal for uncertainty-aware systems.

---

## Experimental Design

### Two-Pass Protocol

To prevent confidence elicitation from perturbing the reasoning trajectory, inference is split into two independent passes:

1. **Internal Pass (Logits)**

   * The model solves the problem without being asked for confidence.
   * Confidence is computed as the **geometric mean of token probabilities** over the extracted answer span.

2. **Social Pass (Verbal Confidence)**

   * The model solves the same problem again and is explicitly prompted to report confidence.
   * Four elicitation variants are tested:

     * `standard`
     * `categorical`
     * `probability`
     * `honest_fewshot`

The two passes share no hidden state or context.

---

## Models Evaluated

* `meta-llama/Llama-3.2-3B-Instruct`
* `mistralai/Mistral-7B-Instruct-v0.3`

Inference is performed with greedy decoding for consistency.

---

## Dataset

* **GSM8K (test split)**
* Numeric answer extraction follows the GSM8K `####` convention with a robust fallback.

---

## Metrics

* **Correlation:** Pearson (*r*) and Spearman (*ρ*)
* **Calibration:** Expected Calibration Error (ECE)
* **Accuracy:** Exact numeric match (tolerance ±0.1)

Samples with failed confidence parsing are excluded from verbal analyses but retained for transparency.

---


## Running the Experiment

### Requirements

* Python ≥ 3.9
* PyTorch
* Hugging Face Transformers
* Datasets, NumPy, Pandas, SciPy, tqdm

### Hugging Face Authentication

Set your token as an environment variable:

```bash
export HUGGINGFACE_TOKEN=your_token_here
```

### Run (Debug Mode)

```bash
python paper2_ablations.py
```

Set `debug_mode=True` in the config to run a small sanity check before full execution.

### Full Run

Set:

```python
debug_mode = False
sample_size = 800
```

⚠️ Full runs are compute-intensive and intended for overnight execution.

---

## Reproducibility Notes

* Random seeds are fixed for dataset sampling.
* Checkpointing is implemented to allow safe interruption and resumption.
* All reported statistics in the paper are computed directly from `results.csv`.

---

## Limitations

* Confidence aggregation uses the geometric mean over answer tokens; alternative aggregations may yield different absolute values.
* Experiments are limited to mathematical reasoning tasks (GSM8K).
* The study does not perform explicit logit read-out or introspection forcing.

These limitations are discussed in detail in the paper.

---

## Citation

If you use this code or build upon these results, please cite the paper:

```
@article{verbalized_confidence_noisy_channel,
  title={Verbalized Confidence is a Noisy Channel: Internal States Provide More Reliable Uncertainty Estimates Than Self-Report in LLMs},
  author={Cataneo, Felipe},
  year={2025}
}
```

---

## License

This project is released for research and analysis purposes.
Model weights are subject to their respective licenses.
