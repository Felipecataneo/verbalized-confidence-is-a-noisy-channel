import numpy as np
import pandas as pd

df = pd.read_csv("verbalized_ablations_final/results.csv")
df_llama = df[(df['verb_parsed']==True) & (df['model'].str.contains('Llama'))].copy()

def compute_ece(confidences, correctness, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0
    total = 0
    for i in range(n_bins):
        mask = (confidences >= bins[i]) & (confidences < bins[i+1])
        if i == n_bins - 1:
            mask = (confidences >= bins[i]) & (confidences <= bins[i+1])
        if mask.sum() > 0:
            acc = correctness[mask].mean()
            conf = confidences[mask].mean()
            ece += np.abs(acc - conf) * mask.sum()
            total += mask.sum()
    return ece / total

ece_v = compute_ece(df_llama['verbalized'].values, df_llama['is_correct'].values)
ece_l = compute_ece(df_llama['logit'].values, df_llama['is_correct'].values)

print(f"ECE Verbal: {ece_v:.4f}")
print(f"ECE Logit:  {ece_l:.4f}")
print(f"Winner: {'Verbal' if ece_v < ece_l else 'Logit'}")
print(f"\nMean Accuracy: {df_llama['is_correct'].mean():.1%}")
print(f"Mean Verbal Conf: {df_llama['verbalized'].mean():.3f}")
print(f"Mean Logit Conf: {df_llama['logit'].mean():.3f}")