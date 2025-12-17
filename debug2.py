import pandas as pd
from scipy.stats import pearsonr

df = pd.read_csv("verbalized_ablations_final/results.csv")
df_valid = df[df['verb_parsed']==True]

# Geral
r, p = pearsonr(df_valid['verbalized'], df_valid['logit'])
print(f"Correlação Geral: r={r:.3f}, p={p:.4f}")

# Por modelo
for model in df_valid['model'].unique():
    subset = df_valid[df_valid['model']==model]
    r, p = pearsonr(subset['verbalized'], subset['logit'])
    print(f"{model}: r={r:.3f}, p={p:.4f}, N={len(subset)}")

# Por variante (Llama apenas)
df_llama = df_valid[df_valid['model'].str.contains('Llama')]
for var in df_llama['variant'].unique():
    subset = df_llama[df_llama['variant']==var]
    if len(subset) > 30:
        r, p = pearsonr(subset['verbalized'], subset['logit'])
        print(f"Llama-{var}: r={r:.3f}, p={p:.4f}, N={len(subset)}")