import pandas as pd
df = pd.read_csv("verbalized_ablations_final/results.csv")

# 1. Verifica distribuição de logits
print("=== LOGITS ===")
print(df['logit'].describe())
print(df[df['logit'] < 0.7]['logit'].count(), "amostras com logit < 0.7")

# 2. Verifica valores impossíveis
print("\n=== VALORES IMPOSSÍVEIS ===")
print(f"Verbalized > 1.0: {(df['verbalized'] > 1.0).sum()}")
print(f"Verbalized < 0.0: {(df['verbalized'] < 0.0).sum()}")

# 3. Compara verbal vs accuracy
print("\n=== VERBAL vs ACCURACY ===")
df_valid = df[df['verb_parsed']==True].copy()
df_valid['conf_bin'] = pd.cut(df_valid['verbalized'], bins=[0, 0.5, 0.8, 1.0])
print(df_valid.groupby('conf_bin')['is_correct'].mean())