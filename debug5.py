import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, zscore

df = pd.read_csv("verbalized_ablations_final/results.csv")
df_llama = df[(df['verb_parsed']==True) & (df['model'].str.contains('Llama'))].copy()

# =============================================================================
# 1. ANÁLISE DE OUTLIERS (NOVO)
# =============================================================================
print("="*60)
print("ANÁLISE DE OUTLIERS - INVESTIGAÇÃO DE INVERSÃO DE SINAL")
print("="*60)

# Calcula z-scores
df_llama['logit_z'] = zscore(df_llama['logit'])
df_llama['verbal_z'] = zscore(df_llama['verbalized'])

# Identifica outliers (|z| > 3 é padrão estatístico)
outliers = df_llama[(abs(df_llama['logit_z']) > 3) | (abs(df_llama['verbal_z']) > 3)]
print(f"\nOutliers detectados: {len(outliers)} ({len(outliers)/len(df_llama):.1%})")

if len(outliers) > 0:
    print("\nExemplos de outliers:")
    print(outliers[['model', 'variant', 'verbalized', 'logit', 'is_correct']].head(10))
    
    print("\nDistribuição dos outliers:")
    print(f"  - Verbal extremo (|z| > 3): {(abs(df_llama['verbal_z']) > 3).sum()}")
    print(f"  - Logit extremo (|z| > 3):  {(abs(df_llama['logit_z']) > 3).sum()}")

# Dataset limpo (sem outliers)
df_clean = df_llama[(abs(df_llama['logit_z']) <= 3) & (abs(df_llama['verbal_z']) <= 3)]
print(f"\nDataset limpo: {len(df_clean)} amostras ({len(df_clean)/len(df_llama):.1%})")

# =============================================================================
# 2. COMPARAÇÃO: ORIGINAL vs LIMPO
# =============================================================================
print("\n" + "="*60)
print("CORRELAÇÃO: COM vs SEM OUTLIERS")
print("="*60)

# Dataset original
r_orig, p_orig = pearsonr(df_llama['logit'], df_llama['verbalized'])
rho_orig, p_rho_orig = spearmanr(df_llama['logit'], df_llama['verbalized'])

print(f"\n>>> ORIGINAL (N={len(df_llama)})")
print(f"  Pearson:  r={r_orig:+.4f}, p={p_orig:.4f}")
print(f"  Spearman: ρ={rho_orig:+.4f}, p={p_rho_orig:.4f}")
print(f"  Inversão de sinal? {'SIM ⚠️' if np.sign(r_orig) != np.sign(rho_orig) else 'Não'}")

# Dataset limpo
r_clean, p_clean = pearsonr(df_clean['logit'], df_clean['verbalized'])
rho_clean, p_rho_clean = spearmanr(df_clean['logit'], df_clean['verbalized'])

print(f"\n>>> LIMPO (N={len(df_clean)})")
print(f"  Pearson:  r={r_clean:+.4f}, p={p_clean:.4f}")
print(f"  Spearman: ρ={rho_clean:+.4f}, p={p_rho_clean:.4f}")
print(f"  Inversão de sinal? {'SIM ⚠️' if np.sign(r_clean) != np.sign(rho_clean) else 'Não'}")

# Delta (mudança após remoção)
print(f"\n>>> IMPACTO DA REMOÇÃO")
print(f"  Δ Pearson:  {r_clean - r_orig:+.4f}")
print(f"  Δ Spearman: {rho_clean - rho_orig:+.4f}")

if abs(r_clean - r_orig) > 0.05:
    print("  ⚠️ ATENÇÃO: Outliers influenciam significativamente Pearson!")
    
# =============================================================================
# 3. ANÁLISE POR VARIANTE (ROBUSTEZ)
# =============================================================================
print("\n" + "="*60)
print("CORRELAÇÃO POR VARIANTE (Dataset Limpo)")
print("="*60)

for variant in df_clean['variant'].unique():
    df_var = df_clean[df_clean['variant'] == variant]
    if len(df_var) < 50:  # Skip se N muito pequeno
        continue
    
    r_var, p_var = pearsonr(df_var['logit'], df_var['verbalized'])
    rho_var, p_rho_var = spearmanr(df_var['logit'], df_var['verbalized'])
    
    print(f"\n{variant.upper()} (N={len(df_var)})")
    print(f"  Pearson:  r={r_var:+.4f} (p={p_var:.4f})")
    print(f"  Spearman: ρ={rho_var:+.4f} (p={p_rho_var:.4f})")

# =============================================================================
# 4. ECE (Mantém cálculo original)
# =============================================================================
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

print("\n" + "="*60)
print("CALIBRAÇÃO (ECE)")
print("="*60)

ece_v = compute_ece(df_llama['verbalized'].values, df_llama['is_correct'].values)
ece_l = compute_ece(df_llama['logit'].values, df_llama['is_correct'].values)

print(f"\nECE Verbal: {ece_v:.4f}")
print(f"ECE Logit:  {ece_l:.4f}")
print(f"Winner: {'Verbal' if ece_v < ece_l else 'Logit'}")

print(f"\nMean Accuracy: {df_llama['is_correct'].mean():.1%}")
print(f"Mean Verbal Conf: {df_llama['verbalized'].mean():.3f}")
print(f"Mean Logit Conf: {df_llama['logit'].mean():.3f}")

# =============================================================================
# 5. DIAGNÓSTICO FINAL
# =============================================================================
print("\n" + "="*60)
print("DIAGNÓSTICO E RECOMENDAÇÃO")
print("="*60)

# Testa se a inversão é espúria
if np.sign(r_orig) != np.sign(rho_orig):
    print("\n⚠️ INVERSÃO DE SINAL DETECTADA (Pearson vs Spearman)")
    
    if abs(r_clean - r_orig) > 0.05:
        print("  → CAUSA: Outliers influenciam Pearson")
        print("  → AÇÃO: Reporte ambos os valores no paper com nota explicativa")
    else:
        print("  → CAUSA: Ruído estatístico + tamanho de efeito minúsculo")
        print("  → AÇÃO: Enfatize que |r| e |ρ| < 0.02 (praticamente zero)")

if max(abs(r_clean), abs(rho_clean)) < 0.05:
    print("\n✓ CONCLUSÃO: Correlação é negligível independente do método")
    print("  → SAFE TO CLAIM: 'No meaningful correlation'")
else:
    print("\n⚠️ ATENÇÃO: Correlação limpa é > 0.05")
    print("  → CUIDADO: Não exagere o claim de 'zero correlation'")