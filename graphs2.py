import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, beta
from pathlib import Path

# Configuração
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("colorblind")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.family'] = 'serif'

INPUT_FILE = "verbalized_ablations_final/results.csv"
OUTPUT_DIR = Path("paper_figures")
OUTPUT_DIR.mkdir(exist_ok=True)

print(">>> Carregando dados...")
df = pd.read_csv(INPUT_FILE)
df_clean = df[(df['verb_parsed'] == True) & (df['model'].str.contains('Llama'))].copy()

# =============================================================================
# FIGURA 1: SCATTER COM PEARSON E SPEARMAN
# =============================================================================
def plot_correlation_scatter():
    print("Gerando Figura 1 (Scatter + Spearman)...")
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    
    variants = ['standard', 'categorical', 'probability', 'honest_fewshot']
    titles = ['Standard', 'Categorical', 'Probability', 'Honest Few-Shot']
    
    for idx, (var, title) in enumerate(zip(variants, titles)):
        ax = axes[idx // 2, idx % 2]
        subset = df_clean[df_clean['variant'] == var]
        
        # Plot com alpha baixo para ver densidade
        ax.scatter(subset['logit'], subset['verbalized'], 
                  alpha=0.3, s=20, color='gray', label='Samples')
        
        # Estatísticas
        r_p, p_p = pearsonr(subset['verbalized'], subset['logit'])
        r_s, p_s = spearmanr(subset['verbalized'], subset['logit'])
        
        stats_text = (f"Pearson $r = {r_p:+.3f}$ ($p={p_p:.2f}$)\n"
                      f"Spearman $\\rho = {r_s:+.3f}$ ($p={p_s:.2f}$)\n"
                      f"$N = {len(subset)}$")
        
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, va='top', ha='left',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        
        ax.set_xlabel('Internal Confidence (Logits)')
        ax.set_ylabel('Verbalized Confidence')
        ax.set_title(title, fontweight='bold')
        ax.set_xlim(0.4, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig1_correlation_scatter.pdf')

# =============================================================================
# FIGURA 2: RELIABILITY COM INTERVALOS DE CONFIANÇA
# =============================================================================
def plot_calibration_rigorous():
    print("Gerando Figura 2 (Calibration CI)...")
    bins = np.array([0.0, 0.5, 0.7, 0.85, 0.95, 1.0])
    
    def get_bin_stats(conf, acc):
        means_conf, means_acc, errors_lower, errors_upper = [], [], [], []
        
        for i in range(len(bins)-1):
            if i == 0: mask = (conf >= bins[i]) & (conf <= bins[i+1])
            else: mask = (conf > bins[i]) & (conf <= bins[i+1])
            
            n = mask.sum()
            if n > 5:
                k = acc[mask].sum()
                means_conf.append(conf[mask].mean())
                means_acc.append(k/n)
                
                # Wilson Score Interval (ou Beta approximation)
                lower = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0
                upper = beta.ppf(0.975, k + 1, n - k) if k < n else 1
                errors_lower.append((k/n) - lower)
                errors_upper.append(upper - (k/n))
            else:
                means_conf.append(np.nan); means_acc.append(np.nan)
                errors_lower.append(0); errors_upper.append(0)
                
        return means_conf, means_acc, [errors_lower, errors_upper]

    v_c, v_a, v_e = get_bin_stats(df_clean['verbalized'].values, df_clean['is_correct'].values)
    l_c, l_a, l_e = get_bin_stats(df_clean['logit'].values, df_clean['is_correct'].values)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0.4, 1], [0.4, 1], 'k:', label='Perfect Calibration', alpha=0.5)
    
    ax.errorbar(l_c, l_a, yerr=l_e, fmt='o-', capsize=4, color='#ff7f0e', label='Logits', linewidth=2)
    ax.errorbar(v_c, v_a, yerr=v_e, fmt='s--', capsize=4, color='#1f77b4', label='Verbalized', linewidth=2)
    
    ax.set_xlabel('Confidence Score')
    ax.set_ylabel('Accuracy')
    ax.set_title('Reliability Diagram (Llama-3.2) with 95% CI')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.4, 1.02); ax.set_ylim(0.4, 1.02)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig2_calibration_errorbars.pdf')

if __name__ == "__main__":
    plot_correlation_scatter()
    plot_calibration_rigorous()
    print("Figuras atualizadas.")