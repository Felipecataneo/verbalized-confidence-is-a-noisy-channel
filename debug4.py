import pandas as pd
import numpy as np

# Carrega dados
df = pd.read_csv("verbalized_ablations_final/results.csv")
df = df[df['verb_parsed'] == True].copy()

# Bins de confiança
bins = [0.0, 0.5, 0.7, 0.85, 0.95, 1.0]
labels = ['0-50%', '50-70%', '70-85%', '85-95%', '95-100%']
df['conf_bin'] = pd.cut(df['verbalized'], bins=bins, labels=labels)

print("="*60)
print("TESTE DE SIMPSON'S PARADOX")
print("="*60)

for model in df['model'].unique():
    print(f"\n>>> MODELO: {model.split('/')[-1]}")
    
    # Agrupa por bin
    stats = df[df['model'] == model].groupby('conf_bin', observed=False).agg({
        'is_correct': ['mean', 'count'],
        'verbalized': 'mean',
        'logit': 'mean'
    })
    
    # Formata para leitura fácil
    stats.columns = ['Accuracy', 'N', 'Avg_Verbal', 'Avg_Logit']
    stats['Accuracy'] = stats['Accuracy'] * 100
    
    print(stats)
    
    # Verifica monotonicidade
    accs = stats['Accuracy'].values
    # Ignora bins com N < 20 para evitar ruído
    valid_accs = stats[stats['N'] > 20]['Accuracy'].values
    
    is_monotonic = np.all(np.diff(valid_accs) >= -2.0) # Tolerância de 2%
    print(f"\n>> Comportamento Monotônico? {'SIM' if is_monotonic else 'NÃO (Trap Confirmada)'}")
    print("-" * 40)