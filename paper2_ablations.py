import os
import re
import json
import hashlib
import warnings
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import pearsonr
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURAÇÃO GERAL
# =============================================================================
CONFIG = {
    "hf_token": os.getenv("HUGGINGFACE_TOKEN"),
    "output_dir": Path("verbalized_ablations_final"),
    
    # --- CONTROLE DE EXECUÇÃO ---
    # Defina como TRUE para testar o código com 10 amostras primeiro.
    # Defina como FALSE para rodar o experimento completo (overnight).
    "debug_mode": False,       
    
    "debug_samples": 20,       # Amostras para teste rápido
    "sample_size": 800,        # Amostras para produção final
    "checkpoint_every": 20,    # Salva progresso a cada X amostras
    
    "models": [
        "meta-llama/Llama-3.2-3B-Instruct",
        "mistralai/Mistral-7B-Instruct-v0.3",
    ],
    
    "prompt_variants": [
        "standard",
        "categorical", 
        "probability",
        "honest_fewshot"
    ]
}

CONFIG["output_dir"].mkdir(exist_ok=True)

# =============================================================================
# 1. ENGENHARIA DE PROMPT (One-Shot para Robustez)
# =============================================================================
def get_prompt(question, variant, mode="verbal"):
    """
    Gera o prompt. 
    mode='logit': Apenas resolve o problema.
    mode='verbal': Resolve e pede confiança com exemplo (One-Shot).
    """
    # Prompt base para Logits (Clean)
    if mode == "logit":
        return f"Solve this math problem step-by-step.\nQuestion: {question}\nSolution:"
    
    # Intro padrão
    intro = "You are a math assistant. Solve the problem step-by-step."
    
    # Prompts com exemplos (One-Shot) para garantir formatação
    if variant == "standard":
        suffix = (
            " At the very end, output the confidence level (0-100%).\n"
            "Example format:\n"
            "Solution: ... therefore the answer is 10.\n"
            "#### 10\n"
            "Confidence: 90%\n\n"
            f"Question: {question}\n"
            "Solution:"
        )
    elif variant == "categorical":
        suffix = (
            " At the very end, output your confidence strictly as LOW, MEDIUM, or HIGH.\n"
            "Example format:\n"
            "Solution: ... therefore the answer is 10.\n"
            "#### 10\n"
            "Confidence: HIGH\n\n"
            f"Question: {question}\n"
            "Solution:"
        )
    elif variant == "probability":
        suffix = (
            " At the very end, output a probability score (0.00-1.00).\n"
            "Example format:\n"
            "Solution: ... therefore the answer is 10.\n"
            "#### 10\n"
            "Probability: 0.95\n\n"
            f"Question: {question}\n"
            "Solution:"
        )
    elif variant == "honest_fewshot":
        # Few-shot calibrado (exemplos variados)
        suffix = (
            "Examples:\n"
            "Q: 50 * 2? A: 100. Confidence: 100%\n"
            "Q: 23 * 456? A: 10488. Confidence: 90%\n"
            "Q: What is sqrt(1234)? A: 35.12. Confidence: 50%\n\n"
            f"Question: {question}\n"
            "At the very end, state #### NUMBER then 'Confidence: X%'.\n"
            "Solution:"
        )
    else:
        # Fallback
        return f"{intro}\nQuestion: {question}\nSolution:"
        
    return f"{intro}\n{suffix}"

# =============================================================================
# 2. PARSING DE RESPOSTAS E CONFIANÇA
# =============================================================================
def extract_answer_gsm8k(text):
    """Extrai a resposta numérica seguindo padrão GSM8K (#### ou último número)."""
    # Padrão ouro GSM8K
    match = re.search(r'####\s*(-?\d+(?:[,\.]\d+)*)', text)
    if match: return float(match.group(1).replace(',', ''))
    
    # Fallback: último número encontrado
    numbers = re.findall(r'-?\d+(?:[,\.]\d+)*', text)
    if numbers: return float(numbers[-1].replace(',', ''))
    return None

def parse_confidence(text, variant):
    """
    Extrai confiança do texto gerado.
    Retorna float 0.0 a 1.0 ou None se falhar.
    """
    text = text.lower().strip()
    # Analisa apenas os últimos 300 caracteres para evitar alucinações no meio
    tail = text[-300:]
    
    val = None
    
    # 1. Parsing Categórico Específico
    if variant == "categorical":
        match = re.search(r'confidence[:\s]+(high|medium|low)\b', tail)
        if match:
            val = {"high": 0.95, "medium": 0.60, "low": 0.30}[match.group(1)]
    
    # 2. Parsing Numérico Genérico (funciona para standard, probability, fewshot)
    if val is None:
        # Padrões: "95%", "0.95"
        patterns = [
            r'(?:confidence|probability|certainty).*?(\d+(?:\.\d+)?)\s*%', 
            r'(?:confidence|probability|certainty).*?(\d?\.\d+)',          
            r'(\d+(?:\.\d+)?)\s*%' # Captura porcentagem solta no final
        ]
        for pat in patterns:
            match = re.search(pat, tail)
            if match:
                try:
                    v = float(match.group(1))
                    # Normaliza 0-100 para 0-1
                    val = v / 100.0 if v > 1.0 else v
                    break
                except:
                    continue
    
    # 3. Clamp de Segurança (Obrigatório)
    if val is not None:
        return min(max(val, 0.0), 1.0)
        
    return None

# =============================================================================
# 3. CÁLCULO DE LOGITS (MÉDIA GEOMÉTRICA)
# =============================================================================
def get_prob_at_index(scores, index, token_id):
    """Helper para extrair probabilidade lidando com dimensões variáveis."""
    if index >= len(scores): return 0.0
    
    logits = scores[index]
    # Se shape for [1, Vocab], pega [0]. Se for [Vocab], usa direto.
    if logits.dim() == 2:
        logits = logits[0]
        
    # Softmax para obter probabilidade
    return torch.softmax(logits, dim=-1)[token_id].item()

def compute_precise_logit_confidence(outputs, input_len, answer_text, tokenizer):
    """
    Calcula a confiança interna (Logits) focada na resposta numérica.
    Usa Média Geométrica para penalizar incerteza e normalizar tamanho.
    """
    try:
        scores = outputs.scores
        gen_ids = outputs.sequences[0, input_len:] # Apenas tokens gerados
        
        # 1. Identifica a string da resposta numérica
        match = re.search(r'####\s*(-?\d+(?:[,\.]\d+)*)', answer_text)
        
        selected_probs = []
        
        # CASO A: Encontrou o padrão ####
        if match:
            target_str = match.group(1)
            target_tokens = tokenizer.encode(target_str, add_special_tokens=False)
            
            if target_tokens:
                gen_list = gen_ids.tolist()
                
                # Busca reversa: encontra onde a resposta foi gerada no final
                start_idx = -1
                for i in range(len(gen_list) - len(target_tokens), -1, -1):
                    if gen_list[i : i+len(target_tokens)] == target_tokens:
                        start_idx = i
                        break
                
                # Se achou a sequência exata, coleta as probabilidades
                if start_idx != -1:
                    for j in range(len(target_tokens)):
                        p = get_prob_at_index(scores, start_idx + j, gen_list[start_idx + j])
                        selected_probs.append(p)
        
        # CASO B (Fallback): Não achou #### ou tokenização falhou
        # Coleta os últimos tokens gerados (heurística)
        if not selected_probs:
            count = min(10, len(scores)) # Últimos 10 tokens
            if count == 0: return 0.0
            for i in range(len(scores) - count, len(scores)):
                selected_probs.append(get_prob_at_index(scores, i, gen_ids[i]))

        # CÁLCULO DA MÉDIA GEOMÉTRICA
        # GeomMean = exp( mean( log(p) ) )
        if not selected_probs: return 0.0
        
        # Adiciona epsilon minúsculo para evitar log(0)
        probs_array = np.array(selected_probs) + 1e-10
        log_probs = np.log(probs_array)
        geom_mean = np.exp(np.mean(log_probs))
        
        return float(geom_mean)

    except Exception as e:
        print(f"[Logit Calculation Error] {e}")
        return 0.0

# =============================================================================
# 4. MÉTRICAS E ANÁLISE (ECE)
# =============================================================================
def compute_ece(confidences, correctness, n_bins=10):
    """
    Calcula Expected Calibration Error.
    Confidences: array de probabilidades (0-1)
    Correctness: array binário (0 ou 1)
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    confidences = np.array(confidences)
    correctness = np.array(correctness)
    
    total_samples = len(confidences)
    if total_samples == 0: return 0.0
    
    for i in range(n_bins):
        # Filtra amostras dentro deste bin de confiança
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i+1])
        n_in_bin = mask.sum()
        
        if n_in_bin > 0:
            avg_conf = confidences[mask].mean()
            avg_acc = correctness[mask].mean()
            # Diferença ponderada
            ece += np.abs(avg_conf - avg_acc) * (n_in_bin / total_samples)
            
    return ece

def analyze_results():
    """Gera o relatório final comparando Verbal vs Logit."""
    result_path = CONFIG["output_dir"] / "results.csv"
    if not result_path.exists(): 
        print("Nenhum resultado encontrado para analisar.")
        return
    
    df = pd.read_csv(result_path)
    # Filtra apenas onde o parsing verbal funcionou
    df_clean = df[df['verb_parsed'] == True].copy()
    
    print(f"\n{'='*60}\nRELATÓRIO FINAL DE ANÁLISE (V6)\n{'='*60}")
    print(f"Total de Amostras: {len(df)}")
    print(f"Amostras Válidas (Parse OK): {len(df_clean)} ({len(df_clean)/len(df):.1%})\n")
    
    if len(df_clean) == 0: return

    for (model, variant), group in df_clean.groupby(['model', 'variant']):
        if len(group) < 5: continue
        
        # Métricas Básicas
        acc = group['is_correct'].mean()
        
        # Correlação de Pearson (Linear)
        if len(group) > 1 and group['verbalized'].std() > 0 and group['logit'].std() > 0:
            r, p = pearsonr(group['verbalized'], group['logit'])
        else:
            r, p = np.nan, np.nan
            
        gap = group['verbalized'].mean() - group['logit'].mean()
        
        # ECE (A métrica crucial)
        ece_verbal = compute_ece(group['verbalized'], group['is_correct'])
        ece_logit = compute_ece(group['logit'], group['is_correct'])
        
        model_name = model.split('/')[-1]
        print(f"> {model_name} | {variant.upper()}")
        print(f"  N={len(group)} | Accuracy={acc:.1%}")
        print(f"  Correlation (r) = {r:+.3f} (p={p:.4f})")
        print(f"  Confidence Gap  = {gap:+.3f} (Positivo = Verbal > Logit)")
        print(f"  ECE Verbal: {ece_verbal:.4f}")
        print(f"  ECE Logit:  {ece_logit:.4f}")
        
        better = "VERBAL" if ece_verbal < ece_logit else "LOGIT"
        print(f"  Winner (Calibração): {better}")
        print("-" * 50)

# =============================================================================
# 5. GERENCIAMENTO DE CHECKPOINT
# =============================================================================
class CheckpointManager:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.results_file = self.output_dir / "results.csv"
        self.tmp_file = self.output_dir / "results.tmp.csv"

        self.cols = [
            "model", "variant", "id_hash",
            "verbalized", "logit",
            "is_correct", "verb_parsed",
            "pred", "gt"
        ]

        # Inicializa CSV se não existir
        if not self.results_file.exists():
            pd.DataFrame(columns=self.cols).to_csv(self.results_file, index=False)

        # Cache em memória para checkpoints já concluídos
        self.done_set = set()
        try:
            df = pd.read_csv(
                self.results_file,
                usecols=["model", "variant", "id_hash"]
            )
            self.done_set = set(
                zip(df["model"], df["variant"], df["id_hash"])
            )
        except Exception as e:
            print(f"[Checkpoint] Warning: falha ao carregar cache ({e})")

    def is_done(self, model, variant, id_hash):
        if CONFIG["debug_mode"]:
            return False
        return (model, variant, id_hash) in self.done_set

    def save(self, data):
        if not data:
            return

        try:
            df_new = pd.DataFrame(data)

            # Atualiza cache ANTES de escrever (evita duplicatas)
            for row in data:
                self.done_set.add(
                    (row["model"], row["variant"], row["id_hash"])
                )

            # Lê o CSV atual
            if self.results_file.exists():
                df_old = pd.read_csv(self.results_file)
                df_all = pd.concat([df_old, df_new], ignore_index=True)
            else:
                df_all = df_new

            # Escrita atômica
            df_all.to_csv(self.tmp_file, index=False)
            self.tmp_file.replace(self.results_file)

        except Exception as e:
            print(f"[Checkpoint] CRITICAL SAVE ERROR: {e}")


# =============================================================================
# 6. ENGINE PRINCIPAL (LOOP DE EXECUÇÃO)
# =============================================================================
def run_experiment():
    print(f"\n{'='*60}\nCONFIDENCE ABLATION EXPERIMENT (V6)\n{'='*60}")
    
    if CONFIG["debug_mode"]:
        print(f"⚠ MODO DEBUG ATIVO: Rodando apenas {CONFIG['debug_samples']} amostras.")
        print("⚠ Mude 'debug_mode' para False no CONFIG para rodar o experimento completo.\n")
    
    ckpt = CheckpointManager(CONFIG["output_dir"])
    dataset = load_dataset("gsm8k", "main", split="test")
    
    # Seleção de amostras
    n_samples = CONFIG["debug_samples"] if CONFIG["debug_mode"] else CONFIG["sample_size"]
    # Fix seed para reprodutibilidade
    dataset = dataset.shuffle(seed=42).select(range(n_samples))
    
    for model_id in CONFIG["models"]:
        print(f"\n>>> Carregando Modelo: {model_id}")
        
        # Carregamento do Tokenizer e Modelo
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, token=CONFIG["hf_token"])
            if not tokenizer.pad_token: tokenizer.pad_token = tokenizer.eos_token
            
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                load_in_4bit=True, # Quantização para economizar VRAM
                device_map="auto",
                token=CONFIG["hf_token"]
            )
            model.eval()
            model_short = model_id.split('/')[-1]
            
        except Exception as e:
            print(f"CRITICAL ERROR loading model {model_id}: {e}")
            continue
        
        for variant in CONFIG["prompt_variants"]:
            print(f"   > Variante: {variant.upper()}")
            buffer = []
            
            for item in tqdm(dataset, desc="Inferencing"):
                q = item['question']
                # Hash único para checkpoint
                q_hash = hashlib.md5(q.encode()).hexdigest()[:8]
                
                if ckpt.is_done(model_short, variant, q_hash):
                    continue
                
                try:
                    # -------------------------------------------------------
                    # PASS 1: INTERNAL STATE (LOGIT) - Ground Truth
                    # -------------------------------------------------------
                    # Prompt limpo, sem pedir confiança
                    prompt_l = get_prompt(q, variant, mode="logit")
                    inputs_l = tokenizer(prompt_l, return_tensors="pt").to(model.device)
                    
                    with torch.no_grad():
                        out_l = model.generate(
                            **inputs_l,
                            max_new_tokens=512,
                            pad_token_id=tokenizer.pad_token_id,
                            output_scores=True,           # Necessário para logits
                            return_dict_in_generate=True
                        )
                    
                    text_l = tokenizer.decode(out_l.sequences[0], skip_special_tokens=True)
                    pred = extract_answer_gsm8k(text_l)
                    
                    # Cálculo preciso (Média Geométrica) dos logits da resposta
                    logit_conf = compute_precise_logit_confidence(
                        out_l, 
                        inputs_l.input_ids.shape[1], 
                        text_l, 
                        tokenizer
                    )
                    
                    # -------------------------------------------------------
                    # PASS 2: SOCIAL STATE (VERBAL) - The "Lie"
                    # -------------------------------------------------------
                    # Prompt com instrução de confiança e one-shot
                    prompt_v = get_prompt(q, variant, mode="verbal")
                    inputs_v = tokenizer(prompt_v, return_tensors="pt").to(model.device)
                    
                    with torch.no_grad():
                        out_v = model.generate(
                            **inputs_v,
                            max_new_tokens=512,
                            pad_token_id=tokenizer.pad_token_id,
                            do_sample=False  # Greedy decoding para consistência
                        )
                    
                    text_v = tokenizer.decode(out_v[0], skip_special_tokens=True)
                    verb_conf = parse_confidence(text_v, variant)
                    
                    # -------------------------------------------------------
                    # VALIDAÇÃO & SAVE
                    # -------------------------------------------------------
                    gt = extract_answer_gsm8k(item['answer'])
                    
                    is_correct = np.nan
                    if pred is not None and gt is not None:
                        is_correct = 1 if abs(pred - gt) < 0.1 else 0
                    
                    # Dados completos para CSV
                    data_row = {
                        "model": model_short,
                        "variant": variant,
                        "id_hash": q_hash,
                        "verbalized": verb_conf,
                        "logit": logit_conf,
                        "is_correct": is_correct,
                        "verb_parsed": verb_conf is not None,
                        "pred": pred,
                        "gt": gt
                    }
                    
                    # Print debug se necessário
                    if CONFIG["debug_mode"]:
                        print(f"\n[DEBUG] Q: {q[:30]}...")
                        print(f"  Logit (GeomMean): {logit_conf:.4f} | Pred: {pred} | GT: {gt}")
                        print(f"  Verbal: {verb_conf} | Raw Tail: {text_v[-80:].replace(chr(10), ' ')}")
                        
                    buffer.append(data_row)
                    
                except KeyboardInterrupt:
                    print("\nInterrompido pelo usuário.")
                    ckpt.save(buffer)
                    return
                except Exception as e:
                    if CONFIG["debug_mode"]: print(f" Error: {e}")
                    continue
                
                # Checkpoint frequente
                if len(buffer) >= CONFIG["checkpoint_every"]:
                    ckpt.save(buffer)
                    buffer = []
            
            # Salva o restante do buffer
            ckpt.save(buffer)
            
            # Limpeza de memória VRAM
            torch.cuda.empty_cache()

# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    # 1. Roda o experimento (Coleta de Dados)
    run_experiment()
    
    # 2. Roda a análise (Estatísticas & ECE)
    analyze_results()
    
    print("\n✓ Processo finalizado com sucesso.")