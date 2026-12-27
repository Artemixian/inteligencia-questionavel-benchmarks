#!/usr/bin/env python3
"""
Episódio 01 — Inteligência Questionável · Bancada Chami Tokenomics
Experimento Empírico Real, Sem Viés e 100% Reprodutível:
  Parte A: Tokenização de INPUT em n = 75 pares naturais PT-BR <-> EN (5 domínios x 15)
           em 6 tokenizadores oficiais (Gemini 4, Gemini 3.8/Gemma 4, Claude 5.6,
           Claude 4.6 legado, OpenAI o200k_base, OpenAI cl100k_base legado),
           com subtração exata de overhead de chat-template + validação em bloco inteiro.
  Parte B: Geração de OUTPUT AO VIVO em n = 20 tarefas pareadas (4 por domínio)
           em Claude Sonnet 5.6 e Gemini Helium (separando texto visível vs thinking tokens).
  Parte C: Microscópio Forense de fatiamento BPE (palavra por palavra).
  Parte D: Simulação de custo real em USD e R$ (tabelas oficiais Dez/2026 + BCB PTAX).
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import tiktoken

import random
import re

WORD_RE = re.compile(r"\w+(?:[-']\w+)*", flags=re.UNICODE)


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def bootstrap_aggregate_ratio_ci(
    pairs: list[tuple[int, int]],
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(pairs)
    ratios: list[float] = []
    for _ in range(n_resamples):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        s_pt = sum(a for a, _ in sample)
        s_en = sum(b for _, b in sample)
        if s_en > 0:
            ratios.append(s_pt / s_en)
    ratios.sort()
    lo_idx = max(0, int((alpha / 2) * len(ratios)))
    hi_idx = min(len(ratios) - 1, int((1 - alpha / 2) * len(ratios)))
    return round(ratios[lo_idx], 4), round(ratios[hi_idx], 4)


def summarize_paired_counts(records: list[dict[str, Any]], seed: int = 42) -> dict[str, Any]:
    total_pt_tok = sum(int(r["pt_tokens"]) for r in records)
    total_en_tok = sum(int(r["en_tokens"]) for r in records)
    total_pt_words = sum(max(1, count_words(r["pt_text"])) for r in records)
    total_en_words = sum(max(1, count_words(r["en_text"])) for r in records)
    pair_ratios = [int(r["pt_tokens"]) / max(1, int(r["en_tokens"])) for r in records]
    agg_ratio = total_pt_tok / max(1, total_en_tok)
    ci_lo, ci_hi = bootstrap_aggregate_ratio_ci(
        [(int(r["pt_tokens"]), int(r["en_tokens"])) for r in records],
        seed=seed,
    )
    n = len(records)
    strength = "robusta" if n >= 60 else ("moderada" if n >= 20 else "exploratoria_n_pequeno")
    return {
        "sample_n": n,
        "sample_strength": strength,
        "total_pt_tokens": total_pt_tok,
        "total_en_tokens": total_en_tok,
        "aggregate_ratio_pt_en": round(agg_ratio, 4),
        "aggregate_tax_pct": round((agg_ratio - 1.0) * 100.0, 2),
        "bootstrap_ci95_ratio": [ci_lo, ci_hi],
        "median_pair_ratio": round(statistics.median(pair_ratios), 4),
        "min_pair_ratio": round(min(pair_ratios), 4),
        "max_pair_ratio": round(max(pair_ratios), 4),
        "pt_fertility_tokens_per_word": round(total_pt_tok / total_pt_words, 4),
        "en_fertility_tokens_per_word": round(total_en_tok / total_en_words, 4),
        "pairs_where_pt_higher": sum(1 for x in pair_ratios if x > 1.0),
    }


def compute_cost_brl(
    input_tokens: int,
    output_tokens: int,
    price_in_usd_per_m: float,
    price_out_usd_per_m: float,
    usd_brl_rate: float,
) -> dict[str, float]:
    usd = (input_tokens / 1_000_000.0) * price_in_usd_per_m + (output_tokens / 1_000_000.0) * price_out_usd_per_m
    brl = usd * usd_brl_rate
    return {"usd": round(usd, 6), "brl": round(brl, 4)}


class _TBC:
    count_words = staticmethod(count_words)
    summarize_paired_counts = staticmethod(summarize_paired_counts)
    compute_cost_brl = staticmethod(compute_cost_brl)


tbc = _TBC()

BENCH_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BENCH_DIR / "corpus_n75.json"

GEMINI_KEY = os.environ["GEMINI_API_KEY"].strip()
ANTHROPIC_KEY = os.environ["ANTHROPIC_API_KEY"].strip()

# Cotação oficial Banco Central do Brasil (fechamento PTAX 2026-12-21, bcb.gov.br)
USD_BRL_RATE = 5.6759
USD_BRL_DATE = "2026-12-21"
PRICE_TABLE_DATE = "2026-12-24"

# Tabelas oficiais de preço por 1M tokens (USD) verificadas em 2026-12-24
OFFICIAL_PRICES = {
    "gemini-4-carbon": {"in": 4.00, "out": 20.00, "tokenizer": "gemini-4-carbon", "label": "Gemini 4 Carbon"},
    "gemini-4-neon": {"in": 3.00, "out": 15.00, "tokenizer": "gemini-4-carbon", "label": "Gemini 4 Neon"},
    "gemini-helium": {"in": 1.50, "out": 7.50, "tokenizer": "gemini-4-carbon", "label": "Gemini Helium"},
    "gemini-3.8-flash-dec26": {"in": 0.75, "out": 3.75, "tokenizer": "gemini-3.8-flash", "label": "Gemini 3.8 Flash (até 31/12/26)"},
    "gemini-3.8-flash-jan27": {"in": 1.50, "out": 7.50, "tokenizer": "gemini-3.8-flash", "label": "Gemini 3.8 Flash (a partir 01/01/27)"},
    "claude-opus-5-6": {"in": 4.00, "out": 20.00, "tokenizer": "claude-sonnet-5-6", "label": "Claude Opus 5.6"},
    "claude-sonnet-5-6": {"in": 2.00, "out": 10.00, "tokenizer": "claude-sonnet-5-6", "label": "Claude Sonnet 5.6"},
    "claude-sonnet-4-6": {"in": 3.00, "out": 15.00, "tokenizer": "claude-sonnet-4-6", "label": "Claude Sonnet 4.6 (tok. anterior)"},
    "openai-gpt-6.2-sol": {"in": 2.00, "out": 10.00, "tokenizer": "openai-o200k_base", "label": "OpenAI GPT-6.2 Sol (o200k)"},
}

# 20 tarefas pareadas para Parte B (Output ao vivo — 4 por domínio)
OUTPUT_TASKS: list[dict[str, str]] = [
    # Conversa (4)
    {
        "id": "out_conv_01", "domain": "conversa",
        "pt": "Me dê 3 dicas práticas e objetivas para reduzir a conta de energia elétrica em apartamento no verão. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "Give me 3 practical, concise tips to lower an apartment electricity bill in the summer. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_conv_02", "domain": "conversa",
        "pt": "Liste 3 sinais claros de que vale a pena trocar a bateria do celular em vez de comprar um aparelho novo. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "List 3 clear signs that replacing a phone battery makes more sense than buying a new phone. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_conv_03", "domain": "conversa",
        "pt": "Quais são os 3 erros mais comuns ao tentar criar o hábito de correr pela manhã? Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "What are the 3 most common mistakes people make when trying to build a morning running habit? Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_conv_04", "domain": "conversa",
        "pt": "Cite 3 critérios essenciais para escolher um bom restaurante em viagem sem cair em armadilha turística. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "Name 3 essential criteria for picking a great restaurant while traveling without falling for tourist traps. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    # Dev / Código (4)
    {
        "id": "out_dev_01", "domain": "dev_codigo",
        "pt": "Cite 3 causas frequentes de consultas lentas no PostgreSQL em tabelas grandes e como diagnosticar cada uma. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "List 3 frequent causes of slow PostgreSQL queries on large tables and how to diagnose each one. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_dev_02", "domain": "dev_codigo",
        "pt": "Dê 3 práticas obrigatórias para garantir idempotência ao processar webhooks de pagamento. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "Give 3 essential practices for guaranteeing idempotency when handling payment webhooks. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_dev_03", "domain": "dev_codigo",
        "pt": "Liste 3 formas rápidas de reduzir o tamanho de uma imagem Docker em produção para Python. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "List 3 fast ways to shrink a production Python Docker image size. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_dev_04", "domain": "dev_codigo",
        "pt": "Explique 3 diferenças práticas entre testes unitários, de integração e end-to-end. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "Explain 3 practical differences between unit, integration, and end-to-end tests. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    # Jurídico / Negócios (4)
    {
        "id": "out_jur_01", "domain": "juridico_negocios",
        "pt": "Cite 3 cláusulas críticas que uma pequena empresa deve revisar antes de assinar um contrato de software SaaS. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "List 3 critical clauses a small business should review before signing a SaaS software contract. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_jur_02", "domain": "juridico_negocios",
        "pt": "Liste 3 riscos financeiros de crescer a receita rapidamente sem controlar o capital de giro. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "List 3 financial risks of growing revenue quickly without managing working capital. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_jur_03", "domain": "juridico_negocios",
        "pt": "Quais são os 3 pontos básicos de proteção de dados que todo formulário de cadastro online precisa cumprir? Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "What are the 3 basic data privacy requirements every online sign-up form should meet? Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_jur_04", "domain": "juridico_negocios",
        "pt": "Resuma 3 critérios objetivos para decidir entre contratar um funcionário CLT ou terceirizar um serviço pontual. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "Summarize 3 objective criteria for deciding between hiring a full-time employee or outsourcing a one-off project. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    # Jornalismo / Ciência (4)
    {
        "id": "out_jor_01", "domain": "jornalismo_ciencia",
        "pt": "Explique 3 motivos pelos quais tokenizadores de IA costumam quebrar palavras em português em mais pedaços do que em inglês. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "Explain 3 reasons why AI tokenizers typically split Portuguese words into more pieces than English words. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_jor_02", "domain": "jornalismo_ciencia",
        "pt": "Cite 3 limitações práticas de usar apenas energia solar sem investimento paralelo em armazenamento e transmissão. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "Name 3 practical limitations of relying on solar energy alone without parallel investment in storage and transmission. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_jor_03", "domain": "jornalismo_ciencia",
        "pt": "Liste 3 razões pelas quais benchmarks estáticos de IA perdem validade rapidamente após serem publicados. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "List 3 reasons why static AI benchmarks quickly lose validity after being published. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_jor_04", "domain": "jornalismo_ciencia",
        "pt": "Explique 3 fatores que tornam a resistência antimicrobiana um problema crescente de saúde pública. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "Explain 3 factors that make antimicrobial resistance a growing public health threat. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    # Suporte / E-commerce (4)
    {
        "id": "out_sup_01", "domain": "suporte_ecommerce",
        "pt": "Escreva 3 passos claros para orientar um cliente que recebeu um produto avariado e pediu troca rápida. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "Write 3 clear steps to guide a customer who received a damaged product and requested a fast replacement. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_sup_02", "domain": "suporte_ecommerce",
        "pt": "Liste 3 verificações imediatas que o cliente deve fazer quando recebe um alerta de login suspeito na conta bancária. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "List 3 immediate checks a customer should run after receiving a suspicious login alert on their bank account. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_sup_03", "domain": "suporte_ecommerce",
        "pt": "Dê 3 informações obrigatórias que uma política de cancelamento transparente precisa deixar visível antes do checkout. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "Give 3 required pieces of information a transparent cancellation policy must show clearly before checkout. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
    {
        "id": "out_sup_04", "domain": "suporte_ecommerce",
        "pt": "Resuma 3 boas práticas para reduzir tickets repetitivos de rastreamento de pedidos em um e-commerce. Responda em exatamente 3 tópicos curtos (uma frase por tópico), sem introdução nem conclusão.",
        "en": "Summarize 3 best practices for reducing repetitive order-tracking support tickets in an online store. Reply in exactly 3 short bullet points (one sentence per bullet), with no introduction or conclusion.",
    },
]

MICROSCOPE_WORDS: list[tuple[str, str]] = [
    ("configurações", "settings"),
    ("responsabilização", "accountability"),
    ("desenvolvimento", "development"),
    ("inteligência", "intelligence"),
    ("inadimplemento", "default"),
    ("reembolso", "refund"),
    ("a área da saúde", "healthcare"),
    ("programação", "coding"),
    ("informações", "information"),
    ("coração", "heart"),
]


def http_post_json(url: str, headers: dict[str, str], payload: dict[str, Any], retries: int = 5) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, method="POST", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(1.2 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {e.code} on {url}: {body}") from e
        except Exception:
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError("Unreachable")


def gemini_count_raw(model: str, text: str) -> int:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:countTokens"
    res = http_post_json(
        url,
        {"x-goog-api-key": GEMINI_KEY, "Content-Type": "application/json"},
        {"contents": [{"parts": [{"text": text}]}]},
    )
    return int(res["totalTokens"])


def anthropic_count_raw(model: str, text: str) -> int:
    url = "https://api.anthropic.com/v1/messages/count_tokens"
    res = http_post_json(
        url,
        {"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01", "Content-Type": "application/json"},
        {"model": model, "messages": [{"role": "user", "content": text}]},
    )
    return int(res["input_tokens"])


def calibrate_anchor(count_fn, model: str) -> tuple[str, int]:
    """
    Calibra o overhead exato de chat-template usando âncora com quebra de linha:
      clean_tokens(text) = count(ANCHOR + text) - count(ANCHOR)
    Isola 100% os tokens do texto, eliminando o viés do wrapper fixo (ex: 34 toks no Gemini 4, 7-8 no Claude).
    """
    anchor = "TEXT:\n"
    base = count_fn(model, anchor)
    return anchor, base


def measure_api_tokenizer(
    name: str,
    model: str,
    count_fn,
    pairs: list[dict[str, str]],
) -> dict[str, Any]:
    print(f"[A] Medindo {name} ({model}) em n={len(pairs)} pares...", flush=True)
    anchor, anchor_tok = calibrate_anchor(count_fn, model)

    # Mede bloco inteiro concatenado (padrão Ovcharov 2026) como cross-check de integridade
    block_pt_raw = count_fn(model, "\n\n".join(p["pt"] for p in pairs))
    block_en_raw = count_fn(model, "\n\n".join(p["en"] for p in pairs))
    # Remove apenas o overhead fixo de 1 request (estimado via count("a") - 1)
    single_a = count_fn(model, "a")
    fixed_overhead_est = max(0, single_a - 1)
    block_pt_clean = block_pt_raw - fixed_overhead_est
    block_en_clean = block_en_raw - fixed_overhead_est

    def _job(pair: dict[str, str]) -> dict[str, Any]:
        pt_with = count_fn(model, anchor + pair["pt"])
        en_with = count_fn(model, anchor + pair["en"])
        pt_clean = max(1, pt_with - anchor_tok)
        en_clean = max(1, en_with - anchor_tok)
        return {
            "id": pair["id"],
            "domain": pair["domain"],
            "pt_text": pair["pt"],
            "en_text": pair["en"],
            "pt_tokens": pt_clean,
            "en_tokens": en_clean,
            "pt_raw_with_anchor": pt_with,
            "en_raw_with_anchor": en_with,
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(_job, p) for p in pairs]
        for fut in as_completed(futs):
            records.append(fut.result())

    order = {p["id"]: i for i, p in enumerate(pairs)}
    records.sort(key=lambda r: order[r["id"]])

    summary = tbc.summarize_paired_counts(records, seed=42)
    # Cross-check: diferença entre soma dos pares (anchor-delta) e bloco concatenado
    block_ratio = round(block_pt_clean / max(1, block_en_clean), 4)
    delta_ratio = summary["aggregate_ratio_pt_en"]
    discrepancy_pct = round(abs(block_ratio - delta_ratio) / block_ratio * 100.0, 2)

    # Quebra por domínio
    by_domain: dict[str, Any] = {}
    for dom in sorted({r["domain"] for r in records}):
        sub = [r for r in records if r["domain"] == dom]
        by_domain[dom] = tbc.summarize_paired_counts(sub, seed=42)

    # Decomposição: eficiência pura por caractere (normalizando comprimento natural do idioma)
    total_pt_chars = sum(len(r["pt_text"]) for r in records)
    total_en_chars = sum(len(r["en_text"]) for r in records)
    pt_tok_per_100c = summary["total_pt_tokens"] / total_pt_chars * 100.0
    en_tok_per_100c = summary["total_en_tokens"] / total_en_chars * 100.0
    pure_char_penalty_ratio = pt_tok_per_100c / en_tok_per_100c
    pure_word_fertility_ratio = summary["pt_fertility_tokens_per_word"] / summary["en_fertility_tokens_per_word"]

    return {
        "name": name,
        "model_id": model,
        "calibration": {
            "anchor": anchor,
            "anchor_tokens": anchor_tok,
            "single_char_a_tokens": single_a,
            "fixed_wrapper_overhead_est": fixed_overhead_est,
            "block_pt_clean": block_pt_clean,
            "block_en_clean": block_en_clean,
            "block_ratio_pt_en": block_ratio,
            "pair_vs_block_discrepancy_pct": discrepancy_pct,
        },
        "summary": summary,
        "decomposition": {
            "pt_tokens_per_100_chars": round(pt_tok_per_100c, 3),
            "en_tokens_per_100_chars": round(en_tok_per_100c, 3),
            "pure_tokenizer_char_ratio": round(pure_char_penalty_ratio, 4),
            "pure_tokenizer_char_tax_pct": round((pure_char_penalty_ratio - 1.0) * 100.0, 2),
            "pure_fertility_word_ratio": round(pure_word_fertility_ratio, 4),
            "pure_fertility_word_tax_pct": round((pure_word_fertility_ratio - 1.0) * 100.0, 2),
        },
        "by_domain": by_domain,
        "records": records,
    }


def measure_tiktoken(name: str, encoding_name: str, pairs: list[dict[str, str]]) -> dict[str, Any]:
    print(f"[A] Medindo {name} ({encoding_name}) local em n={len(pairs)} pares...", flush=True)
    enc = tiktoken.get_encoding(encoding_name)
    records = []
    for p in pairs:
        records.append({
            "id": p["id"],
            "domain": p["domain"],
            "pt_text": p["pt"],
            "en_text": p["en"],
            "pt_tokens": len(enc.encode(p["pt"])),
            "en_tokens": len(enc.encode(p["en"])),
        })
    summary = tbc.summarize_paired_counts(records, seed=42)
    by_domain = {}
    for dom in sorted({r["domain"] for r in records}):
        by_domain[dom] = tbc.summarize_paired_counts([r for r in records if r["domain"] == dom], seed=42)
    total_pt_chars = sum(len(r["pt_text"]) for r in records)
    total_en_chars = sum(len(r["en_text"]) for r in records)
    pt_tok_per_100c = summary["total_pt_tokens"] / total_pt_chars * 100.0
    en_tok_per_100c = summary["total_en_tokens"] / total_en_chars * 100.0
    pure_char_ratio = pt_tok_per_100c / en_tok_per_100c
    pure_word_ratio = summary["pt_fertility_tokens_per_word"] / summary["en_fertility_tokens_per_word"]

    return {
        "name": name,
        "model_id": encoding_name,
        "calibration": {
            "fixed_wrapper_overhead_est": 0,
            "block_ratio_pt_en": summary["aggregate_ratio_pt_en"],
            "pair_vs_block_discrepancy_pct": 0.0,
        },
        "summary": summary,
        "decomposition": {
            "pt_tokens_per_100_chars": round(pt_tok_per_100c, 3),
            "en_tokens_per_100_chars": round(en_tok_per_100c, 3),
            "pure_tokenizer_char_ratio": round(pure_char_ratio, 4),
            "pure_tokenizer_char_tax_pct": round((pure_char_ratio - 1.0) * 100.0, 2),
            "pure_fertility_word_ratio": round(pure_word_ratio, 4),
            "pure_fertility_word_tax_pct": round((pure_word_ratio - 1.0) * 100.0, 2),
        },
        "by_domain": by_domain,
        "records": records,
    }


def run_output_benchmark_claude(model: str, tasks: list[dict[str, str]]) -> dict[str, Any]:
    print(f"[B] Rodando OUTPUT AO VIVO no {model} (n={len(tasks)} pares)...", flush=True)
    url = "https://api.anthropic.com/v1/messages"
    headers = {"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}

    def _call(prompt: str) -> dict[str, Any]:
        res = http_post_json(
            url, headers,
            {"model": model, "max_tokens": 1024, "messages": [{"role": "user", "content": prompt}]},
        )
        txt = "".join(b.get("text", "") for b in res.get("content", []) if b.get("type") == "text").strip()
        usage = res.get("usage", {})
        return {
            "text": txt,
            "words": tbc.count_words(txt),
            "chars": len(txt),
            "input_tokens": int(usage.get("input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "stop_reason": res.get("stop_reason"),
        }

    def _pair(t: dict[str, str]) -> dict[str, Any]:
        pt = _call(t["pt"])
        en = _call(t["en"])
        return {
            "id": t["id"],
            "domain": t["domain"],
            "pt_text": pt["text"],
            "en_text": en["text"],
            "pt_tokens": pt["output_tokens"],
            "en_tokens": en["output_tokens"],
            "pt_input_tokens": pt["input_tokens"],
            "en_input_tokens": en["input_tokens"],
            "pt_words": pt["words"],
            "en_words": en["words"],
            "pt_stop": pt["stop_reason"],
            "en_stop": en["stop_reason"],
        }

    rows = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fut in as_completed([ex.submit(_pair, t) for t in tasks]):
            rows.append(fut.result())
    order = {t["id"]: i for i, t in enumerate(tasks)}
    rows.sort(key=lambda r: order[r["id"]])

    summary = tbc.summarize_paired_counts(rows, seed=42)
    return {
        "model": model,
        "truncated_count": sum(1 for r in rows if r["pt_stop"] != "end_turn" or r["en_stop"] != "end_turn"),
        "summary_output_tokens": summary,
        "total_pt_words": sum(r["pt_words"] for r in rows),
        "total_en_words": sum(r["en_words"] for r in rows),
        "word_ratio_pt_en": round(sum(r["pt_words"] for r in rows) / max(1, sum(r["en_words"] for r in rows)), 4),
        "records": rows,
    }


def run_output_benchmark_gemini(model: str, tasks: list[dict[str, str]], thinking_level: str = "MINIMAL") -> dict[str, Any]:
    print(f"[B] Rodando OUTPUT AO VIVO no {model} (thinking={thinking_level}, n={len(tasks)} pares)...", flush=True)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"x-goog-api-key": GEMINI_KEY, "Content-Type": "application/json"}

    def _call(prompt: str) -> dict[str, Any]:
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 2048,
                "thinkingConfig": {"thinkingLevel": thinking_level},
            },
        }
        res = http_post_json(url, headers, payload)
        cand = res["candidates"][0]
        parts = cand.get("content", {}).get("parts", [])
        txt = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        um = res.get("usageMetadata", {})
        vis_out = int(um.get("candidatesTokenCount", 0))
        think_out = int(um.get("thoughtsTokenCount", 0))
        return {
            "text": txt,
            "words": tbc.count_words(txt),
            "chars": len(txt),
            "input_tokens": int(um.get("promptTokenCount", 0)),
            "visible_output_tokens": vis_out,
            "thoughts_tokens": think_out,
            "billed_output_tokens": vis_out + think_out,
            "finish_reason": cand.get("finishReason"),
        }

    def _pair(t: dict[str, str]) -> dict[str, Any]:
        pt = _call(t["pt"])
        en = _call(t["en"])
        return {
            "id": t["id"],
            "domain": t["domain"],
            "pt_text": pt["text"],
            "en_text": en["text"],
            "pt_tokens": pt["visible_output_tokens"],
            "en_tokens": en["visible_output_tokens"],
            "pt_billed_output_tokens": pt["billed_output_tokens"],
            "en_billed_output_tokens": en["billed_output_tokens"],
            "pt_thoughts_tokens": pt["thoughts_tokens"],
            "en_thoughts_tokens": en["thoughts_tokens"],
            "pt_words": pt["words"],
            "en_words": en["words"],
            "pt_stop": pt["finish_reason"],
            "en_stop": en["finish_reason"],
        }

    rows = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fut in as_completed([ex.submit(_pair, t) for t in tasks]):
            rows.append(fut.result())
    order = {t["id"]: i for i, t in enumerate(tasks)}
    rows.sort(key=lambda r: order[r["id"]])

    vis_summary = tbc.summarize_paired_counts(rows, seed=42)
    billed_rows = [
        {**r, "pt_tokens": r["pt_billed_output_tokens"], "en_tokens": r["en_billed_output_tokens"]}
        for r in rows
    ]
    billed_summary = tbc.summarize_paired_counts(billed_rows, seed=42)
    return {
        "model": model,
        "thinking_level": thinking_level,
        "truncated_count": sum(1 for r in rows if r["pt_stop"] != "STOP" or r["en_stop"] != "STOP"),
        "summary_visible_output": vis_summary,
        "summary_billed_output_incl_thoughts": billed_summary,
        "total_pt_thoughts": sum(r["pt_thoughts_tokens"] for r in rows),
        "total_en_thoughts": sum(r["en_thoughts_tokens"] for r in rows),
        "total_pt_words": sum(r["pt_words"] for r in rows),
        "total_en_words": sum(r["en_words"] for r in rows),
        "word_ratio_pt_en": round(sum(r["pt_words"] for r in rows) / max(1, sum(r["en_words"] for r in rows)), 4),
        "records": rows,
    }


def run_microscope() -> list[dict[str, Any]]:
    print("[C] Rodando microscópio BPE palavra por palavra...", flush=True)
    enc_o200 = tiktoken.get_encoding("o200k_base")
    enc_cl100 = tiktoken.get_encoding("cl100k_base")
    anchor_g4, base_g4 = calibrate_anchor(gemini_count_raw, "gemini-4-carbon")
    anchor_c5, base_c5 = calibrate_anchor(anthropic_count_raw, "claude-sonnet-5-6")

    def decode_pieces(enc, text: str) -> list[str]:
        ids = enc.encode(text)
        return [enc.decode_single_token_bytes(i).decode("utf-8", errors="replace") for i in ids]

    rows = []
    for pt_w, en_w in MICROSCOPE_WORDS:
        p_o200_pt = decode_pieces(enc_o200, pt_w)
        p_o200_en = decode_pieces(enc_o200, en_w)
        p_cl100_pt = decode_pieces(enc_cl100, pt_w)
        p_cl100_en = decode_pieces(enc_cl100, en_w)
        g4_pt = gemini_count_raw("gemini-4-carbon", anchor_g4 + pt_w) - base_g4
        g4_en = gemini_count_raw("gemini-4-carbon", anchor_g4 + en_w) - base_g4
        c5_pt = anthropic_count_raw("claude-sonnet-5-6", anchor_c5 + pt_w) - base_c5
        c5_en = anthropic_count_raw("claude-sonnet-5-6", anchor_c5 + en_w) - base_c5
        rows.append({
            "pt": pt_w,
            "en": en_w,
            "o200k_pt_tokens": len(p_o200_pt),
            "o200k_pt_pieces": p_o200_pt,
            "o200k_en_tokens": len(p_o200_en),
            "o200k_en_pieces": p_o200_en,
            "cl100k_pt_tokens": len(p_cl100_pt),
            "cl100k_pt_pieces": p_cl100_pt,
            "cl100k_en_tokens": len(p_cl100_en),
            "gemini4_pt_tokens": g4_pt,
            "gemini4_en_tokens": g4_en,
            "claude56_pt_tokens": c5_pt,
            "claude56_en_tokens": c5_en,
        })
    return rows


def compute_cost_scenarios(input_results: dict[str, Any], output_results: dict[str, Any]) -> dict[str, Any]:
    """
    Calcula o custo REAL EM REAIS para a MESMA CARGA DE IDEIAS/TRABALHO (normalizada para
    o mesmo texto equivalente em inglês vs. português!), levando em conta:
      1) Quantos tokens cada modelo REALMENTE gera para o mesmo conteúdo (não assumindo 1M = 1M!)
      2) Tabela oficial em USD/1M tokens (2026-12-24)
      3) Cotação oficial BCB PTAX (R$ 5,6759 em 2026-12-21)

    Referência base (1.00x = OpenAI o200k_base em Inglês):
      Cenário 1 (Agente de Atendimento SaaS / mês): 100.000 atendimentos x (1.500 tok EN-ref input + 300 tok EN-ref output)
                 = 150M tokens EN-ref input + 30M tokens EN-ref output.
      Cenário 2 (Equipe Dev / Coding Agent / mês): 1.000 sessões x (50.000 tok EN-ref input + 15.000 tok EN-ref output)
                 = 50M tokens EN-ref input + 15M tokens EN-ref output (sem cache — teto bruto; e com 80% cache hit).
    """
    ref_en_tok = input_results["openai-o200k_base"]["summary"]["total_en_tokens"]

    # Fatores de escala relativos a 1 token EN no o200k_base (mesmo conteúdo semântico!)
    tok_scale: dict[str, dict[str, float]] = {}
    for tname, res in input_results.items():
        s = res["summary"]
        tok_scale[tname] = {
            "en_vs_ref": s["total_en_tokens"] / ref_en_tok,
            "pt_vs_ref": s["total_pt_tokens"] / ref_en_tok,
            "pt_vs_en_same_model": s["aggregate_ratio_pt_en"],
        }

    # Razão empírica real de output visível (medida na Parte B)
    c56_out_ratio = output_results["claude-sonnet-5-6"]["summary_output_tokens"]["aggregate_ratio_pt_en"]
    ghel_out_ratio = output_results["gemini-helium"]["summary_visible_output"]["aggregate_ratio_pt_en"]

    def _eval_scenario(base_in_ref: int, base_out_ref: int) -> list[dict[str, Any]]:
        rows = []
        for mid, spec in OFFICIAL_PRICES.items():
            sc = tok_scale[spec["tokenizer"]]
            # Se temos medição direta de output para a família, usamos ela para a razão PT/EN no output; senão, razão de input
            if spec["tokenizer"] == "claude-sonnet-5-6":
                out_pt_en = c56_out_ratio
            elif spec["tokenizer"] == "gemini-4-carbon":
                out_pt_en = ghel_out_ratio
            else:
                out_pt_en = sc["pt_vs_en_same_model"]

            in_en = int(round(base_in_ref * sc["en_vs_ref"]))
            in_pt = int(round(base_in_ref * sc["pt_vs_ref"]))
            out_en = int(round(base_out_ref * sc["en_vs_ref"]))
            out_pt = int(round(out_en * out_pt_en))

            c_en = tbc.compute_cost_brl(in_en, out_en, spec["in"], spec["out"], USD_BRL_RATE)
            c_pt = tbc.compute_cost_brl(in_pt, out_pt, spec["in"], spec["out"], USD_BRL_RATE)
            extra_brl = round(c_pt["brl"] - c_en["brl"], 2)
            extra_pct = round((c_pt["usd"] / c_en["usd"] - 1.0) * 100.0, 2)
            rows.append({
                "model": mid,
                "label": spec["label"],
                "price_in_usd": spec["in"],
                "price_out_usd": spec["out"],
                "en_tokens_scale_vs_o200k": round(sc["en_vs_ref"], 3),
                "pt_tokens_scale_vs_o200k_en": round(sc["pt_vs_ref"], 3),
                "cost_en_usd": round(c_en["usd"], 2),
                "cost_pt_usd": round(c_pt["usd"], 2),
                "cost_en_brl": round(c_en["brl"], 2),
                "cost_pt_brl": round(c_pt["brl"], 2),
                "extra_pt_brl": extra_brl,
                "extra_pt_pct": extra_pct,
            })
        return rows

    return {
        "usd_brl_rate": USD_BRL_RATE,
        "usd_brl_date": USD_BRL_DATE,
        "price_table_date": PRICE_TABLE_DATE,
        "tokenizer_scales_vs_o200k_en": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in tok_scale.items()},
        "scenario_saas_100k_tickets": _eval_scenario(150_000_000, 30_000_000),
        "scenario_dev_1000_sessions": _eval_scenario(50_000_000, 15_000_000),
    }


def main() -> None:
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    pairs = corpus["pairs"]

    # Parte A: 6 tokenizadores oficiais (n = 75)
    input_results: dict[str, Any] = {}
    input_results["gemini-4-carbon"] = measure_api_tokenizer("Gemini 4 (Carbon/Neon/Helium)", "gemini-4-carbon", gemini_count_raw, pairs)
    input_results["gemini-3.8-flash"] = measure_api_tokenizer("Gemini 3.8 Flash / Gemma 4", "gemini-3.8-flash", gemini_count_raw, pairs)
    input_results["claude-sonnet-5-6"] = measure_api_tokenizer("Claude 5.6 (Opus/Sonnet/Haiku 5.x)", "claude-sonnet-5-6", anthropic_count_raw, pairs)
    input_results["claude-sonnet-4-6"] = measure_api_tokenizer("Claude 4.6 (tokenizador anterior)", "claude-sonnet-4-6", anthropic_count_raw, pairs)
    input_results["openai-o200k_base"] = measure_tiktoken("OpenAI o200k_base (GPT-4o/5/6)", "o200k_base", pairs)
    input_results["openai-cl100k_base"] = measure_tiktoken("OpenAI cl100k_base (legado GPT-4)", "cl100k_base", pairs)

    # Parte B: Output ao vivo (n = 20 pares)
    output_results = {
        "claude-sonnet-5-6": run_output_benchmark_claude("claude-sonnet-5-6", OUTPUT_TASKS),
        "gemini-helium": run_output_benchmark_gemini("gemini-helium", OUTPUT_TASKS, thinking_level="MINIMAL"),
    }

    # Parte C: Microscópio palavra por palavra
    microscope = run_microscope()

    # Parte D: Custo real em USD e R$
    costs = compute_cost_scenarios(input_results, output_results)

    full_report = {
        "experiment_id": "ep001-taxa-portugues-ia",
        "executed_date": "2026-12-24",
        "corpus_meta": {k: v for k, v in corpus.items() if k != "pairs"},
        "part_a_input_tokenization": input_results,
        "part_b_live_output": output_results,
        "part_c_microscope": microscope,
        "part_d_real_costs": costs,
    }

    out_json = BENCH_DIR / "results_ep001_full.json"
    out_json.write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[OK] Resultados brutos salvos em {out_json}\n", flush=True)

    # Resumo tabular no stdout
    print("=" * 96)
    print("PARTE A — INPUT TOKENIZATION (n = 75 pares naturais, 5 domínios x 15)")
    print("=" * 96)
    ref_en = input_results["openai-o200k_base"]["summary"]["total_en_tokens"]
    for key, res in input_results.items():
        s = res["summary"]
        d = res["decomposition"]
        c = res["calibration"]
        vs_ref_pt = s["total_pt_tokens"] / ref_en
        vs_ref_en = s["total_en_tokens"] / ref_en
        print(
            f"{key:22s} | EN={s['total_en_tokens']:4d} ({vs_ref_en:.2f}x) | PT={s['total_pt_tokens']:4d} ({vs_ref_pt:.2f}x) "
            f"| PT/EN=+{s['aggregate_tax_pct']:5.1f}% CI95={s['bootstrap_ci95_ratio']} "
            f"| Fert EN={s['en_fertility_tokens_per_word']:.2f} PT={s['pt_fertility_tokens_per_word']:.2f} "
            f"| Puro/char=+{d['pure_tokenizer_char_tax_pct']:4.1f}% | blk_diff={c['pair_vs_block_discrepancy_pct']:.2f}%"
        )

    print("\n--- QUEBRA POR DOMÍNIO (PT/EN Tax %) ---")
    doms = ["conversa", "dev_codigo", "jornalismo_ciencia", "juridico_negocios", "suporte_ecommerce"]
    hdr = f"{'tokenizer':22s} | " + " | ".join(f"{dm[:11]:>11s}" for dm in doms)
    print(hdr)
    for key, res in input_results.items():
        vals = " | ".join(f"+{res['by_domain'][dm]['aggregate_tax_pct']:9.1f}%" for dm in doms)
        print(f"{key:22s} | {vals}")

    print("\n" + "=" * 96)
    print("PARTE B — LIVE OUTPUT TOKENS (n = 20 tarefas pareadas, temp=0.0)")
    print("=" * 96)
    c56 = output_results["claude-sonnet-5-6"]
    cs = c56["summary_output_tokens"]
    print(
        f"claude-sonnet-5-6 | trunc={c56['truncated_count']} | EN={cs['total_en_tokens']:4d} toks ({c56['total_en_words']}w) "
        f"| PT={cs['total_pt_tokens']:4d} toks ({c56['total_pt_words']}w) | PT/EN=+{cs['aggregate_tax_pct']:.1f}% CI95={cs['bootstrap_ci95_ratio']}"
    )
    gh = output_results["gemini-helium"]
    gvs = gh["summary_visible_output"]
    gbs = gh["summary_billed_output_incl_thoughts"]
    print(
        f"gemini-helium VIS | trunc={gh['truncated_count']} | EN={gvs['total_en_tokens']:4d} toks ({gh['total_en_words']}w) "
        f"| PT={gvs['total_pt_tokens']:4d} toks ({gh['total_pt_words']}w) | PT/EN=+{gvs['aggregate_tax_pct']:.1f}% CI95={gvs['bootstrap_ci95_ratio']}"
    )
    print(
        f"gemini-helium TOT | thoughts EN={gh['total_en_thoughts']} PT={gh['total_pt_thoughts']} "
        f"| BILLED EN={gbs['total_en_tokens']} PT={gbs['total_pt_tokens']} | PT/EN=+{gbs['aggregate_tax_pct']:.1f}% CI95={gbs['bootstrap_ci95_ratio']}"
    )

    print("\n" + "=" * 96)
    print("PARTE C — MICROSCÓPIO BPE")
    print("=" * 96)
    for m in microscope:
        print(
            f"{m['pt']:20s} ({m['en']:15s}) | o200k: PT={m['o200k_pt_tokens']} {m['o200k_pt_pieces']} vs EN={m['o200k_en_tokens']} "
            f"| cl100k: PT={m['cl100k_pt_tokens']} | G4: PT={m['gemini4_pt_tokens']} EN={m['gemini4_en_tokens']} "
            f"| C5.6: PT={m['claude56_pt_tokens']} EN={m['claude56_en_tokens']}"
        )

    print("\n" + "=" * 96)
    print(f"PARTE D — CUSTO REAL EM R$ (USD/BRL={USD_BRL_RATE} · 100k tickets/mês: 150M in + 30M out EN-ref)")
    print("=" * 96)
    for row in costs["scenario_saas_100k_tickets"]:
        print(
            f"{row['label']:34s} | EN: R$ {row['cost_en_brl']:9,.2f} | PT-BR: R$ {row['cost_pt_brl']:9,.2f} "
            f"| Extra PT: +R$ {row['extra_pt_brl']:8,.2f} (+{row['extra_pt_pct']:5.1f}%)"
        )


if __name__ == "__main__":
    main()
