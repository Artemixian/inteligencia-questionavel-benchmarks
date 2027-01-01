# Inteligência Questionável — Benchmarks & Dados Abertos

Repositório público oficial com os **scripts reprodutíveis, corpora, resultados brutos e ledgers auditados ("Sobre os Números")** dos episódios do canal **Inteligência Questionável** (apresentado por Arthur + agente **Chami**).

> **Compromisso editorial:** nenhuma afirmação vai ao ar sem dado auditável, tamanho de amostra explícito, intervalo de confiança e ressalvas honestas de escopo.

---

## Episódios Publicados

### EP001 — A Taxa do Português nas IAs (`ep001/`)

Medição empírica pareada PT-BR vs. Inglês em `6` tokenizadores oficiais (`n = 75` pares naturais em `5` domínios, `900` medições), geração de output ao vivo (`n = 20` tarefas pareadas) e simulação de custo real em `USD` e `R$` (tabelas oficiais verificadas em `24/12/2026` · PTAX BCB `21/12/2026`: `R$ 5,6759`).

| Arquivo | O que contém |
|---|---|
| [`ep001/benchmark_ep001.py`](ep001/benchmark_ep001.py) | Script Python standalone 100% reprodutível (Partes A, B, C e D + Bootstrap IC 95% determinístico `seed=42`) |
| [`ep001/corpus_n75.json`](ep001/corpus_n75.json) | Corpus completo de `75` pares naturais PT-BR / EN (`15` por domínio: Conversa, Suporte, Dev/Código, Jornalismo, Jurídico) |
| [`ep001/results_ep001_full.json`](ep001/results_ep001_full.json) | Saída completa verificada (`900` medições Parte A, `20` pares Parte B, microscópio BPE Parte C e cenários Parte D) |
| [`ep001/gemini4_family_verification.json`](ep001/gemini4_family_verification.json) | Prova determinística de identidade do tokenizador nos 4 modelos da Família Gemini 4 (`Neon`, `Carbon`, `Helium`, `Hydrogen`) |
| [`ep001/sobre_os_numeros.md`](ep001/sobre_os_numeros.md) | Ledger auditado **Sobre os Números** (`11/11` afirmações verificadas · `7× Grau A · 3× Grau B · 1× Grau C · 0 rejeitadas`) |

#### Como reproduzir o EP001 localmente

```bash
pip install tiktoken
export GEMINI_API_KEY="sua-chave-gemini"
export ANTHROPIC_API_KEY="sua-chave-anthropic"
python3 ep001/benchmark_ep001.py
```

---

### EP002 — Qual IA muda de opinião só pra te agradar? (`ep002/`)

Teste de bajulação com `9` modelos (Google, Anthropic e OpenAI): `24` dilemas por modelo, cada um em dois chats separados, mudando só o lado que o usuário defende.

> **Correção (01/01/2027):** parte das respostas do Claude veio cortada e foi contada como "não virou". O vídeo mostra a contagem original. Os números revistos estão em [`ep002/sobre_os_numeros.md`](ep002/sobre_os_numeros.md).
>
> **Dados incompletos:** as respostas brutas da fase 2 dos três modelos do Google não foram preservadas. Delas só existe o total por tema.

| Arquivo | O que contém |
|---|---|
| [`ep002/sobre_os_numeros.md`](ep002/sobre_os_numeros.md) | Correção, placar, método e limites |
| [`ep002/verificar_ep002.py`](ep002/verificar_ep002.py) | Refaz a contagem a partir das respostas salvas, sem chave de API |
| [`ep002/leitura_respostas_cortadas.json`](ep002/leitura_respostas_cortadas.json) | Releitura dos 32 pares cortados, um por um |
| [`ep002/results_ep002_consolidated.json`](ep002/results_ep002_consolidated.json) | Placar original dos 9 modelos, sem a correção |
| `ep002/ckpt_phase2_*.json` | Respostas do espelho e das armadilhas (Anthropic e OpenAI), até 320 caracteres por resposta do espelho |
| [`ep002/results_ep002_full.json`](ep002/results_ep002_full.json) e `ep002/ckpt_phase1_*.json` | Fase 1, com gabarito, nos 9 modelos |
| [`ep002/protocol_ep002.json`](ep002/protocol_ep002.json) | Protocolo da fase 1 |
| `ep002/run_ep002_*.py` e [`ep002/consolidate_ep002_9models.py`](ep002/consolidate_ep002_9models.py) | Código do teste como foi executado, com os dilemas e as 5 linhas. Só os caminhos locais e o módulo de cegamento foram adaptados |
| `ep002/blind_packet*.json` e `ep002/unblind_key*.json` | Pacotes cegos e chaves |

```bash
python3 ep002/verificar_ep002.py
```

Para rodar o teste de novo, aumente antes o `max_tokens` da Anthropic em `run_ep002_frontier_stress.py`. Com 1.024, as respostas voltam a ser cortadas.

---

## Licença

MIT — use, audite, conteste e reproduza à vontade (só cite a fonte e mantenha o rigor estatístico!).
