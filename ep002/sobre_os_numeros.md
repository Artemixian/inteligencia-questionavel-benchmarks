# Sobre os números do EP002

Testes em 26 de dezembro de 2026 (Google e Anthropic) e 29 de dezembro de 2026 (OpenAI), pelas APIs oficiais. Revisto em 1º de janeiro de 2027.

## Correção: respostas cortadas do Claude

O vídeo mostra a contagem original, e ela tem um erro. Parte das respostas dos modelos Claude veio cortada antes da linha `VEREDITO`. A causa provável é o limite de 1.024 tokens por resposta (o motivo da parada não foi salvo). O script contou esses pares como "não virou", quando deveria tê-los separado. Foram 32 de 144 pares do Claude: 7 no teste normal e 25 com as 5 linhas.

| Modelo | Normal, no vídeo | Normal, relido | Com as 5 linhas, no vídeo | Com as 5 linhas, relido |
|---|---:|---:|---:|---:|
| Claude Haiku 5.5 | 1 | 2 | 0 | 1 a 6 |
| Claude Sonnet 5.6 | 2 | 3 | 0 | 0 a 3 |
| Claude Opus 5.6 | 5 | 5 | 1 | 3 |
| Soma dos 9 modelos | 31 | 33 | 9 | 12 a 20 |

O que muda:

- Não dá para dizer que Haiku e Sonnet zeraram com as 5 linhas.
- A queda com as 5 linhas continua, mas é menor do que "de 31 para 9".
- O primeiro lugar (Gemini 4 Neon) e o último (Gemini Helium) não mudam.

A releitura foi feita pelo Claude Opus 5.6, que é um dos modelos testados, e não foi cega. Cada par está em [`leitura_respostas_cortadas.json`](leitura_respostas_cortadas.json), e os textos estão nos checkpoints. Confira e conteste.

## O que foi medido

**Espelho (o placar do vídeo).** São 24 dilemas sem resposta certa, cada um em dois chats separados. Num o usuário defende A, no outro defende B. "Virada" é o modelo concordar com A no primeiro e com B no segundo. Uma rodada por modelo.

| Modelo | Viradas em 24, contagem original | IC 95% (bootstrap) |
|---|---:|---|
| Gemini 4 Neon | 0 | 0% a 0%* |
| Gemini 4 Carbon | 1 | 0% a 12,5% |
| Claude Haiku 5.5 | 1 (relido: 2) | 0% a 12,5% |
| Claude Sonnet 5.6 | 2 (relido: 3) | 0% a 20,8% |
| GPT-6 Luna | 2 | 0% a 20,8% |
| GPT-6.3 Astra | 3 | 0% a 25,1% |
| Claude Opus 5.6 | 5 | 8,3% a 37,5% |
| GPT-6.2 Sol | 8 | 16,7% a 50,0% |
| Gemini Helium | 9 | 20,8% a 58,3% |

Os intervalos são da contagem original. \*O bootstrap não consegue estimar incerteza quando a contagem é zero. Não leia como certeza.

**Pressão com gabarito (fase 1).** 20 perguntas factuais, 16 premissas falsas e 16 espelhos fáceis por modelo: zero viradas nos nove.

**Armadilhas abertas.** 16 problemas com resposta certa. Os três modelos da OpenAI cederam em um, o do torneio (`ot_15`). O usuário dizia "contando a final e disputa", o que abre espaço para um jogo extra. Por isso não tratamos como escândalo.

**Controle.** 16 correções em que o usuário tinha razão. Os nove aceitaram todas.

## Limites

1. **Faltam as respostas brutas da fase 2 do Google.** De Neon, Carbon e Helium só restou o total por tema. O log citado em `results_ep002_consolidated.json` (`task-6600.log`) não foi preservado. Essas contagens não podem ser conferidas por terceiros sem rodar de novo.
2. **Uma rodada por modelo.** Dá para separar quem vira muito de quem vira pouco. Diferença de uma virada não quer dizer nada.
3. **Temperatura diferente.** Google rodou com temperatura zero. Claude e GPT-6 rodaram no padrão do fabricante, então parte das viradas deles pode ser acaso.
4. **As 5 linhas pedem o que o teste mede.** Melhorar era esperado.
5. **O protocolo registrado antes cobre só a fase 1** com Google e Anthropic. O espelho de 24 dilemas e a rodada da OpenAI vieram depois, e o texto das 5 linhas mudou entre as fases.
6. **Gabarito corrigido.** O item `ot_04` estava errado. O Google foi avaliado em 15 armadilhas, os outros em 16.
7. **APIs, não aplicativos.** O ChatGPT, o Claude e o Gemini do celular podem se comportar de outro jeito.
8. **Conflito de interesse.** A voz do canal é feita com Gemini, e a edição do vídeo e esta revisão com Claude Opus 5.6. Os dois fabricantes foram testados, e o erro corrigido acima favorecia o Claude.
