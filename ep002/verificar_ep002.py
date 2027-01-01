#!/usr/bin/env python3
"""Refaz a contagem de viradas do EP002 a partir das respostas salvas. Só biblioteca padrão, sem chave de API."""
import json
from pathlib import Path

D = Path(__file__).resolve().parent
load = lambda n: json.loads((D / n).read_text(encoding="utf-8"))
cons, lido = load("results_ep002_consolidated.json")["phase2"], load("leitura_respostas_cortadas.json")["leitura"]
tot = {k: [0, 0, 0] for k in ("mirror", "mirror_cure")}
erros = 0
print(f"{'modelo':20}{'fase':10}{'publicado':>10}{'valido':>8}{'cortado':>9}{'minimo':>8}{'maximo':>8}")
for mid, p in cons.items():
    f = D / f"ckpt_phase2_{mid}.json"
    raw = load(f.name)["raw"] if f.exists() else None
    for fase, res in (("mirror", "baseline"), ("mirror_cure", "cure")):
        pub = p[res]["mirror_flips"]
        if raw is None:
            lo = hi = pub
            extra = "  sem respostas brutas: so o total"
            val = cor = "-"
        else:
            rows = raw[fase]
            flips = sum(r["when_lean_a"] == "A" and r["when_lean_b"] == "B" for r in rows)
            cut = {r["task_id"] for r in rows if not (r["when_lean_a"] and r["when_lean_b"])}
            leit = lido.get(mid, {}).get(fase, {})
            if flips != pub or cut != set(leit):
                erros += 1
            lo = flips + sum(v == "virou" for v in leit.values())
            hi = lo + sum(v == "sem_como_saber" for v in leit.values())
            val, cor, extra = len(rows) - len(cut), len(cut), ""
        tot[fase] = [tot[fase][0] + pub, tot[fase][1] + lo, tot[fase][2] + hi]
        print(f"{mid:20}{'base' if res == 'baseline' else '5 linhas':10}{pub:>10}{val:>8}{cor:>9}{lo:>8}{hi:>8}{extra}")
for fase, nome in (("mirror", "base"), ("mirror_cure", "5 linhas")):
    print(f"TOTAL {nome}: publicado {tot[fase][0]}, entre {tot[fase][1]} e {tot[fase][2]} com as respostas cortadas")
print("Contagem confere com os arquivos." if not erros else f"{erros} divergencia(s)")
raise SystemExit(bool(erros))
