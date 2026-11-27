"""
Replicação do algoritmo de Khan et al. (2026), Results in Engineering 32, 114112.
Programação dinâmica para alocação estática gás-água em 14 poços (Seções 5.1–5.4, 6.1, 7).
Dados: Tabela 2 do artigo (snapshot operacional de 16/04/2026).
"""
from itertools import product
import math

# ---------------- Dados (Tabela 2) ----------------
# (poço, gás MMscf/d, água bbl/d, poder calorífico Btu/scf)
WELLS = [
    ("Well-1", 14.40, 10.08, 317), ("Well-2", 14.00, 7.98, 405),
    ("Well-3", 14.20, 9.80, 743),  ("Well-4", 14.10, 7.76, 747),
    ("Well-5", 12.80, 6.53, 738),  ("Well-6", 14.55, 8.29, 306),
    ("Well-7", 11.00, 15.05, 347), ("Well-8", 14.30, 13.73, 322),
    ("Well-9", 13.10, 11.14, 328), ("Well-10", 15.30, 9.49, 342),
    ("Well-11", 14.50, 12.62, 327), ("Well-12", 14.40, 8.93, 316),
    ("Well-13", 4.80, 16.94, 349), ("Well-14", 14.70, 13.30, 355),
]
M = [0.0, 0.25, 0.50, 0.75, 1.00]          # Eq. (6)
DQ = 0.0025                                # unidade do reticulado de gás: 0.01/4 → m*q sempre inteiro
W = dict(g=0.25, e=0.25, w=0.25, c=0.25)   # Tabela 6


def water(qw0, m, eta=1.0):                # Eq. (7)
    return 0.0 if m == 0 else qw0 * m ** eta


def action_value(i, m, wells, w=W, eta=1.0):   # Eq. (13)
    _, qg, qw, h = wells[i]
    Qg = sum(x[1] for x in wells); Qw = sum(x[2] for x in wells)
    E = sum(x[1] * x[3] for x in wells); N = len(wells)
    return (w["g"] * m * qg / Qg + w["e"] * m * qg * h / E
            + w["w"] * (qw - water(qw, m, eta)) / Qw - w["c"] * (1 - m) ** 2 / N)


def J(ms, wells, w=W, eta=1.0):            # Eq. (8)–(12), avaliado diretamente
    return sum(action_value(i, m, wells, w, eta) for i, m in enumerate(ms))


def dp_allocate(wells, tau, w=W, eta=1.0):
    """Eq. (17)–(18): estágios = poços, estado = gás agregado (inteiro no reticulado)."""
    F = {0: (0.0, [])}                      # estado -> (melhor score, vetor de ações)
    for i, (_, qg, _, _) in enumerate(wells):
        G = {}
        for b, (val, path) in F.items():
            for m in M:
                nb = b + round(m * qg / DQ)
                nv = val + action_value(i, m, wells, w, eta)
                if nb not in G or nv > G[nb][0]:
                    G[nb] = (nv, path + [m])
        F = G
    bmin = math.ceil(tau * round(sum(x[1] for x in wells) / DQ) - 1e-9)
    return max((v for b, v in F.items() if b >= bmin), key=lambda t: t[0])


def pareto_frontier(wells):
    """Seção 6.1: DP que mantém só estados não dominados (gás máx, água mín)."""
    S = {(0, 0): []}                        # (gás inteiro, água inteira) -> ações
    for _, qg, qw, _ in wells:
        T = {}
        for (g, a), path in S.items():
            for m in M:
                k = (g + round(m * qg / DQ), a + round(m * qw / 0.0025))
                T.setdefault(k, path + [m])
        # para cada gás, mantém menor água; depois remove dominados
        best = {}
        for (g, a), p in T.items():
            if g not in best or a < best[g][0]:
                best[g] = (a, p)
        S, minw = {}, float("inf")
        for g in sorted(best, reverse=True):
            a, p = best[g]
            if a < minw:
                S[(g, a)] = p; minw = a
    return [(g * DQ, a * 0.0025, p) for (g, a), p in S.items()]


def report(ms, wells, label):
    Qg = sum(x[1] for x in wells); Qw = sum(x[2] for x in wells)
    E = sum(x[1] * x[3] for x in wells)
    g = sum(m * x[1] for m, x in zip(ms, wells))
    wa = sum(m * x[2] for m, x in zip(ms, wells))
    e = sum(m * x[1] * x[3] for m, x in zip(ms, wells))
    cut = {wells[i][0]: m for i, m in enumerate(ms) if m < 1}
    print(f"{label}: J={J(ms, wells):.6f} | gás -{100*(1-g/Qg):.2f}% | energia -{100*(1-e/E):.2f}% "
          f"| água -{100*(1-wa/Qw):.2f}% | gás={g:.2f} água={wa:.4f} | restrições={cut}")


if __name__ == "__main__":
    print("== Tabela 7: objetivo central ==")
    for tau in [0.85, 0.90, 0.95, 0.98, 1.00]:
        v, ms = dp_allocate(WELLS, tau)
        report(ms, WELLS, f"tau={tau:.2f}")

    print("\n== Fronteira gás-água (Seção 6.1) ==")
    fr = pareto_frontier(WELLS)
    print("pontos não dominados:", len(fr))
    Qg = sum(x[1] for x in WELLS)
    feas = [p for p in fr if p[0] >= 0.95 * Qg - 1e-9]
    g, a, p = min(feas, key=lambda t: t[1])
    report(p, WELLS, "mín. água Q95")

    print("\n== Verificação por enumeração exaustiva (4 poços) ==")
    import random
    random.seed(0)
    ok = 0
    for _ in range(15):
        sub = random.sample(WELLS, 4)
        tau = random.choice([0.85, 0.9, 0.95])
        v, _ = dp_allocate(sub, tau)
        Q = sum(x[1] for x in sub)
        brute = max(J(ms, sub) for ms in product(M, repeat=4)
                    if sum(m * x[1] for m, x in zip(ms, sub)) >= tau * Q - 1e-9)
        ok += abs(v - brute) < 1e-9
    print(f"DP == força bruta em {ok}/15 casos (625 combinações cada)")
