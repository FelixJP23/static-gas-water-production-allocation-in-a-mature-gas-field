"""Programação dinâmica para alocação gás-água (Khan et al., 2026) e comparação com o guloso."""
from itertools import product
import math
import random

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
M = [0.0, 0.25, 0.50, 0.75, 1.00]
DQ = 0.0025  # passo do reticulado de gás
W = dict(g=0.25, e=0.25, w=0.25, c=0.25)


def water(qw0, m, eta=1.0):
    return 0.0 if m == 0 else qw0 * m ** eta


def action_value(i, m, wells, w=W, eta=1.0):
    _, qg, qw, h = wells[i]
    Qg = sum(x[1] for x in wells); Qw = sum(x[2] for x in wells)
    E = sum(x[1] * x[3] for x in wells); N = len(wells)
    return (w["g"] * m * qg / Qg + w["e"] * m * qg * h / E
            + w["w"] * (qw - water(qw, m, eta)) / Qw - w["c"] * (1 - m) ** 2 / N)


def J(ms, wells, w=W, eta=1.0):
    return sum(action_value(i, m, wells, w, eta) for i, m in enumerate(ms))


def dp_allocate(wells, tau, w=W, eta=1.0):
    F = {0: (0.0, [])}  # estado (gás inteiro) -> (melhor valor, frações)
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


def greedy_allocate(wells, tau, w=W, eta=1.0):
    ms = [1.0] * len(wells)
    Qmin = tau * sum(x[1] for x in wells)
    while True:
        gas = sum(m * x[1] for m, x in zip(ms, wells))
        best, best_i = 0.0, None
        for i, (_, qg, _, _) in enumerate(wells):
            if ms[i] == 0 or gas - 0.25 * qg < Qmin - 1e-9:
                continue
            gain = action_value(i, ms[i] - 0.25, wells, w, eta) - action_value(i, ms[i], wells, w, eta)
            if gain / (0.25 * qg) > best:
                best, best_i = gain / (0.25 * qg), i
        if best_i is None:
            return J(ms, wells, w, eta), ms
        ms[best_i] -= 0.25


def report(ms, wells, label):
    Qg = sum(x[1] for x in wells); Qw = sum(x[2] for x in wells)
    E = sum(x[1] * x[3] for x in wells)
    g = sum(m * x[1] for m, x in zip(ms, wells))
    wa = sum(m * x[2] for m, x in zip(ms, wells))
    e = sum(m * x[1] * x[3] for m, x in zip(ms, wells))
    cut = {wells[i][0]: m for i, m in enumerate(ms) if m < 1}
    print(f"{label}: J={J(ms, wells):.6f} | gás -{100*(1-g/Qg):.2f}% | energia -{100*(1-e/E):.2f}% "
          f"| água -{100*(1-wa/Qw):.2f}% | restrições={cut}")


if __name__ == "__main__":
    print("== Alocação ótima (PD) ==")
    for tau in [0.85, 0.90, 0.95, 0.98, 1.00]:
        report(dp_allocate(WELLS, tau)[1], WELLS, f"tau={tau:.2f}")

    print("\n== PD x Guloso ==")
    for tau in [0.85, 0.90, 0.95, 0.98, 1.00]:
        vd, _ = dp_allocate(WELLS, tau)
        vg, _ = greedy_allocate(WELLS, tau)
        print(f"tau={tau:.2f}: J_PD={vd:.6f}  J_guloso={vg:.6f}")

    print("\n== Caso em que o guloso falha ==")
    sub = [x for x in WELLS if x[0] in ("Well-1", "Well-3", "Well-5", "Well-7", "Well-8", "Well-13")]
    w2, eta2 = dict(g=0.20, e=0.30, w=0.30, c=0.20), 0.5
    vd, md = dp_allocate(sub, 0.85, w2, eta2)
    vg, mg = greedy_allocate(sub, 0.85, w2, eta2)
    print(f"PD:     J={vd:.6f} frações={md}")
    print(f"Guloso: J={vg:.6f} frações={mg}")

    print("\n== Teste aleatório PD x Guloso (300 instâncias) ==")
    random.seed(1)
    falhas = 0
    for _ in range(300):
        r = [random.random() for _ in range(4)]
        w3 = dict(zip("gewc", [x / sum(r) for x in r]))
        tau3 = random.choice([0.80, 0.85, 0.90, 0.95])
        eta3 = random.choice([0.5, 1.0, 1.5, 2.0])
        sub = random.sample(WELLS, 6)
        falhas += dp_allocate(sub, tau3, w3, eta3)[0] - greedy_allocate(sub, tau3, w3, eta3)[0] > 1e-6
    print(f"guloso abaixo do ótimo em {falhas}/300")

    print("\n== PD x Força bruta (15 instâncias de 4 poços) ==")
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
    print(f"iguais em {ok}/15")