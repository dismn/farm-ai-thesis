"""
Модель оптимізації структури посівів і розподілу ресурсів (підрозділ 2.7), бібліотека PuLP.
  змінні:      z_{ijl} ∈ {0,1} (2.39); g_{rt} ≥ 0 – залучення ресурсу ззовні; ζ, s_ω – для CVaR
  обмеження:   одне призначення на поле (2.40), ресурси (2.41), бюджет (2.42),
               сівозміна (2.43), частка культури (2.44)
  прибуток:    P_ω = Σ (c_j γ_l y_{ijω} − v_{jl}) S_i z_{ijl} − Σ e_{rt} g_{rt}   (2.45)
  критерій:    max E[P] − λ · CVaR_β(втрат) з лінеаризацією Рокафеллара–Урясева (2.50)–(2.51)
               λ = 0 – стохастична постановка (2.47); один сценарій ŷ – детермінована (2.46).
Урожайність у ц/га, ціна c_j у грн/ц, витрати v_{jl} у грн/га.
"""
from dataclasses import dataclass, field

import numpy as np
import pulp


@dataclass
class FarmData:
    fields: dict                 # поле -> площа S_i, га
    prev_crop: dict              # поле -> попередник h_i
    crops: list                  # J
    price: dict                  # культура -> c_j, грн/ц
    levels: list                 # Λ, рівні технології
    gamma: dict                  # рівень -> γ_l, множник урожайності
    cost: dict                   # (культура, рівень) -> v_{jl}, грн/га
    use: dict = field(default_factory=dict)        # (культура, рівень, ресурс, період) -> a_{jlrt} на 1 га
    capacity: dict = field(default_factory=dict)   # (ресурс, період) -> B_{rt}
    hire_max: dict = field(default_factory=dict)   # (ресурс, період) -> G_{rt}
    hire_cost: dict = field(default_factory=dict)  # (ресурс, період) -> e_{rt}
    budget: float | None = None                    # K, грн
    forbidden: set = field(default_factory=set)    # F: пари (попередник, культура)
    max_share: dict = field(default_factory=dict)  # культура -> θ_j


def _solver():
    for name in ("HiGHS", "PULP_CBC_CMD", "COIN_CMD", "GLPK_CMD"):
        if name in pulp.listSolvers(onlyAvailable=True):
            return pulp.getSolver(name, msg=False)
    raise RuntimeError("Не знайдено жодного розв'язувача. Встановіть: python -m pip install highspy")


def solve(d: FarmData, y, p, lam=0.0, beta=0.9):
    """y: {(поле, культура): масив урожайності за сценаріями}, p: ймовірності сценаріїв.
    Повертає словник із планом і показниками."""
    I, J, Lv = list(d.fields), d.crops, d.levels
    W = range(len(p))
    RT = sorted(d.capacity)
    m = pulp.LpProblem("crop_plan", pulp.LpMaximize)
    z = {(i, j, l): pulp.LpVariable(f"z_{a}_{b}_{c}", cat="Binary")
         for a, i in enumerate(I) for b, j in enumerate(J) for c, l in enumerate(Lv)}
    g = {rt: pulp.LpVariable(f"g_{k}", 0, d.hire_max.get(rt, 0)) for k, rt in enumerate(RT)}
    zeta = pulp.LpVariable("zeta")
    s = {w: pulp.LpVariable(f"s_{w}", 0) for w in W}

    hire = pulp.lpSum(d.hire_cost.get(rt, 0) * g[rt] for rt in RT)
    profit = {w: pulp.lpSum((d.price[j] * d.gamma[l] * y[i, j][w] - d.cost[j, l]) * d.fields[i] * z[i, j, l]
                            for (i, j, l) in z) - hire for w in W}                          # (2.45)
    expected = pulp.lpSum(p[w] * profit[w] for w in W)
    cvar = zeta + (1 / (1 - beta)) * pulp.lpSum(p[w] * s[w] for w in W)                     # (2.50)
    m += expected - lam * cvar                                                              # (2.51)

    for i in I:                                                                              # (2.40)
        m += pulp.lpSum(z[i, j, l] for j in J for l in Lv) == 1
    for (r, t) in RT:                                                                        # (2.41)
        m += pulp.lpSum(d.use.get((j, l, r, t), 0) * d.fields[i] * z[i, j, l] for (i, j, l) in z) \
             <= d.capacity[r, t] + g[r, t]
    if d.budget is not None:                                                                 # (2.42)
        m += pulp.lpSum(d.cost[j, l] * d.fields[i] * z[i, j, l] for (i, j, l) in z) + hire <= d.budget
    for i in I:                                                                              # (2.43)
        for j in J:
            if (d.prev_crop.get(i), j) in d.forbidden:
                m += pulp.lpSum(z[i, j, l] for l in Lv) == 0
    total = sum(d.fields.values())
    for j, theta in d.max_share.items():                                                     # (2.44)
        m += pulp.lpSum(d.fields[i] * z[i, j, l] for i in I for l in Lv) <= theta * total
    for w in W:                                                                              # лінеаризація CVaR
        m += s[w] >= -profit[w] - zeta

    status = m.solve(_solver())
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"Розв'язок не знайдено: {pulp.LpStatus[status]}")
    plan = {i: (j, l) for (i, j, l), v in z.items() if v.value() > 0.5}
    return {"plan": plan, "hire": {rt: g[rt].value() for rt in RT if g[rt].value() > 1e-6}}


def evaluate(d: FarmData, plan, y, p, beta=0.9, hire=None):
    """Прибуток плану в кожному сценарії, його середнє E[P] і CVaR_β прибутку
    (середній прибуток у найгірших (1 − β)·100 % сценаріїв)."""
    hire_cost = sum(d.hire_cost.get(rt, 0) * v for rt, v in (hire or {}).items())
    P = np.zeros(len(p))
    for i, (j, l) in plan.items():
        P += (d.price[j] * d.gamma[l] * np.asarray(y[i, j]) - d.cost[j, l]) * d.fields[i]
    P -= hire_cost
    order = np.argsort(P)
    tail, acc, need = 0.0, 0.0, 1 - beta
    for k in order:                                    # точний CVaR для дискретного розподілу
        take = min(p[k], need - acc)
        if take <= 0:
            break
        tail += take * P[k]; acc += take
    return {"profits": P, "E": float(np.dot(p, P)), "CVaR": float(tail / need)}
