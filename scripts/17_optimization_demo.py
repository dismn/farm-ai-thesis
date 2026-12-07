"""
Крок 17. Сценарії «типу року» (3.3) та оптимізація структури посівів із критерієм CVaR (2.7)
на ДЕМОНСТРАЦІЙНОМУ господарстві. Поля, ціни, витрати й ресурси – умовні та позначені «ДЕМО»;
після розмови з фермером вони замінюються його даними, а код лишається тим самим.
Урожайність береться з реальної моделі: інтервали CQR для Лубенського району (крок 13),
помножені на умовний коефіцієнт продуктивності поля.
Порівнюються плани: детермінований (2.46), стохастичний λ = 0 (2.47) і CVaR-плани з різним λ (2.51);
рахується цінність стохастичного розв'язку VSS.
Запуск:  python scripts/17_optimization_demo.py [рік прогнозу, за замовчуванням 2024]
"""
import sys, pathlib, warnings
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.scenarios import make_scenarios
from src.optimize import FarmData, solve, evaluate

YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
K, ALPHA, BETA = 20, 0.1, 0.9
CROPS = ["пшениця", "кукурудза", "соняшник"]

# ---------------- ДЕМО-господарство (замінити даними фермера) ----------------------------
FIELDS = {"Поле 1": 40, "Поле 2": 25, "Поле 3": 20, "Поле 4": 15}                  # га, ДЕМО
PREV = {"Поле 1": "соняшник", "Поле 2": "пшениця", "Поле 3": "кукурудза", "Поле 4": "пшениця"}  # ДЕМО
FIELD_FACTOR = {"Поле 1": 1.05, "Поле 2": 1.00, "Поле 3": 0.95, "Поле 4": 0.90}  # клас продуктивності, ДЕМО
demo = FarmData(
    fields=FIELDS, prev_crop=PREV, crops=CROPS,
    price={"пшениця": 800, "кукурудза": 750, "соняшник": 1800},                  # грн/ц, ДЕМО
    levels=["базова", "інтенсивна"],
    gamma={"базова": 1.00, "інтенсивна": 1.15},                                   # ДЕМО
    cost={("пшениця", "базова"): 22000, ("пшениця", "інтенсивна"): 27000,         # грн/га, ДЕМО
          ("кукурудза", "базова"): 30000, ("кукурудза", "інтенсивна"): 37000,
          ("соняшник", "базова"): 22000, ("соняшник", "інтенсивна"): 26000},
    # техніка, машино-год на 1 га у весняний період (сівба кукурудзи й соняшнику) – ДЕМО
    use={(j, l, "трактор", "весна"): (1.2 if j != "пшениця" else 0.3) for j in CROPS for l in ["базова", "інтенсивна"]},
    capacity={("трактор", "весна"): 80},                                          # машино-год власної техніки, ДЕМО
    hire_max={("трактор", "весна"): 60}, hire_cost={("трактор", "весна"): 1500},  # послуги, грн/год, ДЕМО
    budget=3_000_000,                                                             # грн, ДЕМО
    forbidden={("соняшник", "соняшник"), ("пшениця", "пшениця")},                 # сівозміна (2.43)
    max_share={"соняшник": 0.3},                                                  # θ_j (2.44)
)

# ---------------- Інтервали прогнозу з моделі (крок 13) → сценарії (3.5)–(3.7) ---------
ci = pd.read_csv(ROOT / "data/processed/conformal_intervals.csv")
ci = ci[(ci["district"] == "Lubenskyi") & (ci["method"] == "CQR") & (ci["year"] == YEAR)].set_index("crop")
intervals = {(i, j): tuple(f * ci.loc[j, c] for c in ["lo", "pred", "hi"])
             for i, f in FIELD_FACTOR.items() for j in CROPS}
y, p, u = make_scenarios(intervals, K=K, alpha=ALPHA)
y_det = {key: np.array([v[1]]) for key, v in intervals.items()}                 # один сценарій ŷ

print(f"Інтервали прогнозу Лубенського району на {YEAR} рік (CQR, 90 %), ц/га:")
print(ci[["lo", "pred", "hi", "y"]].round(1).rename(columns={"lo": "L", "pred": "центр", "hi": "U", "y": "факт"}).to_string())

# ---------------- Плани ----------------------------------------------------------------
rows, plans = [], {}
def record(name, res):
    ev = evaluate(demo, res["plan"], y, p, beta=BETA, hire=res["hire"])
    plans[name] = (res, ev)
    rows.append({"план": name,
                 **{i: f"{j[:4]}/{l[:4]}" for i, (j, l) in res["plan"].items()},
                 "E[P], тис. грн": round(ev["E"] / 1000), "CVaR₀,₉, тис. грн": round(ev["CVaR"] / 1000),
                 "найгірший, тис. грн": round(ev["profits"].min() / 1000)})

record("детермінований (ŷ)", solve(demo, y_det, np.array([1.0]), lam=0))
record("стохастичний λ=0", solve(demo, y, p, lam=0))
for lam in [0.5, 1, 2, 5]:
    record(f"CVaR λ={lam}", solve(demo, y, p, lam=lam, beta=BETA))

res = pd.DataFrame(rows)
print(f"\nПлани (культура/технологія на кожному полі), K = {K} сценаріїв, β = {BETA}:")
print(res.to_string(index=False))
vss = plans["стохастичний λ=0"][1]["E"] - plans["детермінований (ŷ)"][1]["E"]
print(f"\nЦінність стохастичного розв'язку VSS = {vss / 1000:.0f} тис. грн")
res.to_csv(ROOT / "data/processed/optimization_demo.csv", index=False)

# ---------------- Графіки --------------------------------------------------------------
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
for k, j in enumerate(CROPS):
    a1.step(u, y["Поле 2", j], where="mid", color=f"C{k}", label=j)
    L, c, U = intervals["Поле 2", j]
    a1.scatter([0.05, 0.5, 0.95], [L, c, U], color=f"C{k}", s=25, zorder=3)
a1.set_xlabel("Рівень u (0 – дуже поганий рік, 1 – дуже добрий)")
a1.set_ylabel("Урожайність, ц/га")
a1.set_title(f"Сценарії для «Поля 2» (K = {K}); точки – L, центр, U")
a1.grid(alpha=0.3); a1.legend()
points = {}                                   # однакові плани показуємо однією точкою
for name, (_, ev) in plans.items():
    points.setdefault((round(ev["CVaR"] / 1000), round(ev["E"] / 1000)), []).append(name)
for (cv, e), names in points.items():
    a2.scatter(cv, e, s=40)
    a2.annotate("\n".join(names), (cv, e), fontsize=8, xytext=(6, -4), textcoords="offset points", va="top")
a2.margins(x=0.25, y=0.15)
a2.set_xlabel("CVaR₀,₉ прибутку (середнє у 10 % найгірших років), тис. грн")
a2.set_ylabel("Очікуваний прибуток E[P], тис. грн")
a2.set_title("Компроміс «прибуток – ризик» (ДЕМО-господарство)")
a2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "docs/figures/optimization_demo.png", dpi=200)
print("\nГрафік: docs/figures/optimization_demo.png")
