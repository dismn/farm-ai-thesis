"""
Крок 20. Створення бази даних інформаційної системи (підрозділ 3.5) і початкове наповнення:
  • господарство ФГ «Покрова»;
  • дозволи (permission) і ролі з ієрархією (RBAC, рисунок 3.5): Фермер, Агроном, Бухгалтер,
    Працівник → Механізатор, Водій (нові ролі фермер зможе додавати без зміни коду);
  • довідники культур і сезонів;
  • обліковий запис фермера (пароль вводиться з клавіатури і зберігається лише як хеш).
Поля, техніку, склад і правила сівозміни буде внесено після розмови з фермером.
Запуск:  python scripts/20_init_db.py          (створює data/farm.db)
"""
import sys, pathlib, getpass
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from sqlalchemy import select
from sqlalchemy.orm import Session
from src.ims.db import (DB_URL, Crop, Farm, Permission, Role, Season, User, create_all, get_engine,
                        role_permissions)

PERMISSIONS = {
    "field.view": "Перегляд полів, карти й класів продуктивності",
    "field.edit": "Додавання та редагування полів і їх історії",
    "prediction.view": "Перегляд прогнозів урожайності з інтервалами",
    "plan.create": "Розрахунок і збереження плану посівів",
    "plan.view": "Перегляд планів",
    "stock.view": "Перегляд складу й залишків",
    "stock.edit": "Надходження та списання матеріалів",
    "task.view": "Перегляд власних нарядів",
    "task.assign": "Формування й призначення нарядів",
    "operation.create": "Внесення фактично виконаних робіт і рейсів",
    "finance.view": "Перегляд витрат і фінансових показників",
    "report.export": "Вивантаження звітів (XLSX для BAS)",
    "users.manage": "Керування користувачами й ролями",
}
# роль: (батьківська роль, власні дозволи); дочірня роль успадковує дозволи батьківської
ROLES = {
    "Працівник": (None, ["task.view", "operation.create"]),
    "Механізатор": ("Працівник", ["field.view"]),
    "Водій": ("Працівник", []),
    "Бухгалтер": (None, ["finance.view", "report.export", "stock.view", "plan.view"]),
    "Агроном": (None, ["field.view", "field.edit", "prediction.view", "plan.create", "plan.view",
                       "stock.view", "stock.edit", "task.view", "task.assign", "report.export"]),
    "Фермер": ("Агроном", ["finance.view", "operation.create", "users.manage"]),
}
CROPS = ["пшениця озима", "кукурудза", "соняшник", "ячмінь ярий", "соя", "ріпак озимий"]
SEASONS = range(2020, 2027)

db_file = ROOT / "data" / "farm.db"
if db_file.exists():
    sys.exit(f"База {db_file} вже існує. Щоб створити заново, спершу видаліть цей файл.")

engine = get_engine()
create_all(engine)
with Session(engine) as s:
    farm = Farm(name="ФГ «Покрова»", address="с. Покровська Багачка, Лубенський р-н, Полтавська обл.")
    s.add(farm)
    s.flush()

    perms = {code: Permission(code=code, description=d) for code, d in PERMISSIONS.items()}
    s.add_all(perms.values())

    roles = {}
    for name, (parent, codes) in ROLES.items():           # батьківські ролі в словнику йдуть раніше
        roles[name] = Role(farm_id=farm.id, name=name, parent=roles.get(parent),
                           permissions=[perms[c] for c in codes])
    s.add_all(roles.values())

    s.add_all(Crop(name=c) for c in CROPS)
    s.add_all(Season(year=y) for y in SEASONS)

    print("Обліковий запис фермера (адміністратора системи)")
    login = input("  логін [farmer]: ").strip() or "farmer"
    while True:
        p1 = getpass.getpass("  пароль (не відображається): ")
        if len(p1) >= 8 and p1 == getpass.getpass("  повторіть пароль: "):
            break
        print("  Пароль має містити щонайменше 8 символів і збігатися в обох полях.")
    user = User(farm_id=farm.id, name="Фермер", login=login, roles=[roles["Фермер"]])
    user.set_password(p1)
    s.add(user)
    s.commit()

    # Перевірка RBAC: що може кожна роль (з успадкуванням)
    print(f"\nБазу створено: {DB_URL}")
    print("\nДозволи ролей (з урахуванням ієрархії):")
    for r in s.scalars(select(Role)).all():
        codes = role_permissions(r)
        print(f"  {r.name:<12} {len(codes):>2}: {', '.join(sorted(codes))}")
    u = s.scalar(select(User).where(User.login == login))
    print(f"\nПеревірка входу: пароль правильний – {u.check_password(p1)}, "
          f"неправильний – {u.check_password(p1 + 'x')}; може керувати користувачами – {u.can('users.manage')}")
    print(f"\nКультур: {len(CROPS)}, сезонів: {len(SEASONS)}. Поля й техніку внесемо після розмови з фермером.")
