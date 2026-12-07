"""
Модель даних інформаційної системи (підрозділ 3.5, рисунки 3.4–3.6).
SQLAlchemy 2.0; на етапі прототипу – SQLite (файл data/farm.db), без змін коду можна перейти на PostgreSQL,
замінивши рядок підключення DB_URL.
Таблиці:
  основна схема (рис. 3.4): farm, users, resource, operation, field, ndvi_obs, field_season, season,
                            field_class, prediction, crop, rotation_rule, model_version, plan, plan_item
  RBAC (рис. 3.5):           user_role, role, role_permission, permission
  оперативна (рис. 3.6):     material, stock_movement, tech_operation, material_norm, task
"""
from __future__ import annotations

import datetime as dt
import hashlib
import os
import pathlib

from sqlalchemy import (Boolean, Column, Date, DateTime, Float, ForeignKey, Index, Integer, String,
                        Table, Text, UniqueConstraint, create_engine, func, select)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

ROOT = pathlib.Path(__file__).resolve().parents[2]
DB_URL = os.environ.get("FARM_DB_URL", f"sqlite:///{(ROOT / 'data' / 'farm.db').as_posix()}")


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------- RBAC (рисунок 3.5)
user_role = Table(
    "user_role", Base.metadata,
    Column("user_id", ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("role_id", ForeignKey("role.id", ondelete="CASCADE"), primary_key=True),
)
role_permission = Table(
    "role_permission", Base.metadata,
    Column("role_id", ForeignKey("role.id", ondelete="CASCADE"), primary_key=True),
    Column("permission_id", ForeignKey("permission.id", ondelete="CASCADE"), primary_key=True),
)


class Farm(Base):
    __tablename__ = "farm"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    address: Mapped[str | None] = mapped_column(String(300))
    fields: Mapped[list["Field"]] = relationship(back_populates="farm")


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    farm_id: Mapped[int] = mapped_column(ForeignKey("farm.id"))
    name: Mapped[str] = mapped_column(String(200))
    login: Mapped[str] = mapped_column(String(100), unique=True)
    password_hash: Mapped[str] = mapped_column(String(200))
    roles: Mapped[list["Role"]] = relationship(secondary=user_role, back_populates="users")

    def set_password(self, password: str) -> None:
        salt = os.urandom(16)
        h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
        self.password_hash = f"pbkdf2${salt.hex()}${h.hex()}"

    def check_password(self, password: str) -> bool:
        _, salt, h = self.password_hash.split("$")
        return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex() == h

    def permissions(self) -> set[str]:
        """Усі дозволи користувача: об'єднання дозволів усіх його ролей (з успадкуванням)."""
        codes = set()
        for role in self.roles:
            codes |= role_permissions(role)
        return codes

    def can(self, code: str) -> bool:
        return code in self.permissions()


class Role(Base):
    __tablename__ = "role"
    __table_args__ = (UniqueConstraint("farm_id", "name"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    farm_id: Mapped[int] = mapped_column(ForeignKey("farm.id"))
    name: Mapped[str] = mapped_column(String(100))
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("role.id"))
    parent: Mapped["Role | None"] = relationship(remote_side=[id])
    users: Mapped[list[User]] = relationship(secondary=user_role, back_populates="roles")
    permissions: Mapped[list["Permission"]] = relationship(secondary=role_permission)


def role_permissions(role: "Role") -> set[str]:
    """Дозволи ролі з урахуванням ієрархії: дочірня роль успадковує всі дозволи батьківських ролей."""
    codes, seen, r = set(), set(), role
    while r is not None and r.id not in seen:      # захист від випадкового циклу parent_id
        seen.add(r.id)
        codes |= {p.code for p in r.permissions}
        r = r.parent
    return codes


class Permission(Base):
    __tablename__ = "permission"
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(100), unique=True)
    description: Mapped[str | None] = mapped_column(String(300))


# ---------------------------------------------------------------- основна схема (рисунок 3.4)
class Resource(Base):
    __tablename__ = "resource"
    id: Mapped[int] = mapped_column(primary_key=True)
    farm_id: Mapped[int] = mapped_column(ForeignKey("farm.id"))
    type: Mapped[str] = mapped_column(String(50))          # техніка / люди / ...
    name: Mapped[str] = mapped_column(String(200))
    capacity: Mapped[float | None] = mapped_column(Float)    # годин на сезон або інша одиниця
    unit_cost: Mapped[float | None] = mapped_column(Float)


class Field(Base):
    __tablename__ = "field"
    id: Mapped[int] = mapped_column(primary_key=True)
    farm_id: Mapped[int] = mapped_column(ForeignKey("farm.id"))
    name: Mapped[str] = mapped_column(String(200))
    cadastral_no: Mapped[str | None] = mapped_column(String(50))
    area_ha: Mapped[float] = mapped_column(Float)
    geometry: Mapped[str | None] = mapped_column(Text)      # контур у форматі GeoJSON
    farm: Mapped[Farm] = relationship(back_populates="fields")


class Season(Base):
    __tablename__ = "season"
    id: Mapped[int] = mapped_column(primary_key=True)
    year: Mapped[int] = mapped_column(Integer, unique=True)


class Crop(Base):
    __tablename__ = "crop"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    t_base: Mapped[float | None] = mapped_column(Float)     # базова температура, °C
    price: Mapped[float | None] = mapped_column(Float)      # ціна, грн/т


class FieldSeason(Base):
    __tablename__ = "field_season"
    __table_args__ = (UniqueConstraint("field_id", "season_id"), Index("ix_fs_field_season", "field_id", "season_id"))
    id: Mapped[int] = mapped_column(primary_key=True)
    field_id: Mapped[int] = mapped_column(ForeignKey("field.id"))
    season_id: Mapped[int] = mapped_column(ForeignKey("season.id"))
    crop_id: Mapped[int] = mapped_column(ForeignKey("crop.id"))
    tech_level: Mapped[str | None] = mapped_column(String(50))
    actual_yield: Mapped[float | None] = mapped_column(Float)  # ц/га


class Operation(Base):
    """Фактично виконані роботи й рейси (облік, підрозділ 3.7.3)."""
    __tablename__ = "operation"
    id: Mapped[int] = mapped_column(primary_key=True)
    field_season_id: Mapped[int | None] = mapped_column(ForeignKey("field_season.id"))
    resource_id: Mapped[int | None] = mapped_column(ForeignKey("resource.id"))
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    date: Mapped[dt.date] = mapped_column(Date)
    op_type: Mapped[str] = mapped_column(String(100))
    hours: Mapped[float | None] = mapped_column(Float)
    fuel_l: Mapped[float | None] = mapped_column(Float)
    quantity: Mapped[float | None] = mapped_column(Float)
    unit: Mapped[str | None] = mapped_column(String(20))
    cost: Mapped[float | None] = mapped_column(Float)


class NdviObs(Base):
    __tablename__ = "ndvi_obs"
    __table_args__ = (UniqueConstraint("field_id", "date"), Index("ix_ndvi_field_date", "field_id", "date"))
    id: Mapped[int] = mapped_column(primary_key=True)
    field_id: Mapped[int] = mapped_column(ForeignKey("field.id"))
    date: Mapped[dt.date] = mapped_column(Date)
    ndvi: Mapped[float] = mapped_column(Float)
    valid_share: Mapped[float] = mapped_column(Float)


class FieldClass(Base):
    __tablename__ = "field_class"
    id: Mapped[int] = mapped_column(primary_key=True)
    field_id: Mapped[int] = mapped_column(ForeignKey("field.id"))
    computed_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.now)
    m_rel: Mapped[float | None] = mapped_column(Float)
    d_rel: Mapped[float | None] = mapped_column(Float)
    class_k: Mapped[int] = mapped_column(Integer)


class ModelVersion(Base):
    __tablename__ = "model_version"
    id: Mapped[int] = mapped_column(primary_key=True)
    crop_id: Mapped[int] = mapped_column(ForeignKey("crop.id"))
    algorithm: Mapped[str] = mapped_column(String(100))
    alpha: Mapped[float] = mapped_column(Float)
    metrics: Mapped[str | None] = mapped_column(Text)        # JSON
    file_path: Mapped[str | None] = mapped_column(String(300))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.now)


class Prediction(Base):
    __tablename__ = "prediction"
    id: Mapped[int] = mapped_column(primary_key=True)
    field_id: Mapped[int] = mapped_column(ForeignKey("field.id"))
    season_id: Mapped[int] = mapped_column(ForeignKey("season.id"))
    crop_id: Mapped[int] = mapped_column(ForeignKey("crop.id"))
    model_id: Mapped[int] = mapped_column(ForeignKey("model_version.id"))
    y_hat: Mapped[float] = mapped_column(Float)
    lower: Mapped[float] = mapped_column(Float)
    upper: Mapped[float] = mapped_column(Float)
    bias_b: Mapped[float | None] = mapped_column(Float)


class RotationRule(Base):
    __tablename__ = "rotation_rule"
    prev_crop_id: Mapped[int] = mapped_column(ForeignKey("crop.id"), primary_key=True)
    crop_id: Mapped[int] = mapped_column(ForeignKey("crop.id"), primary_key=True)
    allowed: Mapped[bool] = mapped_column(Boolean)


class Plan(Base):
    __tablename__ = "plan"
    id: Mapped[int] = mapped_column(primary_key=True)
    farm_id: Mapped[int] = mapped_column(ForeignKey("farm.id"))
    season_id: Mapped[int] = mapped_column(ForeignKey("season.id"))
    lam: Mapped[float] = mapped_column("lambda", Float)
    beta: Mapped[float] = mapped_column(Float)
    k_scen: Mapped[int] = mapped_column(Integer)
    exp_profit: Mapped[float | None] = mapped_column(Float)
    cvar: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.now)
    items: Mapped[list["PlanItem"]] = relationship(cascade="all, delete-orphan")


class PlanItem(Base):
    __tablename__ = "plan_item"
    id: Mapped[int] = mapped_column(primary_key=True)
    plan_id: Mapped[int] = mapped_column(ForeignKey("plan.id"))
    field_id: Mapped[int] = mapped_column(ForeignKey("field.id"))
    crop_id: Mapped[int] = mapped_column(ForeignKey("crop.id"))
    tech_level: Mapped[str | None] = mapped_column(String(50))


# ---------------------------------------------------------------- оперативна підсхема (рисунок 3.6)
class Material(Base):
    __tablename__ = "material"
    id: Mapped[int] = mapped_column(primary_key=True)
    farm_id: Mapped[int] = mapped_column(ForeignKey("farm.id"))
    name: Mapped[str] = mapped_column(String(200))
    category: Mapped[str | None] = mapped_column(String(100))  # насіння / добрива / ЗЗР / пальне
    unit: Mapped[str] = mapped_column(String(20))
    price: Mapped[float | None] = mapped_column(Float)
    min_stock: Mapped[float | None] = mapped_column(Float)


class StockMovement(Base):
    """Рух матеріалу: + надходження, − витрата/списання. Залишок = сума рухів (не зберігається окремо)."""
    __tablename__ = "stock_movement"
    id: Mapped[int] = mapped_column(primary_key=True)
    material_id: Mapped[int] = mapped_column(ForeignKey("material.id"))
    date: Mapped[dt.date] = mapped_column(Date)
    qty: Mapped[float] = mapped_column(Float)
    kind: Mapped[str] = mapped_column(String(30))              # надходження / витрата / списання
    task_id: Mapped[int | None] = mapped_column(ForeignKey("task.id"))


class TechOperation(Base):
    __tablename__ = "tech_operation"
    id: Mapped[int] = mapped_column(primary_key=True)
    crop_id: Mapped[int] = mapped_column(ForeignKey("crop.id"))
    tech_level: Mapped[str | None] = mapped_column(String(50))
    op_type: Mapped[str] = mapped_column(String(100))
    window_start: Mapped[str | None] = mapped_column(String(5))  # 'MM-DD'
    window_end: Mapped[str | None] = mapped_column(String(5))
    machine_type: Mapped[str | None] = mapped_column(String(100))
    rate_ha_h: Mapped[float | None] = mapped_column(Float)
    prev_op_id: Mapped[int | None] = mapped_column(ForeignKey("tech_operation.id"))


class MaterialNorm(Base):
    __tablename__ = "material_norm"
    tech_operation_id: Mapped[int] = mapped_column(ForeignKey("tech_operation.id"), primary_key=True)
    material_id: Mapped[int] = mapped_column(ForeignKey("material.id"), primary_key=True)
    qty_per_ha: Mapped[float] = mapped_column(Float)


class Task(Base):
    __tablename__ = "task"
    id: Mapped[int] = mapped_column(primary_key=True)
    plan_item_id: Mapped[int | None] = mapped_column(ForeignKey("plan_item.id"))
    tech_operation_id: Mapped[int | None] = mapped_column(ForeignKey("tech_operation.id"))
    resource_id: Mapped[int | None] = mapped_column(ForeignKey("resource.id"))
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    date: Mapped[dt.date] = mapped_column(Date)
    hours_plan: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(30), default="заплановано")
    operation_id: Mapped[int | None] = mapped_column(ForeignKey("operation.id"))


# ---------------------------------------------------------------- службові функції
def get_engine(url: str = DB_URL):
    return create_engine(url, future=True)


def create_all(engine) -> None:
    Base.metadata.create_all(engine)


def stock_balance(session: Session, material_id: int) -> float:
    """Залишок матеріалу як сума всіх його рухів (формула залишку, підрозділ 3.7.1)."""
    total = session.scalar(select(func.coalesce(func.sum(StockMovement.qty), 0.0))
                           .where(StockMovement.material_id == material_id))
    return float(total)
