"""《星晶地窟（PrismCrypt）》锁定数值表、难度参数与评分规则配置。

所有难度数值与星级评分阈值在本模块集中定义，Python 端、离线 HTML 端与文档表格严格同源。
"""

from __future__ import annotations
from dataclasses import dataclass

DEFAULT_SEED = 2026201
DEFAULT_DIFFICULTY = "normal"

# 固定逻辑步长（30 TPS），保证 Python 与 JavaScript 跨端确定性模拟一致
TICK_RATE = 30
DT = 1.0 / TICK_RATE

# 地形效果常量
MUD_SPEED_MULTIPLIER = 0.65  # 泥沼使玩家移速降至 65%（同时在带权寻路中进入代价=3）

# 圆形实体半径（以地牢格为单位）
PLAYER_RADIUS = 0.30
MELEE_RADIUS = 0.30
RANGED_RADIUS = 0.28
BOSS_RADIUS = 0.48
BULLET_RADIUS = 0.14
PICKUP_RADIUS = 0.36


@dataclass(frozen=True)
class DifficultyConfig:
    """单档难度的完整锁定数值配置。"""

    key: str
    label: str
    width: int
    height: int
    min_room_size: int
    loop_ratio: float
    player_max_hp: int
    player_atk: int
    player_speed: float
    player_atk_cd: float
    dash_cd: float
    dash_duration: float
    dash_invuln: float
    dash_speed_mult: float
    room_monsters_min: int
    room_monsters_max: int
    melee_hp: int
    melee_dmg: int
    melee_speed: float
    ranged_hp: int
    ranged_dmg: int
    ranged_speed: float
    ranged_fire_cd: float
    boss_hp: int
    boss_bullet_dmg: int
    boss_melee_dmg: int
    boss_speed: float
    boss_fire_cd: float
    max_heal_drops: int
    heal_amount: int
    trap_damage: int
    trap_cooldown: float
    combat_par_seconds: float  # 理论基准战斗参考耗时（用于计算通关耗时比）


DIFFICULTIES: dict[str, DifficultyConfig] = {
    "easy": DifficultyConfig(
        key="easy",
        label="简单",
        width=35,
        height=25,
        min_room_size=5,
        loop_ratio=0.25,
        player_max_hp=14,
        player_atk=3,
        player_speed=5.8,
        player_atk_cd=0.26,
        dash_cd=1.5,
        dash_duration=0.20,
        dash_invuln=0.24,
        dash_speed_mult=2.5,
        room_monsters_min=2,
        room_monsters_max=3,
        melee_hp=4,
        melee_dmg=1,
        melee_speed=2.4,
        ranged_hp=3,
        ranged_dmg=1,
        ranged_speed=1.9,
        ranged_fire_cd=2.0,
        boss_hp=22,
        boss_bullet_dmg=1,
        boss_melee_dmg=2,
        boss_speed=2.0,
        boss_fire_cd=1.6,
        max_heal_drops=4,
        heal_amount=3,
        trap_damage=1,
        trap_cooldown=1.2,
        combat_par_seconds=32.0,
    ),
    "normal": DifficultyConfig(
        key="normal",
        label="普通",
        width=45,
        height=33,
        min_room_size=5,
        loop_ratio=0.20,
        player_max_hp=10,
        player_atk=2,
        player_speed=5.5,
        player_atk_cd=0.28,
        dash_cd=1.8,
        dash_duration=0.20,
        dash_invuln=0.22,
        dash_speed_mult=2.4,
        room_monsters_min=3,
        room_monsters_max=4,
        melee_hp=5,
        melee_dmg=1,
        melee_speed=2.7,
        ranged_hp=4,
        ranged_dmg=1,
        ranged_speed=2.1,
        ranged_fire_cd=1.7,
        boss_hp=32,
        boss_bullet_dmg=2,
        boss_melee_dmg=2,
        boss_speed=2.2,
        boss_fire_cd=1.35,
        max_heal_drops=3,
        heal_amount=2,
        trap_damage=1,
        trap_cooldown=1.2,
        combat_par_seconds=45.0,
    ),
    "hard": DifficultyConfig(
        key="hard",
        label="困难",
        width=55,
        height=41,
        min_room_size=5,
        loop_ratio=0.15,
        player_max_hp=8,
        player_atk=2,
        player_speed=5.3,
        player_atk_cd=0.30,
        dash_cd=2.1,
        dash_duration=0.18,
        dash_invuln=0.20,
        dash_speed_mult=2.3,
        room_monsters_min=4,
        room_monsters_max=5,
        melee_hp=6,
        melee_dmg=2,
        melee_speed=3.0,
        ranged_hp=5,
        ranged_dmg=2,
        ranged_speed=2.3,
        ranged_fire_cd=1.4,
        boss_hp=44,
        boss_bullet_dmg=2,
        boss_melee_dmg=3,
        boss_speed=2.4,
        boss_fire_cd=1.15,
        max_heal_drops=2,
        heal_amount=2,
        trap_damage=2,
        trap_cooldown=1.0,
        combat_par_seconds=60.0,
    ),
}

# 二选一成长强化池（均不直接回血，确保有限回血道具与生命值的真实取舍）
UPGRADE_POOL: tuple[dict[str, str], ...] = (
    {"id": "atk_up", "name": "星晶锋刃", "desc": "攻击力 +1"},
    {"id": "firerate_up", "name": "疾速连射", "desc": "攻击冷却 -18%"},
    {"id": "speed_up", "name": "轻灵步伐", "desc": "移动速度 +14%"},
    {"id": "dash_up", "name": "相位跃迁", "desc": "闪避冷却 -22%"},
)

# 星级评分阈值（依据 20 条简单 + 20 条普通种子批量模拟分布校准并固定，严禁为全三星反向放宽）
# 评价口径：同时要求通关耗时比（实际时间 / 基准时间）、剩余生命比例、受伤次数三项达标
STAR_THRESHOLDS: dict[str, dict[str, float | int]] = {
    "three_star": {
        "max_time_ratio": 0.90,
        "min_hp_ratio": 0.70,
        "max_hits_taken": 4,
    },
    "two_star": {
        "max_time_ratio": 1.25,
        "min_hp_ratio": 0.40,
        "max_hits_taken": 8,
    },
}


def validate_difficulty(difficulty: str) -> DifficultyConfig:
    """校验难度名称，非法输入抛出中文 ValueError。"""
    key = str(difficulty).strip().lower()
    if key not in DIFFICULTIES:
        valid = " / ".join(DIFFICULTIES.keys())
        raise ValueError(f"难度参数非法：'{difficulty}'，仅支持 {valid}（简单/普通/困难）。")
    return DIFFICULTIES[key]


def evaluate_star_rating(
    elapsed_time: float,
    baseline_time: float,
    hp: int,
    max_hp: int,
    hits_taken: int,
) -> dict[str, object]:
    """根据通关时间、剩余生命比例与受伤次数综合评定 1–3 星等级。"""
    safe_base = max(1.0, baseline_time)
    time_ratio = elapsed_time / safe_base
    hp_ratio = max(0.0, hp) / max(1, max_hp)

    t3 = STAR_THRESHOLDS["three_star"]
    t2 = STAR_THRESHOLDS["two_star"]
    if (
        time_ratio <= float(t3["max_time_ratio"])
        and hp_ratio >= float(t3["min_hp_ratio"])
        and hits_taken <= int(t3["max_hits_taken"])
    ):
        stars = 3
        grade = "三星·星晶大师"
    elif (
        time_ratio <= float(t2["max_time_ratio"])
        and hp_ratio >= float(t2["min_hp_ratio"])
        and hits_taken <= int(t2["max_hits_taken"])
    ):
        stars = 2
        grade = "二星·稳健探险者"
    else:
        stars = 1
        grade = "一星·险胜脱出"

    return {
        "stars": stars,
        "grade": grade,
        "elapsed_time": round(elapsed_time, 2),
        "baseline_time": round(safe_base, 2),
        "time_ratio": round(time_ratio, 3),
        "hp_ratio": round(hp_ratio, 3),
        "hits_taken": hits_taken,
    }
