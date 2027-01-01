"""《星晶地窟（PrismCrypt）》固定时间步长实时动作地牢引擎。

核心数据结构在玩法中的真实分工：
1. BSP 二叉树 + 并查集/快排 Kruskal：生成房间、走廊与拓扑门道；
2. 循环队列 BFS 共享距离场：全体怪物共享到玩家的最短距离表追击，玩家换格或固定间隔才重算；
3. 手工哈希表空间哈希网格（SpatialHashGrid）：每帧管理怪物、子弹、掉落物碰撞查询；
4. 手工最小堆事件调度器（EventScheduler）+ 循环队列（CircularQueue）：管理怪物波次出场、远程/Boss 射击冷却与 Boss 二阶段狂暴；
5. 状态图 BFS (x, y, mask)：计算“理论最短收集路线（不计怪物与战斗）”，仅用于方向提示与评级基准。
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Any

from ..structures.prng import Mulberry32
from ..structures.circular_queue import CircularQueue
from ..structures.spatial_hash import SpatialHashGrid
from ..structures.event_scheduler import EventScheduler
from ..dungeon.generator import (
    TILE_WALL,
    TILE_MUD,
    TILE_TRAP,
    DungeonData,
    Room,
    generate_dungeon,
)
from ..dungeon.pathfinding import (
    CollectionRouteResult,
    compute_distance_field,
    solve_crystal_collection_bfs,
)
from .config import (
    DEFAULT_SEED,
    DEFAULT_DIFFICULTY,
    DT,
    MUD_SPEED_MULTIPLIER,
    PLAYER_RADIUS,
    MELEE_RADIUS,
    RANGED_RADIUS,
    BOSS_RADIUS,
    BULLET_RADIUS,
    PICKUP_RADIUS,
    UPGRADE_POOL,
    DifficultyConfig,
    validate_difficulty,
    evaluate_star_rating,
)

# 预计算 8 方向单位向量（避免 Python 与 JS 间三角函数最后 1 ULP 差异，保证跨端位级确定性）
_INV_SQRT2 = 0.7071067811865475
RADIAL_8: tuple[tuple[float, float], ...] = (
    (1.0, 0.0),
    (_INV_SQRT2, _INV_SQRT2),
    (0.0, 1.0),
    (-_INV_SQRT2, _INV_SQRT2),
    (-1.0, 0.0),
    (-_INV_SQRT2, -_INV_SQRT2),
    (0.0, -1.0),
    (_INV_SQRT2, -_INV_SQRT2),
)

# Boss 3 路扇形散射偏移（正负约 16.26 度：cos=0.96, sin=0.28，精确有理数无三角函数误差）
_SPREAD_COS = 0.96
_SPREAD_SIN = 0.28

DIRS_4: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass
class InputState:
    """单帧玩家输入状态（固定时间步长消费）。"""

    move_x: float = 0.0
    move_y: float = 0.0
    aim_x: float = 0.0
    aim_y: float = 0.0
    has_aim: bool = False
    attack: bool = False
    dash: bool = False
    choose_upgrade: int = 0  # 0=未选择, 1=选项一, 2=选项二


@dataclass
class Monster:
    """怪物实体（近战幽影潜行者 / 远程晶刺射手 / Boss 晶核守卫）。"""

    entity_id: int
    kind: str  # melee | ranged | boss
    room_id: int
    x: float
    y: float
    radius: float
    hp: int
    max_hp: int
    speed: float
    damage: int
    melee_cd_timer: float = 0.0
    hit_flash: float = 0.0
    phase2_triggered: bool = False
    alive: bool = True


@dataclass
class Projectile:
    """弹丸实体（玩家星晶弹或敌方晶刺弹）。"""

    proj_id: int
    from_player: bool
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    damage: int
    ttl: float
    alive: bool = True


@dataclass
class Pickup:
    """地上可拾取道具（星晶 / 星露回血 / 传送出口）。"""

    pickup_id: int
    kind: str  # crystal | heal | exit
    x: float
    y: float
    value: int = 0  # crystal 对应索引 0/1/2；heal 对应回血量
    collected: bool = False


@dataclass
class FloatingText:
    """受击伤害数字与提示飘字（仅视觉表现，不影响物理状态）。"""

    x: float
    y: float
    text: str
    color: str
    ttl: float


class GameEngine:
    """《星晶地窟》实时动作地牢核心模拟引擎（与 UI 完全解耦）。"""

    def __init__(
        self,
        seed: int = DEFAULT_SEED,
        difficulty: str = DEFAULT_DIFFICULTY,
        width: int | None = None,
        height: int | None = None,
        min_room_size: int | None = None,
        loop_ratio: float | None = None,
    ) -> None:
        self.cfg: DifficultyConfig = validate_difficulty(difficulty)
        w = self.cfg.width if width is None else width
        h = self.cfg.height if height is None else height
        mr = self.cfg.min_room_size if min_room_size is None else min_room_size
        lr = self.cfg.loop_ratio if loop_ratio is None else loop_ratio

        self.dungeon: DungeonData = generate_dungeon(
            seed=seed,
            width=w,
            height=h,
            min_room_size=mr,
            loop_ratio=lr,
        )
        # 独立于地图生成的运行时随机流（确定性）
        self.play_rng: Mulberry32 = Mulberry32((self.dungeon.seed ^ 0x9E3779B9) & 0xFFFFFFFF)

        # 理论最短收集路线（状态图 BFS，不计怪物与战斗），仅作方向指引与评级基准
        self.collection_route: CollectionRouteResult = solve_crystal_collection_bfs(
            self.dungeon.grid,
            self.dungeon.width,
            self.dungeon.height,
            self.dungeon.start_pos,
            self.dungeon.crystal_positions,
            self.dungeon.exit_pos,
        )
        self.baseline_time: float = (
            self.collection_route.steps / self.cfg.player_speed + self.cfg.combat_par_seconds
        )

        # 玩家状态
        sx, sy = self.dungeon.start_pos
        self.px: float = sx + 0.5
        self.py: float = sy + 0.5
        self.facing_x: float = 1.0
        self.facing_y: float = 0.0
        self.hp: int = self.cfg.player_max_hp
        self.max_hp: int = self.cfg.player_max_hp
        self.atk: int = self.cfg.player_atk
        self.speed: float = self.cfg.player_speed
        self.atk_cd: float = self.cfg.player_atk_cd
        self.atk_timer: float = 0.0
        self.dash_cd: float = self.cfg.dash_cd
        self.dash_cd_timer: float = 0.0
        self.dash_timer: float = 0.0
        self.dash_dx: float = 1.0
        self.dash_dy: float = 0.0
        self.invuln_timer: float = 0.0
        self.trap_cd_timer: float = 0.0
        self.player_hit_flash: float = 0.0

        # 进度与战斗状态
        self.tick: int = 0
        self.active_ticks: int = 0
        self.run_started: bool = False  # 玩家首次移动/攻击/闪避后开始正式计时
        self.elapsed_time: float = 0.0
        self.status: str = "playing"  # playing | paused | upgrade | victory | defeat
        self.crystals_collected: int = 0
        self.collected_crystal_mask: int = 0
        self.kills: int = 0
        self.hits_taken: int = 0
        self.damage_dealt: int = 0
        self.heal_drops_spawned: int = 0
        self.upgrades_taken: list[str] = []
        self.pending_upgrades: list[dict[str, str]] = []
        self.banner_message: str = "探索地牢，集齐 3 颗星晶后开启首领房！"
        self.banner_timer: float = 4.0

        # 房间状态
        self.cleared_rooms: set[int] = {self.dungeon.start_room_id}
        for r in self.dungeon.rooms:
            if r.role == "normal":
                self.cleared_rooms.add(r.room_id)
        self.active_room_id: int | None = None
        self.locked_doors: set[tuple[int, int]] = set()
        self.boss_sealed: bool = True
        self._apply_boss_seal(True)

        # 视野迷雾（仅记录已探索区域，默认不全图可见）
        self.explored: list[list[bool]] = [
            [False] * self.dungeon.width for _ in range(self.dungeon.height)
        ]
        self.discovered_rooms: set[int] = {self.dungeon.start_room_id}

        # 实体与手工数据结构实例
        self._next_entity_id: int = 1
        self._next_proj_id: int = 1
        self._next_pickup_id: int = 1
        self.monsters: list[Monster] = []
        self.projectiles: list[Projectile] = []
        self.pickups: list[Pickup] = []
        self.floating_texts: list[FloatingText] = []

        # 1) 怪物波次循环队列
        self.wave_queue: CircularQueue[dict[str, Any]] = CircularQueue(initial_capacity=32)
        # 2) 最小堆事件调度器
        self.scheduler: EventScheduler = EventScheduler()
        # 3) 空间哈希网格（管理怪物、子弹、掉落物碰撞查询）
        self.monster_hash: SpatialHashGrid = SpatialHashGrid(cell_size=2.0, initial_capacity=64)
        self.pickup_hash: SpatialHashGrid = SpatialHashGrid(cell_size=2.0, initial_capacity=32)
        # 4) 循环队列 BFS 共享距离场
        self.distance_field: list[list[int]] = []
        self._df_player_tile: tuple[int, int] = (-1, -1)
        self._df_next_recompute_tick: int = 0
        self.distance_field_recomputes: int = 0

        self._update_fog_of_war()
        self._recompute_distance_field(force=True)

    def _apply_boss_seal(self, sealed: bool) -> None:
        boss_room = self.dungeon.rooms[self.dungeon.boss_room_id]
        self.boss_sealed = sealed
        for door in boss_room.doorways:
            if sealed:
                self.locked_doors.add(door)
            else:
                self.locked_doors.discard(door)

    def _add_floating_text(self, x: float, y: float, text: str, color: str) -> None:
        self.floating_texts.append(FloatingText(x=x, y=y, text=text, color=color, ttl=0.75))

    def _set_banner(self, msg: str, duration: float = 3.0) -> None:
        self.banner_message = msg
        self.banner_timer = duration

    def _is_tile_blocked(self, tx: int, ty: int) -> bool:
        if tx < 0 or ty < 0 or tx >= self.dungeon.width or ty >= self.dungeon.height:
            return True
        if self.dungeon.grid[ty][tx] == TILE_WALL:
            return True
        if (tx, ty) in self.locked_doors:
            return True
        return False

    def _circle_collides_wall(self, cx: float, cy: float, radius: float) -> bool:
        min_tx = math.floor(cx - radius)
        max_tx = math.floor(cx + radius)
        min_ty = math.floor(cy - radius)
        max_ty = math.floor(cy + radius)
        r2 = radius * radius
        for ty in range(min_ty, max_ty + 1):
            for tx in range(min_tx, max_tx + 1):
                if not self._is_tile_blocked(tx, ty):
                    continue
                # 点到格矩形 [tx, tx+1] x [ty, ty+1] 最近点距离检测
                nearest_x = max(float(tx), min(cx, float(tx + 1)))
                nearest_y = max(float(ty), min(cy, float(ty + 1)))
                dx = cx - nearest_x
                dy = cy - nearest_y
                if dx * dx + dy * dy < r2:
                    return True
        return False

    def _move_with_slide(self, x: float, y: float, dx: float, dy: float, radius: float) -> tuple[float, float, bool]:
        """沿墙壁平滑滑动移动，返回 (new_x, new_y, hit_wall)。"""
        hit = False
        nx = x + dx
        if not self._circle_collides_wall(nx, y, radius):
            x = nx
        else:
            hit = True
        ny = y + dy
        if not self._circle_collides_wall(x, ny, radius):
            y = ny
        else:
            hit = True
        return x, y, hit

    def _update_fog_of_war(self) -> None:
        """更新玩家周围视野迷雾与已探索房间记录。"""
        ptx = int(self.px)
        pty = int(self.py)
        vis_r = 6
        r2 = vis_r * vis_r
        w = self.dungeon.width
        h = self.dungeon.height
        y0 = max(0, pty - vis_r)
        y1 = min(h - 1, pty + vis_r)
        x0 = max(0, ptx - vis_r)
        x1 = min(w - 1, ptx + vis_r)
        for ty in range(y0, y1 + 1):
            dy = ty - pty
            row = self.explored[ty]
            for tx in range(x0, x1 + 1):
                dx = tx - ptx
                if dx * dx + dy * dy <= r2:
                    row[tx] = True

        for room in self.dungeon.rooms:
            if room.contains_tile(ptx, pty):
                self.discovered_rooms.add(room.room_id)
                for ry in range(max(0, room.y - 1), min(h, room.y + room.h + 1)):
                    for rx in range(max(0, room.x - 1), min(w, room.x + room.w + 1)):
                        self.explored[ry][rx] = True
                break

    def _recompute_distance_field(self, force: bool = False) -> None:
        ptile = (int(self.px), int(self.py))
        if force or ptile != self._df_player_tile or self.tick >= self._df_next_recompute_tick:
            self.distance_field = compute_distance_field(
                self.dungeon.grid,
                self.dungeon.width,
                self.dungeon.height,
                ptile,
                locked_doors=self.locked_doors,
            )
            self._df_player_tile = ptile
            self._df_next_recompute_tick = self.tick + 12  # 最多每 0.4s 重算一次
            self.distance_field_recomputes += 1

    def get_hint_target(self) -> dict[str, Any]:
        """依据状态图 BFS 理论最短收集路线返回下一目标坐标与方向（不绘制全图路线）。"""
        # 优先按状态图最优收集顺序找第一颗未收集星晶
        order = self.collection_route.crystal_order
        if not order:
            order = list(range(len(self.dungeon.crystal_positions)))
        for c_idx in order:
            if not (self.collected_crystal_mask & (1 << c_idx)):
                cx, cy = self.dungeon.crystal_positions[c_idx]
                tx, ty = cx + 0.5, cy + 0.5
                dx, dy = tx - self.px, ty - self.py
                dist = math.sqrt(dx * dx + dy * dy)
                ux, uy = (dx / dist, dy / dist) if dist > 1e-6 else (1.0, 0.0)
                return {
                    "kind": "crystal",
                    "label": f"下一目标：星晶 #{c_idx + 1}",
                    "x": tx,
                    "y": ty,
                    "dir_x": ux,
                    "dir_y": uy,
                    "dist": dist,
                    "note": self.collection_route.note,
                }

        ex, ey = self.dungeon.exit_pos
        tx, ty = ex + 0.5, ey + 0.5
        dx, dy = tx - self.px, ty - self.py
        dist = math.sqrt(dx * dx + dy * dy)
        ux, uy = (dx / dist, dy / dist) if dist > 1e-6 else (1.0, 0.0)
        return {
            "kind": "boss_exit",
            "label": "下一目标：首领房 / 星晶出口",
            "x": tx,
            "y": ty,
            "dir_x": ux,
            "dir_y": uy,
            "dist": dist,
            "note": self.collection_route.note,
        }

    def toggle_pause(self) -> None:
        if self.status == "playing":
            self.status = "paused"
        elif self.status == "paused":
            self.status = "playing"

    def choose_upgrade(self, option_index: int) -> bool:
        """在二选一成长强化弹窗中选择第 1 或第 2 项（1-indexed）。"""
        if self.status != "upgrade":
            return False
        if option_index not in (1, 2) or option_index > len(self.pending_upgrades):
            return False
        choice = self.pending_upgrades[option_index - 1]
        uid = choice["id"]
        if uid == "atk_up":
            self.atk += 1
        elif uid == "firerate_up":
            self.atk_cd = max(0.14, self.atk_cd * 0.82)
        elif uid == "speed_up":
            self.speed = min(8.2, self.speed * 1.14)
        elif uid == "dash_up":
            self.dash_cd = max(0.85, self.dash_cd * 0.78)
        self.upgrades_taken.append(uid)
        self.pending_upgrades.clear()
        self.status = "playing"
        self._set_banner(f"获得强化：{choice['name']}（{choice['desc']}）", 2.5)
        self._add_floating_text(self.px, self.py - 0.5, choice["name"], "#38bdf8")
        return True

    def _check_room_entry_trigger(self) -> None:
        """检测玩家是否进入未清理的战斗房 / 星晶房 / Boss 房，触发关门与波次刷怪。"""
        if self.active_room_id is not None:
            return
        for room in self.dungeon.rooms:
            if room.room_id in self.cleared_rooms:
                continue
            if room.role not in ("combat", "crystal", "boss"):
                continue
            if room.role == "boss" and self.boss_sealed:
                continue
            # 玩家身体完全进入房间内部再关门，避免卡在门框上
            if (
                room.x + 0.45 <= self.px <= room.x + room.w - 0.45
                and room.y + 0.45 <= self.py <= room.y + room.h - 0.45
            ):
                self._start_room_encounter(room)
                break

    def _pick_spawn_position(self, room: Room) -> tuple[float, float]:
        """在房间内挑选距离玩家尽量远的可行走出生点。"""
        best_pos = (room.cx + 0.5, room.cy + 0.5)
        best_d2 = -1.0
        for _ in range(12):
            tx = self.play_rng.randint(room.x, room.x + room.w - 1)
            ty = self.play_rng.randint(room.y, room.y + room.h - 1)
            if self.dungeon.grid[ty][tx] == TILE_WALL:
                continue
            cx, cy = tx + 0.5, ty + 0.5
            d2 = (cx - self.px) ** 2 + (cy - self.py) ** 2
            if d2 >= 5.5:
                return cx, cy
            if d2 > best_d2:
                best_d2 = d2
                best_pos = (cx, cy)
        return best_pos

    def _start_room_encounter(self, room: Room) -> None:
        self.run_started = True
        self.active_room_id = room.room_id
        for door in room.doorways:
            self.locked_doors.add(door)
        self._recompute_distance_field(force=True)

        if room.role == "boss":
            self._set_banner("首领现身：晶核守卫！击败它开启星晶出口！", 3.5)
            # 波次 1：Boss 居中登场 + 1 只近战护卫，通过循环队列与最小堆事件调度
            self.wave_queue.enqueue(
                {"room_id": room.room_id, "kind": "boss", "x": room.cx + 0.5, "y": room.cy + 0.5}
            )
            sx, sy = self._pick_spawn_position(room)
            self.wave_queue.enqueue({"room_id": room.room_id, "kind": "melee", "x": sx, "y": sy})
            self.scheduler.schedule(self.elapsed_time + 0.15, "spawn_wave", {"count": 2})
        else:
            total = self.play_rng.randint(self.cfg.room_monsters_min, self.cfg.room_monsters_max)
            wave1 = (total + 1) // 2
            wave2 = total - wave1
            for i in range(total):
                kind = "ranged" if (i % 2 == 1) else "melee"
                sx, sy = self._pick_spawn_position(room)
                self.wave_queue.enqueue({"room_id": room.room_id, "kind": kind, "x": sx, "y": sy})
            self.scheduler.schedule(self.elapsed_time + 0.10, "spawn_wave", {"count": wave1})
            if wave2 > 0:
                self.scheduler.schedule(self.elapsed_time + 2.20, "spawn_wave", {"count": wave2})
            label = "星晶守卫房" if room.role == "crystal" else "战斗房"
            self._set_banner(f"进入{label}！门已封锁，消灭全部怪物后解锁！", 2.5)

    def _spawn_monster(self, room_id: int, kind: str, x: float, y: float) -> Monster:
        mid = self._next_entity_id
        self._next_entity_id += 1
        if kind == "boss":
            m = Monster(
                entity_id=mid,
                kind="boss",
                room_id=room_id,
                x=x,
                y=y,
                radius=BOSS_RADIUS,
                hp=self.cfg.boss_hp,
                max_hp=self.cfg.boss_hp,
                speed=self.cfg.boss_speed,
                damage=self.cfg.boss_melee_dmg,
            )
            self.scheduler.schedule(self.elapsed_time + 1.0, "boss_attack", {"monster_id": mid})
        elif kind == "ranged":
            m = Monster(
                entity_id=mid,
                kind="ranged",
                room_id=room_id,
                x=x,
                y=y,
                radius=RANGED_RADIUS,
                hp=self.cfg.ranged_hp,
                max_hp=self.cfg.ranged_hp,
                speed=self.cfg.ranged_speed,
                damage=self.cfg.ranged_dmg,
            )
            self.scheduler.schedule(
                self.elapsed_time + self.cfg.ranged_fire_cd * 0.65,
                "ranged_attack",
                {"monster_id": mid},
            )
        else:
            m = Monster(
                entity_id=mid,
                kind="melee",
                room_id=room_id,
                x=x,
                y=y,
                radius=MELEE_RADIUS,
                hp=self.cfg.melee_hp,
                max_hp=self.cfg.melee_hp,
                speed=self.cfg.melee_speed,
                damage=self.cfg.melee_dmg,
            )
        self.monsters.append(m)
        return m

    def _find_monster(self, monster_id: int) -> Monster | None:
        for m in self.monsters:
            if m.entity_id == monster_id and m.alive:
                return m
        return None

    def _spawn_projectile(
        self,
        from_player: bool,
        x: float,
        y: float,
        ux: float,
        uy: float,
        speed: float,
        damage: int,
        ttl: float = 1.6,
    ) -> None:
        pid = self._next_proj_id
        self._next_proj_id += 1
        self.projectiles.append(
            Projectile(
                proj_id=pid,
                from_player=from_player,
                x=x,
                y=y,
                vx=ux * speed,
                vy=uy * speed,
                radius=BULLET_RADIUS,
                damage=damage,
                ttl=ttl,
            )
        )

    def _process_scheduled_events(self) -> None:
        """从最小堆事件调度器中弹出并执行当前时刻的所有到期事件。"""
        events = self.scheduler.pop_ready(self.elapsed_time)
        for ev in events:
            if ev.kind == "spawn_wave":
                count = int(ev.payload["count"])
                for _ in range(count):
                    if self.wave_queue.is_empty():
                        break
                    item = self.wave_queue.dequeue()
                    self._spawn_monster(item["room_id"], item["kind"], item["x"], item["y"])
            elif ev.kind == "ranged_attack":
                m = self._find_monster(int(ev.payload["monster_id"]))
                if m is None:
                    continue
                dx = self.px - m.x
                dy = self.py - m.y
                dist = math.sqrt(dx * dx + dy * dy)
                if dist > 1e-6 and dist <= 12.0:
                    self._spawn_projectile(
                        from_player=False,
                        x=m.x,
                        y=m.y,
                        ux=dx / dist,
                        uy=dy / dist,
                        speed=6.4,
                        damage=self.cfg.ranged_dmg,
                        ttl=2.0,
                    )
                self.scheduler.schedule(
                    self.elapsed_time + self.cfg.ranged_fire_cd,
                    "ranged_attack",
                    {"monster_id": m.entity_id},
                )
            elif ev.kind == "boss_attack":
                m = self._find_monster(int(ev.payload["monster_id"]))
                if m is None:
                    continue
                dx = self.px - m.x
                dy = self.py - m.y
                dist = math.sqrt(dx * dx + dy * dy)
                ux, uy = (dx / dist, dy / dist) if dist > 1e-6 else (1.0, 0.0)
                if m.phase2_triggered:
                    # 二阶段：3 路扇形齐射
                    dirs = [
                        (ux, uy),
                        (ux * _SPREAD_COS - uy * _SPREAD_SIN, ux * _SPREAD_SIN + uy * _SPREAD_COS),
                        (ux * _SPREAD_COS + uy * _SPREAD_SIN, -ux * _SPREAD_SIN + uy * _SPREAD_COS),
                    ]
                    for bdx, bdy in dirs:
                        self._spawn_projectile(
                            from_player=False,
                            x=m.x,
                            y=m.y,
                            ux=bdx,
                            uy=bdy,
                            speed=6.8,
                            damage=self.cfg.boss_bullet_dmg,
                            ttl=2.2,
                        )
                    cd = self.cfg.boss_fire_cd * 0.85
                else:
                    self._spawn_projectile(
                        from_player=False,
                        x=m.x,
                        y=m.y,
                        ux=ux,
                        uy=uy,
                        speed=6.5,
                        damage=self.cfg.boss_bullet_dmg,
                        ttl=2.2,
                    )
                    cd = self.cfg.boss_fire_cd
                self.scheduler.schedule(
                    self.elapsed_time + cd,
                    "boss_attack",
                    {"monster_id": m.entity_id},
                )
            elif ev.kind == "boss_phase2":
                m = self._find_monster(int(ev.payload["monster_id"]))
                if m is None:
                    continue
                # 8 方向环形星晶弹幕 + 召唤 2 只近战小怪
                for rdx, rdy in RADIAL_8:
                    self._spawn_projectile(
                        from_player=False,
                        x=m.x,
                        y=m.y,
                        ux=rdx,
                        uy=rdy,
                        speed=5.8,
                        damage=self.cfg.boss_bullet_dmg,
                        ttl=2.0,
                    )
                room = self.dungeon.rooms[m.room_id]
                for _ in range(2):
                    sx, sy = self._pick_spawn_position(room)
                    self.wave_queue.enqueue({"room_id": room.room_id, "kind": "melee", "x": sx, "y": sy})
                self.scheduler.schedule(self.elapsed_time + 0.25, "spawn_wave", {"count": 2})
                self._set_banner("晶核守卫进入狂暴二阶段！小心环形弹幕与援兵！", 3.0)

    def _damage_player(self, amount: int, source_label: str) -> None:
        if self.invuln_timer > 0.0 or self.dash_timer > 0.0 or self.status != "playing":
            return
        self.hp = max(0, self.hp - amount)
        self.hits_taken += 1
        self.invuln_timer = 0.55
        self.player_hit_flash = 0.25
        self._add_floating_text(self.px, self.py - 0.45, f"-{amount}", "#ef4444")
        if self.hp <= 0:
            self.status = "defeat"
            self._set_banner(f"探险失败（被{source_label}击败），按重开再次挑战。", 5.0)

    def _check_room_clear(self) -> None:
        if self.active_room_id is None:
            return
        if not self.wave_queue.is_empty():
            return
        # 检查当前房间是否还有存活怪物或待触发的 spawn_wave
        for m in self.monsters:
            if m.alive and m.room_id == self.active_room_id:
                return
        room = self.dungeon.rooms[self.active_room_id]
        self.cleared_rooms.add(room.room_id)
        for door in room.doorways:
            self.locked_doors.discard(door)
        self.active_room_id = None
        self._recompute_distance_field(force=True)

        # 生成房间奖励与进度物件
        if room.role == "crystal":
            c_idx = self.dungeon.crystal_room_ids.index(room.room_id)
            cx, cy = self.dungeon.crystal_positions[c_idx]
            self._spawn_pickup("crystal", cx + 0.5, cy + 0.5, value=c_idx)
            self._set_banner(f"星晶房已清理！拾取第 {c_idx + 1} 颗星晶！", 3.0)
        elif room.role == "boss":
            ex, ey = self.dungeon.exit_pos
            self._spawn_pickup("exit", ex + 0.5, ey + 0.5, value=0)
            self._set_banner("晶核守卫已倒下！星晶传送门开启，触碰即可通关！", 4.0)
            return

        # 有限回血道具掉落（受难度全局上限约束）
        if self.heal_drops_spawned < self.cfg.max_heal_drops:
            self.heal_drops_spawned += 1
            hx = min(room.x + room.w - 0.6, room.cx + 1.1)
            hy = room.cy + 0.5
            self._spawn_pickup("heal", hx, hy, value=self.cfg.heal_amount)

        # 触发二选一成长强化（从 4 个强化中确定性随机选 2 个）
        pool = list(UPGRADE_POOL)
        self.play_rng.shuffle_in_place(pool)
        self.pending_upgrades = [pool[0], pool[1]]
        self.status = "upgrade"

    def _spawn_pickup(self, kind: str, x: float, y: float, value: int = 0) -> None:
        pid = self._next_pickup_id
        self._next_pickup_id += 1
        self.pickups.append(Pickup(pickup_id=pid, kind=kind, x=x, y=y, value=value))

    def _monster_flow_direction(self, m: Monster) -> tuple[float, float]:
        """利用全图共享 BFS 距离场做 O(1) 梯度查询，决定怪物追击方向。"""
        tx = int(m.x)
        ty = int(m.y)
        w = self.dungeon.width
        h = self.dungeon.height
        if 0 <= tx < w and 0 <= ty < h:
            cur_d = self.distance_field[ty][tx]
        else:
            cur_d = -1

        # 若距离玩家极近（同格或相邻 1 格），直接朝玩家精确坐标移动
        dx = self.px - m.x
        dy = self.py - m.y
        dist = math.sqrt(dx * dx + dy * dy)
        if dist <= 1.6 or cur_d <= 1:
            return (dx / dist, dy / dist) if dist > 1e-6 else (0.0, 0.0)

        # 查四邻域中距离场值最小的格
        best_d = cur_d if cur_d >= 0 else 10**9
        best_nx, best_ny = tx, ty
        for ox, oy in DIRS_4:
            nx, ny = tx + ox, ty + oy
            if 0 <= nx < w and 0 <= ny < h:
                nd = self.distance_field[ny][nx]
                if 0 <= nd < best_d:
                    best_d = nd
                    best_nx, best_ny = nx, ny
        if best_nx != tx or best_ny != ty:
            gx = best_nx + 0.5 - m.x
            gy = best_ny + 0.5 - m.y
            gd = math.sqrt(gx * gx + gy * gy)
            if gd > 1e-6:
                return gx / gd, gy / gd
        return (dx / dist, dy / dist) if dist > 1e-6 else (0.0, 0.0)

    def _rebuild_spatial_hashes(self) -> None:
        """每帧用手工空间哈希网格索引所有存活怪物与未拾取道具，加速碰撞查询。"""
        self.monster_hash.clear()
        for idx, m in enumerate(self.monsters):
            if m.alive:
                self.monster_hash.insert(idx, m.x, m.y, m.radius)

        self.pickup_hash.clear()
        for idx, pk in enumerate(self.pickups):
            if not pk.collected:
                self.pickup_hash.insert(idx, pk.x, pk.y, PICKUP_RADIUS)

    def step(self, inp: InputState) -> None:
        """推进 1 个固定时间步长（DT = 1/30 秒）。"""
        if self.status == "upgrade":
            if inp.choose_upgrade in (1, 2):
                self.choose_upgrade(inp.choose_upgrade)
            return
        if self.status != "playing":
            return

        self.tick += 1
        # 计时从玩家首次移动、攻击或闪避后开始，避免开局读说明占用星级时间
        if not self.run_started and (
            inp.move_x != 0.0 or inp.move_y != 0.0 or inp.attack or inp.dash
        ):
            self.run_started = True
        if self.run_started:
            self.active_ticks += 1
            self.elapsed_time = self.active_ticks * DT

        # 1. 衰减计时器
        self.atk_timer = max(0.0, self.atk_timer - DT)
        self.dash_cd_timer = max(0.0, self.dash_cd_timer - DT)
        self.dash_timer = max(0.0, self.dash_timer - DT)
        self.invuln_timer = max(0.0, self.invuln_timer - DT)
        self.trap_cd_timer = max(0.0, self.trap_cd_timer - DT)
        self.player_hit_flash = max(0.0, self.player_hit_flash - DT)
        if self.banner_timer > 0.0:
            self.banner_timer = max(0.0, self.banner_timer - DT)

        # 2. 处理瞄准方向
        if inp.has_aim:
            adx = inp.aim_x - self.px
            ady = inp.aim_y - self.py
            ad = math.sqrt(adx * adx + ady * ady)
            if ad > 1e-6:
                self.facing_x = adx / ad
                self.facing_y = ady / ad
        elif inp.move_x != 0.0 or inp.move_y != 0.0:
            md = math.sqrt(inp.move_x * inp.move_x + inp.move_y * inp.move_y)
            self.facing_x = inp.move_x / md
            self.facing_y = inp.move_y / md

        # 3. 闪避冲刺触发（空格，带冷却与无敌帧）
        if inp.dash and self.dash_cd_timer <= 0.0 and self.dash_timer <= 0.0:
            if inp.move_x != 0.0 or inp.move_y != 0.0:
                md = math.sqrt(inp.move_x * inp.move_x + inp.move_y * inp.move_y)
                self.dash_dx = inp.move_x / md
                self.dash_dy = inp.move_y / md
            else:
                self.dash_dx = self.facing_x
                self.dash_dy = self.facing_y
            self.dash_timer = self.cfg.dash_duration
            self.dash_cd_timer = self.cfg.dash_cd
            self.invuln_timer = max(self.invuln_timer, self.cfg.dash_invuln)

        # 4. 玩家连续移动（含泥沼减速与墙壁平滑滑动）
        cur_tile = self.dungeon.grid[int(self.py)][int(self.px)]
        terrain_mult = MUD_SPEED_MULTIPLIER if cur_tile == TILE_MUD else 1.0
        if self.dash_timer > 0.0:
            spd = self.speed * self.cfg.dash_speed_mult
            vx = self.dash_dx * spd * DT
            vy = self.dash_dy * spd * DT
        elif inp.move_x != 0.0 or inp.move_y != 0.0:
            md = math.sqrt(inp.move_x * inp.move_x + inp.move_y * inp.move_y)
            spd = self.speed * terrain_mult
            vx = (inp.move_x / md) * spd * DT
            vy = (inp.move_y / md) * spd * DT
        else:
            vx, vy = 0.0, 0.0

        if vx != 0.0 or vy != 0.0:
            self.px, self.py, _ = self._move_with_slide(self.px, self.py, vx, vy, PLAYER_RADIUS)
            self._update_fog_of_war()

        # 5. 地形陷阱判定（荆棘陷阱扣血 + 重复触发冷却）
        ptx, pty = int(self.px), int(self.py)
        if self.dungeon.grid[pty][ptx] == TILE_TRAP and self.trap_cd_timer <= 0.0 and self.dash_timer <= 0.0:
            self.trap_cd_timer = self.cfg.trap_cooldown
            self._damage_player(self.cfg.trap_damage, "荆棘陷阱")
            if self.status != "playing":
                return

        # 6. 玩家发射攻击（左键 / J）
        if inp.attack and self.atk_timer <= 0.0:
            self.atk_timer = self.atk_cd
            self._spawn_projectile(
                from_player=True,
                x=self.px + self.facing_x * 0.35,
                y=self.py + self.facing_y * 0.35,
                ux=self.facing_x,
                uy=self.facing_y,
                speed=12.0,
                damage=self.atk,
                ttl=1.1,
            )

        # 7. 检测进入战斗房/星晶房/Boss 房，更新共享 BFS 距离场，并处理最小堆调度事件
        self._check_room_entry_trigger()
        self._recompute_distance_field(force=False)
        self._process_scheduled_events()

        # 8. 怪物移动与近战接触伤害（共享 BFS 距离场追击）
        for m in self.monsters:
            if not m.alive:
                continue
            m.hit_flash = max(0.0, m.hit_flash - DT)
            m.melee_cd_timer = max(0.0, m.melee_cd_timer - DT)

            dx = self.px - m.x
            dy = self.py - m.y
            dist = math.sqrt(dx * dx + dy * dy)
            fx, fy = self._monster_flow_direction(m)

            if m.kind == "ranged":
                # 远程怪保持中距离走位
                if dist < 2.4 and dist > 1e-6:
                    mvx, mvy = (-dx / dist) * m.speed * 0.75 * DT, (-dy / dist) * m.speed * 0.75 * DT
                elif dist > 5.0:
                    mvx, mvy = fx * m.speed * DT, fy * m.speed * DT
                else:
                    mvx, mvy = 0.0, 0.0
            else:
                mvx, mvy = fx * m.speed * DT, fy * m.speed * DT

            if mvx != 0.0 or mvy != 0.0:
                m.x, m.y, _ = self._move_with_slide(m.x, m.y, mvx, mvy, m.radius)

        # 9. 重建空间哈希网格，用于玩家-怪物近战、子弹-怪物、玩家-掉落物碰撞检测
        self._rebuild_spatial_hashes()

        # 9a. 玩家与怪物近战碰撞（通过空间哈希查询邻近怪物）
        for m_idx in self.monster_hash.query(self.px, self.py, PLAYER_RADIUS + BOSS_RADIUS + 0.1):
            m = self.monsters[m_idx]
            if not m.alive or m.melee_cd_timer > 0.0:
                continue
            dx = self.px - m.x
            dy = self.py - m.y
            rr = PLAYER_RADIUS + m.radius + 0.06
            if dx * dx + dy * dy <= rr * rr:
                m.melee_cd_timer = 0.85
                label = "晶核守卫" if m.kind == "boss" else ("幽影潜行者" if m.kind == "melee" else "晶刺射手")
                self._damage_player(m.damage, label)
                if self.status != "playing":
                    return

        # 9b. 子弹更新与碰撞（通过空间哈希查询命中怪物）
        for p in self.projectiles:
            if not p.alive:
                continue
            p.ttl -= DT
            if p.ttl <= 0.0:
                p.alive = False
                continue
            p.x += p.vx * DT
            p.y += p.vy * DT
            if self._circle_collides_wall(p.x, p.y, p.radius * 0.7):
                p.alive = False
                continue
            if p.from_player:
                candidates = self.monster_hash.query(p.x, p.y, p.radius + BOSS_RADIUS)
                for m_idx in candidates:
                    m = self.monsters[m_idx]
                    if not m.alive:
                        continue
                    dx = p.x - m.x
                    dy = p.y - m.y
                    rr = p.radius + m.radius
                    if dx * dx + dy * dy <= rr * rr:
                        p.alive = False
                        m.hp -= p.damage
                        m.hit_flash = 0.16
                        self.damage_dealt += p.damage
                        self._add_floating_text(m.x, m.y - 0.35, f"-{p.damage}", "#facc15")
                        if m.kind == "boss" and not m.phase2_triggered and 0 < m.hp <= m.max_hp // 2:
                            m.phase2_triggered = True
                            self.scheduler.schedule(
                                self.elapsed_time + 0.05,
                                "boss_phase2",
                                {"monster_id": m.entity_id},
                            )
                        if m.hp <= 0:
                            m.alive = False
                            self.kills += 1
                        break
            else:
                dx = p.x - self.px
                dy = p.y - self.py
                rr = p.radius + PLAYER_RADIUS
                if dx * dx + dy * dy <= rr * rr:
                    p.alive = False
                    self._damage_player(p.damage, "敌方弹幕")
                    if self.status != "playing":
                        return

        # 9c. 玩家拾取道具（通过空间哈希查询邻近掉落物）
        for pk_idx in self.pickup_hash.query(self.px, self.py, PLAYER_RADIUS + PICKUP_RADIUS):
            pk = self.pickups[pk_idx]
            if pk.collected:
                continue
            dx = self.px - pk.x
            dy = self.py - pk.y
            rr = PLAYER_RADIUS + PICKUP_RADIUS
            if dx * dx + dy * dy <= rr * rr:
                pk.collected = True
                if pk.kind == "crystal":
                    self.collected_crystal_mask |= 1 << pk.value
                    self.crystals_collected += 1
                    self._add_floating_text(self.px, self.py - 0.5, f"星晶 {self.crystals_collected}/3", "#22d3ee")
                    if self.crystals_collected >= 3:
                        self._apply_boss_seal(False)
                        self._recompute_distance_field(force=True)
                        self._set_banner("3 颗星晶集齐！首领房封印已解除，前往挑战晶核守卫！", 4.0)
                elif pk.kind == "heal":
                    before = self.hp
                    self.hp = min(self.max_hp, self.hp + pk.value)
                    gained = self.hp - before
                    self._add_floating_text(self.px, self.py - 0.5, f"+{gained} HP", "#4ade80")
                elif pk.kind == "exit":
                    self.status = "victory"
                    self._set_banner("恭喜通关《星晶地窟》！", 6.0)
                    return

        # 10. 清理失效子弹/怪物/飘字，并检查房间清怪结算
        self.projectiles = [p for p in self.projectiles if p.alive]
        self.monsters = [m for m in self.monsters if m.alive]
        for ft in self.floating_texts:
            ft.ttl -= DT
            ft.y -= 0.7 * DT
        self.floating_texts = [ft for ft in self.floating_texts if ft.ttl > 0.0]

        self._check_room_clear()

    def get_rating(self) -> dict[str, Any]:
        """计算当前或通关后的综合星级评分。"""
        return evaluate_star_rating(
            elapsed_time=self.elapsed_time,
            baseline_time=self.baseline_time,
            hp=self.hp,
            max_hp=self.max_hp,
            hits_taken=self.hits_taken,
        )

    def get_state_digest(self) -> dict[str, Any]:
        """返回跨端一致性抽查用的关键确定性状态摘要。"""
        return {
            "tick": self.tick,
            "px": round(self.px, 6),
            "py": round(self.py, 6),
            "hp": self.hp,
            "max_hp": self.max_hp,
            "atk": self.atk,
            "crystals": self.crystals_collected,
            "kills": self.kills,
            "hits_taken": self.hits_taken,
            "alive_monsters": len(self.monsters),
            "status": self.status,
            "df_recomputes": self.distance_field_recomputes,
        }
