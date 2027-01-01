"""确定性自动通关策略（Bot）：用于验证默认种子与多批次种子的可通关性、校准星级阈值。

策略诚实模拟玩家实时操作（WASD 移动 + 瞄准射击 + 闪避 + 拾取 + 强化选择），
不作弊、不穿墙、不改血量、不跳过战斗。若某些种子下失败，如实记录失败原因。
"""

from __future__ import annotations
import math
from typing import Any
from ..dungeon.pathfinding import dijkstra_shortest_path, bfs_shortest_path
from .engine import GameEngine, InputState


def _line_has_wall(engine: GameEngine, x1: float, y1: float, x2: float, y2: float) -> bool:
    """简易射线采样检查两点间是否有墙壁遮挡。"""
    dx = x2 - x1
    dy = y2 - y1
    dist = math.sqrt(dx * dx + dy * dy)
    steps = max(1, int(dist * 3))
    for i in range(1, steps):
        t = i / steps
        tx = int(x1 + dx * t)
        ty = int(y1 + dy * t)
        if engine._is_tile_blocked(tx, ty):
            return True
    return False


def run_autoplay(
    seed: int,
    difficulty: str = "normal",
    max_seconds: float = 180.0,
    playstyle: str = "balanced",  # balanced | aggressive
) -> dict[str, Any]:
    """运行一局确定性自动探险模拟并返回实测结果。

    playstyle:
    - balanced: 遇怪拉开中距离走位射击 + 遇近弹/贴脸闪避 + 优先绕过陷阱（Dijkstra 寻路）
    - aggressive: 沿无权最短路直线硬闯（BFS 寻路，不刻意绕陷阱），用于对照“硬闯 vs 绕行”的星级差异
    """
    engine = GameEngine(seed=seed, difficulty=difficulty)
    max_ticks = int(max_seconds * 30)
    cached_path: list[tuple[int, int]] = []
    cached_goal: tuple[int, int] = (-1, -1)
    repath_tick = 0
    strafe_sign = 1.0

    for _ in range(max_ticks):
        if engine.status in ("victory", "defeat"):
            break

        if engine.status == "upgrade":
            # 优先选择攻击力或攻速强化
            pick = 1
            for idx, opt in enumerate(engine.pending_upgrades, start=1):
                if opt["id"] in ("atk_up", "firerate_up"):
                    pick = idx
                    break
            engine.step(InputState(choose_upgrade=pick))
            continue

        inp = InputState()

        # 1. 若有存活怪物，进入实时风筝战斗逻辑
        if engine.monsters:
            # 选最近怪物作为主目标
            nearest_m = min(engine.monsters, key=lambda m: (m.x - engine.px) ** 2 + (m.y - engine.py) ** 2)
            dx = nearest_m.x - engine.px
            dy = nearest_m.y - engine.py
            dist = math.sqrt(dx * dx + dy * dy)
            inp.aim_x = nearest_m.x
            inp.aim_y = nearest_m.y
            inp.has_aim = True
            inp.attack = not _line_has_wall(engine, engine.px, engine.py, nearest_m.x, nearest_m.y)

            # 检测威胁子弹（距离 < 1.8 且朝向玩家飞行）
            threat_bullet = None
            for p in engine.projectiles:
                if p.from_player:
                    continue
                bx = engine.px - p.x
                by = engine.py - p.y
                bd = math.sqrt(bx * bx + by * by)
                if bd < 1.75:
                    # 速度点积大于 0 说明子弹正飞向玩家
                    if p.vx * bx + p.vy * by > 0:
                        threat_bullet = p
                        break

            # 每 45 tick 切换一次环绕方向避免撞死角
            if engine.tick % 45 == 0:
                strafe_sign = -strafe_sign

            if threat_bullet is not None:
                # 垂直于子弹方向侧移并触发闪避
                bspd = math.sqrt(threat_bullet.vx ** 2 + threat_bullet.vy ** 2) or 1.0
                perp_x = -threat_bullet.vy / bspd * strafe_sign
                perp_y = threat_bullet.vx / bspd * strafe_sign
                inp.move_x = perp_x
                inp.move_y = perp_y
                inp.dash = True
            elif dist < 2.6:
                # 怪物贴身：后撤 + 侧移风筝，极近时闪避
                ux, uy = (dx / dist, dy / dist) if dist > 1e-6 else (1.0, 0.0)
                inp.move_x = -ux * 0.8 + (-uy) * 0.6 * strafe_sign
                inp.move_y = -uy * 0.8 + ux * 0.6 * strafe_sign
                if dist < 1.5:
                    inp.dash = True
            elif dist > 5.2:
                # 距离过远或隔墙，拉近以便命中
                ux, uy = (dx / dist, dy / dist) if dist > 1e-6 else (1.0, 0.0)
                inp.move_x = ux
                inp.move_y = uy
            else:
                # 中距离切线风筝走位（balanced 额外躲避近处陷阱格）
                ux, uy = (dx / dist, dy / dist) if dist > 1e-6 else (1.0, 0.0)
                inp.move_x = -uy * strafe_sign
                inp.move_y = ux * strafe_sign

            # 若前进目标点是墙或锁门，反转侧移方向
            cand_x = engine.px + inp.move_x * 0.55
            cand_y = engine.py + inp.move_y * 0.55
            if engine._circle_collides_wall(cand_x, cand_y, 0.28):
                strafe_sign = -strafe_sign
                inp.move_x = -inp.move_x
                inp.move_y = -inp.move_y

            engine.step(inp)
            continue

        # 2. 无战斗时，优先拾取同房或附近的地上道具（星晶 / 出口 / 缺血时回血球）
        target_pk = None
        for pk in engine.pickups:
            if pk.collected:
                continue
            if pk.kind in ("crystal", "exit") or (pk.kind == "heal" and engine.hp < engine.max_hp):
                target_pk = pk
                break

        if target_pk is not None:
            goal_tile = (int(target_pk.x), int(target_pk.y))
            goal_world = (target_pk.x, target_pk.y)
        else:
            hint = engine.get_hint_target()
            goal_tile = (int(hint["x"]), int(hint["y"]))
            goal_world = (hint["x"], hint["y"])

        # 重新规划路径（balanced 用带权 Dijkstra 绕陷阱/泥沼；aggressive 用无权 BFS 硬闯；均避开锁闭门）
        ptile = (int(engine.px), int(engine.py))
        if goal_tile != cached_goal or not cached_path or engine.tick >= repath_tick:
            if playstyle == "balanced":
                res = dijkstra_shortest_path(
                    engine.dungeon.grid,
                    engine.dungeon.width,
                    engine.dungeon.height,
                    ptile,
                    goal_tile,
                    blocked_tiles=engine.locked_doors,
                )
            else:
                res = bfs_shortest_path(
                    engine.dungeon.grid,
                    engine.dungeon.width,
                    engine.dungeon.height,
                    ptile,
                    goal_tile,
                    blocked_tiles=engine.locked_doors,
                )
            cached_path = res.path
            cached_goal = goal_tile
            repath_tick = engine.tick + 20

        # 沿路径下一个航点移动
        wx, wy = goal_world
        while len(cached_path) > 1:
            nx, ny = cached_path[0]
            if (nx + 0.5 - engine.px) ** 2 + (ny + 0.5 - engine.py) ** 2 < 0.32:
                cached_path.pop(0)
            else:
                break
        if len(cached_path) >= 2:
            wx = cached_path[1][0] + 0.5
            wy = cached_path[1][1] + 0.5
        elif len(cached_path) == 1:
            wx = cached_path[0][0] + 0.5
            wy = cached_path[0][1] + 0.5

        dx = wx - engine.px
        dy = wy - engine.py
        dist = math.sqrt(dx * dx + dy * dy)
        if dist > 1e-6:
            inp.move_x = dx / dist
            inp.move_y = dy / dist
            inp.aim_x = wx
            inp.aim_y = wy
            inp.has_aim = True

        engine.step(inp)

    if engine.status == "victory":
        fail_reason = ""
    elif engine.status == "defeat":
        fail_reason = "生命归零战败"
    else:
        fail_reason = f"超过 {int(max_seconds)}s 时限未通关（已收星晶 {engine.crystals_collected}/3）"

    rating = engine.get_rating()
    return {
        "seed": seed,
        "difficulty": difficulty,
        "playstyle": playstyle,
        "victory": engine.status == "victory",
        "status": engine.status,
        "fail_reason": fail_reason,
        "elapsed_time": round(engine.elapsed_time, 2),
        "baseline_time": round(engine.baseline_time, 2),
        "time_ratio": rating["time_ratio"],
        "hp": engine.hp,
        "max_hp": engine.max_hp,
        "hp_ratio": rating["hp_ratio"],
        "hits_taken": engine.hits_taken,
        "kills": engine.kills,
        "crystals": engine.crystals_collected,
        "stars": rating["stars"] if engine.status == "victory" else 0,
        "grade": rating["grade"] if engine.status == "victory" else "未通关",
        "df_recomputes": engine.distance_field_recomputes,
    }
