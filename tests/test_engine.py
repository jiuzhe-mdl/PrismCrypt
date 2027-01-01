"""实时动作引擎战斗、房间机制、地形规则、评分星级与可通关性单元测试。"""

from __future__ import annotations
import unittest
from src.dungeon import TILE_MUD, TILE_TRAP
from src.game import DEFAULT_SEED, GameEngine, InputState, evaluate_star_rating
from src.game.bot import run_autoplay


class TestGameEngine(unittest.TestCase):
    def test_timer_starts_on_first_action(self) -> None:
        eng = GameEngine(seed=DEFAULT_SEED, difficulty="normal")
        # 开局静置 30 tick，不应开始计时
        for _ in range(30):
            eng.step(InputState())
        self.assertFalse(eng.run_started)
        self.assertEqual(eng.elapsed_time, 0.0)
        # 首次移动后立即开始计时
        eng.step(InputState(move_x=1.0))
        self.assertTrue(eng.run_started)
        self.assertGreater(eng.elapsed_time, 0.0)

    def test_continuous_movement_wall_collision_and_pause(self) -> None:
        eng = GameEngine(seed=DEFAULT_SEED, difficulty="normal")
        x0, y0 = eng.px, eng.py
        for _ in range(10):
            eng.step(InputState(move_x=1.0, move_y=0.0))
        self.assertGreater(eng.px, x0)

        # 暂停后步进不再改变坐标与 tick
        t_before = eng.tick
        px_before, py_before = eng.px, eng.py
        eng.toggle_pause()
        self.assertEqual(eng.status, "paused")
        for _ in range(10):
            eng.step(InputState(move_x=1.0, move_y=1.0))
        self.assertEqual(eng.tick, t_before)
        self.assertEqual((eng.px, eng.py), (px_before, py_before))
        eng.toggle_pause()
        self.assertEqual(eng.status, "playing")

    def test_dash_cooldown_and_invulnerability(self) -> None:
        eng = GameEngine(seed=DEFAULT_SEED, difficulty="normal")
        eng.step(InputState(move_x=1.0, dash=True))
        self.assertGreater(eng.dash_timer, 0.0)
        self.assertGreater(eng.dash_cd_timer, 0.0)
        self.assertGreater(eng.invuln_timer, 0.0)
        hp0 = eng.hp
        eng._damage_player(3, "测试攻击")
        self.assertEqual(eng.hp, hp0, "闪避无敌帧期间不应扣血")

    def test_trap_damage_and_cooldown_non_retrigger(self) -> None:
        eng = GameEngine(seed=DEFAULT_SEED, difficulty="normal")
        # 定位地图中的一个荆棘陷阱格
        trap_pos = None
        for y in range(eng.dungeon.height):
            for x in range(eng.dungeon.width):
                if eng.dungeon.grid[y][x] == TILE_TRAP:
                    trap_pos = (x + 0.5, y + 0.5)
                    break
            if trap_pos:
                break
        self.assertIsNotNone(trap_pos)
        eng.px, eng.py = trap_pos  # type: ignore[misc]
        hp0 = eng.hp
        eng.step(InputState())
        self.assertEqual(eng.hp, hp0 - eng.cfg.trap_damage)
        # 冷却期内连续停留在陷阱格不会立即重复扣血
        for _ in range(15):
            eng.step(InputState())
        self.assertEqual(eng.hp, hp0 - eng.cfg.trap_damage)

    def test_mud_slows_movement_speed(self) -> None:
        eng = GameEngine(seed=DEFAULT_SEED, difficulty="normal")
        mud_pos = None
        for y in range(1, eng.dungeon.height - 1):
            for x in range(1, eng.dungeon.width - 1):
                if eng.dungeon.grid[y][x] == TILE_MUD and eng.dungeon.grid[y][x + 1] != 0:
                    mud_pos = (x + 0.25, y + 0.5)
                    break
            if mud_pos:
                break
        self.assertIsNotNone(mud_pos)
        eng.px, eng.py = mud_pos  # type: ignore[misc]
        x_before = eng.px
        eng.step(InputState(move_x=1.0))
        mud_delta = eng.px - x_before
        expected_normal = eng.speed * (1.0 / 30.0)
        self.assertLess(mud_delta, expected_normal * 0.75)

    def test_room_lock_wave_spawn_clear_and_upgrade(self) -> None:
        eng = GameEngine(seed=DEFAULT_SEED, difficulty="normal")
        # 传送至第一座星晶房内部，验证关门 -> 波次队列与事件堆刷怪 -> 清怪开门 -> 掉落与二选一
        c_rid = eng.dungeon.crystal_room_ids[0]
        c_room = eng.dungeon.rooms[c_rid]
        eng.px = c_room.cx + 0.5
        eng.py = c_room.cy + 0.5
        eng.step(InputState())
        self.assertEqual(eng.active_room_id, c_rid)
        self.assertTrue(all(d in eng.locked_doors for d in c_room.doorways))

        # 推进足够 tick 让全部波次出完（> 2.5s = 75 ticks）
        for _ in range(85):
            eng.invuln_timer = 1.0  # 仅测房间波次与清怪机制
            eng.step(InputState())
        self.assertGreater(len(eng.monsters), 0)
        self.assertTrue(eng.wave_queue.is_empty())

        # 击杀房间内所有怪物后验证自动开门、掉落星晶与进入二选一强化状态
        for m in eng.monsters:
            m.alive = False
        eng.step(InputState())
        self.assertIsNone(eng.active_room_id)
        self.assertIn(c_rid, eng.cleared_rooms)
        self.assertEqual(eng.status, "upgrade")
        self.assertEqual(len(eng.pending_upgrades), 2)
        self.assertTrue(any(pk.kind == "crystal" for pk in eng.pickups))
        self.assertTrue(eng.choose_upgrade(1))
        self.assertEqual(eng.status, "playing")

    def test_boss_phase2_and_victory_flow(self) -> None:
        eng = GameEngine(seed=DEFAULT_SEED, difficulty="normal")
        self.assertTrue(eng.boss_sealed)
        # 模拟集齐 3 颗星晶后首领房解封
        eng.crystals_collected = 3
        eng.collected_crystal_mask = 0b111
        eng._apply_boss_seal(False)
        self.assertFalse(eng.boss_sealed)

        boss_room = eng.dungeon.rooms[eng.dungeon.boss_room_id]
        eng.px = boss_room.x + 0.8
        eng.py = boss_room.y + 0.8
        for _ in range(10):
            eng.invuln_timer = 1.0
            eng.step(InputState())
        boss = next((m for m in eng.monsters if m.kind == "boss"), None)
        self.assertIsNotNone(boss)
        assert boss is not None

        # 将 Boss 打入半血以下，触发最小堆二阶段事件（8 方向环形弹幕 + 召唤 2 只小怪）
        boss.hp = boss.max_hp // 2
        boss.phase2_triggered = True
        eng.scheduler.schedule(eng.elapsed_time + 0.05, "boss_phase2", {"monster_id": boss.entity_id})
        # 推进 3 tick（0.10s）检查 8 方向环形弹幕在飞行中（尚未撞墙）
        for _ in range(3):
            eng.invuln_timer = 1.0
            eng.step(InputState())
        self.assertGreaterEqual(len(eng.projectiles), 6)
        # 继续推进 10 tick（总计 >0.35s）检查 2 只近战援兵通过循环队列与事件堆刷出
        for _ in range(10):
            eng.invuln_timer = 1.0
            eng.step(InputState())
        self.assertGreaterEqual(len(eng.monsters), 3)

        # 清空首领房全部怪物后生成出口并触碰通关
        for m in eng.monsters:
            m.alive = False
        eng.wave_queue.clear()
        eng.step(InputState())
        exit_pk = next((pk for pk in eng.pickups if pk.kind == "exit"), None)
        self.assertIsNotNone(exit_pk)
        assert exit_pk is not None
        eng.px, eng.py = exit_pk.x, exit_pk.y
        eng.step(InputState())
        self.assertEqual(eng.status, "victory")

    def test_star_rating_distinguishes_hp_hits_and_time(self) -> None:
        r3 = evaluate_star_rating(elapsed_time=50.0, baseline_time=65.0, hp=8, max_hp=10, hits_taken=3)
        r2_hits = evaluate_star_rating(elapsed_time=50.0, baseline_time=65.0, hp=8, max_hp=10, hits_taken=6)
        r2_hp = evaluate_star_rating(elapsed_time=50.0, baseline_time=65.0, hp=5, max_hp=10, hits_taken=3)
        r1 = evaluate_star_rating(elapsed_time=95.0, baseline_time=65.0, hp=3, max_hp=10, hits_taken=10)
        self.assertEqual(r3["stars"], 3)
        self.assertEqual(r2_hits["stars"], 2)
        self.assertEqual(r2_hp["stars"], 2)
        self.assertEqual(r1["stars"], 1)

    def test_default_seed_normal_is_winnable(self) -> None:
        res = run_autoplay(seed=DEFAULT_SEED, difficulty="normal", playstyle="balanced")
        self.assertTrue(res["victory"], f"默认演示种子未能通关：{res}")
        self.assertEqual(res["crystals"], 3)
        self.assertGreaterEqual(res["stars"], 1)

    def test_distance_field_recompute_throttling(self) -> None:
        eng = GameEngine(seed=DEFAULT_SEED, difficulty="normal")
        before = eng.distance_field_recomputes
        # 玩家静止 24 tick（0.8s），按 12 tick 间隔应仅重算 2 次，而非每帧每怪重算
        for _ in range(24):
            eng.step(InputState())
        delta = eng.distance_field_recomputes - before
        self.assertLessEqual(delta, 3)

    def test_invalid_difficulty_raises_chinese_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            GameEngine(seed=DEFAULT_SEED, difficulty="impossible")
        self.assertIn("难度参数非法", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
