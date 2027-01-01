"""《星晶地窟（PrismCrypt）》Python Tkinter 桌面图形界面。

复用 src/ 全部核心数据结构与固定时间步长实时引擎（30 TPS），提供三个完整页签：
1. 探险挑战：WASD 连续移动、鼠标瞄准、左键/J 发射、空格闪避、P/Esc 暂停、小地图、距离场热力图开关、方向指引；
2. 生成实验室：可调种子/尺寸/最小房间/加环率、动画回放 BSP+Kruskal+加环全过程、四种遍历展示与量化指标；
3. 寻路实验：同图对比循环队列 BFS 与手工最小堆 Dijkstra，支持导出批量 CSV。
"""

from __future__ import annotations
import math
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from pathlib import Path

from .dungeon.generator import (
    TILE_WALL,
    TILE_FLOOR,
    TILE_CORRIDOR,
    TILE_MUD,
    TILE_TRAP,
    DungeonData,
    generate_dungeon,
)
from .dungeon.pathfinding import (
    bfs_shortest_path,
    dijkstra_shortest_path,
    solve_crystal_collection_bfs,
)
from .game.config import DEFAULT_SEED, DEFAULT_DIFFICULTY, DIFFICULTIES
from .game.engine import GameEngine, InputState
from .experiments.benchmark import run_pathfinding_benchmark


class PrismCryptApp(tk.Tk):
    """Tkinter 桌面主窗口。"""

    def __init__(self) -> None:
        super().__init__()
        self.title("《星晶地窟（PrismCrypt）》— 数据结构课程项目桌面版")
        self.geometry("1120x740")
        self.minsize(980, 660)
        self.configure(bg="#0f172a")

        self.style = ttk.Style(self)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass
        self.style.configure("TNotebook", background="#0f172a", borderwidth=0)
        self.style.configure("TNotebook.Tab", padding=[14, 6], font=("Microsoft YaHei UI", 10, "bold"))

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # 状态变量
        self.engine = GameEngine(seed=DEFAULT_SEED, difficulty=DEFAULT_DIFFICULTY)
        self.keys_down: set[str] = set()
        self.dash_queued: bool = False
        self.mouse_down: bool = False
        self.mouse_canvas_x: float = 360.0
        self.mouse_canvas_y: float = 280.0
        self.show_heatmap = tk.BooleanVar(value=False)
        self.show_hint = tk.BooleanVar(value=False)

        # 生成实验室动画状态
        self.lab_dungeon: DungeonData | None = None
        self.lab_step_idx: int = 0
        self.lab_anim_job: str | None = None

        # 寻路实验状态
        self.pf_dungeon: DungeonData | None = None

        self._build_play_tab()
        self._build_gen_tab()
        self._build_pf_tab()

        # 绑定键盘事件与窗口失焦保护（防止切窗丢 keyup 导致方向键卡住）
        self.bind_all("<KeyPress>", self._on_key_press)
        self.bind_all("<KeyRelease>", self._on_key_release)
        self.bind("<FocusOut>", self._on_window_focus_out)

        # 初始化生成实验室与寻路实验默认视图
        self._lab_generate(animate=False)
        self._pf_run()

        # 启动 30 TPS 主循环（~33ms）
        self.after(33, self._game_loop)

    # ------------------------------------------------------------------
    # 页签 1：探险挑战（实时动作）
    # ------------------------------------------------------------------
    def _build_play_tab(self) -> None:
        tab = tk.Frame(self.notebook, bg="#0f172a")
        self.notebook.add(tab, text=" 探险挑战（实时动作） ")

        # 顶部控制栏
        bar = tk.Frame(tab, bg="#1e293b", pady=6, padx=8)
        bar.pack(fill=tk.X)

        tk.Label(bar, text="种子：", bg="#1e293b", fg="#e2e8f0", font=("Microsoft YaHei UI", 9)).pack(side=tk.LEFT)
        self.play_seed_var = tk.StringVar(value=str(DEFAULT_SEED))
        self.play_seed_entry = tk.Entry(bar, textvariable=self.play_seed_var, width=10, bg="#0f172a", fg="#f8fafc", insertbackground="white")
        self.play_seed_entry.pack(side=tk.LEFT, padx=(0, 8))
        self.play_seed_entry.bind("<FocusIn>", self._on_seed_focus_in)
        self.play_seed_entry.bind("<Return>", lambda _e: self._play_restart())
        self.upgrade_unlock_at: float = 0.0
        self._last_status: str = "playing"

        tk.Label(bar, text="难度：", bg="#1e293b", fg="#e2e8f0", font=("Microsoft YaHei UI", 9)).pack(side=tk.LEFT)
        self.play_diff_var = tk.StringVar(value=DEFAULT_DIFFICULTY)
        diff_cb = ttk.Combobox(bar, textvariable=self.play_diff_var, values=["easy", "normal", "hard"], width=8, state="readonly")
        diff_cb.pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(bar, text="开始/重开", command=self._play_restart, bg="#0284c7", fg="white", relief=tk.FLAT, padx=10).pack(side=tk.LEFT, padx=3)
        tk.Button(bar, text="随机种子", command=self._play_random_seed, bg="#334155", fg="white", relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=3)
        tk.Button(bar, text="暂停/继续 (P)", command=self._play_toggle_pause, bg="#475569", fg="white", relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=3)

        tk.Checkbutton(
            bar, text="方向指引 (H)", variable=self.show_hint,
            bg="#1e293b", fg="#38bdf8", selectcolor="#0f172a", activebackground="#1e293b"
        ).pack(side=tk.LEFT, padx=8)
        tk.Checkbutton(
            bar, text="BFS 距离场热力图", variable=self.show_heatmap,
            bg="#1e293b", fg="#fb923c", selectcolor="#0f172a", activebackground="#1e293b"
        ).pack(side=tk.LEFT, padx=4)

        # 主内容区：左侧实时画布 + 右侧状态面板与小地图
        body = tk.Frame(tab, bg="#0f172a")
        body.pack(fill=tk.BOTH, expand=True, pady=6)

        self.play_canvas = tk.Canvas(body, bg="#060b16", highlightthickness=1, highlightbackground="#334155")
        self.play_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        self.play_canvas.bind("<Motion>", self._on_mouse_move)
        self.play_canvas.bind("<ButtonPress-1>", lambda e: self._set_mouse(True, e))
        self.play_canvas.bind("<ButtonRelease-1>", lambda e: self._set_mouse(False, e))

        side = tk.Frame(body, width=290, bg="#1e293b", padx=10, pady=10)
        side.pack(side=tk.RIGHT, fill=tk.Y)
        side.pack_propagate(False)

        tk.Label(side, text="已探索小地图", bg="#1e293b", fg="#94a3b8", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w")
        self.minimap_canvas = tk.Canvas(side, width=260, height=185, bg="#020617", highlightthickness=1, highlightbackground="#334155")
        self.minimap_canvas.pack(pady=(4, 10))

        self.hud_var = tk.StringVar(value="")
        tk.Label(
            side, textvariable=self.hud_var, justify=tk.LEFT, anchor="w",
            bg="#0f172a", fg="#e2e8f0", font=("Consolas", 10), padx=8, pady=8
        ).pack(fill=tk.X, pady=(0, 8))

        # 强化二选一按钮区（仅 upgrade 状态启用）
        self.upg_frame = tk.Frame(side, bg="#1e293b")
        self.upg_frame.pack(fill=tk.X, pady=(0, 8))
        self.upg_label = tk.Label(self.upg_frame, text="", bg="#1e293b", fg="#facc15", font=("Microsoft YaHei UI", 9, "bold"))
        self.upg_label.pack(anchor="w")
        self.upg_btn1 = tk.Button(self.upg_frame, text="", command=lambda: self._try_choose_upgrade(1), bg="#0369a1", fg="white", relief=tk.FLAT)
        self.upg_btn2 = tk.Button(self.upg_frame, text="", command=lambda: self._try_choose_upgrade(2), bg="#7c3aed", fg="white", relief=tk.FLAT)

        guide = (
            "操作说明：\n"
            "• WASD：连续移动\n"
            "• 鼠标瞄准 + 左键 / J：发射攻击\n"
            "• 空格：闪避冲刺（冷却+无敌帧）\n"
            "• P / Esc：暂停或继续\n"
            "• H：切换方向箭头指引\n"
            "• 1 / 2：清房强化二选一\n\n"
            "地形说明：\n"
            "• 泥沼：移速降为 65%（寻路代价 3）\n"
            "• 荆棘陷阱：踩中扣血（冷却内免重复）"
        )
        tk.Label(
            side, text=guide, justify=tk.LEFT, anchor="nw",
            bg="#1e293b", fg="#cbd5e1", font=("Microsoft YaHei UI", 8)
        ).pack(fill=tk.BOTH, expand=True)

    def _on_seed_focus_in(self, _event: tk.Event) -> None:
        if self.engine.status == "playing":
            self.engine.toggle_pause()

    def _try_choose_upgrade(self, idx: int) -> None:
        if self.engine.status == "upgrade" and time.perf_counter() >= self.upgrade_unlock_at:
            self.engine.choose_upgrade(idx)
            self.play_canvas.focus_set()

    def _play_restart(self) -> None:
        try:
            seed_str = self.play_seed_var.get().strip()
            diff = self.play_diff_var.get()
            self.engine = GameEngine(seed=int(seed_str), difficulty=diff)
            self.play_seed_var.set(str(self.engine.dungeon.seed))
            self.keys_down.clear()
            self.play_canvas.focus_set()
        except ValueError as exc:
            messagebox.showerror("参数错误", f"无法启动游戏：{exc}\n请输入有效的整数种子（如 2026201）。")

    def _play_random_seed(self) -> None:
        new_seed = int(time.time() * 1000) % 900000 + 100000
        self.play_seed_var.set(str(new_seed))
        self._play_restart()

    def _play_toggle_pause(self) -> None:
        self.engine.toggle_pause()

    def _on_mouse_move(self, event: tk.Event) -> None:
        self.mouse_canvas_x = float(event.x)
        self.mouse_canvas_y = float(event.y)

    def _set_mouse(self, pressed: bool, event: tk.Event) -> None:
        self.mouse_down = pressed
        self.mouse_canvas_x = float(event.x)
        self.mouse_canvas_y = float(event.y)
        self.play_canvas.focus_set()

    def _on_key_press(self, event: tk.Event) -> None:
        # 输入框获得焦点时不拦截字母输入
        if isinstance(self.focus_get(), (tk.Entry, ttk.Entry)):
            return
        k = event.keysym.lower()
        self.keys_down.add(k)
        if k == "space":
            self.dash_queued = True
        if k in ("p", "escape"):
            self.engine.toggle_pause()
        elif k == "h":
            self.show_hint.set(not self.show_hint.get())
        elif k == "1" and self.engine.status == "upgrade":
            self._try_choose_upgrade(1)
        elif k == "2" and self.engine.status == "upgrade":
            self._try_choose_upgrade(2)

    def _on_window_focus_out(self, event: tk.Event) -> None:
        if event.widget is self:
            self.keys_down.clear()
            self.dash_queued = False
            self.mouse_down = False
            if self.engine.status == "playing":
                self.engine.toggle_pause()

    def _on_key_release(self, event: tk.Event) -> None:
        self.keys_down.discard(event.keysym.lower())

    def _game_loop(self) -> None:
        # 仅在当前处于“探险挑战”页签时推进实时引擎
        if self.notebook.index(self.notebook.select()) == 0:
            mx = (1.0 if "d" in self.keys_down or "right" in self.keys_down else 0.0) - (
                1.0 if "a" in self.keys_down or "left" in self.keys_down else 0.0
            )
            my = (1.0 if "s" in self.keys_down or "down" in self.keys_down else 0.0) - (
                1.0 if "w" in self.keys_down or "up" in self.keys_down else 0.0
            )
            cw = max(1, self.play_canvas.winfo_width())
            ch = max(1, self.play_canvas.winfo_height())
            tile_px = 34.0
            aim_wx = self.engine.px + (self.mouse_canvas_x - cw / 2.0) / tile_px
            aim_wy = self.engine.py + (self.mouse_canvas_y - ch / 2.0) / tile_px
            inp = InputState(
                move_x=mx,
                move_y=my,
                aim_x=aim_wx,
                aim_y=aim_wy,
                has_aim=True,
                attack=self.mouse_down or ("j" in self.keys_down),
                dash=self.dash_queued or ("space" in self.keys_down),
            )
            self.dash_queued = False
            self.engine.step(inp)
            self._render_play()
        self.after(33, self._game_loop)

    def _render_play(self) -> None:
        e = self.engine
        c = self.play_canvas
        c.delete("all")
        cw = max(200, c.winfo_width())
        ch = max(200, c.winfo_height())
        tile_px = 34.0
        cam_x = e.px - (cw / 2.0) / tile_px
        cam_y = e.py - (ch / 2.0) / tile_px

        min_tx = max(0, int(cam_x) - 1)
        max_tx = min(e.dungeon.width - 1, int(cam_x + cw / tile_px) + 1)
        min_ty = max(0, int(cam_y) - 1)
        max_ty = min(e.dungeon.height - 1, int(cam_y + ch / tile_px) + 1)

        vis_r2 = 7.2 * 7.2
        tile_colors = {
            TILE_WALL: "#1e293b",
            TILE_FLOOR: "#0f172a",
            TILE_CORRIDOR: "#172033",
            TILE_MUD: "#3f2e1d",
            TILE_TRAP: "#451a2b",
        }

        for ty in range(min_ty, max_ty + 1):
            for tx in range(min_tx, max_tx + 1):
                if not e.explored[ty][tx]:
                    continue
                sx = (tx - cam_x) * tile_px
                sy = (ty - cam_y) * tile_px
                t = e.dungeon.grid[ty][tx]
                col = tile_colors.get(t, "#0f172a")
                dx = tx + 0.5 - e.px
                dy = ty + 0.5 - e.py
                in_sight = (dx * dx + dy * dy) <= vis_r2
                if (tx, ty) in e.locked_doors:
                    col = "#9333ea" if e.boss_sealed else "#dc2626"
                elif not in_sight:
                    col = "#090f1d" if t != TILE_WALL else "#131b2c"
                c.create_rectangle(sx, sy, sx + tile_px, sy + tile_px, fill=col, outline="#1e293b" if t != TILE_WALL else "#0f172a")

                if in_sight and t == TILE_TRAP:
                    c.create_text(sx + tile_px / 2, sy + tile_px / 2, text="▲", fill="#f43f5e", font=("Consolas", 11))
                elif in_sight and t == TILE_MUD:
                    c.create_text(sx + tile_px / 2, sy + tile_px / 2, text="≈", fill="#b45309", font=("Consolas", 11))

                # 可选：BFS 共享距离场热力图
                if self.show_heatmap.get() and in_sight and t != TILE_WALL:
                    dval = e.distance_field[ty][tx]
                    if dval >= 0:
                        c.create_text(sx + tile_px / 2, sy + tile_px / 2, text=str(dval), fill="#fb923c", font=("Consolas", 8, "bold"))

        # 道具
        for pk in e.pickups:
            if pk.collected:
                continue
            sx = (pk.x - cam_x) * tile_px
            sy = (pk.y - cam_y) * tile_px
            if pk.kind == "crystal":
                c.create_polygon(sx, sy - 11, sx + 9, sy, sx, sy + 11, sx - 9, sy, fill="#22d3ee", outline="#ecfeff", width=2)
            elif pk.kind == "heal":
                c.create_oval(sx - 8, sy - 8, sx + 8, sy + 8, fill="#22c55e", outline="#dcfce7", width=2)
                c.create_text(sx, sy, text="+", fill="#052e16", font=("Consolas", 10, "bold"))
            elif pk.kind == "exit":
                c.create_oval(sx - 13, sy - 13, sx + 13, sy + 13, fill="#a855f7", outline="#facc15", width=3)

        # 怪物与血条
        for m in e.monsters:
            if not m.alive:
                continue
            sx = (m.x - cam_x) * tile_px
            sy = (m.y - cam_y) * tile_px
            r = m.radius * tile_px
            fill = "#ffffff" if m.hit_flash > 0 else ("#ef4444" if m.kind == "boss" else ("#f97316" if m.kind == "ranged" else "#e11d48"))
            c.create_oval(sx - r, sy - r, sx + r, sy + r, fill=fill, outline="#fecdd3", width=2)
            # 血条
            bw = max(24.0, r * 2)
            ratio = max(0.0, m.hp / max(1, m.max_hp))
            c.create_rectangle(sx - bw / 2, sy - r - 8, sx + bw / 2, sy - r - 3, fill="#1e293b", outline="")
            c.create_rectangle(sx - bw / 2, sy - r - 8, sx - bw / 2 + bw * ratio, sy - r - 3, fill="#ef4444", outline="")

        # 子弹
        for p in e.projectiles:
            sx = (p.x - cam_x) * tile_px
            sy = (p.y - cam_y) * tile_px
            r = p.radius * tile_px
            col = "#38bdf8" if p.from_player else "#fb7185"
            c.create_oval(sx - r, sy - r, sx + r, sy + r, fill=col, outline="")

        # 玩家
        psx = (e.px - cam_x) * tile_px
        psy = (e.py - cam_y) * tile_px
        pr = 0.30 * tile_px
        pcol = "#fef08a" if e.dash_timer > 0 else ("#fca5a5" if e.player_hit_flash > 0 else "#38bdf8")
        c.create_oval(psx - pr, psy - pr, psx + pr, psy + pr, fill=pcol, outline="#e0f2fe", width=2)
        c.create_line(psx, psy, psx + e.facing_x * 16, psy + e.facing_y * 16, fill="#f8fafc", width=2)

        # 方向提示箭头（仅方向箭头，不画全图路线）
        if self.show_hint.get():
            hint = e.get_hint_target()
            ax = psx + hint["dir_x"] * 34
            ay = psy + hint["dir_y"] * 34
            c.create_line(psx + hint["dir_x"] * 18, psy + hint["dir_y"] * 18, ax, ay, fill="#facc15", width=3, arrow=tk.LAST)
            c.create_text(cw / 2, 42, text=f"{hint['label']}（{hint['note']}）", fill="#facc15", font=("Microsoft YaHei UI", 9, "bold"))

        # 飘字
        for ft in e.floating_texts:
            sx = (ft.x - cam_x) * tile_px
            sy = (ft.y - cam_y) * tile_px
            c.create_text(sx, sy, text=ft.text, fill=ft.color, font=("Consolas", 10, "bold"))

        # 顶部横幅或状态遮罩
        if e.banner_timer > 0:
            c.create_rectangle(20, 8, cw - 20, 32, fill="#1e293b", outline="#38bdf8")
            c.create_text(cw / 2, 20, text=e.banner_message, fill="#f8fafc", font=("Microsoft YaHei UI", 9, "bold"))

        if e.status in ("paused", "victory", "defeat"):
            c.create_rectangle(cw * 0.2, ch * 0.32, cw * 0.8, ch * 0.68, fill="#0f172a", outline="#38bdf8", width=2)
            if e.status == "paused":
                msg = "已暂停\n按 P / Esc 继续探险"
            elif e.status == "victory":
                rt = e.get_rating()
                msg = (
                    f"通关成功！{rt['grade']}（{'★' * int(rt['stars'])}{'☆' * (3 - int(rt['stars']))}）\n"
                    f"耗时：{rt['elapsed_time']}s / 基准 {rt['baseline_time']}s\n"
                    f"剩余生命：{e.hp}/{e.max_hp} | 受伤次数：{e.hits_taken}"
                )
            else:
                msg = f"挑战失败\n已收星晶：{e.crystals_collected}/3 | 击杀：{e.kills}\n点击“开始/重开”重新挑战"
            c.create_text(cw / 2, ch / 2, text=msg, fill="#f8fafc", font=("Microsoft YaHei UI", 12, "bold"), justify=tk.CENTER)

        # 小地图渲染（仅已探索区域）
        mc = self.minimap_canvas
        mc.delete("all")
        mw, mh = 260.0, 185.0
        scale = min((mw - 8) / e.dungeon.width, (mh - 8) / e.dungeon.height)
        ox = (mw - e.dungeon.width * scale) / 2.0
        oy = (mh - e.dungeon.height * scale) / 2.0
        for ty in range(e.dungeon.height):
            for tx in range(e.dungeon.width):
                if not e.explored[ty][tx]:
                    continue
                t = e.dungeon.grid[ty][tx]
                if t == TILE_WALL:
                    continue
                col = "#475569"
                if (tx, ty) in e.locked_doors:
                    col = "#a855f7"
                mc.create_rectangle(
                    ox + tx * scale, oy + ty * scale,
                    ox + (tx + 1) * scale, oy + (ty + 1) * scale,
                    fill=col, outline=""
                )
        # 提示目标脉冲点
        if self.show_hint.get():
            hint = e.get_hint_target()
            hx = ox + hint["x"] * scale
            hy = oy + hint["y"] * scale
            mc.create_oval(hx - 4, hy - 4, hx + 4, hy + 4, fill="#facc15", outline="white")
        # 玩家点
        pxm = ox + e.px * scale
        pym = oy + e.py * scale
        mc.create_oval(pxm - 3, pym - 3, pxm + 3, pym + 3, fill="#38bdf8", outline="")

        # HUD 文本与强化弹窗
        self.hud_var.set(
            f"难度: {e.cfg.label}  种子: {e.dungeon.seed}\n"
            f"生命: {e.hp}/{e.max_hp}  攻击: {e.atk}  受伤: {e.hits_taken}\n"
            f"星晶: {e.crystals_collected}/3  击杀: {e.kills}\n"
            f"用时: {e.elapsed_time:5.1f}s  闪避冷却: {e.dash_cd_timer:3.1f}s\n"
            f"距离场重算: {e.distance_field_recomputes} 次"
        )

        if e.status == "upgrade" and self._last_status != "upgrade":
            self.upgrade_unlock_at = time.perf_counter() + 0.8
            self.mouse_down = False
        self._last_status = e.status

        if e.status == "upgrade" and len(e.pending_upgrades) == 2:
            rem = max(0.0, self.upgrade_unlock_at - time.perf_counter())
            locked = rem > 0.0
            self.upg_label.config(
                text=f"防误触锁定中 ({rem:.1f}s)…" if locked else "房间已清理！选择一项强化 (按 1 或 2)："
            )
            u1, u2 = e.pending_upgrades[0], e.pending_upgrades[1]
            self.upg_btn1.config(text=f"[1] {u1['name']}：{u1['desc']}", state=(tk.DISABLED if locked else tk.NORMAL))
            self.upg_btn2.config(text=f"[2] {u2['name']}：{u2['desc']}", state=(tk.DISABLED if locked else tk.NORMAL))
            self.upg_btn1.pack(fill=tk.X, pady=2)
            self.upg_btn2.pack(fill=tk.X, pady=2)
        else:
            self.upg_label.config(text="")
            self.upg_btn1.pack_forget()
            self.upg_btn2.pack_forget()

    # ------------------------------------------------------------------
    # 页签 2：生成实验室
    # ------------------------------------------------------------------
    def _build_gen_tab(self) -> None:
        tab = tk.Frame(self.notebook, bg="#0f172a")
        self.notebook.add(tab, text=" 生成实验室（BSP + Kruskal） ")

        ctrl = tk.Frame(tab, bg="#1e293b", pady=6, padx=8)
        ctrl.pack(fill=tk.X)

        self.lab_seed = tk.StringVar(value=str(DEFAULT_SEED))
        self.lab_w = tk.StringVar(value="45")
        self.lab_h = tk.StringVar(value="33")
        self.lab_mr = tk.StringVar(value="5")
        self.lab_lr = tk.StringVar(value="0.20")

        for lbl, var, w in [("种子", self.lab_seed, 9), ("宽", self.lab_w, 4), ("高", self.lab_h, 4), ("最小房", self.lab_mr, 3), ("加环率", self.lab_lr, 5)]:
            tk.Label(ctrl, text=f"{lbl}:", bg="#1e293b", fg="#e2e8f0").pack(side=tk.LEFT, padx=(4, 1))
            tk.Entry(ctrl, textvariable=var, width=w, bg="#0f172a", fg="white", insertbackground="white").pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(ctrl, text="立即生成", command=lambda: self._lab_generate(animate=False), bg="#0284c7", fg="white", relief=tk.FLAT, padx=10).pack(side=tk.LEFT, padx=3)
        tk.Button(ctrl, text="动画回放过程", command=lambda: self._lab_generate(animate=True), bg="#7c3aed", fg="white", relief=tk.FLAT, padx=10).pack(side=tk.LEFT, padx=3)

        body = tk.Frame(tab, bg="#0f172a")
        body.pack(fill=tk.BOTH, expand=True, pady=6)

        self.lab_canvas = tk.Canvas(body, bg="#060b16", highlightthickness=1, highlightbackground="#334155")
        self.lab_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        right = tk.Frame(body, width=320, bg="#1e293b", padx=10, pady=10)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)
        tk.Label(right, text="量化指标与 BSP 二叉树遍历", bg="#1e293b", fg="#38bdf8", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        self.lab_info = tk.Text(right, bg="#0f172a", fg="#e2e8f0", font=("Consolas", 9), wrap=tk.WORD, relief=tk.FLAT)
        self.lab_info.pack(fill=tk.BOTH, expand=True, pady=6)

    def _lab_generate(self, animate: bool) -> None:
        if self.lab_anim_job is not None:
            self.after_cancel(self.lab_anim_job)
            self.lab_anim_job = None
        try:
            t0 = time.perf_counter()
            d = generate_dungeon(
                seed=self.lab_seed.get(),
                width=self.lab_w.get(),
                height=self.lab_h.get(),
                min_room_size=self.lab_mr.get(),
                loop_ratio=self.lab_lr.get(),
            )
            gen_ms = (time.perf_counter() - t0) * 1000.0
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc))
            return

        self.lab_dungeon = d
        col = solve_crystal_collection_bfs(d.grid, d.width, d.height, d.start_pos, d.crystal_positions, d.exit_pos)
        tr = d.bsp_traversals
        text = (
            f"种子：{d.seed}   尺寸：{d.width}x{d.height}\n"
            f"生成耗时：{gen_ms:.3f} ms\n"
            f"房间数：{len(d.rooms)}   MST 边：{len(d.mst_edges)}   加环边：{len(d.loop_edges)}\n"
            f"走廊格：{d.corridor_tile_count}   泥沼：{d.mud_tile_count}   陷阱：{d.trap_tile_count}\n"
            f"理论最短收集路线（不计怪物与战斗）：{col.steps} 步\n"
            f"（状态图 BFS 探索 {col.explored_states} 态）\n\n"
            f"【BSP 前序遍历】\n{' -> '.join(tr['preorder'])}\n\n"
            f"【BSP 中序遍历】\n{' -> '.join(tr['inorder'])}\n\n"
            f"【BSP 后序遍历】\n{' -> '.join(tr['postorder'])}\n\n"
            f"【BSP 层序遍历】\n{' -> '.join(tr['levelorder'])}"
        )
        self.lab_info.delete("1.0", tk.END)
        self.lab_info.insert(tk.END, text)

        if animate:
            self.lab_step_idx = 0
            self._lab_anim_tick()
        else:
            self._lab_draw(len(d.build_steps))

    def _lab_anim_tick(self) -> None:
        if self.lab_dungeon is None:
            return
        self.lab_step_idx += 1
        self._lab_draw(self.lab_step_idx)
        if self.lab_step_idx < len(self.lab_dungeon.build_steps):
            self.lab_anim_job = self.after(110, self._lab_anim_tick)
        else:
            self.lab_anim_job = None

    def _lab_draw(self, upto_step: int) -> None:
        d = self.lab_dungeon
        if d is None:
            return
        c = self.lab_canvas
        c.delete("all")
        cw = max(300, c.winfo_width())
        ch = max(300, c.winfo_height())
        cell = min((cw - 20) / d.width, (ch - 20) / d.height)
        ox = (cw - d.width * cell) / 2.0
        oy = (ch - d.height * cell) / 2.0

        # 完整阶段直接画最终网格 + 房间编号 + MST/环路叠加线
        if upto_step >= len(d.build_steps):
            colors = {TILE_WALL: "#0b1120", TILE_FLOOR: "#1e293b", TILE_CORRIDOR: "#334155", TILE_MUD: "#713f12", TILE_TRAP: "#881337"}
            for y in range(d.height):
                for x in range(d.width):
                    c.create_rectangle(ox + x * cell, oy + y * cell, ox + (x + 1) * cell, oy + (y + 1) * cell, fill=colors[d.grid[y][x]], outline="")
            for e in d.mst_edges:
                r1, r2 = d.rooms[e.u], d.rooms[e.v]
                c.create_line(ox + (r1.cx + 0.5) * cell, oy + (r1.cy + 0.5) * cell, ox + (r2.cx + 0.5) * cell, oy + (r2.cy + 0.5) * cell, fill="#38bdf8", width=2)
            for e in d.loop_edges:
                r1, r2 = d.rooms[e.u], d.rooms[e.v]
                c.create_line(ox + (r1.cx + 0.5) * cell, oy + (r1.cy + 0.5) * cell, ox + (r2.cx + 0.5) * cell, oy + (r2.cy + 0.5) * cell, fill="#facc15", width=2, dash=(4, 3))
            for r in d.rooms:
                role_col = {"start": "#22c55e", "boss": "#ef4444", "crystal": "#22d3ee", "combat": "#fb923c"}.get(r.role, "#94a3b8")
                c.create_text(ox + (r.cx + 0.5) * cell, oy + (r.cy + 0.5) * cell, text=f"R{r.room_id}", fill=role_col, font=("Consolas", 9, "bold"))
            return

        # 动画分步回放：BSP 切分线 -> 房间 -> 走廊
        c.create_rectangle(ox, oy, ox + d.width * cell, oy + d.height * cell, fill="#0b1120", outline="#334155")
        for st in d.build_steps[:upto_step]:
            t = st["type"]
            if t == "split":
                rx, ry, rw, rh = st["rect"]
                if st["axis"] == "V":
                    px = ox + st["pos"] * cell
                    c.create_line(px, oy + ry * cell, px, oy + (ry + rh) * cell, fill="#6366f1", width=2)
                else:
                    py = oy + st["pos"] * cell
                    c.create_line(ox + rx * cell, py, ox + (rx + rw) * cell, py, fill="#6366f1", width=2)
            elif t == "room":
                rx, ry, rw, rh = st["rect"]
                c.create_rectangle(ox + rx * cell, oy + ry * cell, ox + (rx + rw) * cell, oy + (ry + rh) * cell, fill="#1e3a5f", outline="#38bdf8")
            elif t == "corridor":
                col = "#22d3ee" if st["is_mst"] else "#facc15"
                for cx, cy in st["cells"]:
                    c.create_rectangle(ox + cx * cell, oy + cy * cell, ox + (cx + 1) * cell, oy + (cy + 1) * cell, fill=col, outline="")

    # ------------------------------------------------------------------
    # 页签 3：寻路实验（BFS vs Dijkstra）
    # ------------------------------------------------------------------
    def _build_pf_tab(self) -> None:
        tab = tk.Frame(self.notebook, bg="#0f172a")
        self.notebook.add(tab, text=" 寻路实验（BFS vs Dijkstra） ")

        ctrl = tk.Frame(tab, bg="#1e293b", pady=6, padx=8)
        ctrl.pack(fill=tk.X)

        self.pf_seed = tk.StringVar(value=str(DEFAULT_SEED))
        self.pf_w = tk.StringVar(value="45")
        self.pf_h = tk.StringVar(value="33")
        for lbl, var, w in [("种子", self.pf_seed, 9), ("宽", self.pf_w, 4), ("高", self.pf_h, 4)]:
            tk.Label(ctrl, text=f"{lbl}:", bg="#1e293b", fg="#e2e8f0").pack(side=tk.LEFT, padx=(4, 1))
            tk.Entry(ctrl, textvariable=var, width=w, bg="#0f172a", fg="white", insertbackground="white").pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(ctrl, text="运行同图对比", command=self._pf_run, bg="#0284c7", fg="white", relief=tk.FLAT, padx=10).pack(side=tk.LEFT, padx=4)
        tk.Button(ctrl, text="批量 3 尺寸×20 种子导出 CSV", command=self._pf_export_csv, bg="#059669", fg="white", relief=tk.FLAT, padx=10).pack(side=tk.LEFT, padx=4)

        body = tk.Frame(tab, bg="#0f172a")
        body.pack(fill=tk.BOTH, expand=True, pady=6)

        self.pf_canvas = tk.Canvas(body, bg="#060b16", highlightthickness=1, highlightbackground="#334155")
        self.pf_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        right = tk.Frame(body, width=320, bg="#1e293b", padx=10, pady=10)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)
        tk.Label(right, text="寻路指标对比报告", bg="#1e293b", fg="#38bdf8", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        self.pf_info = tk.Text(right, bg="#0f172a", fg="#e2e8f0", font=("Consolas", 9), wrap=tk.WORD, relief=tk.FLAT)
        self.pf_info.pack(fill=tk.BOTH, expand=True, pady=6)

    def _pf_run(self) -> None:
        try:
            d = generate_dungeon(seed=self.pf_seed.get(), width=self.pf_w.get(), height=self.pf_h.get(), min_room_size=5, loop_ratio=0.20)
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc))
            return

        t0 = time.perf_counter()
        bfs_res = bfs_shortest_path(d.grid, d.width, d.height, d.start_pos, d.exit_pos)
        bfs_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        dij_res = dijkstra_shortest_path(d.grid, d.width, d.height, d.start_pos, d.exit_pos)
        dij_ms = (time.perf_counter() - t1) * 1000.0

        col_res = solve_crystal_collection_bfs(d.grid, d.width, d.height, d.start_pos, d.crystal_positions, d.exit_pos)

        self.pf_info.delete("1.0", tk.END)
        self.pf_info.insert(
            tk.END,
            f"地图：{d.width}x{d.height}  种子：{d.seed}\n"
            f"起点 {d.start_pos} -> 出口 {d.exit_pos}\n"
            f"地形权值：石地/走廊=1，泥沼=3，荆棘陷阱=5\n\n"
            f"【循环队列 BFS（无权步数最优）】\n"
            f"  探索结点：{bfs_res.explored_count}\n"
            f"  路径步数：{bfs_res.steps}\n"
            f"  真实总代价：{bfs_res.total_cost}\n"
            f"  单次耗时：{bfs_ms:.3f} ms\n\n"
            f"【手工最小堆 Dijkstra（带权代价最优）】\n"
            f"  探索结点：{dij_res.explored_count}\n"
            f"  路径步数：{dij_res.steps}\n"
            f"  真实总代价：{dij_res.total_cost}\n"
            f"  单次耗时：{dij_ms:.3f} ms\n\n"
            f"代价节省：{bfs_res.total_cost - dij_res.total_cost}\n"
            f"步数差（Dijkstra - BFS）：{dij_res.steps - bfs_res.steps}\n\n"
            f"【状态图 BFS】\n"
            f"  {col_res.note}\n"
            f"  理论最短步数：{col_res.steps} 步\n"
            f"  探索状态数：{col_res.explored_states}\n\n"
            f"图例：青线=BFS 路径，金线=Dijkstra 路径，\n"
            f"浅青底=BFS 探索区，浅紫底=Dijkstra 探索区。"
        )

        c = self.pf_canvas
        c.delete("all")
        cw = max(300, c.winfo_width())
        ch = max(300, c.winfo_height())
        cell = min((cw - 20) / d.width, (ch - 20) / d.height)
        ox = (cw - d.width * cell) / 2.0
        oy = (ch - d.height * cell) / 2.0

        bfs_vis = set(bfs_res.visited_order)
        dij_vis = set(dij_res.visited_order)
        base_col = {TILE_WALL: "#0b1120", TILE_FLOOR: "#1e293b", TILE_CORRIDOR: "#263248", TILE_MUD: "#713f12", TILE_TRAP: "#881337"}
        for y in range(d.height):
            for x in range(d.width):
                col = base_col[d.grid[y][x]]
                if d.grid[y][x] in (TILE_FLOOR, TILE_CORRIDOR):
                    if (x, y) in bfs_vis and (x, y) in dij_vis:
                        col = "#1e3a5f"
                    elif (x, y) in bfs_vis:
                        col = "#164e63"
                    elif (x, y) in dij_vis:
                        col = "#3b1d5a"
                c.create_rectangle(ox + x * cell, oy + y * cell, ox + (x + 1) * cell, oy + (y + 1) * cell, fill=col, outline="")

        def draw_poly(path: list[tuple[int, int]], color: str, offset: float) -> None:
            if len(path) < 2:
                return
            pts: list[float] = []
            for px, py in path:
                pts.extend([ox + (px + 0.5) * cell + offset, oy + (py + 0.5) * cell + offset])
            c.create_line(*pts, fill=color, width=3)

        draw_poly(bfs_res.path, "#22d3ee", -1.5)
        draw_poly(dij_res.path, "#facc15", 1.5)

    def _pf_export_csv(self) -> None:
        save_path = filedialog.asksaveasfilename(
            title="导出批量寻路对比 CSV",
            defaultextension=".csv",
            initialfile="exp_pathfinding.csv",
            filetypes=[("CSV 文件", "*.csv")],
        )
        if not save_path:
            return
        rows = run_pathfinding_benchmark(Path(save_path))
        messagebox.showinfo("导出完成", f"已完成 3 种尺寸×20 条种子共 {len(rows)} 组实测并保存至：\n{save_path}")


def launch_gui() -> None:
    app = PrismCryptApp()
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
