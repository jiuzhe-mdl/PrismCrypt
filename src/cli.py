"""《星晶地窟（PrismCrypt）》命令行入口。

支持：
- generate: 按种子与参数生成地牢、打印 ASCII 预览、BSP 遍历与量化指标
- pathfind: 同图对比循环队列 BFS 与手工最小堆 Dijkstra 及状态图理论最短收集路线
- simulate: 运行确定性自动策略模拟验证指定种子可通关性与星级评分
- benchmark: 执行全部 4 组批量实验并导出 CSV
- gui: 启动 Python Tkinter 桌面版图形界面
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

from .dungeon.generator import (
    TILE_WALL,
    TILE_FLOOR,
    TILE_CORRIDOR,
    TILE_MUD,
    TILE_TRAP,
    generate_dungeon,
)
from .dungeon.pathfinding import (
    bfs_shortest_path,
    dijkstra_shortest_path,
    solve_crystal_collection_bfs,
)
from .game.config import DEFAULT_SEED, DEFAULT_DIFFICULTY, validate_difficulty
from .game.bot import run_autoplay
from .experiments.benchmark import (
    get_machine_info,
    run_all_benchmarks,
    run_pathfinding_benchmark,
)


class _FriendlyParser(argparse.ArgumentParser):
    """重写 error() 以中文提示非法命令行参数，不直接抛原始 traceback。"""

    def error(self, message: str) -> None:
        print(f"【参数错误】命令行参数无效：{message}", file=sys.stderr)
        print("请使用 `python -m src.cli --help` 查看正确用法。", file=sys.stderr)
        raise SystemExit(2)


def _render_ascii(dungeon) -> str:
    symbols = {
        TILE_WALL: "#",
        TILE_FLOOR: ".",
        TILE_CORRIDOR: ",",
        TILE_MUD: "~",
        TILE_TRAP: "^",
    }
    crystal_set = set(dungeon.crystal_positions)
    lines: list[str] = []
    for y in range(dungeon.height):
        row_chars: list[str] = []
        for x in range(dungeon.width):
            pos = (x, y)
            if pos == dungeon.start_pos:
                row_chars.append("S")
            elif pos == dungeon.exit_pos:
                row_chars.append("B")
            elif pos in crystal_set:
                row_chars.append("C")
            else:
                row_chars.append(symbols.get(dungeon.grid[y][x], "?"))
        lines.append("".join(row_chars))
    return "\n".join(lines)


def _cmd_generate(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    d = generate_dungeon(
        seed=args.seed,
        width=args.width,
        height=args.height,
        min_room_size=args.min_room,
        loop_ratio=args.loop_ratio,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    col = solve_crystal_collection_bfs(
        d.grid, d.width, d.height, d.start_pos, d.crystal_positions, d.exit_pos
    )

    print(f"=== 《星晶地窟（PrismCrypt）》地牢生成报告（种子={d.seed}）===")
    print(
        f"尺寸：{d.width}x{d.height} | 房间数：{len(d.rooms)} | MST 边：{len(d.mst_edges)} | "
        f"加环边：{len(d.loop_edges)} | 走廊格：{d.corridor_tile_count}"
    )
    print(
        f"特殊地形：泥沼 {d.mud_tile_count} 格（代价 3），荆棘陷阱 {d.trap_tile_count} 格（代价 5） | "
        f"生成耗时：{elapsed_ms:.3f} ms"
    )
    print(
        f"理论最短收集路线（不计怪物与战斗）：{col.steps} 步（状态图 BFS 探索 {col.explored_states} 态）"
    )
    print(f"BSP 前序遍历（前 10 项）：{' -> '.join(d.bsp_traversals['preorder'][:10])}")
    print(f"BSP 层序遍历（前 10 项）：{' -> '.join(d.bsp_traversals['levelorder'][:10])}")
    if not args.no_ascii:
        print("\n图例：#=墙 .=地板 ,=走廊 ~=泥沼 ^=陷阱 S=起点 C=星晶 B=首领/出口")
        print(_render_ascii(d))
    return 0


def _cmd_pathfind(args: argparse.Namespace) -> int:
    d = generate_dungeon(
        seed=args.seed,
        width=args.width,
        height=args.height,
        min_room_size=args.min_room,
        loop_ratio=args.loop_ratio,
    )
    t0 = time.perf_counter()
    bfs_res = bfs_shortest_path(d.grid, d.width, d.height, d.start_pos, d.exit_pos)
    bfs_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    dij_res = dijkstra_shortest_path(d.grid, d.width, d.height, d.start_pos, d.exit_pos)
    dij_ms = (time.perf_counter() - t1) * 1000.0

    col_res = solve_crystal_collection_bfs(
        d.grid, d.width, d.height, d.start_pos, d.crystal_positions, d.exit_pos
    )

    print(f"=== 同图寻路对比（种子={d.seed}，尺寸={d.width}x{d.height}）===")
    print(f"起点 {d.start_pos} -> 首领/出口 {d.exit_pos}")
    print(
        f"[循环队列 BFS]     探索结点={bfs_res.explored_count:4d} | 步数={bfs_res.steps:3d} | "
        f"总地形代价={bfs_res.total_cost:3d} | 耗时={bfs_ms:.3f} ms"
    )
    print(
        f"[最小堆 Dijkstra]  探索结点={dij_res.explored_count:4d} | 步数={dij_res.steps:3d} | "
        f"总地形代价={dij_res.total_cost:3d} | 耗时={dij_ms:.3f} ms"
    )
    print(
        f"代价节省：{bfs_res.total_cost - dij_res.total_cost} | 步数差（Dijkstra-BFS）：{dij_res.steps - bfs_res.steps}"
    )
    print(
        f"[状态图 BFS] {col_res.note}：最短步数={col_res.steps}，"
        f"星晶顺序={col_res.crystal_order}，探索状态={col_res.explored_states}"
    )
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    validate_difficulty(args.difficulty)
    # 校验种子是否为有效整数
    generate_dungeon(seed=args.seed, width=35, height=25)
    style = args.playstyle
    if style not in ("balanced", "aggressive"):
        raise ValueError(f"策略参数非法：'{style}'，仅支持 balanced 或 aggressive。")
    res = run_autoplay(seed=int(str(args.seed).strip()), difficulty=args.difficulty, playstyle=style)
    print(f"=== 自动探险模拟结果（种子={res['seed']}，难度={res['difficulty']}，策略={style}）===")
    print(f"结果：{'通关成功' if res['victory'] else '挑战失败'}（{res['grade']}）")
    if res["fail_reason"]:
        print(f"失败原因：{res['fail_reason']}")
    print(
        f"耗时：{res['elapsed_time']}s / 基准 {res['baseline_time']}s（比值 {res['time_ratio']}） | "
        f"剩余生命：{res['hp']}/{res['max_hp']}（{res['hp_ratio'] * 100:.1f}%） | "
        f"受伤次数：{res['hits_taken']} | 击杀：{res['kills']} | 星晶：{res['crystals']}/3"
    )
    print(f"共享 BFS 距离场全局限频重算次数：{res['df_recomputes']}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    print("正在执行批量实验（3 种地图尺寸×20 种子寻路、共享距离场、空间哈希、可通关性模拟）...")
    t0 = time.perf_counter()
    if args.only_pathfinding:
        rows = run_pathfinding_benchmark(out_dir / "exp_pathfinding.csv")
        print(f"寻路实验完成：{len(rows)} 条记录已写入 {out_dir / 'exp_pathfinding.csv'}")
        return 0
    summary = run_all_benchmarks(out_dir)
    elapsed = time.perf_counter() - t0
    info = summary["machine"]
    print(f"全部实验完成，总耗时 {elapsed:.2f}s。机器环境：{info['os']} / Python {info['python']}")
    print(
        f"已导出：{out_dir / 'exp_pathfinding.csv'}（{summary['pathfinding_rows']} 行）、"
        f"{out_dir / 'exp_flowfield.csv'}（{summary['flowfield_rows']} 行）、"
        f"{out_dir / 'exp_spatial_hash.csv'}（{summary['spatial_hash_rows']} 行）、"
        f"{out_dir / 'exp_playability.csv'}（{summary['playability_rows']} 行）"
    )
    return 0


def _cmd_gui(_args: argparse.Namespace) -> int:
    from .gui import launch_gui

    launch_gui()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _FriendlyParser(
        prog="python -m src.cli",
        description="《星晶地窟（PrismCrypt）》数据结构课程项目命令行工具",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="按指定种子与参数生成地牢")
    p_gen.add_argument("--seed", default=str(DEFAULT_SEED), help="整数随机种子（默认 2026201）")
    p_gen.add_argument("--width", default="45", help="地图宽度 [25, 81]（默认 45）")
    p_gen.add_argument("--height", default="33", help="地图高度 [19, 61]（默认 33）")
    p_gen.add_argument("--min-room", default="5", help="最小房间尺寸 [4, 8]（默认 5）")
    p_gen.add_argument("--loop-ratio", default="0.20", help="加环比例 [0.0, 0.6]（默认 0.20）")
    p_gen.add_argument("--no-ascii", action="store_true", help="不打印 ASCII 地图")
    p_gen.set_defaults(func=_cmd_generate)

    p_pf = sub.add_parser("pathfind", help="同图对比 BFS 与 Dijkstra 寻路及状态图最短收集路线")
    p_pf.add_argument("--seed", default=str(DEFAULT_SEED), help="整数随机种子（默认 2026201）")
    p_pf.add_argument("--width", default="45", help="地图宽度 [25, 81]")
    p_pf.add_argument("--height", default="33", help="地图高度 [19, 61]")
    p_pf.add_argument("--min-room", default="5", help="最小房间尺寸 [4, 8]")
    p_pf.add_argument("--loop-ratio", default="0.20", help="加环比例 [0.0, 0.6]")
    p_pf.set_defaults(func=_cmd_pathfind)

    p_sim = sub.add_parser("simulate", help="运行确定性自动策略验证可通关性与评分")
    p_sim.add_argument("--seed", default=str(DEFAULT_SEED), help="整数随机种子（默认 2026201）")
    p_sim.add_argument("--difficulty", default=DEFAULT_DIFFICULTY, help="难度：easy / normal / hard")
    p_sim.add_argument("--playstyle", default="balanced", help="策略：balanced（绕险） / aggressive（硬闯）")
    p_sim.set_defaults(func=_cmd_simulate)

    p_bm = sub.add_parser("benchmark", help="运行全部批量实验并导出 CSV")
    p_bm.add_argument("--output-dir", default="docs", help="CSV 输出目录（默认 docs）")
    p_bm.add_argument("--only-pathfinding", action="store_true", help="仅运行寻路对比实验")
    p_bm.set_defaults(func=_cmd_benchmark)

    p_gui = sub.add_parser("gui", help="启动 Python Tkinter 桌面版界面")
    p_gui.set_defaults(func=_cmd_gui)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"【参数错误】{exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"【运行异常】{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
