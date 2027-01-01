"""地牢程序化生成与图搜索寻路模块。"""

from .bsp import BSPNode, Room, build_bsp_tree, traverse_bsp
from .generator import (
    TILE_WALL,
    TILE_FLOOR,
    TILE_CORRIDOR,
    TILE_MUD,
    TILE_TRAP,
    TILE_COST,
    DungeonData,
    CorridorEdge,
    validate_generation_params,
    generate_dungeon,
)
from .pathfinding import (
    PathResult,
    CollectionRouteResult,
    bfs_shortest_path,
    dijkstra_shortest_path,
    compute_distance_field,
    solve_crystal_collection_bfs,
)

__all__ = [
    "BSPNode",
    "Room",
    "build_bsp_tree",
    "traverse_bsp",
    "TILE_WALL",
    "TILE_FLOOR",
    "TILE_CORRIDOR",
    "TILE_MUD",
    "TILE_TRAP",
    "TILE_COST",
    "DungeonData",
    "CorridorEdge",
    "validate_generation_params",
    "generate_dungeon",
    "PathResult",
    "CollectionRouteResult",
    "bfs_shortest_path",
    "dijkstra_shortest_path",
    "compute_distance_field",
    "solve_crystal_collection_bfs",
]
