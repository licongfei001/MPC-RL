"""Isaac Lab terrain generators for MPX training."""

import numpy as np
import trimesh
from omni.isaac.lab.terrains import MeshRandomGridTerrainCfg
from omni.isaac.lab.terrains.trimesh.mesh_terrains import random_grid_terrain
from omni.isaac.lab.utils import configclass

from .box_terrain import box_bevel_rings, validate_boxes_angle


# Each row triangulates four side quads between two counterclockwise rings.
_RING_SIDES = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
_BOTTOM = np.array([[0, 2, 1], [0, 3, 2]])
_TOP = np.array([[0, 1, 2], [0, 2, 3]])


def beveled_boxes_terrain(difficulty, cfg):
    angle = validate_boxes_angle(cfg.boxes_angle)
    meshes, origin = random_grid_terrain(difficulty, cfg)
    if angle is None:
        return meshes, origin

    # The stock generator returns the cell mesh just before the spawn platform.
    grid = meshes[-2]
    cell_count = int(cfg.size[0] / cfg.grid_width)
    half_border = (cfg.size[0] - cell_count * cfg.grid_width) / 2
    edges = half_border + np.arange(cell_count + 1) * cfg.grid_width

    # Recover the stock samples from the two upward-facing triangles per cell.
    top_faces = grid.triangles_center[grid.face_normals[:, 2] > 0.5]
    indices = ((top_faces[:, :2] - half_border) / cfg.grid_width).astype(int)
    cells, top_indices = np.unique(indices, axis=0, return_index=True)
    heights = top_faces[top_indices, 2]
    bottom, highest = grid.bounds[:, 2]
    lowest = heights.min()
    if highest == lowest:
        return meshes, origin

    bounds = (edges[0], edges[-1], edges[0], edges[-1])
    gradient = np.tan(np.deg2rad(angle))
    vertices, faces = [], []
    vertex_offset = 0
    for (i, j), height in zip(cells, heights):
        cell = (edges[i], edges[i + 1], edges[j], edges[j + 1])
        rings = box_bevel_rings(cell, bounds, height, lowest, gradient, bottom)
        side_offsets = np.arange(len(rings) - 1) * 4
        sides = (_RING_SIDES + side_offsets[:, None, None]).reshape(-1, 3)
        caps = np.concatenate((_BOTTOM, _TOP + 4 * (len(rings) - 1)))
        vertices.append(rings.reshape(-1, 3))
        faces.append(np.concatenate((caps, sides)) + vertex_offset)
        vertex_offset += 4 * len(rings)

    vertices = np.concatenate(vertices)
    faces = np.concatenate(faces)
    # The float32 collider can collapse triangles at angles near the limits.
    triangles = vertices.astype(np.float32)[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    meshes[-2] = trimesh.Trimesh(vertices=vertices, faces=faces[np.any(normals, axis=1)], process=False)
    return meshes, origin


@configclass
class BeveledBoxesTerrainCfg(MeshRandomGridTerrainCfg):
    function = beveled_boxes_terrain
    boxes_angle: float | None = None
