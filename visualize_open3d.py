#!/usr/bin/env python3
"""
visualize_open3d.py

Open3D-based interactive visualizer for:
 - mesh (.obj)
 - nav_graph.json produced by mesh_to_nav.py

Features:
 - High-quality interactive 3D view
 - Node overlay (region nodes = blue spheres, portal = green)
 - Graph edges overlay (thin black lines)
 - Last A* path overlay (magenta thick polyline)
 - Click-to-pick vertices: uses Open3D's draw_geometries_with_editing -> prints coords
   (picked vertices indices are returned; we convert to 3D coordinates and print/save)
"""

import argparse
import json
import numpy as np
import open3d as o3d
import os
from pathlib import Path

# -----------------------
# Helpers for geometry
# -----------------------
def make_sphere_at(point, radius=0.1, color=(0.0, 0.0, 1.0), resolution=20):
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=resolution)
    mesh.translate(point)
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(color)
    return mesh

def make_line_set_from_edges(node_positions, edges, color=(0,0,0), linewidth=1.0):
    """
    node_positions: dict id->(x,y,z)
    edges: list of (u,v) ids
    returns: open3d.geometry.LineSet with points and lines
    """
    # build point array and mapping id->index
    ids = list(node_positions.keys())
    index_map = {nid: i for i, nid in enumerate(ids)}
    pts = np.array([node_positions[nid] for nid in ids])
    lines = []
    for (u, v) in edges:
        if u in index_map and v in index_map:
            lines.append([index_map[u], index_map[v]])
    if len(lines) == 0:
        # empty lines
        return o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(pts))
    ls = o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(pts),
                             lines=o3d.utility.Vector2iVector(np.array(lines, dtype=int)))
    ls.paint_uniform_color(color)
    return ls

def make_path_line_set(points3d, color=(1.0, 0.0, 1.0), width=3.0):
    """
    Create a LineSet representing the path connecting points in order.
    """
    if len(points3d) < 2:
        return None
    pts = np.array(points3d)
    lines = [[i, i+1] for i in range(len(points3d)-1)]
    ls = o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(pts),
                             lines=o3d.utility.Vector2iVector(np.array(lines, dtype=int)))
    ls.paint_uniform_color(color)
    return ls

# -----------------------
# Main visualization
# -----------------------
def load_nav_graph(json_path):
    with open(json_path, 'r') as f:
        j = json.load(f)
    # produce node_pos dict and edges list
    node_pos = {n['id']: tuple(n['pos']) for n in j.get('nodes', [])}
    edges = [(e['u'], e['v']) for e in j.get('edges', [])]
    last_path = j.get('last_path_nodes', [])
    return j, node_pos, edges, last_path

def visualize(mesh_path, graph_path, pick_save_path=None, sphere_radius=0.15):
    # Load mesh with Open3D
    if not os.path.exists(mesh_path):
        raise FileNotFoundError(f"Mesh not found: {mesh_path}")
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if mesh.is_empty():
        raise RuntimeError("Loaded mesh is empty or unsupported format.")

    mesh.compute_vertex_normals()

    # Load nav graph
    nav_json, node_pos, edges, last_path_nodes = load_nav_graph(graph_path)

    # Build visual objects:
    draw_list = []

    # 1) mesh (semi-transparent)
    mesh_to_draw = mesh
    mesh_to_draw.paint_uniform_color([0.8, 0.8, 0.8])
    draw_list.append(mesh_to_draw)

    # 2) nodes: regions and portals
    # identify node types (metadata exists in nav_json)
    nodes_meta = {n['id']: n for n in nav_json.get('nodes', [])}
    spheres = []
    for nid, pos in node_pos.items():
        node_info = nodes_meta.get(nid, {})
        ntype = node_info.get('type', '')
        if ntype == 'region':
            col = (0.0, 0.2, 1.0)  # blue
        elif ntype == 'portal':
            col = (0.0, 0.8, 0.0)  # green
        else:
            col = (0.5, 0.5, 0.5)
        s = make_sphere_at(np.array(pos), radius=sphere_radius, color=col)
        spheres.append(s)
        draw_list.append(s)

    # 3) edges (lines)
    line_set = make_line_set_from_edges(node_pos, edges, color=(0.0,0.0,0.0))
    draw_list.append(line_set)

    # 4) path (if exists)
    path_points = []
    for pid in last_path_nodes:
        if pid in node_pos:
            path_points.append(node_pos[pid])
    if len(path_points) >= 2:
        path_ls = make_path_line_set(path_points, color=(1.0, 0.0, 1.0))
        draw_list.append(path_ls)

    # Optional: display small labels using PointCloud with colors (Open3D doesn't natively render text labels in 3D)
    # We will print node IDs to console instead for clarity.
    print(f"Loaded {len(node_pos)} nav nodes, {len(edges)} edges, path length (nodes): {len(last_path_nodes)}")
    print("Node sample (id -> pos):")
    for i, (nid, pos) in enumerate(node_pos.items()):
        if i < 12:
            print(f"  {nid} -> {pos}")
    if len(node_pos) > 12:
        print("  ...")

    # ----------------------------
    # Interactive picking (vertex picking)
    # We'll use Open3D's draw_geometries_with_editing which returns picked points' vertex indices.
    # ----------------------------
    print("")
    print("INSTRUCTIONS:")
    print(" - Use the mouse to rotate/zoom/pan the scene.")
    print(" - If you want to pick points on the mesh, close the visualizer window and you'll be prompted")
    print("   to pick vertices in a new window. Alternatively, use the --pick flag to go straight to picking.")
    print("")

    # First: show a standard viewer
    o3d.visualization.draw_geometries(draw_list, window_name="NavGraph Viewer - mesh + nodes + edges + path")

    # After user closes the viewer, offer optional picking
    do_pick = input("Do you want to pick vertices on the mesh to get their coordinates? (y/N): ").strip().lower() == 'y'
    if not do_pick:
        print("Done.")
        return

    # Prepare a triangle mesh copy for editing/picking
    mesh_for_pick = mesh.clone()
    # Make colored to aid picking
    mesh_for_pick.paint_uniform_color([0.9, 0.85, 0.7])
    print("A new window will open allowing you to pick vertex indices (left click to pick, 'q' or close when finished).")
    print("Picked vertex indices will be printed when you close the window.")

    # The function draw_geometries_with_editing opens a window allowing you to select vertices.
    # It returns a list of picked points' indices (vertex indices).
    picked_vertex_indices = o3d.visualization.draw_geometries_with_editing([mesh_for_pick], window_name="Pick vertices - left click to pick. Press 'q' to finish.")
    # The returned list contains the indices (int) of the chosen vertices
    if picked_vertex_indices is None:
        print("No picks returned (None).")
        return

    # Convert indices to coordinates
    vertices = np.asarray(mesh.vertices)
    picked_coords = [vertices[idx].tolist() for idx in picked_vertex_indices if idx < len(vertices)]
    print("Picked vertex indices:", picked_vertex_indices)
    print("Picked coordinates (x, y, z):")
    for p in picked_coords:
        print(" ", p)

    # Optionally save picks to file
    if pick_save_path:
        out = {'picked_vertex_indices': picked_vertex_indices, 'picked_coords': picked_coords}
        with open(pick_save_path, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"Saved picked coordinates to: {pick_save_path}")

# -----------------------
# CLI
# -----------------------
def main():
    parser = argparse.ArgumentParser(description="Open3D NavGraph Visualizer & Picker")
    parser.add_argument('--input', '-i', required=True, help='Path to mesh (.obj)')
    parser.add_argument('--graph', '-g', required=True, help='Path to nav_graph.json')
    parser.add_argument('--pick-out', help='Optional: save picked coords JSON to this path')
    parser.add_argument('--sphere-radius', type=float, default=0.12, help='Radius for node spheres')
    args = parser.parse_args()

    visualize(args.input, args.graph, pick_save_path=args.pick_out, sphere_radius=args.sphere_radius)

if __name__ == "__main__":
    main()
