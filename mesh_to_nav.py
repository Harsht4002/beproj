
import numpy as np
import math
from collections import defaultdict
import argparse
import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict

import numpy as np
import networkx as nx
import trimesh
from scipy.spatial import KDTree

# ----------------------------
# Data classes
# ----------------------------
@dataclass
class Node:
    id: str
    pos: Tuple[float, float, float]
    type: str  # 'region' | 'portal' | 'special'
    meta: dict

@dataclass
class Edge:
    u: str
    v: str
    weight: float

# ----------------------------
# Geometry helpers
# ----------------------------
def tri_normal(v0, v1, v2):
    n = np.cross(v1 - v0, v2 - v0)
    norm = np.linalg.norm(n)
    return n / (norm + 1e-12)

def tri_centroid(v0, v1, v2):
    return (v0 + v1 + v2) / 3.0

def tri_area(v0, v1, v2):
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))

# ----------------------------
# Pipeline steps
# ----------------------------
def fix_face_winding_for_z(mesh, z_axis=(0,0,1), threshold_cos=0.0):
    """
    Optional (safe) attempt to fix face winding so faces that are mostly horizontal
    face upward. For each face, if its normal dot z_axis < threshold_cos, we flip
    the face indices (swap 1 and 2) so the normal points the other way.
    - threshold_cos: if set to 0.0, will flip faces whose normal has negative z component.
    Note: This mutates mesh.faces in-place. Use only when you suspect flipped normals.
    """
    z = np.array(z_axis, dtype=float)
    faces = mesh.faces.copy()  # (nfaces, 3)
    verts = mesh.vertices
    # compute current face normals (not necessarily normalized via trimesh)
    # Use triangles to compute normals robustly
    tris = mesh.triangles  # (n,3,3)
    normals = np.cross(tris[:,1] - tris[:,0], tris[:,2] - tris[:,0])
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 1e-12
    normals[valid] = normals[valid] / norms[valid][:,None]
    # For faces where dot(normal, z) < threshold, flip winding
    dots = np.dot(normals, z)
    to_flip = np.where(dots < threshold_cos)[0]
    if len(to_flip) == 0:
        return 0
    # Flip by swapping second and third vertex index
    for fi in to_flip:
        a,b,c = faces[fi]
        faces[fi] = [a, c, b]
    mesh.faces = faces
    mesh.remove_duplicate_faces()  # optional cleanup
    mesh.remove_degenerate_faces()
    # recompute normals in caller if needed
    return len(to_flip)


def cluster_by_height(face_centroids_z, min_cluster_size=3, height_tol=0.35):
    """
    Simple 1D clustering of face centroid heights.
    - face_centroids_z: numpy array (n_faces,) of Z coordinates for faces
    - height_tol: max vertical gap (meters) between faces in same cluster
    - returns: list of clusters; each cluster is list of face indices
    Implementation: sort by z then group contiguous entries separated by <= height_tol.
    """
    n = len(face_centroids_z)
    idxs = np.argsort(face_centroids_z)
    sorted_z = face_centroids_z[idxs]
    clusters = []
    if n == 0:
        return clusters
    cur_cluster = [idxs[0]]
    for i in range(1, n):
        if sorted_z[i] - sorted_z[i-1] <= height_tol:
            cur_cluster.append(idxs[i])
        else:
            # close cluster
            if len(cur_cluster) >= min_cluster_size:
                clusters.append(cur_cluster)
            cur_cluster = [idxs[i]]
    if len(cur_cluster) >= min_cluster_size:
        clusters.append(cur_cluster)
    return clusters


def detect_walkable_faces(mesh: trimesh.Trimesh,
                          z_axis=(0,0,1),
                          max_slope_deg: float = 30.0,
                          min_area: float = 0.01,
                          use_height_clusters: bool = False,
                          height_tol: float = 0.35,
                          min_cluster_size: int = 3,
                          auto_fix_winding: bool = False):
    """
    Improved walkable detection. Options:
      - Normal-based test (faces with normal within max_slope_deg of +Z)
      - Height-cluster test (faces whose centroids belong to a dominant floor cluster)
      - Both tests can be combined (walkable if either test passes)
    Parameters:
      - use_height_clusters: if True, will cluster face centroids' Z-values to detect floors
      - height_tol: vertical tolerance (meters) for clustering
      - min_cluster_size: minimum faces in a cluster to consider it a floor
      - auto_fix_winding: if True, attempt flipping face winding for faces facing downwards
    Returns:
      - boolean numpy array mask of length == n_faces indicating walkable faces
    """
    z = np.array(z_axis, dtype=float)

    # Optional: attempt to fix winding so that horizontal faces point up
    if auto_fix_winding:
        flipped = fix_face_winding_for_z(mesh, z_axis=z, threshold_cos=0.0)
        if flipped:
            # recompute mesh properties if trimesh cached them
            mesh.rezero() if hasattr(mesh, 'rezero') else None
            mesh.update_vertices(mesh.vertices) if hasattr(mesh, 'update_vertices') else None

    # per-face normals and areas (trimesh gives normalized face normals)
    face_normals = mesh.face_normals  # normalized
    face_areas = mesh.area_faces
    face_centroids = mesh.triangles_center  # (n,3)

    # Normal-based mask: accept faces whose normal has dot >= cos(threshold)
    cos_thresh = math.cos(math.radians(max_slope_deg))
    # use absolute dot so flipped normals don't break detection
    dot = np.dot(face_normals, z)
    normal_mask = (dot >= cos_thresh) & (face_areas >= min_area)

    # Height-cluster mask (optional)
    height_mask = np.zeros(len(face_areas), dtype=bool)
    if use_height_clusters:
        zvals = face_centroids[:, 2]
        # filter tiny faces first (they add noise)
        valid_face_idxs = np.where(face_areas >= min_area)[0]
        if len(valid_face_idxs) > 0:
            # cluster only the valid faces' z values
            sub_z = zvals[valid_face_idxs]
            clusters = cluster_by_height(sub_z, min_cluster_size=min_cluster_size, height_tol=height_tol)
            # clusters is list of lists of indices into valid_face_idxs; convert to face indices
            chosen_faces = []
            for c in clusters:
                # convert to original face indices
                cluster_face_idxs = [int(valid_face_idxs[i]) for i in c]
                chosen_faces.extend(cluster_face_idxs)
            height_mask[np.array(chosen_faces, dtype=int)] = True

    # final mask: either normal or height cluster (so robust)
    final_mask = (normal_mask) | (height_mask)
    # ensure area threshold applied
    final_mask = final_mask & (face_areas >= min_area)
    return final_mask

def load_mesh(path: str) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force='mesh')
    if mesh.is_empty:
        raise RuntimeError("Loaded mesh is empty.")
    # unify units if metadata present? keep as-is — assume meters
    mesh.remove_duplicate_faces()
    mesh.remove_degenerate_faces()
    mesh.remove_unreferenced_vertices()
    return mesh

def detect_walkable_faces(mesh: trimesh.Trimesh,
                          z_axis=(0,0,1),
                          max_slope_deg: float = 30.0,
                          min_area: float = 0.01) -> np.ndarray:
    """
    Return boolean mask length == n_faces indicating walkable faces.
    Criteria:
      - face normal within max_slope_deg of +Z
      - area >= min_area
    """
    z = np.array(z_axis, dtype=float)
    face_normals = mesh.face_normals  # trimesh provides normalized normals
    face_areas = mesh.area_faces
    cos_thresh = math.cos(math.radians(max_slope_deg))
    # face normals may be inward/outward: use absolute dot with z
    dot = np.dot(face_normals, z)
    mask = (dot >= cos_thresh) & (face_areas >= min_area)
    return mask

def build_face_adjacency(mesh: trimesh.Trimesh) -> Dict[Tuple[int,int], List[int]]:
    """
    Build mapping edge->list of face indices. Edges are stored sorted (min,max).
    """
    edge_to_faces = defaultdict(list)
    faces = mesh.faces
    for fi, f in enumerate(faces):
        for i in range(3):
            a = int(f[i]); b = int(f[(i+1)%3])
            key = tuple(sorted((a,b)))
            edge_to_faces[key].append(fi)
    return edge_to_faces

def segment_walkable_regions(walkable_mask: np.ndarray, edge_to_faces: Dict[Tuple[int,int],List[int]]) -> List[List[int]]:
    """
    Flood-fill walkable faces into connected components using adjacency via shared edges.
    Returns list of lists of face indices (regions).
    """
    n_faces = len(walkable_mask)
    face_adj = [[] for _ in range(n_faces)]
    for edge, faces_list in edge_to_faces.items():
        if len(faces_list) > 1:
            for f in faces_list:
                for g in faces_list:
                    if f != g and g not in face_adj[f]:
                        face_adj[f].append(g)
    visited = [False] * n_faces
    regions = []
    for fi in range(n_faces):
        if not walkable_mask[fi] or visited[fi]:
            continue
        stack = [fi]
        visited[fi] = True
        comp = [fi]
        while stack:
            u = stack.pop()
            for v in face_adj[u]:
                if not visited[v] and walkable_mask[v]:
                    visited[v] = True
                    comp.append(v)
                    stack.append(v)
        regions.append(comp)
    return regions

def compute_region_centroid(mesh: trimesh.Trimesh, faces: List[int]) -> np.ndarray:
    centroids = mesh.triangles_center[faces]
    return centroids.mean(axis=0)

def find_portals(mesh: trimesh.Trimesh, regions: List[List[int]], face_region_map: Dict[int,int],
                 edge_to_faces: Dict[Tuple[int,int],List[int]]) -> List[Tuple[Tuple[int,int], int, int]]:
    """
    Return list of portals: (edge_vertices, regionA, regionB)
    Each portal is an edge (vA, vB) shared between two faces that lie in different regions.
    """
    portals = []
    for edge, faces_list in edge_to_faces.items():
        # find unique region ids for walkable faces attached to this edge
        regs = set()
        reg_faces = {}
        for f in faces_list:
            r = face_region_map.get(f, -1)
            if r != -1:
                regs.add(r)
                reg_faces.setdefault(r, []).append(f)
        if len(regs) >= 2:
            regs = list(regs)
            # create portal between each distinct pair
            for i in range(len(regs)):
                for j in range(i+1, len(regs)):
                    a = regs[i]; b = regs[j]
                    portals.append((edge, a, b))
    # remove duplicates (edge, a, b) and (edge, b, a)
    uniq = {}
    out = []
    for edge, a, b in portals:
        key = (edge, min(a,b), max(a,b))
        if key not in uniq:
            uniq[key] = True
            out.append((edge, key[1], key[2]))
    return out

def build_nav_graph(mesh: trimesh.Trimesh, regions: List[List[int]], portals: List[Tuple[Tuple[int,int],int,int]]):
    """
    Create nodes:
      - region nodes: centroid per region (id='r{idx}')
      - portal nodes: midpoint of edge (id='p_{v0}_{v1}')
    Edges:
      - region <-> portal
      - optionally region <-> region if centroids are near (configurable)
    """
    nodes: Dict[str, Node] = {}
    edges: List[Edge] = []
    # region nodes
    for rid, faces in enumerate(regions):
        c = compute_region_centroid(mesh, faces)
        nid = f"r{rid}"
        nodes[nid] = Node(id=nid, pos=tuple(c.tolist()), type='region', meta={'faces': faces})
    # portal nodes
    for edge, a, b in portals:
        v0, v1 = edge
        p0 = mesh.vertices[v0]; p1 = mesh.vertices[v1]
        mid = (p0 + p1) / 2.0
        pid = f"p_{int(v0)}_{int(v1)}"
        nodes[pid] = Node(id=pid, pos=tuple(mid.tolist()), type='portal', meta={'edge': (int(v0), int(v1)), 'connects': (f"r{a}", f"r{b}")})
        # connect portal to its two regions (weights = euclidean distance)
        u = f"r{a}"; v = f"r{b}"
        w_a = float(np.linalg.norm(np.array(nodes[u].pos) - mid))
        w_b = float(np.linalg.norm(np.array(nodes[v].pos) - mid))
        edges.append(Edge(u=u, v=pid, weight=w_a))
        edges.append(Edge(u=v, v=pid, weight=w_b))

    # Optional: connect nearby region-centroids directly (same floor) if close
    # Build KDTree on region centroids to connect neighbors within threshold
    region_ids = [nid for nid, n in nodes.items() if n.type == 'region']
    positions = np.array([nodes[rid].pos for rid in region_ids])
    if len(positions) >= 2:
        kdt = KDTree(positions)
        max_conn = 5.0  # meters; tweakable
        for idx, rid in enumerate(region_ids):
            pos = positions[idx]
            idxs = kdt.query_ball_point(pos, r=max_conn)
            for j in idxs:
                if j == idx: continue
                rj = region_ids[j]
                w = float(np.linalg.norm(np.array(nodes[rid].pos) - np.array(nodes[rj].pos)))
                # avoid duplicates
                if not any((e.u==rid and e.v==rj) or (e.u==rj and e.v==rid) for e in edges):
                    edges.append(Edge(u=rid, v=rj, weight=w))
    return nodes, edges

def nodes_edges_to_graph(nodes: Dict[str, Node], edges: List[Edge]) -> nx.Graph:
    G = nx.Graph()
    for nid, nd in nodes.items():
        G.add_node(nid, pos=np.array(nd.pos), type=nd.type, meta=nd.meta)
    for e in edges:
        G.add_edge(e.u, e.v, weight=e.weight)
    return G

# ----------------------------
# Pathfinding & smoothing
# ----------------------------
def snap_to_nearest_node(point: Tuple[float,float,float], nodes: Dict[str, Node]):
    ids = list(nodes.keys())
    pts = np.array([nodes[i].pos for i in ids])
    kdt = KDTree(pts)
    dist, idx = kdt.query(np.array(point))
    return ids[idx], float(dist)

def astar_path_on_graph(G: nx.Graph, nodes: Dict[str, Node], start_id: str, goal_id: str) -> List[str]:
    pos = nx.get_node_attributes(G, 'pos')
    # heuristic
    def heuristic(u, v):
        return float(np.linalg.norm(pos[u] - pos[v]))
    path = nx.astar_path(G, start_id, goal_id, heuristic=heuristic, weight='weight')
    return path

def simple_path_smooth(coords: List[Tuple[float,float,float]], max_skip=2):
    """
    Basic shortcut smoothing: try to shortcut by removing intermediate points if straight-line
    between i and j is inside walkable area. We do not do collision-check here (requires navmesh polygons).
    So we implement geometric shortcutting that only removes small detours (straight-line distance tolerance).
    """
    pts = [np.array(p) for p in coords]
    out = []
    i = 0
    n = len(pts)
    while i < n:
        out.append(pts[i])
        # try furthest j within max_skip steps that reduces path length
        j = min(n-1, i + max_skip)
        progressed = False
        while j > i:
            # allow shortcut if direct distance close to path by factor (i.e., near straight)
            direct = np.linalg.norm(pts[j] - pts[i])
            via = 0.0
            for k in range(i, j):
                via += np.linalg.norm(pts[k+1] - pts[k])
            if direct * 1.02 <= via:  # 2% tolerance
                # accept shortcut
                i = j
                progressed = True
                break
            j -= 1
        if not progressed:
            i += 1
    return [tuple(p.tolist()) for p in out]

# ----------------------------
# Export
# ----------------------------
def export_nav_json(nodes: Dict[str, Node], edges: List[Edge], path_node_ids: List[str], out_path: str):
    out = {
        'nodes': [ {'id': n.id, 'pos': n.pos, 'type': n.type, 'meta': n.meta} for n in nodes.values() ],
        'edges': [ asdict(e) for e in edges ],
        'last_path_nodes': path_node_ids
    }
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Exported nav graph to {out_path}")

# ----------------------------
# High-level pipeline entry
# ----------------------------
def build_nav_from_obj(obj_path: str,
                       max_slope_deg: float = 30.0,
                       min_area: float = 0.01):
    mesh = load_mesh(obj_path)
    print("Mesh loaded: vertices=", len(mesh.vertices), "faces=", len(mesh.faces))
    walkable_mask = detect_walkable_faces(mesh, max_slope_deg=max_slope_deg, min_area=min_area)
    print("Walkable faces count:", int(walkable_mask.sum()))
    edge_to_faces = build_face_adjacency(mesh)
    regions = segment_walkable_regions(walkable_mask, edge_to_faces)
    print("Regions found:", len(regions))
    # build face->region map
    face_region = {f: rid for rid, faces in enumerate(regions) for f in faces}
    portals = find_portals(mesh, regions, face_region, edge_to_faces)
    print("Portals found:", len(portals))
    nodes, edges = build_nav_graph(mesh, regions, portals)
    G = nodes_edges_to_graph(nodes, edges)
    return {
        'mesh': mesh,
        'walkable_mask': walkable_mask,
        'regions': regions,
        'nodes': nodes,
        'edges': edges,
        'graph': G
    }

# ----------------------------
# Command-line utils
# ----------------------------
def parse_tuple3(s: str):
    parts = s.replace(',', ' ').split()
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Expect 3 coordinates as 'x,y,z'")
    return (float(parts[0]), float(parts[1]), float(parts[2]))

def main_cli():
    p = argparse.ArgumentParser(description="Convert OBJ -> NavGraph and compute path")
    p.add_argument('--input', '-i', required=True, help="Input OBJ file")
    p.add_argument('--start', required=True, help="Start point as 'x,y,z'")
    p.add_argument('--goal', required=True, help="Goal point as 'x,y,z'")
    p.add_argument('--out', '-o', default='nav_graph.json', help="Output JSON")

    # Normal-based walkability settings
    p.add_argument('--slope', type=float, default=30.0, help='Max slope (deg) for walkable faces')
    p.add_argument('--minarea', type=float, default=0.01, help='Min triangle area for walkable faces')

    # NEW: Height clustering floor detector
    p.add_argument('--use-height-clusters', action='store_true',
                help='Enable height-based clustering to detect floors')
    p.add_argument('--height-tol', type=float, default=0.35,
                help='Vertical tolerance (meters) to group faces into floor clusters')
    p.add_argument('--min-cluster-size', type=int, default=3,
                help='Minimum faces required for a height cluster to be considered a floor')

    # NEW: Auto-fix face winding
    p.add_argument('--auto-fix-winding', action='store_true',
                help='Flip downward-facing faces so normals point upward')
    args = p.parse_args()

    start = parse_tuple3(args.start)
    goal = parse_tuple3(args.goal)

    result = build_nav_from_obj(args.input, max_slope_deg=args.slope, min_area=args.minarea)
    nodes = result['nodes']
    edges = result['edges']
    G = result['graph']

    start_node, sd = snap_to_nearest_node(start, nodes)
    goal_node, gd = snap_to_nearest_node(goal, nodes)
    print(f"Start snapped to {start_node} (dist={sd:.3f}); Goal snapped to {goal_node} (dist={gd:.3f})")

    if start_node == goal_node:
        path_nodes = [start_node]
    else:
        try:
            path_nodes = astar_path_on_graph(G, nodes, start_node, goal_node)
        except Exception as e:
            print("A* failed:", e)
            path_nodes = []

    print("Path nodes:", path_nodes)
    path_coords = [nodes[nid].pos for nid in path_nodes]
    smoothed = simple_path_smooth(path_coords, max_skip=3)
    print("Smoothed coords:", smoothed)
    export_nav_json(nodes, edges, path_nodes, args.out)

if __name__ == '__main__':
    main_cli()
