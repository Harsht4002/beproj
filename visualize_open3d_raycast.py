import argparse
import json
import numpy as np
import open3d as o3d
import open3d.visualization as o3dv

def make_sphere(point, radius=0.15, color=(0, 0, 1)):
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius)
    sphere.translate(point)
    sphere.paint_uniform_color(color)
    return sphere

def make_lines(node_pos, edges, color=(0,0,0)):
    points = [node_pos[n] for n in node_pos]
    id_to_index = {nid:i for i,nid in enumerate(node_pos)}
    line_indices = []

    for u,v in edges:
        if u in id_to_index and v in id_to_index:
            line_indices.append([id_to_index[u], id_to_index[v]])

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(points)
    ls.lines  = o3d.utility.Vector2iVector(line_indices)
    ls.colors = o3d.utility.Vector3dVector([color] * len(line_indices))
    return ls

def make_path(path_nodes, node_pos, color=(1,0,1)):
    if len(path_nodes) < 2:
        return None
    pts = [node_pos[n] for n in path_nodes]
    lines = [[i, i+1] for i in range(len(pts)-1)]

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(pts)
    ls.lines  = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector([color]*len(lines))
    return ls


# ---------------------------------------------------------
# Raycasting utility
# ---------------------------------------------------------
def pick_point(vis, mesh, event):
    if event.type == o3dv.gui.MouseEvent.Type.BUTTON_DOWN and event.is_left_button:
        x = event.x
        y = event.y
        
        # cast a ray into the Scene
        scene = vis.scene
        w, h = vis.window.content_rect.width, vis.window.content_rect.height
        px = x - vis.window.content_rect.x
        py = y - vis.window.content_rect.y

        # Returns a list of hits (closest first)
        hits = scene.pick(px, py)
        if len(hits) > 0:
            hit = hits[0]
            point = hit.point
            print(f"Picked point: {point}")
        return True
    return False


# ---------------------------------------------------------
# Main visualizer
# ---------------------------------------------------------
def visualize(mesh_path, graph_path):

    # Load mesh
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    mesh.compute_vertex_normals()

    # Load nav graph
    with open(graph_path) as f:
        nav = json.load(f)

    node_pos = {n['id']: np.array(n['pos']) for n in nav['nodes']}
    edges = [(e['u'], e['v']) for e in nav['edges']]
    path_nodes = nav.get("last_path_nodes", [])

    # Prepare Open3D Scene
    app = o3dv.gui.Application.instance
    app.initialize()

    win = o3dv.gui.Application.instance.create_window("ResQlink Navigation Viewer", 1280, 900)
    vis = o3dv.O3DVisualizer("Nav Viewer", 1280, 900)
    win.add_child(vis)

    # Convert mesh to Open3D scene format
    scene = vis.scene
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.base_color = [0.8, 0.8, 0.8, 1.0]

    mesh_name = "mesh"
    scene.add_geometry(mesh_name, mesh, mat)

    # Add region/portal nodes
    for nid, pos in node_pos.items():
        nmeta = next(n for n in nav['nodes'] if n['id'] == nid)
        if nmeta['type'] == "region":
            sphere = make_sphere(pos, 0.20, (0,0,1))
        else:
            sphere = make_sphere(pos, 0.18, (0,1,0))
        scene.add_geometry(f"node_{nid}", sphere, mat)

    # Add edges
    ls = make_lines(node_pos, edges)
    mat_line = o3d.visualization.rendering.MaterialRecord()
    mat_line.shader = "unlitLine"
    mat_line.line_width = 2.0
    scene.add_geometry("edges", ls, mat_line)

    # Add path polyline
    if len(path_nodes) > 1:
        path_ls = make_path(path_nodes, node_pos)
        scene.add_geometry("path", path_ls, mat_line)

    # Set camera
    bounds = mesh.get_axis_aligned_bounding_box()
    vis.setup_camera(60, bounds, bounds.get_center())

    # Add raycasting picking
    vis.set_on_mouse(pick=lambda e: pick_point(vis, mesh, e))

    app.run()


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to .obj mesh")
    parser.add_argument("--graph", required=True, help="Path to nav_graph.json")
    args = parser.parse_args()

    visualize(args.input, args.graph)


if __name__ == "__main__":
    main()
