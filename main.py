import open3d as o3d
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree
import argparse, traceback


def convert_to_tensor_mesh(legacy_mesh):
    tm = o3d.t.geometry.TriangleMesh()
    tm.vertex_positions = o3d.core.Tensor(np.asarray(legacy_mesh.vertices), dtype=o3d.core.Dtype.Float32)
    tm.triangle_indices = o3d.core.Tensor(np.asarray(legacy_mesh.triangles), dtype=o3d.core.Dtype.Int32)
    return tm


def build_graph(vertices, triangles):
    G = nx.Graph()
    for i,v in enumerate(vertices):
        G.add_node(i, pos=v)
    edges = set()
    for tri in triangles:
        a,b,c = tri
        edges.add(tuple(sorted((a,b))))
        edges.add(tuple(sorted((b,c))))
        edges.add(tuple(sorted((c,a))))
    for u,v in edges:
        d = np.linalg.norm(vertices[u] - vertices[v])
        G.add_edge(u,v, weight=d)
    return G


def make_camera_ray(widget, x, y):
    cam = widget.scene.camera

    vp = widget.frame
    ndc_x = (x - vp.x) / vp.width  * 2.0 - 1.0
    ndc_y = (y - vp.y) / vp.height * 2.0 - 1.0

    P = np.asarray(cam.get_projection_matrix())
    V = np.asarray(cam.get_view_matrix())

    VP = P @ V
    VP_inv = np.linalg.inv(VP)

    # Near plane point in clip space
    p_near = np.array([ndc_x, -ndc_y, -1.0, 1.0])
    p_world = VP_inv @ p_near
    p_world /= p_world[3]

    # Camera world position (eye)
    eye = np.linalg.inv(V)[:,3][:3]

    direction = p_world[:3] - eye
    direction /= np.linalg.norm(direction)

    return eye, direction


def raycast(rscene, origin, direction):
    rays = np.zeros((1,6), dtype=np.float32)
    rays[0,:3] = origin
    rays[0,3:] = direction
    ans = rscene.cast_rays(o3d.core.Tensor(rays))
    hits = ans["t_hit"].numpy()
    if hits[0] == np.inf:
        return None
    return origin + direction * hits[0]


# -------------------------------------------------------------------
# Main viewer
# -------------------------------------------------------------------
def run_viewer(path):

    # Load legacy mesh
    mesh = o3d.io.read_triangle_mesh(path)
    mesh.compute_vertex_normals()

    verts = np.asarray(mesh.vertices)
    tris  = np.asarray(mesh.triangles)
    graph = build_graph(verts, tris)
    kdt   = cKDTree(verts)

    # Prepare tensor mesh for raycasting
    tmesh = convert_to_tensor_mesh(mesh)
    rscene = o3d.t.geometry.RaycastingScene()
    _id = rscene.add_triangles(tmesh)

    # GUI app
    app = o3d.visualization.gui.Application.instance
    app.initialize()
    win = app.create_window("Open3D 0.19 Pathfinder", 1400, 900)
    widget = o3d.visualization.gui.SceneWidget()
    win.add_child(widget)

    # Setup SceneWidget
    widget.scene = o3d.visualization.rendering.Open3DScene(win.renderer)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    widget.scene.add_geometry("mesh", mesh, mat)

    bbox = mesh.get_axis_aligned_bounding_box()
    widget.setup_camera(60, bbox, bbox.get_center())

    # State
    start_idx = None
    end_idx   = None

    # Add marker
    def mark_point(name, pos, color):
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector([pos])
        pc.colors = o3d.utility.Vector3dVector([color])
        widget.scene.add_geometry(name, pc,
            o3d.visualization.rendering.MaterialRecord())

    # Path
    def draw_path(p_list):
        pts = np.array([verts[i] for i in p_list])
        lines = [[i,i+1] for i in range(len(pts)-1)]
        ls = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(pts),
            lines=o3d.utility.Vector2iVector(lines)
        )
        ls.colors = o3d.utility.Vector3dVector(
            np.tile(np.array([[0,1,0]]),(len(lines),1))
        )
        widget.scene.add_geometry("path", ls,
            o3d.visualization.rendering.MaterialRecord())

    # Mouse handler
    def on_mouse(event):
        nonlocal start_idx, end_idx

        if event.type == o3d.visualization.gui.MouseEvent.Type.BUTTON_DOWN:
            if event.is_button_down(o3d.visualization.gui.MouseButton.LEFT):

                try:
                    origin, direction = make_camera_ray(widget, event.x, event.y)
                except Exception:
                    print("Ray construction failed")
                    return True

                hit = raycast(rscene, origin, direction)
                if hit is None:
                    print("No hit at pixel", event.x, event.y)
                    return True

                # nearest vertex
                _, vidx = kdt.query(hit)
                vidx = int(vidx)
                pos = verts[vidx]

                if start_idx is None:
                    start_idx = vidx
                    mark_point("start", pos, [1,0,0])
                    print("Start =", vidx)
                    return True

                if end_idx is None:
                    end_idx = vidx
                    mark_point("end", pos, [0,0,1])
                    print("End =", vidx)

                    # Path
                    try:
                        p = nx.shortest_path(graph, start_idx, end_idx, weight="weight")
                        print("Path length:", len(p))
                        draw_path(p)
                    except:
                        print("No path found")

                    return True

        return False

    widget.set_on_mouse(on_mouse)
    app.run()


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("obj")
    args = parser.parse_args()
    run_viewer(args.obj)
