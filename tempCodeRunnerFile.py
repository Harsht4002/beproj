"""
mesh_to_nav.py

End-to-end: load OBJ -> detect walkable faces -> segment regions -> build nav graph
-> pathfind (A*) -> path smoothing -> export JSON

Usage:
    python mesh_to_nav.py --input Calisma2.obj --start "1,1,0" --goal "58,26,3" --out nav.json

Functions are modular so you can import them into a server or a mobile toolchain.
"""