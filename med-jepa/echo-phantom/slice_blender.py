"""Blender stage: loft each phantom ventricle into a mesh and cut it with the imaging plane.

blender -b -P slice_blender.py -- cases.json slices.json
Units are EchoNet image pixels: x is lateral, z is depth, y is out of the traced plane.
"""

import json
import math
import sys

import bmesh
from mathutils import Vector

WALL = 7.0  # end-diastolic wall thickness, px (assumed, not traced)
SEG = 64


def loft(shape, r_ed, outer):
    p0 = Vector((shape["p0"][0], 0.0, shape["p0"][1]))
    a = Vector((shape["a"][0], 0.0, shape["a"][1]))
    n = Vector((a.z, 0.0, -a.x))
    if n.x < 0:
        n = -n
    y = Vector((0.0, 1.0, 0.0))
    bm = bmesh.new()
    rings = []
    count = len(shape["r"])
    for i, (r, c, red) in enumerate(zip(shape["r"], shape["c"], r_ed)):
        if outer:  # same wall cross-section area as at end-diastole, so it thickens in systole
            r = math.sqrt(r * r + (red + WALL) ** 2 - red * red)
        centre = p0 + a * (shape["L"] * i / (count - 1)) + n * c
        rings.append(
            [bm.verts.new(centre + (n * math.cos(t) + y * math.sin(t)) * r)
             for t in (2 * math.pi * k / SEG for k in range(SEG))]
        )
    for lo, hi in zip(rings, rings[1:]):
        for k in range(SEG):
            bm.faces.new((lo[k], lo[(k + 1) % SEG], hi[(k + 1) % SEG], hi[k]))
    apex = bm.verts.new(p0 + n * shape["c"][0] - a * (WALL * 0.8 if outer else 0.0))
    for k in range(SEG):
        bm.faces.new((apex, rings[0][(k + 1) % SEG], rings[0][k]))
    bm.faces.new(rings[-1])
    base = p0 + a * shape["L"] + n * shape["c"][-1]
    return bm, base, a, n


def cut(shape, r_ed, tilt_deg, outer):
    bm, base, a, n = loft(shape, r_ed, outer)
    y = Vector((0.0, 1.0, 0.0))
    t = math.radians(tilt_deg)
    normal = y * math.cos(t) + a * math.sin(t)
    e2 = a * math.cos(t) - y * math.sin(t)  # in-plane direction that replaces the long axis
    res = bmesh.ops.bisect_plane(
        bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=base, plane_no=normal
    )
    pts = []
    for v in res["geom_cut"]:
        if isinstance(v, bmesh.types.BMVert):
            q = v.co - base
            img = base + n * q.dot(n) + a * q.dot(e2)
            pts.append((img.x, img.z))
    bm.free()
    cx = sum(p[0] for p in pts) / len(pts)
    cz = sum(p[1] for p in pts) / len(pts)
    pts.sort(key=lambda p: math.atan2(p[1] - cz, p[0] - cx))
    return pts


src, dst = sys.argv[sys.argv.index("--") + 1:]
out = {}
for case in json.load(open(src)):
    r_ed = case["phases"][0]["r"]
    out[case["id"]] = [
        {"inner": cut(s, r_ed, case["tilt"], False), "outer": cut(s, r_ed, case["tilt"], True)}
        for s in case["phases"]
    ]
json.dump(out, open(dst, "w"))
