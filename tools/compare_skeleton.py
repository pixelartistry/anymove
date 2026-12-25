"""How close is an auto-rig's skeleton to our hand-corrected one, in the same metres?
blender -b --factory-startup -P compare_skeleton.py -- AUTORIG.glb ASSET_DIR OUT_PREFIX
Applies the creature's prep (turn, scale, ground) to the auto-rig, matches every joint of rig.json to the nearest
auto-rig joint, and writes OUT_PREFIX.json plus side/front pictures: blue = ours, orange = auto-rig, red line = distance."""
import bpy, sys, json, math, numpy as np
from mathutils import Matrix, Vector
src, adir, out = sys.argv[sys.argv.index("--") + 1:][:3]
cfg = json.load(open(f"{adir}/creature.json", encoding="utf-8")); rig = json.load(open(f"{adir}/rig.json")); p = cfg["prep"]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE"); ms = [o for o in bpy.data.objects if o.type == "MESH" and o.vertex_groups]
R = np.array(Matrix.Rotation(math.radians(p.get("rotz_deg", 0)), 3, "Z"))
V = np.concatenate([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in ms]) @ R.T
lo, hi = V.min(0), V.max(0); ax = "xyz".index(p.get("axis", "y")); s = p["length_m"] / (hi[ax] - lo[ax])
off = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]]); f = lambda q: (np.array(q) @ R.T + off) * s
V = f(V @ R) if False else (V + off) * s
B = {b.name: (f(arm.matrix_world @ b.head_local), b.parent.name if b.parent else None, len(b.children)) for b in arm.data.bones}
A = np.array([b[0] for b in B.values()]); an = list(B)
J = {k: np.array(v, float) for k, v in rig["joints"].items()}
for k in list(J):
    if k.endswith("_L") and k[:-2] + "_R" not in J: J[k[:-2] + "_R"] = J[k] * [-1, 1, 1]
size = max(V.max(0) - V.min(0)); rows = {}
for k, q in J.items():
    d = np.linalg.norm(A - q, axis=1); i = int(d.argmin()); rows[k] = {"auto": an[i], "cm": round(float(d[i]) * 100, 1), "pct_of_size": round(float(d[i] / size * 100), 1)}
used = [r["auto"] for r in rows.values()]
w = [sum(1 for g in v.groups if g.weight > 1e-3) for o in ms for v in o.data.vertices]
res = {"bones": len(B), "ours_joints": len(J), "median_cm": float(np.median([r["cm"] for r in rows.values()])), "within_5pct": sum(r["pct_of_size"] <= 5 for r in rows.values()),
       "distinct_auto_joints_used": len(set(used)), "unweighted_verts": int(sum(x == 0 for x in w)), "size_m": round(float(size), 2),
       "auto_joints": {n: [np.round(b[0], 3).tolist(), b[1]] for n, b in B.items()}, "match": rows}
json.dump(res, open(out + ".json", "w"), indent=1)
np.savez(out + "_pts.npz", V=V[:: max(1, len(V) // 30000)], A=A, par=np.array([an.index(b[1]) if b[1] else -1 for b in B.values()]),
         J=np.array(list(J.values())), near=np.array([an.index(r["auto"]) for r in rows.values()]))
print("COMPARE", adir.split("/")[-1], {k: v for k, v in res.items() if k not in ("auto_joints", "match")})
