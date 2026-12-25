"""Automatic SkinTokens skeleton -> anymove rig.json, no hand placing.
python skintokens_to_rig.py AUTO.json TEMPLATE_RIG.json quad|biped OUT_RIG.json
AUTO.json: {"auto_joints": {name: [[x,y,z], parent|null]}} in anymove space (faces -Y, left +X, Z up, ground z=0),
as written by compare_skeleton.py. Bones and limits come from the template; only joint positions change.
If AUTO_pts.npz (mesh points "V") lies next to AUTO.json it is used to decide whether the mesh is asymmetric."""
import json, os, sys, itertools
import numpy as np

ASYM = 0.03          # mirrored-mesh mismatch above this share of the size -> write _L and _R
MID = 0.02           # joints closer than this share of the size to the centre line count as midline


def load_tree(path):
    d = json.load(open(path, encoding="utf-8"))["auto_joints"]
    P = {k: np.array(v[0], float) for k, v in d.items()}
    par = {k: v[1] for k, v in d.items()}
    ch = {k: [] for k in P}
    for k, p in par.items():
        if p:
            ch[p].append(k)
    return P, par, ch


def ancestors(k, par):
    out = []
    while k:
        out.append(k)
        k = par[k]
    return out                                    # k ... root


def subtree(k, ch):
    out = [k]
    for c in ch[k]:
        out += subtree(c, ch)
    return out


def arcs(pts):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(pts), axis=0), axis=1))]


def at_s(pts, s, q):
    """point at arc length q of the polyline"""
    pts = np.array(pts)
    return np.array([np.interp(q, s, pts[:, i]) for i in range(3)])


def fractions(T, names):
    s = arcs([T[n] for n in names])
    return s / s[-1]


def asymmetry(path):
    """95th percentile distance from the mirrored mesh to the mesh, as a share of the size; None without mesh points"""
    f = os.path.splitext(path)[0] + "_pts.npz"
    if not os.path.exists(f):
        return None
    V = np.load(f)["V"]
    size = max(V.max(0) - V.min(0))
    q = V[:: max(1, len(V) // 2000)] * [-1, 1, 1]
    d = np.concatenate([np.sqrt(((q[i:i + 100, None] - V[None]) ** 2).sum(2).min(1)) for i in range(0, len(q), 100)])
    return float(np.percentile(d, 95) / size)


# ---------------------------------------------------------------- limbs
def match_limb(tpl, chain):
    """tpl: template positions root->toe; chain: auto positions attach->leaf. Returns one position per template joint.
    Real auto joints are assigned in order by height relative to the limb root; gaps are filled from the template."""
    K, N = len(tpl), len(chain)
    T = np.array(tpl)
    A = np.array(chain)
    if N < max(3, K - 2):                                   # too few joints: resample by arc length
        s = arcs(A)
        st = arcs(T)
        return [at_s(A, s, f * s[-1]) for f in st / st[-1]], "resampled %d->%d" % (N, K)
    tr, ar = T[:, 2] / T[0, 2], A[:, 2] / max(A[0, 2], 1e-6)
    n = min(K, N)
    best = None
    for ti in itertools.combinations(range(1, K), n - 1):
        for ai in itertools.combinations(range(1, N), n - 1):
            c = sum(abs(tr[i] - ar[j]) for i, j in zip(ti, ai))
            if best is None or c < best[0]:
                best = (c, (0,) + ti, (0,) + ai)
    got = {i: A[j] for i, j in zip(best[1], best[2])}
    keys = sorted(got)
    out = []
    for i in range(K):
        if i in got:
            out.append(got[i])
            continue
        lo = max(k for k in keys if k < i)
        hi = [k for k in keys if k > i]
        if hi:                                              # between two real joints
            h = hi[0]
            s = arcs(T[lo:h + 1])
            out.append(got[lo] + (got[h] - got[lo]) * s[i - lo] / s[-1])
        else:                                               # past the last real joint (usually the toe)
            k = got[lo][2] / T[lo, 2]
            p = got[lo] + (T[i] - T[lo]) * k
            p[2] = max(p[2], 0.0)
            out.append(p)
    miss = K - n
    return out, "%d auto joints -> %d, %s" % (N, K, "%d synthesised" % miss if miss else "all real")


# ---------------------------------------------------------------- quadruped
def quad(P, par, ch, T, size, info):
    cx = float(np.median([p[0] for p in P.values()]))
    root = next(k for k in P if not par[k])
    zref = P[root][2]
    leaves = [k for k in P if not ch[k]]
    low = [k for k in leaves if abs(P[k][0] - cx) > MID * size and P[k][2] < 0.3 * zref]
    # a foot has a partner on the other side at a similar y; a tail resting on the ground does not
    low = [k for k in low if any((P[k][0] - cx) * (P[j][0] - cx) < 0 and abs(P[k][1] - P[j][1]) < 0.2 * size
                                 for j in low)]
    if not low:
        sys.exit("unsupported: no low side chains (no feet found)")
    ymid = (min(P[k][1] for k in low) + max(P[k][1] for k in low)) / 2
    feet = {}
    for end, side in itertools.product("fh", "LR"):
        c = [k for k in low if (P[k][1] < ymid) == (end == "f") and (P[k][0] > cx) == (side == "L")]
        if not c:
            sys.exit("unsupported: foot %s%s not found" % (end, side))
        feet[end + side] = min(c, key=lambda k: P[k][2])
    other = [k for k in leaves if k not in feet.values()]
    # ends of the spine: furthest back / forward, penalised by sideways offset so that wing tips do not win
    tail_leaf = max(other, key=lambda k: P[k][1] - abs(P[k][0] - cx))
    head_leaf = min([k for k in other if P[k][2] > 0.3 * zref] or other, key=lambda k: P[k][1] + abs(P[k][0] - cx))
    a, b = ancestors(tail_leaf, par), ancestors(head_leaf, par)
    lca = next(k for k in a if k in b)
    path = a[:a.index(lca) + 1] + b[:b.index(lca)][::-1]   # tail end ... head end
    S = arcs([P[k] for k in path])

    attach, limbs = {}, {}
    for f, leaf in feet.items():
        up = ancestors(leaf, par)
        i = next(i for i, k in enumerate(up) if k in path)
        chain = up[:i][::-1]
        while len(chain) > 1 and abs(P[chain[0]][0] - cx) <= MID * size:
            chain = chain[1:]
        attach[f], limbs[f] = path.index(up[i]), chain

    def s_at_y(i, y):
        """arc position on the spine path where it crosses y, nearest to path joint i"""
        hits = []
        for j in range(len(path) - 1):
            y0, y1 = P[path[j]][1], P[path[j + 1]][1]
            if min(y0, y1) <= y <= max(y0, y1) and y0 != y1:
                hits.append(S[j] + (y - y0) / (y1 - y0) * (S[j + 1] - S[j]))
        return min(hits, key=lambda s: abs(s - S[i])) if hits else S[i]

    wide = [k for k in leaves if abs(P[k][0] - cx) > 0.2 * size and P[k][2] > zref]
    if wide:
        info.append("WARNING: %d chain ends far out to the sides (wings?) are NOT rigged; "
                    "the result is a plain quadruped" % len(wide))

    ia = {e: max(attach[e + "L"], attach[e + "R"]) for e in "fh"}
    s_hips = s_at_y(min(attach["hL"], attach["hR"]), np.mean([P[limbs["h" + d][0]][1] for d in "LR"]))
    s_chest = s_at_y(ia["f"], np.mean([P[limbs["f" + d][0]][1] for d in "LR"]))
    if not s_hips < s_chest:
        sys.exit("unsupported: chest is not in front of the hips on the spine path")
    head_i = next((i for i in range(ia["f"] + 1, len(path)) if len(ch[path[i]]) >= 2), None)
    if head_i is None:
        s_head = s_chest + 0.75 * (S[-1] - s_chest)
        head_name = "(75% of neck path)"
    else:
        s_head, head_name = S[head_i], path[head_i]
    pts = [P[k] for k in path]
    J = {}
    spine = ["hips"] + sorted(k for k in T if k.startswith("spine")) + ["chest"]
    neck = ["chest"] + sorted(k for k in T if k.startswith("neck")) + ["head"]
    tail = ["hips"] + sorted(k for k in T if k.startswith("tail") and k != "tail_tip") + ["tail_tip"]
    for names, s0, s1 in ((spine, s_hips, s_chest), (neck, s_chest, s_head), (tail, s_hips, 0.0)):
        for n, f in zip(names, fractions(T, names)):
            J[n] = at_s(pts, S, s0 + f * (s1 - s0))
    # nose: the joint beyond the head that lies furthest along the template's head->nose direction
    d = np.array(T["nose"]) - T["head"]
    u = d / np.linalg.norm(d)
    beyond = subtree(path[head_i], ch)[1:] if head_i is not None else [head_leaf]
    nose = max(beyond, key=lambda k: float((P[k] - J["head"]) @ u))
    J["nose"] = P[nose]

    names = {"f": ["scap", "shoulder", "elbow", "wrist", "fpaw", "ftoe"], "h": ["hip", "knee", "hock", "hpaw", "htoe"]}
    for f, chain in limbs.items():
        e, side = f
        tpl = [T[n + "_L"] for n in names[e]]
        pos, how = match_limb(tpl, [P[k] for k in chain])
        for n, p in zip(names[e], pos):
            J[n + "_" + side] = p
        info.append("%s %s: %s (%s)" % ({"f": "front", "h": "hind"}[e], side, " ".join(chain), how))
    info.append("spine path %s .. %s; hips y %.2f, chest y %.2f, head %s, nose %s; tail leaf %s" %
                (path[0], path[-1], J["hips"][1], J["chest"][1], head_name, nose, tail_leaf))
    return J, cx


# ---------------------------------------------------------------- biped (Mixamo names)
BIPED = {"hips": "Hips", "spine1": "Spine", "spine2": "Spine1", "chest": "Spine2", "neck": "Neck", "head": "Head",
         "head_top": "HeadTop_End"}
BIPED_SIDE = {"clav": "Shoulder", "shoulder": "Arm", "elbow": "ForeArm", "wrist": "Hand", "hip": "UpLeg",
              "knee": "Leg", "ankle": "Foot", "ball": "ToeBase", "toetip": "Toe_End"}


def biped(P, par, ch, T, size, info):
    name = {k.split(":")[-1]: k for k in P}
    if "Hips" not in name:
        sys.exit("unsupported: biped needs Mixamo joint names (no 'Hips')")
    J, made = {}, []

    def get(mix):
        return P[name[mix]] if mix in name else None

    def fill(key, p, prev, tkey, tprev):
        if p is None:                                        # missing joint: template offset from its parent
            p = J[prev] + (np.array(T[tkey]) - T[tprev]) * (J["hips"][2] / T["hips"][2])
            made.append(key)
        J[key] = p

    prev = None
    for k, mix in BIPED.items():
        if prev is None:
            J[k] = get(mix)
        else:
            fill(k, get(mix), prev, k, prev)
        prev = k
    for side, word in (("L", "Left"), ("R", "Right")):
        for chain, first in ((["clav", "shoulder", "elbow", "wrist"], "chest"),
                             (["hip", "knee", "ankle", "ball", "toetip"], "hips")):
            prev, tprev = first, first
            for n in chain:
                fill(n + "_" + side, get(word + BIPED_SIDE[n]), prev, n + "_L", tprev)
                prev, tprev = n + "_" + side, n + "_L"
        # hand tip: end of the middle finger, else the finger joint furthest from the wrist
        hand = name.get(word + "Hand")
        tips = subtree(hand, ch)[1:] if hand else []
        mid = [k for k in tips if "Middle" in k]
        if tips:
            J["handtip_" + side] = P[max(mid or tips, key=lambda k: np.linalg.norm(P[k] - P[hand]))]
        else:
            fill("handtip_" + side, None, "wrist_" + side, "handtip_L", "wrist_L")
    # x of the two sides must really be on their side
    if J["hip_L"][0] < J["hip_R"][0]:
        sys.exit("unsupported: Left joints are on -X, creature faces the wrong way")
    info.append("Mixamo names; synthesised: %s" % (", ".join(made) or "none"))
    return J, float(np.mean([J["hips"][0], J["chest"][0]]))


# ----------------------------------------------------------------
def convert(auto, template, kind, out):
    P, par, ch = load_tree(auto)
    rig = json.load(open(template, encoding="utf-8"))
    T = {k: np.array(v, float) for k, v in rig["joints"].items()}
    V = np.array(list(P.values()))
    size = float(max(V.max(0) - V.min(0)))
    info = []
    J, cx = {"quad": quad, "biped": biped}[kind](P, par, ch, T, size, info)

    asym = asymmetry(auto)
    sided = sorted({k[:-2] for k in J if k.endswith("_L")})
    if asym is None:                                         # no mesh: judge from the skeleton itself
        d = [np.linalg.norm((J[k + "_L"] - [cx, 0, 0]) - (J[k + "_R"] - [cx, 0, 0]) * [-1, 1, 1]) for k in sided]
        asym = float(np.median(d) / size)
        how = "skeleton"
    else:
        how = "mesh"
    two = asym > ASYM
    info.append("asymmetry %.1f%% of size (%s) -> %s" % (asym * 100, how, "_L and _R" if two else "averaged _L only"))

    order = list(rig["joints"])
    res = {}
    missing = [k for k in order if k not in J]
    if missing:
        sys.exit("unsupported: template joints without a rule: %s" % missing)
    for k in order:
        if k.endswith("_R"):
            continue
        p = J[k].copy()
        if k.endswith("_L"):
            q = J[k[:-2] + "_R"]
            if two:
                res[k] = p
                res[k[:-2] + "_R"] = q
            else:                                            # mirror about the creature's own centre line
                res[k] = np.array([(p[0] - q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2])
        else:
            if not two:
                p[0] = 0.0
            res[k] = p
    rig["joints"] = {k: [round(float(c), 4) for c in v] for k, v in res.items()}
    rig["note"] = "Made by tools/skintokens_to_rig.py from %s and template %s." % (
        os.path.basename(auto), os.path.basename(os.path.dirname(os.path.abspath(template))))
    json.dump(rig, open(out, "w", encoding="utf-8"), indent=1)
    return info


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[3] not in ("quad", "biped"):
        sys.exit(__doc__)
    for line in convert(*sys.argv[1:]):
        print(line)
