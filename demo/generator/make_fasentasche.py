"""Erzeugt das neutrale Demo-Bauteil „Demo-Fasentasche“ im .s3d-Format (frei erfunden, keine echten Daten).
Welle Ø40 mit runder Tasche Ø16 × 4 tief auf dem Mantel, 1 mm neben einem Bund Ø60 – zum Testen der
Fase an runden Taschen (X/Y/Z-Bahn) und der Kollisionsprüfung des Kegelfräsers am Bund.
Aufruf: python make_fasentasche.py <ziel.s3d>   (benötigt: numpy, manifold3d)"""
import math, sys
import numpy as np
import manifold3d as mf

OUT = sys.argv[1]
X = np.array([1.0, 0, 0])
R1, R2, A_SH, L_ALL, CH = 20.0, 30.0, 45.0, 70.0, 1.0
PK_A, PK_R, PK_FLOOR = 36.0, 8.0, 16.0       # Taschenmitte (Achse), Radius, Grund (Abstand zur Achse)
prof = [(0.0, 0.0), (0.0, R1 - CH), (CH, R1), (A_SH, R1), (A_SH, R2), (L_ALL - CH, R2), (L_ALL, R2 - CH), (L_ALL, 0.0)]
body = mf.Manifold.revolve(mf.CrossSection([[(r, a) for a, r in prof]]), 256).rotate((0, 90, 0))
pocket = mf.Manifold.cylinder(30.0, PK_R, PK_R, 192).translate((PK_A, 0.0, PK_FLOOR))
body = body - pocket
mesh = body.to_mesh()
V = np.asarray(mesh.vert_properties)[:, :3].astype(float)
Tr = np.asarray(mesh.tri_verts).astype(int)
P = V[Tr]
print("Dreiecke", len(Tr))

faces = []
def add(**k):
    faces.append(k); return k
GREY, ORANGE, BLUE = (102, 102, 102), (230, 120, 20), (70, 120, 200)
F_front = add(kind="PLANE", x0=0.0, rlo=0.0, rhi=R1 - CH, col=GREY)
F_ch1 = add(kind="CONE", pA=np.array([0.0, R1 - CH]), pB=np.array([CH, R1]), conc="0", col=ORANGE)
F_c20 = add(kind="CYL", R=R1, alo=CH, ahi=A_SH, conc="0", col=GREY)
F_sh = add(kind="PLANE", x0=A_SH, rlo=R1, rhi=R2, col=GREY)
F_c30 = add(kind="CYL", R=R2, alo=A_SH, ahi=L_ALL - CH, conc="0", col=GREY)
F_ch2 = add(kind="CONE", pA=np.array([L_ALL - CH, R2]), pB=np.array([L_ALL, R2 - CH]), conc="0", col=ORANGE)
F_back = add(kind="PLANE", x0=L_ALL, rlo=0.0, rhi=R2 - CH, col=GREY)
F_pw = add(kind="LCYL", o=np.array([PK_A, 0, 0.0]), d=np.array([0, 0, 1.0]), R=PK_R, tlo=PK_FLOOR, thi=R1 + 0.01, col=BLUE, conc="1")
F_pf = add(kind="ZPLANE", z0=PK_FLOOR, c=np.array([PK_A, 0.0]), R=PK_R, col=BLUE)

def rev(P):
    return P[..., 0], np.hypot(P[..., 1], P[..., 2])

def residual(f, P):
    a, r = rev(P)
    k = f["kind"]; eps = 1e-3
    if k == "PLANE":
        if (r.min() < f["rlo"] - eps) or (r.max() > f["rhi"] + eps): return np.inf
        return np.abs(a - f["x0"]).max()
    if k == "CYL":
        if a.min() < f["alo"] - eps or a.max() > f["ahi"] + eps: return np.inf
        return np.abs(r - f["R"]).max()
    if k == "CONE":
        pA, pB = f["pA"], f["pB"]; t = (pB - pA) / np.linalg.norm(pB - pA); n = np.array([-t[1], t[0]])
        s = (a - pA[0]) * t[0] + (r - pA[1]) * t[1]
        if s.min() < -eps or s.max() > np.linalg.norm(pB - pA) + eps: return np.inf
        return np.abs((a - pA[0]) * n[0] + (r - pA[1]) * n[1]).max()
    if k == "LCYL":
        q = P - f["o"]; t = q @ f["d"]
        if t.min() < f["tlo"] - eps or t.max() > f["thi"] + eps: return np.inf
        return np.abs(np.linalg.norm(q - np.outer(t, f["d"]), axis=1) - f["R"]).max()
    if k == "ZPLANE":
        if np.hypot(P[:, 0] - f["c"][0], P[:, 1] - f["c"][1]).max() > f["R"] + eps: return np.inf
        return np.abs(P[:, 2] - f["z0"]).max()

assign = np.full(len(P), -1); best = np.full(len(P), np.inf)
for fi, f in enumerate(faces):
    res = np.array([residual(f, p) for p in P])
    better = res < best
    assign[better] = fi; best[better] = res[better]
bad = best > 0.02
print("nicht zugeordnet:", bad.sum(), "max Rest", best[~bad].max())
assert bad.sum() == 0, (bad.sum(), P[bad][:5])
for fi, f in enumerate(faces):
    assert (assign == fi).any(), ("Fläche ohne Dreiecke", fi, f["kind"])

edges = []
def circle_edge(center, normal, R):
    center = np.array(center, float); normal = np.array(normal, float)
    perp = np.array([0, 0, 1.0]) if abs(normal[2]) < 0.9 else np.array([0, 1.0, 0])
    perp = perp - (perp @ normal) * normal; perp /= np.linalg.norm(perp)
    e = dict(id=f"Edge-{len(edges)+1}", type="CIRCLE", length=2 * math.pi * R, radius=R, start=center + R * perp,
             tan=np.cross(normal, perp), center=center, normal=normal)
    edges.append(e); return e
def link(e, *fs):
    for f in fs:
        f.setdefault("edges", []).append(e["id"])
def fidx(f):
    return next(i for i, g in enumerate(faces) if g is f)
circle_pairs = set()
for (a, r), fa, fb in [((0.0, R1 - CH), F_front, F_ch1), ((CH, R1), F_ch1, F_c20), ((A_SH, R1), F_c20, F_sh),
                      ((A_SH, R2), F_sh, F_c30), ((L_ALL - CH, R2), F_c30, F_ch2), ((L_ALL, R2 - CH), F_ch2, F_back)]:
    link(circle_edge((a, 0, 0), X, r), fa, fb)
    circle_pairs.add(frozenset((fidx(fa), fidx(fb))))
circle_pairs.add(frozenset((fidx(F_pw), fidx(F_pf))))
# alle übrigen Flächengrenzen (Nut, Schlüsselfläche, Bohrungen) als Freiform-Kanten aus dem Netz
E = np.sort(np.stack([Tr[:, [0, 1]], Tr[:, [1, 2]], Tr[:, [2, 0]]], axis=1).reshape(-1, 2), axis=1)
ef = np.repeat(assign, 3)
key = E[:, 0] * len(V) + E[:, 1]
order = np.argsort(key)
ks, fs_ = key[order], ef[order]
pairs = {}
for i in range(len(ks) - 1):
    if ks[i] == ks[i + 1] and fs_[i] != fs_[i + 1]:
        pr = frozenset((int(fs_[i]), int(fs_[i + 1])))
        if pr in circle_pairs:
            continue
        a_, b_ = int(ks[i] // len(V)), int(ks[i] % len(V))
        pairs.setdefault(pr, []).append((a_, b_))
for pr, segs in pairs.items():
    adj = {}
    for a_, b_ in segs:
        adj.setdefault(a_, []).append(b_); adj.setdefault(b_, []).append(a_)
    seen = set()
    for v0 in adj:
        if v0 in seen:
            continue
        comp, st = [], [v0]; seen.add(v0)
        while st:
            v = st.pop(); comp.append(v)
            for w in adj[v]:
                if w not in seen:
                    seen.add(w); st.append(w)
        L = sum(np.linalg.norm(V[a_] - V[b_]) for a_, b_ in segs if a_ in set(comp))
        e = dict(id=f"Edge-{len(edges)+1}", type="FREEFORM", length=L, start=V[comp[0]], tan=X)
        edges.append(e)
        for fi in pr:
            faces[fi].setdefault("edges", []).append(e["id"])

# Kreiskante Taschengrund
link(circle_edge((PK_A, 0, PK_FLOOR), (0, 0, 1.0), PK_R), F_pw, F_pf)
# ---------------- IDs, Achsen, Features ----------------
for i, f in enumerate(faces):
    f["id"] = f"Face-{i+1}"
axes = [("Axis-1", (0, 0, 0), (1, 0, 0)), ("Axis-2", (PK_A, 0, 0), (0, 0, 1))]
for f in faces:
    f.setdefault("axis", "Axis-1" if f["kind"] in ("CYL", "CONE") else "")
F_pw["axis"] = "Axis-2"
features = [dict(id="Feature-1", name="Drehkontur", type="REVOLVE", params={}),
            dict(id="Feature-2", name="Runde Tasche Ø16 x 4", type="POCKET", params={})]
for f in (F_pw, F_pf):
    f["feat"] = "Feature-2"
for f in faces:
    if not f.get("feat"):
        f["feat"] = "Feature-1"

def v3(p): return "(" + ", ".join(f"{x:.6g}" for x in p) + ")"
def tri_text(Tri):
    return ", ".join(" ".join(f"{x:.6f}".rstrip("0").rstrip(".") for x in p) for p in Tri.reshape(-1, 3))
area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
vol = abs(np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])).sum() / 6)
lo, hi = V.min(0), V.max(0)
L = []; w = L.append
w('<?xml version="1.0" encoding="utf-8"?>')
w('<!-- Demo-Fasentasche für 3D Viewer – frei erfunden, frei verwendbar, keine echten Konstruktionsdaten -->')
w('<classmate-cad version="2.0">')
w('  <identifier>DEMO-FASENTASCHE-001</identifier>\n  <system>3D Viewer Demo</system>\n  <date>2026.11.17 12:00:00</date>')
w('  <configurations><configuration><type>geometry</type><identifier>demo</identifier><views><view>'
  '<name>CLASSMATE</name><type>CLASSMATE</type>'
  '<transform>[(1.0,0.0,0.0,0.0);(0.0,-0.889,-0.458,0.0);(0.0,0.458,-0.889,0.0);(0.0,0.0,0.0,1.0)]</transform>'
  '</view></views></configuration></configurations>')
w('  <models>\n    <model>\n      <id>Model-1</id>\n      <type>part</type>\n      <name>Demo-Fasentasche</name>\n      <units>mm</units>')
w(f'      <length>{hi[0]-lo[0]:.4f}</length>\n      <width>{hi[1]-lo[1]:.4f}</width>\n      <height>{hi[2]-lo[2]:.4f}</height>')
w(f'      <area>{area.sum():.3f}</area>\n      <volume>{vol:.3f}</volume>\n      <mass>{vol*7.85e-6:.4f}</mass>')
w(f'      <center>{v3((lo+hi)/2)}</center>\n      <main-axis>Axis-1</main-axis>')
w('      <parameters>')
for n, v in [("DB_PART_NAME", "Demo-Fasentasche"), ("Material", "C45 (1.0503)"),
             ("Beschreibung", "Demo-Fasentasche: runde Tasche Ø16 auf dem Mantel neben einem Bund"), ("Ersteller", "3D Viewer")]:
    w(f'        <parameter><type>ATTR-STRING</type><name>{n}</name><value>{v}</value></parameter>')
w('      </parameters>\n      <directions>')
for aid, o, d_ in axes:
    w(f'        <axis><id>{aid}</id><origin>{v3(o)}</origin><direction>{v3(d_)}</direction></axis>')
w('      </directions>\n      <features>')
for ft in features:
    w(f'        <feature><id>{ft["id"]}</id><name>{ft["name"]}</name><feature-type>{ft["type"]}</feature-type><parameters>')
    for k, v in ft["params"].items():
        w(f'          <feature-parameter><type>FEATURE</type><name>{k}</name><value>{v}</value></feature-parameter>')
    w('        </parameters></feature>')
w('      </features>\n      <edges>')
for e in edges:
    w(f'        <edge><id>{e["id"]}</id><edge-type>{e["type"]}</edge-type><length>{e["length"]:.6f}</length>')
    if e["type"] == "CIRCLE":
        w(f'          <radius1>{e["radius"]:.6g}</radius1>')
    w(f'          <start>{v3(e["start"])}</start><start-tangent>{v3(e["tan"])}</start-tangent>'
      f'<end>{v3(e["start"])}</end><end-tangent>{v3(e["tan"])}</end-tangent>')
    if e["type"] == "CIRCLE":
        w(f'          <center>{v3(e["center"])}</center><normal>{v3(e["normal"])}</normal>')
    w('        </edge>')
w('      </edges>\n      <faces>')
TYPE = {"ZPLANE": "PLANE", "PLANE": "PLANE", "PLANE_N": "PLANE", "CYL": "CYLINDER", "CONE": "CONE", "TORUS": "TORUS",
        "HCYL": "CYLINDER", "HCONE": "CONE", "LCYL": "CYLINDER", "SPH": "SPHERE"}
for fi, f in enumerate(faces):
    tri = P[assign == fi]
    w(f'        <face><id>{f["id"]}</id><face-type>{TYPE[f["kind"]]}</face-type>')
    if f["kind"] == "CYL":
        w(f'          <start-position>{f["alo"]:.6g}</start-position><end-position>{f["ahi"]:.6g}</end-position>'
          f'<radius1>{f["R"]:.6g}</radius1><radius2>{f["R"]:.6g}</radius2><length>{f["ahi"]-f["alo"]:.6g}</length>')
    if f["kind"] in ("HCYL", "LCYL"):
        w(f'          <radius1>{f["R"]:.6g}</radius1><radius2>{f["R"]:.6g}</radius2>')
    if f["kind"] == "LCYL":
        w(f'          <radius1>{f["R"]:.6g}</radius1><radius2>{f["R"]:.6g}</radius2>')
    if f["kind"] == "CONE":
        pA, pB = f["pA"], f["pB"]
        ang = math.degrees(math.atan2(abs(pB[1] - pA[1]), abs(pB[0] - pA[0])))
        w(f'          <start-position>{pA[0]:.6g}</start-position><end-position>{pB[0]:.6g}</end-position>'
          f'<radius1>{pA[1]:.6g}</radius1><radius2>{pB[1]:.6g}</radius2><angle>{ang:.6g}</angle>')
    if f["kind"] == "HCONE":
        w(f'          <radius1>{f["R"]:.6g}</radius1><radius2>0</radius2><angle>59</angle>')
    if f["kind"] == "SPH":
        w(f'          <radius1>{f["r"]:.6g}</radius1><radius2>{f["r"]:.6g}</radius2>')
    if f["kind"] == "TORUS":
        w(f'          <radius1>{f["c"][1]+f["r"]:.6g}</radius1><radius2>{f["c"][1]-f["r"]:.6g}</radius2>')
    fa = 180 if "side" in f else 360
    w(f'          <face-angle>{fa}</face-angle><area>{area[assign == fi].sum():.4f}</area><concavity>{f.get("conc","0")}</concavity>')
    if f["axis"]:
        w(f'          <face-axis>{f["axis"]}</face-axis>')
    w(f'          <face-feature>{f["feat"]}</face-feature>')
    w(f"          <face-tesselation count='{len(tri)}'><triangles>{tri_text(tri)}</triangles></face-tesselation>")
    c = f["col"]
    w(f'          <parameters><face-parameter><type>CLASSMATE</type><name>DIFFUSECOLOR</name><value>{c[0]};{c[1]};{c[2]}</value></face-parameter></parameters>')
    w('          <contours><contour><external>1</external>')
    for eid in f.get("edges", []):
        w(f'            <contour-item><reverse>0</reverse><edge-ref>{eid}</edge-ref></contour-item>')
    w('          </contour></contours>\n        </face>')
w('      </faces>\n    </model>\n  </models>\n</classmate-cad>')
open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("geschrieben", OUT, len(faces), "Flächen", len(edges), "Kanten", len(features), "Features")
