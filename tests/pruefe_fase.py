"""Prüft die Fase an der runden Tasche (Demo_Fasentasche): gleichmäßige Tiefe in beiden Achsvarianten,
Kollision mit dem Bund bei Ø12, keine bei Ø5, Programmkopf/-ende."""
import numpy as np
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import s3d_core as c

m = c.parse_s3d(os.path.join(os.path.dirname(HERE), "demo", "Demo_Fasentasche.s3d"))
wcs = c.WCS()
wcs.set_lathe(m)
wall = next(i for i, f in enumerate(m.faces) if isinstance(f.surf, c.RevSurf) and f.surf.kind == "CYLINDER"
            and abs(f.surf.d @ c.main_axis(m)[1]) < 0.2)
su = c.pocket_chamfer_setup(m, wall)
fehler = []
for axes in ("yz", "cz"):
    p = c.pocket_chamfer_path(su, 0.2, 5.0, 0.5, 90.0, mode=axes)
    print(f"{axes}: Fasentiefe {p['depth'].min():.4f} … {p['depth'].max():.4f}  Kippung {p['tilt']:.1f}°")
    if abs(p["depth"].min() - 0.2) > 0.005 or abs(p["depth"].max() - 0.2) > 0.005:
        fehler.append(f"{axes}: Fase ungleich")
    txt, inf = c.pocket_chamfer_eia(m, wcs, su, p)
    if not txt.rstrip().endswith("M99") or "G00 X" not in txt:
        fehler.append(f"{axes}: Programm")
for D, soll in ((12.0, False), (5.0, True)):
    p, col = c.pocket_chamfer_best(m, su, 0.2, D, 0.5, 90.0)
    ok = col["clearance"] >= 0
    print(f"Ø{D:g}: Luft {col['clearance']:.3f}")
    if ok != soll:
        fehler.append(f"Ø{D:g}: Kollision falsch erkannt")
# Sicherheitsabstand zum Grund und sichtbare Fase
for axes in ("yz", "cz"):
    p, col = c.pocket_chamfer_best(m, su, 0.2, 5.0, 0.5, 90.0, axes=axes, floor_clear=0.5)
    band, tw = c.pocket_chamfer_band(su, p)
    print(f"{axes}: Spitze–Grund {p['floor_gap']:.3f}  Fasenbreite oben {tw.min():.3f} … {tw.max():.3f}")
    if p["floor_gap"] < 0.5 - 1e-6:
        fehler.append(f"{axes}: Spitze näher als 0,5 am Grund")
    if not (0.1 < tw.min() <= tw.max() < 0.4):
        fehler.append(f"{axes}: Fasenbreite oben unplausibel")
flach = dict(su)
flach["floor"] = su["h_min"] - 0.5
try:
    c.pocket_chamfer_path(flach, 0.2, 8.0, 0.5, 90.0, floor_clear=0.5)
    fehler.append("flache Tasche nicht gemeldet")
except ValueError:
    print("flache Tasche: Meldung kommt")
# Langloch / Längsnut (Demo_Welle): ganze Kontur, gleichmäßige Tiefe
mw = c.parse_s3d(os.path.join(os.path.dirname(HERE), "demo", "Demo_Welle.s3d"))
ww = c.WCS()
ww.set_lathe(mw)
mo_, md_ = c.main_axis(mw)
cylw = [i for i, f in enumerate(mw.faces) if isinstance(f.surf, c.RevSurf) and f.surf.kind == "CYLINDER"
        and abs(f.surf.d @ md_) < 0.2 and abs(f.surf.radius - 6.0) < 1e-6]
sw = c.pocket_chamfer_setup(mw, cylw[0])
print(f"Nut: {sw['kind']} {sw['size_uv'][0]:.3f} x {sw['size_uv'][1]:.3f}  engster Bogen R{sw['rmin']:.3f}")
if sw["kind"] != "kontur" or abs(sw["size_uv"][0] - 28) > 0.01 or abs(sw["size_uv"][1] - 12) > 0.01:
    fehler.append("Nutkontur falsch erkannt")
for axes in ("yz", "cz"):
    p, col = c.pocket_chamfer_best(mw, sw, 0.2, 12.0, 0.5, 90.0, axes=axes)
    q = p["points"] - sw["c0"]
    span_u = (q @ sw["u"]).max() - (q @ sw["u"]).min()
    print(f"Nut {axes}: Tiefe {p['depth'].min():.4f} … {p['depth'].max():.4f}  Bahnlänge in Achsrichtung {span_u:.2f}"
          f"  Luft {col['clearance']:.2f}")
    if abs(p["depth"].min() - 0.2) > 0.005 or abs(p["depth"].max() - 0.2) > 0.005:
        fehler.append(f"Nut {axes}: Fase ungleich")
    if span_u < 28 - 2 * p["d_in"] - 0.05:
        fehler.append(f"Nut {axes}: nicht die ganze Kontur")
    if col["clearance"] < 0:
        fehler.append(f"Nut {axes}: falsche Kollision")
# Anfahren: Start in der Taschenmitte, Halbkreis tangential an die Kontur
for name_, mm_, ss_ in (("Tasche", m, su), ("Nut", mw, sw)):
    p, _ = c.pocket_chamfer_best(mm_, ss_, 0.2, 5.0, 0.5, 90.0, axes="yz")
    Pi = p["lead_in"][0]
    q = Pi[0] - ss_["c0"]
    off = np.hypot(q @ ss_["u"] - ss_["cc"][0], q @ ss_["v"] - ss_["cc"][1])
    t_in = (Pi[-1] - Pi[-2]) / np.linalg.norm(Pi[-1] - Pi[-2])
    t_k = (p["points"][1] - p["points"][0]) / np.linalg.norm(p["points"][1] - p["points"][0])
    print(f"{name_}: Start {off:.4f} neben der Mitte, Halbkreis R{p['lead_r']:.3f}, Übergang {np.degrees(np.arccos(np.clip(t_in @ t_k, -1, 1))):.1f}°")
    if off > 1e-3 or np.degrees(np.arccos(np.clip(t_in @ t_k, -1, 1))) > 12:
        fehler.append(f"{name_}: Anfahren nicht aus der Mitte/tangential")
print("Abweichungen:", len(fehler), *fehler)
sys.exit(1 if fehler else 0)
