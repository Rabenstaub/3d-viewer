# -*- coding: utf-8 -*-
"""Mehrsprachigkeit für den 3D Viewer.

Prinzip: Das Programm ist auf Deutsch geschrieben. Beim Start wird eine Sprache geladen und an den Stellen, an denen
Qt Text anzeigt (Knöpfe, Beschriftungen, Tooltips, Menüs, Tabellen, Meldungen …), automatisch übersetzt.
Die Sprachdateien liegen als JSON im Ordner „sprachen“ (mitgeliefert) und – vom Benutzer geändert oder neu angelegt –
im Benutzerordner (%APPDATA%\\3D Viewer\\sprachen). Aufbau:
    {"_meta": {"name": "English", "flag": "us"},
     "texts": {"Öffnen": "Open", "Fläche {0} gewählt": "Face {0} selected", ...}}
Schlüssel = deutscher Originaltext. {0}, {1} … stehen für Zahlen/Namen, die das Programm einsetzt – sie müssen in der
Übersetzung erhalten bleiben (Reihenfolge darf sich ändern). Leere Übersetzung = deutscher Text bleibt stehen.
"""
import json
import os
import re
import sys

from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import Qt

STANDARD = [("de", "Deutsch", "de"), ("en", "English", "us"), ("it", "Italiano", "it"),
            ("pt", "Português", "br"), ("zh", "中文", "cn"), ("hi", "हिन्दी", "in")]
ORIG_ROLE = Qt.ItemDataRole.UserRole + 500        # ComboBox: deutscher Originaltext je Eintrag

LANG = "de"
_texts = {}            # exakte Übersetzungen
_templates = []        # (regex, Übersetzung, längstes festes Stück)
_cache = {}
_missing = set()
_log_missing = bool(os.environ.get("S3D_I18N_LOG"))
_installed = False


# ------------------------------------------------------------------ Dateien
def _base_dir():
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def bundled_dir():
    return os.path.join(_base_dir(), "sprachen")


def user_dir():
    base = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.StandardLocation.GenericDataLocation)
    d = os.path.join(base or os.path.expanduser("~"), "3D Viewer", "sprachen")
    return d


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def load_language(code):
    """Mitgelieferte Datei + Änderungen des Benutzers (haben Vorrang)."""
    meta, texts = {}, {}
    for d in (bundled_dir(), user_dir()):
        data = _read(os.path.join(d, f"{code}.json"))
        meta.update(data.get("_meta", {}))
        texts.update({k: v for k, v in data.get("texts", {}).items() if isinstance(v, str) and v.strip()})
    return meta, texts


def catalog():
    """Alle deutschen Texte (Schlüssel) in der Reihenfolge der Quelldatei de.json."""
    data = _read(os.path.join(bundled_dir(), "de.json"))
    keys = list(data.get("texts", {}).keys())
    extra = _read(os.path.join(user_dir(), "de.json")).get("texts", {})
    keys += [k for k in extra if k not in data.get("texts", {})]
    return keys


def languages():
    """[(code, name, flag)] – Standardsprachen plus alle weiteren Dateien."""
    out = {c: (c, n, f) for c, n, f in STANDARD}
    for d in (bundled_dir(), user_dir()):
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".json"):
                code = fn[:-5]
                meta = _read(os.path.join(d, fn)).get("_meta", {})
                old = out.get(code, (code, code, ""))
                out[code] = (code, meta.get("name", old[1]), meta.get("flag", old[2]))
    order = [c for c, _, _ in STANDARD]
    return [out[c] for c in order if c in out] + [v for c, v in out.items() if c not in order]


def save_user_language(code, meta, texts):
    os.makedirs(user_dir(), exist_ok=True)
    path = os.path.join(user_dir(), f"{code}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"_meta": meta, "texts": texts}, f, ensure_ascii=False, indent=1)
    return path


# ------------------------------------------------------------------ Übersetzen
_PH = re.compile(r"\{(\d+)\}")


def _compile(key, val):
    parts = _PH.split(key)
    rx, fixed = "", []
    for i, p in enumerate(parts):
        if i % 2 == 0:
            rx += re.escape(p)
            if p.strip():
                fixed.append(p)
        else:
            rx += r"(.*?)"
    if not fixed:
        return None
    longest = max(fixed, key=len)
    return re.compile("^" + rx + "$", re.S), val, longest, [int(x) for x in parts[1::2]]


def set_language(code):
    global LANG
    LANG = code or "de"
    _texts.clear()
    _templates.clear()
    _cache.clear()
    if LANG == "de":
        return
    _, texts = load_language(LANG)
    for k, v in texts.items():
        if _PH.search(k):
            c = _compile(k, v)
            if c:
                _templates.append(c)
        else:
            _texts[k] = v
    _templates.sort(key=lambda t: -len(t[2]))


_SPLIT = re.compile(r"(<br\s*/?>|\n|\s{3,}|\s·\s|\s–\s|:\s+|</p>\s*<p[^>]*>|</li>\s*<li[^>]*>|</?b>|</?i>)")


def _one(s):
    if s in _texts:
        return _texts[s]
    st = s.strip()
    if st != s and st in _texts:
        i = s.index(st)
        return s[:i] + _texts[st] + s[i + len(st):]
    for rx, val, longest, idx in _templates:
        if longest in s:
            m = rx.match(s)
            if m:
                groups = [tr(g) if re.search(r"[A-Za-zÄÖÜäöü]{3}", g) else g for g in m.groups()]
                try:
                    return _PH.sub(lambda mm: groups[idx.index(int(mm.group(1)))]
                                   if int(mm.group(1)) in idx else mm.group(0), val)
                except Exception:
                    return s
    return None


def tr(s):
    """Text in die eingestellte Sprache übersetzen (unbekannte Texte bleiben unverändert)."""
    if LANG == "de" or not isinstance(s, str) or not s:
        return s
    r = _cache.get(s)
    if r is not None:
        return r
    if not re.search(r"[A-Za-zÄÖÜäöüß]{2}", s) or len(s) > 20000:
        _cache[s] = s
        return s
    out = _one(s)
    if out is None and _SPLIT.search(s):
        pieces = _SPLIT.split(s)
        res = [p if i % 2 else (_one(p) if p.strip() else None) for i, p in enumerate(pieces)]
        if any(r_ is not None for i, r_ in enumerate(res) if i % 2 == 0):
            out = "".join((pieces[i] if res[i] is None else res[i]) if i % 2 == 0 else pieces[i]
                          for i in range(len(pieces)))
    if out is not None:
        out = _keys(out)
    elif "[" in s:
        k = _keys(s)
        out = k if k != s else None
    if out is None:
        out = s
        if _log_missing and re.search(r"[a-zäöüß]{3}", s):
            _missing.add(s)
    if len(_cache) > 50000:
        _cache.clear()
    _cache[s] = out
    return out


KEYS = {"Strg": "Ctrl", "Umschalt": "Shift", "Leertaste": "Space", "Entf": "Del", "Rücktaste": "Backspace",
        "Einfg": "Ins", "Bild↑": "PgUp", "Bild↓": "PgDown", "Pos1": "Home", "Ende": "End", "Druck": "Print"}
_KEYRX = re.compile(r"\[([^\]]{1,40})\]")


def _keys(s):
    """Tastennamen in eckigen Klammern [Strg+R] in die international üblichen Namen umsetzen."""
    def f(m):
        t = m.group(1)
        for a, b in KEYS.items():
            t = re.sub(r"(?<![\w])" + re.escape(a) + r"(?![\w])", b, t)
        return "[" + t + "]"
    return _KEYRX.sub(f, s) if "[" in s else s


def missing_texts():
    return sorted(_missing)


# ------------------------------------------------------------------ Qt-Haken
def _wrap(cls, name, *idx, lists=False):
    orig = getattr(cls, name)

    def f(self, *a, **k):
        a = list(a)
        for i in idx:
            if i < len(a):
                if isinstance(a[i], str):
                    a[i] = tr(a[i])
                elif lists and isinstance(a[i], (list, tuple)):
                    a[i] = [tr(x) if isinstance(x, str) else x for x in a[i]]
        return orig(self, *a, **k)
    setattr(cls, name, f)


def _wrap_static(cls, name, *idx):
    orig = getattr(cls, name)

    def f(*a, **k):
        a = list(a)
        for i in idx:
            if i < len(a) and isinstance(a[i], str):
                a[i] = tr(a[i])
        for kk in ("caption", "title", "text", "label", "filter"):
            if isinstance(k.get(kk), str):
                k[kk] = tr(k[kk])
        return orig(*a, **k)
    setattr(cls, name, staticmethod(f))


def _sub(mod, name, *idx, lists=False):
    """Klasse im Modul durch eine Unterklasse ersetzen, die Konstruktor-Texte übersetzt."""
    base = getattr(mod, name)

    def __init__(self, *a, **k):
        a = list(a)
        for i in idx:
            if i < len(a):
                if isinstance(a[i], str):
                    a[i] = tr(a[i])
                elif lists and isinstance(a[i], (list, tuple)):
                    a[i] = [tr(x) if isinstance(x, str) else x for x in a[i]]
        for kk in ("text", "title"):
            if isinstance(k.get(kk), str):
                k[kk] = tr(k[kk])
        base.__init__(self, *a, **k)
    setattr(mod, name, type(name, (base,), {"__init__": __init__}))


def _combo_hooks():
    C = QtWidgets.QComboBox
    o_add, o_ins, o_set = C.addItem, C.insertItem, C.setItemText
    o_cur, o_item, o_find, o_setcur = C.currentText, C.itemText, C.findText, C.setCurrentText

    def addItem(self, *a, **k):
        a = list(a)
        ti = 1 if a and isinstance(a[0], QtGui.QIcon) else 0
        orig = a[ti] if ti < len(a) and isinstance(a[ti], str) else None
        if orig is not None:
            a[ti] = tr(orig)
        o_add(self, *a, **k)
        if orig is not None:
            self.setItemData(self.count() - 1, orig, ORIG_ROLE)

    def addItems(self, items):
        for t in items:
            addItem(self, t)

    def insertItem(self, i, *a, **k):
        a = list(a)
        ti = 1 if a and isinstance(a[0], QtGui.QIcon) else 0
        orig = a[ti] if ti < len(a) and isinstance(a[ti], str) else None
        if orig is not None:
            a[ti] = tr(orig)
        o_ins(self, i, *a, **k)
        if orig is not None:
            self.setItemData(i, orig, ORIG_ROLE)

    def setItemText(self, i, t):
        o_set(self, i, tr(t))
        self.setItemData(i, t, ORIG_ROLE)

    def itemText(self, i):
        v = self.itemData(i, ORIG_ROLE)
        return v if isinstance(v, str) else o_item(self, i)

    def currentText(self):
        i = self.currentIndex()
        if i >= 0 and not self.isEditable():
            v = self.itemData(i, ORIG_ROLE)
            if isinstance(v, str):
                return v
        return o_cur(self)

    def findText(self, t, *a):
        for i in range(self.count()):
            if self.itemData(i, ORIG_ROLE) == t:
                return i
        return o_find(self, t, *a)

    def setCurrentText(self, t):
        i = findText(self, t)
        if i >= 0 and not self.isEditable():
            self.setCurrentIndex(i)
        else:
            o_setcur(self, t)
    for n, f in (("addItem", addItem), ("addItems", addItems), ("insertItem", insertItem),
                 ("setItemText", setItemText), ("itemText", itemText), ("currentText", currentText),
                 ("findText", findText), ("setCurrentText", setCurrentText)):
        setattr(C, n, f)


def _painter_hook():
    P = QtGui.QPainter
    orig = P.drawText

    def drawText(self, *a):
        a = [tr(x) if isinstance(x, str) else x for x in a]
        return orig(self, *a)
    P.drawText = drawText


def install(code):
    """Sprache setzen und – falls nicht Deutsch – die Qt-Haken einbauen. Vor dem Anlegen der Fenster aufrufen."""
    global _installed
    set_language(code)
    if LANG == "de" or _installed:
        return
    _installed = True
    W, G = QtWidgets, QtGui
    _wrap(W.QAbstractButton, "setText", 0)
    _wrap(W.QLabel, "setText", 0)
    _wrap(W.QWidget, "setToolTip", 0)
    _wrap(W.QWidget, "setWindowTitle", 0)
    _wrap(W.QWidget, "setStatusTip", 0)
    _wrap(W.QGroupBox, "setTitle", 0)
    _wrap(W.QTabWidget, "addTab", 1)
    _wrap(W.QTabWidget, "insertTab", 2)
    _wrap(W.QTabWidget, "setTabText", 1)
    _wrap(W.QTabWidget, "setTabToolTip", 1)
    _wrap(W.QTabBar, "addTab", 0)
    _wrap(W.QTabBar, "setTabText", 1)
    _wrap(W.QToolBox, "addItem", 1)
    _wrap(W.QLineEdit, "setPlaceholderText", 0)
    _wrap(W.QTextEdit, "setHtml", 0)
    _wrap(W.QPlainTextEdit, "setPlaceholderText", 0)
    _wrap(W.QTextEdit, "setPlaceholderText", 0)
    _wrap(G.QAction, "setText", 0)
    _wrap(G.QAction, "setToolTip", 0)
    _wrap(G.QAction, "setStatusTip", 0)
    _wrap(W.QMenu, "setTitle", 0)
    _wrap(W.QMenu, "addAction", 0)
    _wrap(W.QMenu, "addMenu", 0)
    _wrap(W.QMenu, "addSection", 0)
    _wrap(W.QToolBar, "addAction", 0)
    _wrap(W.QMainWindow, "addToolBar", 0)
    _wrap(W.QStatusBar, "showMessage", 0)
    _wrap(W.QTableWidgetItem, "setText", 0)
    _wrap(W.QTableWidgetItem, "setToolTip", 0)
    _wrap(W.QListWidgetItem, "setText", 0)
    _wrap(W.QListWidgetItem, "setToolTip", 0)
    _wrap(W.QListWidget, "addItem", 0)
    _wrap(W.QListWidget, "addItems", 0, lists=True)
    _wrap(W.QTreeWidgetItem, "setText", 1)
    _wrap(W.QTreeWidgetItem, "setToolTip", 1)
    _wrap(W.QTableWidget, "setHorizontalHeaderLabels", 0, lists=True)
    _wrap(W.QTableWidget, "setVerticalHeaderLabels", 0, lists=True)
    _wrap(W.QTreeWidget, "setHeaderLabels", 0, lists=True)
    _wrap(W.QTreeWidget, "setHeaderLabel", 0)
    _wrap(G.QStandardItem, "setText", 0)
    _wrap(G.QStandardItemModel, "setHorizontalHeaderLabels", 0, lists=True)
    _wrap(W.QFormLayout, "addRow", 0)
    _wrap(W.QFormLayout, "insertRow", 1)
    _wrap(W.QMessageBox, "setText", 0)
    _wrap(W.QMessageBox, "setInformativeText", 0)
    _wrap(W.QMessageBox, "setDetailedText", 0)
    _wrap(W.QMessageBox, "addButton", 0)
    _wrap(W.QDialogButtonBox, "addButton", 0)
    _wrap(W.QProgressDialog, "setLabelText", 0)
    _wrap(W.QAbstractSpinBox, "setSpecialValueText", 0)
    _wrap(W.QSpinBox, "setSuffix", 0)
    _wrap(W.QDoubleSpinBox, "setSuffix", 0)
    _wrap(W.QSpinBox, "setPrefix", 0)
    _wrap(W.QDoubleSpinBox, "setPrefix", 0)
    for n in ("information", "warning", "critical", "question"):
        _wrap_static(W.QMessageBox, n, 1, 2)
    for n in ("getOpenFileName", "getOpenFileNames", "getSaveFileName", "getExistingDirectory"):
        _wrap_static(W.QFileDialog, n, 1, 3)
    for n in ("getText", "getInt", "getDouble", "getItem", "getMultiLineText"):
        _wrap_static(W.QInputDialog, n, 1, 2)
    _wrap_static(W.QToolTip, "showText", 1)
    _combo_hooks()
    _painter_hook()
    # Konstruktoren mit Text
    for n in ("QPushButton", "QCheckBox", "QRadioButton", "QLabel", "QGroupBox", "QToolButton"):
        _sub(W, n, 0)
    _sub(W, "QDockWidget", 0)
    _sub(W, "QMenu", 0)
    _sub(W, "QToolBar", 0)
    _sub(W, "QTableWidgetItem", 0)
    _sub(W, "QListWidgetItem", 0)
    _sub(W, "QTreeWidgetItem", 0, lists=True)
    _sub(W, "QMessageBox", 1, 2)
    _sub(G, "QAction", 0, 1)
    _sub(G, "QStandardItem", 0)


# ------------------------------------------------------------------ Fahnen
def _star(p, cx, cy, r, rot=0.0):
    import math
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.382
        a = math.radians(-90 + rot + i * 36)
        pts.append(QtCore.QPointF(cx + rr * math.cos(a), cy + rr * math.sin(a)))
    p.drawPolygon(QtGui.QPolygonF(pts))


def flag_pixmap(flag, w=30, h=20, label=""):
    """Kleine, selbst gezeichnete Landesfahne (keine Bilddateien nötig)."""
    import math
    dpr = 2.0
    pm = QtGui.QPixmap(int(w * dpr), int(h * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    C = QtGui.QColor
    f = (flag or "").lower()

    def rect(x, y, ww, hh, col):
        p.setBrush(C(col))
        p.drawRect(QtCore.QRectF(x, y, ww, hh))
    if f == "de":
        for i, c in enumerate(("#000000", "#DD0000", "#FFCE00")):
            rect(0, i * h / 3, w, h / 3 + 0.5, c)
    elif f == "it":
        for i, c in enumerate(("#009246", "#FFFFFF", "#CE2B37")):
            rect(i * w / 3, 0, w / 3 + 0.5, h, c)
    elif f == "us":
        for i in range(13):
            rect(0, i * h / 13, w, h / 13 + 0.3, "#B22234" if i % 2 == 0 else "#FFFFFF")
        rect(0, 0, w * 0.42, h * 7 / 13, "#3C3B6E")
        p.setBrush(C("#FFFFFF"))
        for r_ in range(4):
            for c_ in range(5):
                p.drawEllipse(QtCore.QPointF(1.3 + c_ * w * 0.42 / 5.2, 1.3 + r_ * h * 7 / 13 / 4.2), 0.45, 0.45)
    elif f == "br":
        rect(0, 0, w, h, "#009C3B")
        p.setBrush(C("#FFDF00"))
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(w / 2, h * 0.1), QtCore.QPointF(w * 0.93, h / 2),
                                       QtCore.QPointF(w / 2, h * 0.9), QtCore.QPointF(w * 0.07, h / 2)]))
        p.setBrush(C("#002776"))
        p.drawEllipse(QtCore.QPointF(w / 2, h / 2), h * 0.23, h * 0.23)
        pen = QtGui.QPen(C("#FFFFFF"), h * 0.05)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QtCore.QRectF(w / 2 - h * 0.45, h * 0.3, h * 0.9, h * 0.9), 60 * 16, 60 * 16)
        p.setPen(Qt.PenStyle.NoPen)
    elif f == "cn":
        rect(0, 0, w, h, "#EE1C25")
        p.setBrush(C("#FFFF00"))
        _star(p, w * 0.17, h * 0.27, h * 0.16)
        for (x, y) in ((0.33, 0.1), (0.4, 0.2), (0.4, 0.35), (0.33, 0.45)):
            _star(p, w * x, h * y, h * 0.055, 20)
    elif f == "in":
        for i, c in enumerate(("#FF9933", "#FFFFFF", "#138808")):
            rect(0, i * h / 3, w, h / 3 + 0.5, c)
        pen = QtGui.QPen(C("#000080"), 0.6)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        r = h / 6 * 0.9
        cx, cy = w / 2, h / 2
        p.drawEllipse(QtCore.QPointF(cx, cy), r, r)
        for k in range(12):
            a = math.radians(k * 15)
            p.drawLine(QtCore.QPointF(cx - r * math.cos(a), cy - r * math.sin(a)),
                       QtCore.QPointF(cx + r * math.cos(a), cy + r * math.sin(a)))
        p.setPen(Qt.PenStyle.NoPen)
    else:
        rect(0, 0, w, h, "#8a94a6")
        p.setPen(C("#FFFFFF"))
        fnt = QtGui.QFont()
        fnt.setPixelSize(int(h * 0.55))
        fnt.setBold(True)
        p.setFont(fnt)
        p.drawText(QtCore.QRectF(0, 0, w, h), int(Qt.AlignmentFlag.AlignCenter), (label or f or "?")[:3].upper())
    p.setPen(QtGui.QPen(C(0, 0, 0, 70), 0.8))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(QtCore.QRectF(0.4, 0.4, w - 0.8, h - 0.8))
    p.end()
    return pm


def flag_icon(flag, label=""):
    return QtGui.QIcon(flag_pixmap(flag, label=label))


# ------------------------------------------------------------------ Editor
class LanguageEditor(QtWidgets.QDialog):
    """Übersetzungen bearbeiten oder eine neue Sprache anlegen. Gespeichert wird im Benutzerordner."""

    def __init__(self, parent=None, start_code=None):
        super().__init__(parent)
        self.setWindowTitle("Sprachen bearbeiten")
        self.resize(1100, 760)
        self.keys = catalog()
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Sprache:"))
        self.cb = QtWidgets.QComboBox()
        top.addWidget(self.cb)
        b_new = QtWidgets.QPushButton("Neue Sprache …")
        b_new.clicked.connect(self._new_language)
        top.addWidget(b_new)
        top.addSpacing(16)
        self.flt = QtWidgets.QLineEdit()
        self.flt.setPlaceholderText("Suchen …")
        self.flt.textChanged.connect(self._filter)
        top.addWidget(self.flt, 1)
        self.only_missing = QtWidgets.QCheckBox("nur fehlende")
        self.only_missing.toggled.connect(self._filter)
        top.addWidget(self.only_missing)
        lay.addLayout(top)
        self.info = QtWidgets.QLabel()
        lay.addWidget(self.info)
        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setProperty("keepColumns", True)     # Viewer soll die Spaltenbreiten nicht anpassen
        self.table.setHorizontalHeaderLabels(["Deutsch (Original)", "Übersetzung"])
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(True)
        self.table.itemChanged.connect(self._changed)
        lay.addWidget(self.table, 1)
        hint = QtWidgets.QLabel(tr("{0}, {1} … sind Platzhalter für Zahlen und Namen – sie müssen in der Übersetzung "
                                   "vorkommen. Leer = deutscher Text wird angezeigt. Gespeichert wird in:") +
                                " " + user_dir())
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#6b7890;")
        lay.addWidget(hint)
        bb = QtWidgets.QHBoxLayout()
        b_dir = QtWidgets.QPushButton("Ordner öffnen")
        b_dir.clicked.connect(self._open_dir)
        bb.addWidget(b_dir)
        bb.addStretch(1)
        self.b_save = QtWidgets.QPushButton("Speichern")
        self.b_save.clicked.connect(self._save)
        bb.addWidget(self.b_save)
        b_close = QtWidgets.QPushButton("Schließen")
        b_close.clicked.connect(self.close)
        bb.addWidget(b_close)
        lay.addLayout(bb)
        self._loading = False
        self.dirty = False
        self.cb.currentIndexChanged.connect(self._load)
        self._fill_langs(start_code)

    def _fill_langs(self, select=None):
        self.cb.blockSignals(True)
        self.cb.clear()
        for code, name, flag in languages():
            if code == "de":
                continue
            self.cb.addItem(flag_icon(flag, code), f"{name}  ({code})", code)
        self.cb.blockSignals(False)
        i = max(0, self.cb.findData(select)) if select else 0
        self.cb.setCurrentIndex(i)
        self._load()

    def _code(self):
        return self.cb.currentData()

    def _load(self):
        code = self._code()
        if not code:
            return
        if self.dirty and QtWidgets.QMessageBox.question(self, "Sprachen bearbeiten",
                                                         "Änderungen speichern?") == \
                QtWidgets.QMessageBox.StandardButton.Yes:
            self._save(self._last_code)
        self._last_code = code
        self.meta, texts = load_language(code)
        self._loading = True
        self.table.setRowCount(len(self.keys))
        for r, k in enumerate(self.keys):
            a = QtWidgets.QTableWidgetItem()
            a.setData(Qt.ItemDataRole.DisplayRole, k)        # Original nie übersetzen
            a.setFlags(a.flags() & ~Qt.ItemFlag.ItemIsEditable)
            b = QtWidgets.QTableWidgetItem()
            b.setData(Qt.ItemDataRole.DisplayRole, texts.get(k, ""))
            self.table.setItem(r, 0, a)
            self.table.setItem(r, 1, b)
        self._loading = False
        self.dirty = False
        self.table.resizeRowsToContents()
        self._filter()

    def _changed(self, it):
        if not self._loading:
            self.dirty = True

    def _filter(self):
        q = self.flt.text().lower()
        miss = self.only_missing.isChecked()
        n_done = 0
        for r in range(self.table.rowCount()):
            k = self.table.item(r, 0).data(Qt.ItemDataRole.DisplayRole)
            v = self.table.item(r, 1).data(Qt.ItemDataRole.DisplayRole) or ""
            n_done += bool(v.strip())
            hide = (miss and v.strip()) or (q and q not in k.lower() and q not in v.lower())
            self.table.setRowHidden(r, bool(hide))
        self.info.setText(f"{n_done} von {self.table.rowCount()} Texten übersetzt")

    def _save(self, code=None):
        code = code if isinstance(code, str) else self._code()
        texts, bad = {}, []
        for r in range(self.table.rowCount()):
            k = self.table.item(r, 0).data(Qt.ItemDataRole.DisplayRole)
            v = (self.table.item(r, 1).data(Qt.ItemDataRole.DisplayRole) or "").strip()
            if v:
                if sorted(_PH.findall(k)) != sorted(_PH.findall(v)):
                    bad.append(k)
                texts[k] = v
        if bad:
            QtWidgets.QMessageBox.warning(self, "Sprachen bearbeiten",
                                          "Bei diesen Texten fehlen Platzhalter {0}, {1} … in der Übersetzung:\n\n" +
                                          "\n".join(bad[:12]))
        path = save_user_language(code, self.meta, texts)
        self.dirty = False
        QtWidgets.QMessageBox.information(self, "Sprachen bearbeiten",
                                          "Gespeichert:\n" + path + "\n\nWirksam nach dem nächsten Start.")

    def _new_language(self):
        code, ok = QtWidgets.QInputDialog.getText(self, "Neue Sprache", "Kürzel (z. B. fr, es, kn):")
        code = (code or "").strip().lower()
        if not ok or not re.fullmatch(r"[a-z]{2,3}(-[a-z]{2})?", code):
            return
        name, ok = QtWidgets.QInputDialog.getText(self, "Neue Sprache", "Name der Sprache (in der Sprache selbst):")
        if not ok or not name.strip():
            return
        flags = ["(Kürzel)", "de", "us", "it", "br", "cn", "in"]
        flag, ok = QtWidgets.QInputDialog.getItem(self, "Neue Sprache", "Fahne:", flags, 0, False)
        if not ok:
            return
        meta = {"name": name.strip(), "flag": "" if flag == "(Kürzel)" else flag}
        save_user_language(code, meta, {})
        self.dirty = False
        self._fill_langs(code)

    def _open_dir(self):
        os.makedirs(user_dir(), exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(user_dir()))

    def closeEvent(self, ev):
        if self.dirty:
            r = QtWidgets.QMessageBox.question(self, "Sprachen bearbeiten", "Änderungen speichern?",
                                               QtWidgets.QMessageBox.StandardButton.Yes |
                                               QtWidgets.QMessageBox.StandardButton.No |
                                               QtWidgets.QMessageBox.StandardButton.Cancel)
            if r == QtWidgets.QMessageBox.StandardButton.Cancel:
                ev.ignore()
                return
            if r == QtWidgets.QMessageBox.StandardButton.Yes:
                self._save()
        super().closeEvent(ev)
