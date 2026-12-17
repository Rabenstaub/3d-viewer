# -*- coding: utf-8 -*-
"""Sammelt alle sichtbaren deutschen Texte aus S3D_Viewer.pyw (und die Fehlermeldungen aus s3d_core.py) und schreibt
den Katalog sprachen/de.json. Texte mit {..}-Einsetzungen (f-Strings) werden zu Vorlagen mit {0}, {1} …
Vorhandene Übersetzungen in den anderen Sprachdateien bleiben erhalten; neue Texte kommen leer dazu.
Aufruf (im Programmordner):  python tools/sprachen_extrahieren.py"""
import ast, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_CALLS = {"value", "setValue", "setObjectName", "setStyleSheet", "getattr", "setattr", "hasattr", "get", "pop",
              "startswith", "endswith", "split", "rsplit", "replace", "join", "findall", "sub", "match", "search",
              "compile", "fullmatch", "open", "encode", "decode", "isfile", "isdir", "exists", "splitext", "endswith",
              "strip", "lstrip", "rstrip", "count", "find", "index", "setdefault", "remove", "setProperty",
              "property", "mkdir", "makedirs", "listdir", "glob", "setApplicationName", "QSettings", "QKeySequence",
              "setShortcut", "fromLocalFile", "QColor", "QFont", "setFamily", "QIcon", "QUrl", "environ", "getenv",
              "translate", "ljust", "rjust", "lower", "upper", "dumps", "loads", "write", "print", "reg_key", "eval",
              "exec", "import_module", "__import__", "check_call", "run", "Popen", "setDefaultFormat", "fromString",
              "setMetaInformation", "scrollToAnchor", "setSearchPaths", "seq", "struct", "rgb", "isinstance"}
SKIP_START = ("<html", "#version", "uniform", "varying", "void ", "attribute", "precision", "QWidget", "QPushButton",
              "QToolButton", "QTab", "QTool", "QHeader", "QScroll", "QLabel", "QDock", "QMenu", "QLine", "QCombo",
              "QSplit", "QCheck", "QStatus", "QFrame", "QGroup", "QSpin", "QDouble", "QTable", "QRadio", "QMain",
              "QList", "QText", "QPlain", "QDialog", "QProgress", "QSlider", "*", "background", "color:", "font",
              "border", "padding", "margin", "#", "%", "Ctrl+", "Shift+", "Alt+", "http", "Edge-", "Face-")


UI_CALLS = {"QCheckBox", "QLabel", "QPushButton", "QRadioButton", "QGroupBox", "QToolButton", "QAction", "addItem",
            "addItems", "setText", "addRow", "addTab", "setToolTip", "setWindowTitle", "showMessage", "addAction",
            "addMenu", "setPlaceholderText", "setHorizontalHeaderLabels", "information", "warning", "question",
            "critical", "setTitle", "QTableWidgetItem", "QListWidgetItem", "setItemText", "reg"}


JUNK = {"wendel", "schicht", "schnecke", "zickzack", "auto", "mitte", "open", "refresh", "home", "section", "lines",
        "glass", "tess", "contours", "nocolor", "annot", "points", "pattern", "persp", "zrot", "props", "help",
        "fullscreen", "snip", "tree", "info", "mosaic", "escape", "Fusion", "OpenGL", "PyOpenGL", "PyQt6", "3D Viewer",
        "Deutsch", "English", "Italiano", "Português", "opaque", "inner", "outer"}


def word_ok(s):
    """Einzelnes kleingeschriebenes Wort (durch, innen, flach) – nur in UI-Aufrufen/Bedingungen zulassen."""
    return s.strip() not in JUNK and bool(re.fullmatch(r"[a-zäöüß][a-zäöüß\-]{3,}", s.strip()))


def visible(s):
    t = s.strip()
    bare = re.sub(r"<[^>]*>|\{\d+\}|&\w+;", " ", t)
    if len(t) < 2 or not re.search(r"[A-Za-zÄÖÜäöüß]{3}", bare) and not re.search(r"[ÄÖÜäöüß]", bare):
        return False
    if t in JUNK or re.fullmatch(r"[a-z]+[A-Z]\w*|Q[A-Z]\w+|gl[A-Z]\w+|[\w]+\.[\w.]+", t):
        return False
    if not re.search(r"[a-zäöüß]", bare):                          # nur Großbuchstaben: G-Code-Kommentar
        return False
    if "style=" in t or "->" in t or t.startswith("_") or t in ("Space", "Return", "Enter", "Escape", "Delete", "Print", "opaque", "inner", "outer", "translucent", "additive"):
        return False
    if t.startswith(SKIP_START):
        return False
    if re.fullmatch(r"[a-z0-9_.\-/\\:]+", t):                       # Bezeichner, Schlüssel, Dateinamen
        return False
    if re.fullmatch(r"[A-Z0-9_]+", t) and len(t) > 1 and not re.search(r"[ÄÖÜ]", t):
        return False                                                # Konstanten wie ATTR-STRING
    if re.fullmatch(r"[\w.\-]+\.(s3d|html|png|ico|json|txt|pyw|py|bat|exe|eia|nc|mpf|spf)", t, re.I):
        return False
    if re.fullmatch(r"[A-Za-z]{1,3}\d*", t):                        # G01, X, Ø …
        return False
    return True


def template(node):
    parts, n = [], 0
    for v in node.values:
        if isinstance(v, ast.Constant):
            parts.append(str(v.value).replace("{", "{{").replace("}", "}}") if False else str(v.value))
        else:
            parts.append("{%d}" % n)
            n += 1
    return "".join(parts)


def collect(path, only_errors=False):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    parent = {}
    for p in ast.walk(tree):
        for c in ast.iter_child_nodes(p):
            parent[c] = p
    out = []

    def skip(n):
        p = parent.get(n)
        if isinstance(p, ast.Expr):                                    # Docstring
            return True
        if isinstance(p, ast.JoinedStr):
            return True
        if isinstance(p, (ast.Subscript, ast.Compare)):
            return True
        if isinstance(p, ast.Call):
            f = p.func
            name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
            if name in SKIP_CALLS:
                return True
        if isinstance(p, ast.keyword) and p.arg in ("objectName", "styleSheet", "encoding", "sep", "end", "key"):
            return True
        return False

    func_of = {}
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for c in ast.walk(fn):
                func_of.setdefault(c, fn.name)

    def in_error(n):
        if re.search(r"eia|gcode|g_code|dxf|mpf|_nc|write|program", func_of.get(n, ""), re.I):
            return False
        return True
        
        p = parent.get(n)
        while p is not None:
            if isinstance(p, ast.Raise):
                return True
            p = parent.get(p)
        return False
    def ui_context(n):
        p = parent.get(n)
        for _ in range(3):
            if isinstance(p, ast.IfExp):
                return True
            if isinstance(p, ast.Call):
                f = p.func
                name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
                pos = next((i for i, x in enumerate(p.args) if x is n), -1)
                if name == "reg" and pos == 0:
                    return False                               # reg(„id“, „Text“, …)
                if name in ("addItem", "insertItem") and pos >= 1:
                    return False                               # addItem(„Text“, „daten“)
                return name in UI_CALLS
            if not isinstance(p, (ast.List, ast.Tuple)):
                return False
            p = parent.get(p)
        return False
    for n in ast.walk(tree):
        if only_errors and not in_error(n):
            continue
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            if not skip(n) and (visible(n.value) or (word_ok(n.value) and ui_context(n))):
                out.append((n.lineno, n.value))
        elif isinstance(n, ast.JoinedStr):
            t = template(n)
            if not skip(n) and visible(re.sub(r"\{\d+\}", "", t)) and re.search(r"[A-Za-zÄÖÜäöüß]{3}", re.sub(r"\{\d+\}", "", t)):
                out.append((n.lineno, t))
    out.sort()
    return out


def main():
    items = (collect(os.path.join(ROOT, "S3D_Viewer.pyw")) + collect(os.path.join(ROOT, "s3d_core.py"), True) +
             collect(os.path.join(ROOT, "i18n.py")))
    seen, keys = set(), []
    for _, t in items:
        k = t if not t.strip() == t else t
        k = t.strip() if t.strip() else t
        if k not in seen:
            seen.add(k)
            keys.append(k)
    os.makedirs(os.path.join(ROOT, "sprachen"), exist_ok=True)
    json.dump({"_meta": {"name": "Deutsch", "flag": "de"}, "texts": {k: "" for k in keys}},
              open(os.path.join(ROOT, "sprachen", "de.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(len(keys), "Texte im Katalog")
    for fn in os.listdir(os.path.join(ROOT, "sprachen")):
        if fn.endswith(".json") and fn != "de.json":
            p = os.path.join(ROOT, "sprachen", fn)
            d = json.load(open(p, encoding="utf-8"))
            old = d.get("texts", {})
            d["texts"] = {k: old.get(k, "") for k in keys}
            json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(fn, sum(1 for v in d["texts"].values() if v), "übersetzt")


if __name__ == "__main__":
    main()
