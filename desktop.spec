# desktop.spec
# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

datas = [
    ("templates", "templates"),
    ("static", "static"),
]
binaries = []
hiddenimports = [
    "sqlite3",
    "sentence_transformers",
    "transformers",
    "langchain_huggingface",
    "langgraph.checkpoint.sqlite",
]

for pkg in ["sentence_transformers", "transformers"]:
    pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_bins
    hiddenimports += pkg_hidden

a = Analysis(
    ["src/agentic_course/module_04_rag/rag_desktop.py"],
    pathex=["src"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="agentic-rag-desktop",
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    name="agentic-rag-desktop",
)