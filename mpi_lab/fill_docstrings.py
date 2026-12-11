"""Paste logs/*.log into the '<paste output here>' placeholders of each lab docstring.

Usage: python3 fill_docstrings.py      (after ./run_all.sh)
Safe to re-run: it only replaces placeholders that are still present.
"""
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
PLACEHOLDER = "<paste output here>"
MAP = {
    "lab01_topology.py": [["lab01_run1.log"], ["lab01_run2.log"]],
    "lab02_eager_probe.py": [["lab02.log"]],
    "lab03_buffer_bench.py": [["lab03.log"]],
    "lab04_ring_overlap.py": [["lab04.log"]],
    "lab05_tag_forensics.py": [["lab05.log"]],
    "lab06_scatterv_repair.py": [["lab06_np3.log", "lab06_np5.log", "lab06_np7.log"]],
    "lab07_collective_sync.py": [["lab07.log"]],
    "lab08_custom_op.py": [["lab08.log"]],
    "lab09_mc_integral.py": [["lab09.log"]],
    "lab10_stencil_2d.py": [["lab10.log"]],
    "lab11_derived_vector.py": [["lab11.log"]],
    "lab12_comm_split.py": [["lab12.log"]],
    "lab13_mpi_io.py": [["lab13.log"]],
    "lab14_dynamic_pool.py": [["lab14.log"]],
}

for script, slots in MAP.items():
    path = HERE / script
    src = path.read_text(encoding="utf-8")
    for logs in slots:
        if PLACEHOLDER not in src:
            break
        parts = []
        for name in logs:
            p = HERE / "logs" / name
            if not p.exists():
                print(f"[skip] {script}: missing logs/{name}")
                parts = None
                break
            text = p.read_text(encoding="utf-8", errors="replace").rstrip()
            text = text.replace("\x00", "").replace("\"\"\"", "'''")
            parts.append(f"$ ({name})\n{text}")
        if parts is None:
            break
        block = "\n\n".join(parts)
        block = "\n".join("    " + line if line else "" for line in block.splitlines())
        src = re.sub(r"[ \t]*" + re.escape(PLACEHOLDER), lambda m: block, src, count=1)
    path.write_text(src, encoding="utf-8")
    compile(src, script, "exec")          # make sure the file is still valid Python
    print(f"[ok] {script}")
