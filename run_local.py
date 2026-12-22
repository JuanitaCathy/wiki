"""Run every notebook on this machine:  python run_local.py"""
import os, runpy, shutil, time
import matplotlib
matplotlib.use("Agg")
shutil.rmtree("spark-warehouse", ignore_errors=True)   # tables from the previous run
for name in ("01_load", "02_detect", "03_retrieval", "04_scaling"):
    print(f"\n===== {name} =====", flush=True)
    t = time.time()
    runpy.run_path(os.path.join("notebooks", name + ".py"))
    print(f"[{name} took {time.time() - t:.0f}s]", flush=True)
