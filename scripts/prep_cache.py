"""Build the per-person data once and cache it (speeds up model experiments)."""
import argparse, pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asthma_ew.config import load_config
from asthma_ew.pipeline import prepare

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/tmp/prep06.pkl")
ap.add_argument("--data", default="data/raw/aamos00")
a = ap.parse_args()
t0 = time.time()
d = prepare(load_config(), a.data, log=lambda m: None)
pickle.dump(d, open(a.out, "wb"))
print(f"cached {len(d)} people in {time.time() - t0:.0f}s")
