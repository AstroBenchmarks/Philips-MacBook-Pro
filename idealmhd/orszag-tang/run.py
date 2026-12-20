"""
Orszag-Tang benchmark for lanyonai/IdealMHD (https://github.com/lanyonai/IdealMHD)

Clones IdealMHD next to this folder (../IdealMHD) if needed, compiles the
driver orszag_tang.c against the unmodified implementations/ideal_mhd_2d.c,
runs it at 512^2 to t = 0.5, and writes <commit>/result.json and
<commit>/data.h5 in the AstroBenchmarks format.
"""

import json
import os
import subprocess
import time
from datetime import datetime, timezone

import h5py
import numpy as np

N = 512
CFL = 0.8  # dt = CFL / (max|u_x|/dx + max|u_y|/dy)

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
repo = os.path.join("..", "IdealMHD")

if not os.path.isdir(repo):
    subprocess.run(
        ["git", "clone", "https://github.com/lanyonai/IdealMHD.git", repo], check=True
    )

version = (
    subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"])
    .strip()
    .decode("utf-8")[:7]
)

# compile
subprocess.run(
    ["cc", "-O3", "-mcpu=native", "-o", "orszag_tang", "orszag_tang.c", "-lm"],
    check=True,
    stderr=subprocess.DEVNULL,  # the generated kernels have many unused variables
)

# run (timed end to end, as for the other codes)
start_time = time.time()
out = subprocess.run(
    ["./orszag_tang", str(N), str(CFL), "rho.bin"],
    check=True,
    capture_output=True,
    text=True,
).stdout
runtime = time.time() - start_time
print(out)
print(f"Execution time: {runtime:.2f} seconds")

info = dict(line.split() for line in out.strip().splitlines())
n_timesteps = int(info["n_timesteps"])

rho = np.fromfile("rho.bin", dtype=np.float64).reshape((N, N))  # rho[ix, iy]
os.remove("rho.bin")

metadata = {
    "version": version,
    "date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S%z"),
    "runtime_(seconds)": round(runtime, 1),
    "n_timesteps": n_timesteps,
    "setup": "https://github.com/AstroBenchmarks/Philips-MacBook-Pro/tree/main/idealmhd/orszag-tang",
}

os.makedirs(version, exist_ok=True)

with open(f"{version}/result.json", "w") as f:
    json.dump(metadata, f, indent=2)

with h5py.File(f"{version}/data.h5", "w") as f:
    f.create_dataset("rho", data=rho.astype(np.float32))
