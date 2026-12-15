"""python run_tests.py          -> run all tests/test_*.py
   python run_tests.py wall    -> only files with 'wall' in the name
Exit code 0 = PASS, 77 = TODO (not built yet), anything else = FAIL."""
import os, sys, glob, subprocess, time

ROOT = os.path.dirname(os.path.abspath(__file__))
words = [a.lower() for a in sys.argv[1:]]
files = sorted(glob.glob(os.path.join(ROOT, "tests", "test_*.py")))
if words:
    files = [f for f in files if any(w in os.path.basename(f).lower() for w in words)]

env = dict(os.environ, PYTHONPATH=ROOT, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
counts = {"PASS": 0, "FAIL": 0, "TODO": 0}
for f in files:
    t = time.time()
    try:
        r = subprocess.run([sys.executable, f], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=300)
        status = "PASS" if r.returncode == 0 else "TODO" if r.returncode == 77 else "FAIL"
        out = (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        status, out = "FAIL", "timed out after 300s"
    counts[status] += 1
    print(f"[{status}] {os.path.basename(f)}  ({time.time()-t:.1f}s)")
    if status != "PASS" and out:
        print("        " + out.replace("\n", "\n        ")[-1500:])
print("-" * 50)
print(f"PASS {counts['PASS']}   FAIL {counts['FAIL']}   TODO {counts['TODO']}   (total {len(files)})")
sys.exit(1 if counts["FAIL"] else 0)