# Run the whole VSCC replication in one go.
#
# Usage (from a terminal in this folder, or in Jupyter with %run):
#     python run_all.py            full replication, as in the paper
#     python run_all.py --quick    fast check with few Monte Carlo replications
#     python run_all.py --only empirical      run one part: theory, simulation, estrisk, empirical
#     python run_all.py --rerun    run every step again, even if its results are already saved
#
# Results are saved as .json/.npz files. A step that has already finished with the same settings is
# skipped on the next run, so you can stop and restart at any time without losing work.
# The full run saves into this folder; the quick run saves into the subfolder quick_run, so the two never
# overwrite each other. The results reported in the paper are kept, unchanged, in paper_results.
import os, sys, json, time, shutil, subprocess, importlib

HERE = os.path.dirname(os.path.abspath(__file__))
START = os.getcwd()
QUICK = "--quick" in sys.argv
RERUN = "--rerun" in sys.argv
ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None

# ---------- 1. check packages ----------
missing = []
for pkg in ("numpy", "scipy", "pandas", "arch", "matplotlib", "statsmodels"):
    try:
        importlib.import_module(pkg)
    except Exception as e:
        missing.append(f"{pkg} ({type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''})")
if missing:
    print("These packages are missing or broken:\n  " + "\n  ".join(missing))
    print("\nFix: in Jupyter run   %pip install --upgrade numpy scipy pandas arch matplotlib statsmodels numexpr bottleneck")
    print("then restart the kernel and run this file again.")
    os.chdir(START)
    sys.exit(1)
from scipy import stats  # noqa: E402,F401  (fails here if numpy and scipy do not match)

# ---------- 2. where to run ----------
if QUICK:
    WORK = os.path.join(HERE, "quick_run")
    os.makedirs(WORK, exist_ok=True)
    for f in os.listdir(HERE):
        if f.endswith(".py") and f != "run_all.py":
            shutil.copy2(os.path.join(HERE, f), WORK)
    os.makedirs(os.path.join(WORK, "data"), exist_ok=True)
    for f in os.listdir(os.path.join(HERE, "data")):  # copies any data file not yet in quick_run/data
        if not os.path.exists(os.path.join(WORK, "data", f)):
            shutil.copy2(os.path.join(HERE, "data", f), os.path.join(WORK, "data", f))
else:
    WORK = HERE
os.chdir(WORK)
LOG = os.path.join(WORK, "completed_steps.json")
log = json.load(open(LOG)) if os.path.exists(LOG) else {}

N_MC = 50 if QUICK else 1000      # sim_mc replications per design (paper: 1000)
N_ER = 10 if QUICK else 200       # sim_estrisk replications per seed (paper: 200 x 2 seeds = 400)
N_FS = 50 if QUICK else 300       # failure_sims replications (paper: 300)

STEPS = [
    # (part, description, command, scripts whose results it reads)
    ("theory", "Theorem 2 in finite samples, Figure 1, Proposition A.1 (Table S11)", ["sim_local.py"], []),
    ("theory", "Proposition 2: closed forms and the sign change", ["prop2.py"], []),
    ("theory", "Instrument efficiency (Table 3)", ["instr_eff.py"], []),
    ("theory", "States against continuous instruments (Tables S15 and S16)", ["discretize.py"], []),
    ("simulation", "Monte Carlo and enriched DQ, GARCH-t data (Table 1; Tables S12, S17)", ["sim_mc.py", "garch_t", str(N_MC), "1", "pre"], []),
    ("simulation", "Monte Carlo and enriched DQ, GJR-GARCH-t data", ["sim_mc.py", "gjr_t", str(N_MC), "2", "pre"], []),
    ("simulation", "Monte Carlo and enriched DQ, stochastic volatility data", ["sim_mc.py", "sv", str(N_MC), "3", "pre"], []),
    ("simulation", "Look-ahead thresholds, GARCH-t data (Table S13)", ["sim_mc.py", "garch_t", str(N_MC), "1", "full"], []),
    ("simulation", "Look-ahead thresholds, GJR-GARCH-t data", ["sim_mc.py", "gjr_t", str(N_MC), "2", "full"], []),
    ("simulation", "Look-ahead thresholds, stochastic volatility data", ["sim_mc.py", "sv", str(N_MC), "3", "full"], []),
    ("simulation", "Size-adjusted power and enriched DQ (Tables 2 and S21)", ["sizeadj.py"], ["sim_mc.py"]),
    ("simulation", "Failure cases: jumps and a variance break (Table S18)", ["failure_sims.py", str(N_FS)], []),
    ("estrisk", "Estimation risk, seed 11 (Table S14)", ["sim_estrisk.py", str(N_ER), "11"], []),
    ("estrisk", "Estimation risk, seed 12 (Table S14)", ["sim_estrisk.py", str(N_ER), "12"], []),
    ("empirical", "18 series, seven VaR models (Table 4; Tables S1 to S3)", ["empirical.py", "all"], []),
    ("empirical", "Pooled tests, Figure 2 intervals, economic significance (Table 5; Tables S4, S5, S25)", ["panel_econ.py"], ["empirical.py"]),
    ("empirical", "Choice of state variable (Table S23)", ["state_compare.py"], ["empirical.py"]),
    ("empirical", "Diversified portfolios (Table S6)", ["portfolio.py"], []),
    ("empirical", "Bank stocks and bank-sector funds (Table 6; Tables S7 and S8)", ["banks.py"], []),
    ("empirical", "Banks' disclosed VaR exceptions (Tables S9 and S10)", ["bank_disclosed.py"], []),
    ("empirical", "Enriched DQ in the data and sensitivity to the state definition (Tables S22 and S24)", ["emp_extra.py"], ["empirical.py", "banks.py"]),
    ("empirical", "Figures 1, 2 and S1", ["make_figures.py"], ["panel_econ.py"]),
]


def snapshot():
    """Modification times of all result files in the working folder."""
    out = {}
    for root, _, files in os.walk(WORK):
        if os.path.basename(root) == "data":
            continue
        for f in files:
            if f.endswith((".json", ".npz")) and f != "completed_steps.json":
                p = os.path.relpath(os.path.join(root, f), WORK)
                out[p] = os.path.getmtime(os.path.join(root, f))
    return out


def still_valid(entry, script):
    """A saved step is valid if the script has not changed since the step ran (for example in a newer
    version of this package) and every file it wrote is still there, unchanged."""
    if abs(entry.get("script", 0) - os.path.getmtime(os.path.join(HERE, script))) > 1:
        return False
    return all(os.path.exists(f) and abs(os.path.getmtime(f) - t) < 1 for f, t in entry["files"].items())


print(f"VSCC replication: {'QUICK check' if QUICK else 'FULL run'}" + (f", part '{ONLY}' only" if ONLY else "")
      + f"\nResults folder: {WORK}")
t0 = time.time()
ran = set()   # scripts that actually ran in this session
for part, desc, cmd, depends in STEPS:
    if ONLY and part != ONLY:
        continue
    key = " ".join(cmd)
    print(f"\n[{time.strftime('%H:%M:%S')}] {desc}\n    python {key}", flush=True)
    entry = log.get(key)
    if not RERUN and entry and still_valid(entry, cmd[0]) and not (ran & set(depends)):
        print(f"    already done on {entry['finished']} ({entry['seconds'] / 60:.1f} min); skipped", flush=True)
    else:
        before = snapshot()
        t = time.time()
        # UTF-8 output, so that Greek letters print on Windows consoles that default to cp1252
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        p = subprocess.Popen([sys.executable, "-u"] + cmd, cwd=WORK, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", env=env)
        out = []
        for line in p.stdout:
            out.append(line)
            if line.strip():
                print("    " + line.rstrip(), flush=True)
        p.wait()
        if p.returncode != 0:
            print(f"    exit code {p.returncode}")
            if not "".join(out).strip():
                print("    The script crashed without a message. On Windows this usually means the conda")
                print("    environment was not activated, so numpy/scipy cannot find their DLL files.")
            print(f"\nSTOPPED: {cmd[0]} failed. Copy the error above and send it.")
            print("Steps that finished are saved; the next run starts from this step.")
            os.chdir(START)
            sys.exit(1)
        after = snapshot()
        written = {f: m for f, m in after.items() if before.get(f) != m}
        log[key] = dict(files=written, seconds=time.time() - t, finished=time.strftime("%Y-%m-%d %H:%M"),
                        script=os.path.getmtime(os.path.join(HERE, cmd[0])))
        json.dump(log, open(LOG, "w"), indent=1)
        ran.add(cmd[0])
        print(f"    done in {time.time() - t:.0f} s; results saved", flush=True)
    if cmd[0] == "sim_estrisk.py" and cmd[2] == "12" and os.path.exists("res_estrisk_11.json"):
        a, b = json.load(open("res_estrisk_11.json")), json.load(open("res_estrisk_12.json"))
        json.dump({k: (a[k] + b[k]) / 2 for k in a}, open("res_estrisk.json", "w"), indent=1)
        print("    merged seeds 11 and 12 into res_estrisk.json")

print(f"\nAll steps finished in {(time.time() - t0) / 60:.1f} minutes. Results are in {WORK}")
if QUICK:
    print("Quick run: Monte Carlo numbers use few replications and will differ from the paper.")
else:
    print("Compare the .json files here with those in paper_results/.")
print("To compare with the paper:          from compare_results import compare; compare("
      + ('"quick_run")' if QUICK else '".")'))
print("To display the tables and figures:  from show_results import show; show()"
      + ('  (or show("quick_run") from the main folder)' if QUICK else ""))
os.chdir(START)
