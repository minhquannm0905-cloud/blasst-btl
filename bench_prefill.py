"""Benchmark the prefill kernel variants and keep the fastest correct one.

Run from the project root, after `source /opt/class/etc/env.sh`:
    python bench_prefill.py

For each variant in csrc/prefill_variant.h it rebuilds, runs B1-B6 and reads the score.
Then it keeps the best variant, rebuilds, runs the full test (all 16 cases), saves the
logs and a zip of csrc/ in ~/backup/, and commits the result with git.
"""
import datetime, os, re, subprocess, sys, zipfile

VARIANTS = {
    0: "baseline (first MFMA version)",
    1: "fast exp2 + fused scale + no mask on interior tiles",
    2: "variant 1 + 8 heads per workgroup (G % 8 == 0)",
    3: "variant 1 + fewer VALU ops (bit_cast / v_perm / cheap bf16 round)",
    4: "variant 3 + 8 heads per workgroup (G % 8 == 0)",
}
ROOT = os.path.dirname(os.path.abspath(__file__))
BACKUP = os.path.expanduser("~/backup")
SOURCES = ["blasst.cpp", "decode.cpp", "decode_kernel.h", "decode_mfma.h",
           "prefill.cpp", "prefill_kernel.h", "prefill_variant.h"]


def sh(cmd, log=None):
    r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True)
    out = r.stdout + r.stderr
    if log:
        with open(log, "w") as f:
            f.write(out)
    return r.returncode, out


def set_variant(v):
    with open(os.path.join(ROOT, "csrc", "prefill_variant.h"), "w") as f:
        f.write(f"#define PREFILL_VARIANT {v}\n")


def build(v):
    rc, out = sh("python setup.py build_ext --inplace --force", log=f"{BACKUP}/build_v{v}.log")
    if rc != 0:
        print(f"  build FAILED (see {BACKUP}/build_v{v}.log)")
        print("\n".join(l for l in out.splitlines() if "error" in l.lower())[:2000])
    return rc == 0


def run_tests(cases, log):
    arg = f"--cases {cases}" if cases else ""
    rc, out = sh(f"python test_blasst.py {arg}", log=log)
    score = re.search(r"Performance score \(before class ranking\): ([\d.]+)", out)
    correct = re.search(r"Correct: (\d+)/(\d+)", out)
    times = dict(re.findall(r"\[(B\d)\] PASS .*?([\d.]+) ms", out))
    ok = bool(correct) and correct.group(1) == correct.group(2)
    return (float(score.group(1)) if score else -1.0), ok, times, out


def main():
    os.makedirs(BACKUP, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%m%d-%H%M")
    print(f"Prefill variant benchmark  ({stamp}), logs in {BACKUP}\n")
    results = {}
    for v, desc in VARIANTS.items():
        print(f"[variant {v}] {desc}")
        set_variant(v)
        if not build(v):
            continue
        score, ok, times, _ = run_tests("B1,B2,B3,B4,B5,B6", f"{BACKUP}/bench_v{v}.log")
        results[v] = (score, ok)
        tstr = "  ".join(f"{k}={t}ms" for k, t in sorted(times.items()))
        print(f"  correct={'6/6' if ok else 'NO'}  prefill score={score:.3f}  {tstr}\n")

    good = {v: s for v, (s, ok) in results.items() if ok}
    if not good:
        print("No variant passed: keeping variant 0.")
        best = 0
    else:
        best = max(good, key=lambda v: (good[v], -v))
    print(f"==> best variant: {best} ({VARIANTS[best]}), prefill score {good.get(best, -1):.3f}\n")

    set_variant(best)
    if not build(best):
        print("final build failed!"); sys.exit(1)
    print("Running the full test (16 cases), this takes ~10 minutes ...")
    score, ok, _, out = run_tests("", f"{BACKUP}/final_full_{stamp}.log")
    print("\n".join(out.splitlines()[-50:]))

    zpath = f"{BACKUP}/csrc_v5_{stamp}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in SOURCES:
            z.write(os.path.join(ROOT, "csrc", f), f"csrc/{f}")
    print(f"\nsaved: {zpath}")
    sh("git add -A csrc bench_prefill.py && git -c user.name=user24 -c user.email=user24@local "
       f"commit -qm 'v5: prefill variant {best}, full score {score:.3f}, correct={ok}'")
    print(sh("git log --oneline | head -3")[1])


if __name__ == "__main__":
    main()
