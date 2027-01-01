#!/usr/bin/env python3
"""How solid is the bound that raw telemetry of LISA Pathfinder gives without the published spectra? Checks of the limit from 21 to
24 April 2017 (hidden-signal.txt, part 8), for the paper "A lower bound on the collapse rate of Poissonian hybrid gravity from LISA
Pathfinder".

  python3 -I raw-bound.py FOLDER

FOLDER holds the telemetry files of hidden-signal.py; missing ones are downloaded. The analysis is that of hidden-signal.c.
flash-noise.py, hidden-signal.py and hidden-signal.c must lie next to this program.

  1  the noise before, during and after these days, in pieces of eight hours
  2  the limit if the stretch began or ended at another time
  3  the limit if the true control force were stronger or weaker than recorded
  4  the limit with an allowance for more stretches than nine
  5  how much of a relative acceleration shows in the control force

Python 3.11 or later, standard library, and gcc. Eight processes, about half a minute.
"""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import math
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True                         # leave no __pycache__ next to the paper


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE/f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hidden, flash = load("hidden-signal"), load("flash-noise")
START, END, FILES = hidden.APRIL
HOUR = 3600
MASS, STIFFNESS = 1.928, -4.5e-7                       # as in hidden-signal.c
LEVEL = (2.143e-3, 3.572e-3)


def read(code):
    return hidden.column(code, hidden.APRIL)


def bound(amplitude):
    """lambda for a limit in fm s^-2 Hz^-1/2, with 1 percent for the calibration"""
    return hidden.rate(1.01*amplitude)*hidden.M0


def program(folder, force=1.):
    """the C program, or the same with another scale of the control force, which it divides by the mass"""
    text, line = (HERE/"hidden-signal.c").read_text(), "#define MASS 1.928 "
    if text.count(line) != 1:
        sys.exit("hidden-signal.c: unexpected line for the mass")
    source, out = Path(folder)/f"scale-{force}.c", Path(folder)/f"scale-{force}"
    source.write_text(text if force == 1 else text.replace(line, f"#define MASS (1.928/{force}) "))
    subprocess.run(["gcc", "-O3", "-ffp-contract=off", "-fcx-limited-range", "-o", out, source, "-lm"], check=True)
    return str(out)


def show(job):
    """level at the two frequencies, their windows, joint level, limit for one stretch and for the lowest of nine; the transients"""
    path, start, end = job
    out = subprocess.run([path, "show", str(start), str(end), *(str(hidden.FOLDER/f) for f in FILES)],
                         capture_output=True, text=True, timeout=300, preexec_fn=hidden.limits)
    if out.returncode:
        sys.exit(out.stderr)
    lines = [line.split() for line in out.stdout.splitlines()]
    return [float(v) for v in lines[0][1:]], [(float(w[1]), float(w[2])) for w in lines if w[0] == "transient"]


def response(x, force, f):
    """how much of a relative acceleration of the frequency f shows in the control force, and the coherence of force and distance

    Windows of 32 periods, because the response of the controller changes fast with the frequency."""
    n = round(32/f)
    window = [.35875-.48829*math.cos(a)+.14128*math.cos(2*a)-.01168*math.cos(3*a) for a in (2*math.pi*i/n for i in range(n))]
    c, s = ([w*g(64*math.pi*i/n) for i, w in enumerate(window)] for g in (math.cos, math.sin))
    cross, xx, ff = 0j, 0., 0.
    for i in range(0, len(x)-n+1, n//2):
        a, b = (complex(sum(map(float.__mul__, part, c)), -sum(map(float.__mul__, part, s))) for part in (x[i:i+n], force[i:i+n]))
        cross, xx, ff = cross+b*a.conjugate(), xx+abs(a)**2, ff+abs(b)**2
    h = cross/xx/MASS                                 # force over mass = h times the distance
    return abs(h/(-(2*math.pi*f)**2+STIFFNESS-h)), abs(cross)**2/xx/ff


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    hidden.FOLDER = Path(sys.argv[1]).resolve()
    with ThreadPoolExecutor(2) as pool:
        for name, found in pool.map(hidden.fetch, FILES):
            if not found.startswith(hidden.FILES[name]):
                sys.exit(f"{name}: unexpected contents, SHA-256 {found}")
    pieces = [(START+(8*i-20)*HOUR, START+(8*i-12)*HOUR) for i in range(13)]      # the first begins on 20 April at 16:00
    moved = [(START+a*HOUR//2, END-b*HOUR) for a in (-8, -4, 0, 4, 8) for b in (0, 2, 4, 8)]
    scales = (.91, 1.09)
    with tempfile.TemporaryDirectory() as folder, get_context("fork").Pool(2) as readers, ThreadPoolExecutor(6) as pool:
        series = readers.map_async(read, ["DST11067", "DST11083"], chunksize=1)     # distance, force on the second mass
        plain, *others = [program(folder, s) for s in (1., *scales)]
        jobs = [(plain, *hidden.APRIL[:2])]+[(plain, *p) for p in pieces]+[(plain, *m) for m in moved]+[(o, *hidden.APRIL[:2]) for o in others]+[(plain, START-5*HOUR, END+2*HOUR)]
        found = list(pool.map(show, jobs))
        x, force = series.get()
    (_, first, _, second, level, one, nine), _ = found[0]
    windows = round(first+second)

    hidden.title("1. The noise in pieces of eight hours, fm s^-2 Hz^-1/2")
    print("  start (UTC)         2.143 mHz  3.572 mHz  together  transients")
    inside = []
    for (a, b), (v, cuts) in zip(pieces, found[1:14]):
        quiet = START-4*HOUR <= a and b <= END+HOUR
        if v[1]+v[3] == 0:
            print(f"  {hidden.day(a)}       too little is left after the cuts        {len(cuts)}")
            continue
        print(f"  {hidden.day(a)}     {v[0]:6.2f}     {v[2]:6.2f}    {v[4]:6.2f}       {len(cuts)}{'   quiet days' if quiet else ''}")
        if quiet:
            inside.append(v[4])
    print(f"  together, on the quiet days: {min(inside):.2f} to {max(inside):.2f}")
    print(f"  largest transients from {hidden.day(START-5*HOUR)} to {hidden.day(END+2*HOUR)}: "
          + ", ".join(f"{hidden.day(at)} ({size:.0f} sigma)" for at, size in sorted(found[36][1]) if size > 20))

    hidden.title("2. The limit if the stretch began or ended at another time")
    print(f"  {hidden.day(START)} to {hidden.day(END)}: level {level:.4f}, limit as the lowest of nine {nine:.4f}, lambda > {bound(nine):.3e} per s")
    limits = []
    for (a, b), (v, cuts) in zip(moved, found[14:34]):
        limits.append(v[6])
        print(f"    start {(a-START)/HOUR:+.0f} h, end {(b-END)/HOUR:+.0f} h: level {v[4]:.3f}, limit {v[6]:.3f}, lambda > {bound(v[6]):.2e}, {100*(bound(v[6])/bound(nine)-1):+5.1f} percent")
    print(f"  limits from {min(limits):.3f} to {max(limits):.3f}: lambda > {bound(max(limits)):.2e} to {bound(min(limits)):.2e}, {100*(bound(max(limits))/bound(nine)-1):+.0f} to {100*(bound(min(limits))/bound(nine)-1):+.0f} percent")

    hidden.title("3. The limit if the true control force were stronger or weaker than recorded")
    for s, (v, _) in zip(scales, found[34:36]):
        print(f"  {s:.2f} times the recorded force: level {v[4]:.4f} ({100*(v[4]/level-1):+.2f} percent), limit {v[6]:.4f}, lambda > {bound(v[6]):.3e} ({100*(bound(v[6])/bound(nine)-1):+.1f} percent)")

    hidden.title("4. The limit with an allowance for more stretches than nine")
    for count in (1, 9, 30, 100):
        top = level*math.sqrt(windows/flash.quantile(windows, 1-.95**(1/count)))
        print(f"  lowest of {count:3d}: limit {top:.4f}, lambda > {bound(top):.3e} ({100*(bound(top)/bound(nine)-1):+.1f} percent)")
    print(f"  from hidden-signal.c: {one:.4f} for one stretch, {nine:.4f} for the lowest of nine")

    hidden.title("5. How much of a relative acceleration shows in the control force")
    for f in LEVEL:
        share, coherence = response(x, force, f)
        print(f"  {1e3*f:.3f} mHz: {100*share:.1f} percent; coherence of the recorded force with the distance {coherence:.3f}")


if __name__ == "__main__":
    main()
