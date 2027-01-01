#!/usr/bin/env python3
"""Does the search for flash noise find a flash noise that is there? Runs hidden-signal.c on telemetry of LISA Pathfinder and prints
the numbers of the section "Test with injected signals" and of the appendix of collapse-rate.tex.

  python3 -I hidden-signal.py FOLDER          the whole test
  python3 -I hidden-signal.py FOLDER new      part 2 alone, with a new set of blind copies

FOLDER holds nine weekly telemetry files (2.2 GB). Those that are missing are downloaded from NASA's archive. Every file is checked
against its fingerprint. The method is described at the head of hidden-signal.c.

  1  the data as they are
  2  forty blind copies
  3  many hidden signals
  4  transients
  5  an analysis that is wrong on purpose
  6  the quietest of nine stretches
  7  the scale of the control force
  8  the limit from these data alone
  9  the motion of test mass 1, which is among the fitted series (read and calculated here, without the C program)

Python 3.11 or later, standard library, and gcc. Eight processes, about five minutes.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import hashlib
import math
from pathlib import Path
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent
ARCHIVE = "https://heasarc.gsfc.nasa.gov/FTP/lpf/data/fits/"
FILES = {  # weekly files and the start of their SHA-256 sums
    "drs_20160806_235657__20160814_114429.fits": "4ef41951a5c7e58fb79325a92625eafd",
    "drs_20160820_235647__20160827_235641.fits": "86bb60626bc425d8480648680b91a563",
    "drs_20160903_235637__20160910_235631.fits": "c99ae417f38b4ed244fbe67ba5275620",
    "drs_20160910_235632__20160917_235625.fits": "f2495a98b7b762056cebf5f7e6a8a8cf",
    "drs_20161001_235547__20161008_235541.fits": "128fc8c815ac25e8ab5c8b162013a11a",
    "drs_20161126_235506__20161203_235500.fits": "454c29dfa3fc23501b7d55a6e78c6df4",
    "drs_20161203_235501__20161207_235441.fits": "5c52e4ecd4f8a90d30aa3553da300776",
    "drs_20170415_235326__20170422_235320.fits": "34d6d668d5e732ef858b2597b17a1bd5",
    "drs_20170422_235321__20170429_235256.fits": "f40d9fb7a2d310d316c8ef4cae6e3041",
}
WEEK = list(FILES)
# stretches with a settled noise level, chosen by hand from averages over eight hours; seconds since 2000-01-01 UTC
STRETCHES = [(524325120, 524390640, WEEK[0:1]), (525362400, 525564000, WEEK[1:2]), (526410000, 526448400, WEEK[2:3]),
             (526911000, 527314200, WEEK[2:4]), (528858600, 528966900, WEEK[4:5]), (533848000, 533898240, WEEK[5:6]),
             (534053580, 534168780, WEEK[5:7]), (546018800, 546073500, WEEK[7:8]), (546091200, 546332400, WEEK[7:9])]
APRIL = STRETCHES[-1]
TONE = (545904000, 545990880, WEEK[7:8])               # a test tone: the craft was rocked at 3 mHz
SEED = 1482418251782267058                             # of the blind copies: drawn from /dev/urandom, read after the analysis
# mHz: fm s^-2 Hz^-1/2, April 2017, read off figure 16 of Phys. Rev. D 98, 102005 (2018) to 0.6 percent
PUBLISHED = {.553: 3.52, .924: 2.64, 1.54: 2.45, 2.56: 2.04, 4.29: 2.19,
             7.13: 2.24, 11.9: 2.19, 19.9: 2.66, 33.0: 4.30, 55.3: 10.25}
PAPER = 1.755                                          # the limit of the paper, fm s^-2 Hz^-1/2
FLASH = 9.3966e-15                                     # noise power times flash rate, m^2 s^-4 kg^-1 (flash-noise.py, part 1)
M0 = 1.67262192e-27
WORKERS = 8
FOLDER = PROGRAM = None


def title(text):
    print(f"\n{'='*110}\n{text}\n{'='*110}", flush=True)


def fingerprint(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
    path = FOLDER/name
    if not path.exists():
        part = path.with_suffix(".part")
        with urllib.request.urlopen(ARCHIVE+name, timeout=60) as source, open(part, "wb") as f:
            shutil.copyfileobj(source, f, 1 << 20)
        part.rename(path)
    return name, fingerprint(path)


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))


def run(command, stretch, *options):
    """one run of the C program; its lines as lists of words"""
    args = [PROGRAM, command, *map(str, options), str(stretch[0]), str(stretch[1]), *(str(FOLDER/f) for f in stretch[2])]
    out = subprocess.run(args, capture_output=True, text=True, timeout=600, preexec_fn=limits)
    if out.returncode:
        sys.exit(f"{' '.join(args)}\n{out.stderr}")
    return [line.split() for line in out.stdout.splitlines()]


def many(jobs):
    """trials, eight processes at a time. jobs: {key: (stretch, seed, count, strengths, options)}. Returns {key: {strength: rows}}"""
    tasks = []
    for key, (stretch, seed, count, strengths, options) in jobs.items():
        parts = max(1, round(count*len(strengths)*(stretch[1]-stretch[0])*(5 if "fit" in options else 1)/3e7))
        for i in range(parts):
            tasks.append((key, stretch, seed+i, count*(i+1)//parts-count*i//parts, ",".join(map(str, strengths)), options))
    tasks.sort(key=lambda t: -t[3]*(t[1][1]-t[1][0]))
    out = {key: {} for key in jobs}
    with ThreadPoolExecutor(WORKERS) as pool:
        for task, lines in zip(tasks, pool.map(lambda t: run("trials", t[1], t[2], t[3], t[4], *t[5]), tasks)):
            for line in lines:
                out[task[0]].setdefault(float(line[0]), []).append([float(v) for v in line[1:]])
    return out


def mean(values):
    values = list(values)
    m = sum(values)/len(values)
    return m, math.sqrt(sum((v-m)**2 for v in values)/len(values)/max(1, len(values)-1))


def table(rows, base, spread=0.):
    """what came back of the hidden noise. base, spread: power without a signal and its error. Recovered power: what the signal adds to
    the level, over the hidden power. Share left: part of the hidden noise that the fits have not absorbed"""
    print("  hidden  trials    recovered power      share left       limit above hidden   found  fitted  windows")
    for s in sorted(rows):
        r = rows[s]
        p, error = mean(v[0] for v in r)
        windows, found, fitted = (sum(v[k] for v in r)/len(r) for k in (4, 5, 6))
        tail = f"{found:5.2f}   {fitted:5.2f}      {windows:.0f}"
        if s == 0:
            print(f"  {s:6g}  {len(r):6d}    level {math.sqrt(p):.4f} +- {error/2/math.sqrt(p):.4f}{'':42s}{tail}")
            continue
        left, le = mean(v[3] for v in r)
        above = sum(v[1] >= s*s for v in r)/len(r)
        print(f"  {s:6g}  {len(r):6d}   {(p-base)/s**2:.4f} +- {math.hypot(error, spread)/s**2:.4f}   {left:.4f} +- {le:.4f}   "
              f"{100*above:5.1f} +- {100*math.sqrt(above*(1-above)/len(r)):.1f} percent   {tail}")


def day(t):
    return (datetime(2000, 1, 1)+timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M")


def rate(amplitude):
    return FLASH/(amplitude*1e-15)**2


def main():
    global FOLDER, PROGRAM
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["new"]):
        sys.exit(__doc__)
    FOLDER = Path(sys.argv[1]).resolve()
    FOLDER.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        for name, found in pool.map(fetch, FILES):
            if not found.startswith(FILES[name]):
                sys.exit(f"{name}: unexpected contents, SHA-256 {found}")
    with tempfile.TemporaryDirectory() as scratch:
        PROGRAM = str(Path(scratch)/"hidden-signal")
        source = HERE/"hidden-signal.c"
        subprocess.run(["gcc", "-O3", "-ffp-contract=off", "-fcx-limited-range", "-o", PROGRAM, source, "-lm"], check=True)
        print(f"hidden-signal.c {fingerprint(source)[:16]}; {len(FILES)} telemetry files with the expected contents")
        base = float(run("show", APRIL)[0][5])**2
        if sys.argv[2:]:
            part2(Path(scratch), 0, base)
            return
        part1()
        part2(Path(scratch), SEED, base)
        part3(base)
        part4()
        part5()
        part6()
        part7(base)
        part8()
        part9()


def part1():
    title("1. The data as they are")
    cases = {"": "transients cut out", "fit": "transients fitted", "series=2": "cut out, 2 of the 30 pickup series",
             "series=2 fit": "fitted, 2 of the 30 pickup series"}
    lines = {o: run("show", APRIL, *o.split()) for o in cases}
    seconds, used = lines[""][1][2:]
    print(f"  {day(APRIL[0])} to {day(APRIL[1])}: {seconds} s, {used} s after the cuts")
    print(f"  the recorded distance varies by {lines[''][2][1]} pm rms, the control force by {lines[''][2][2]} fN; amplitudes in fm s^-2 Hz^-1/2")
    for o, name in cases.items():
        v = [float(w) for w in lines[o][0][1:]]
        print(f"    {name:36s} {v[0]:.3f} at 2.143 mHz ({v[1]:.0f} windows), {v[2]:.3f} at 3.572 mHz ({v[3]:.0f}), "
              f"together {v[4]:.4f}, limit {v[5]:.3f}")
    for w in lines[""]:
        if w[0] == "transient":
            print(f"    transient at {day(float(w[1]))}, {w[2]} sigma")
    for w in lines["fit"]:
        if w[0] == "push":
            print(f"    fitted: start {day(float(w[1]))}, decay times {w[2]} and {w[3]} s, impulse {w[4]} pm/s")
    bands = [[float(v) for v in w[1:]] for w in lines[""] if w[0] == "band"]
    for name, row in (("bands, mHz", PUBLISHED), ("  before the cleaning", [b[1] for b in bands]), ("  cleaned", [b[2] for b in bands]),
                      ("  published", PUBLISHED.values()), ("  cleaned/published", [b[2]/v for b, v in zip(bands, PUBLISHED.values())])):
        print(f"  {name:22s}"+"".join(f"{v:7.2f}" for v in row))


def part2(scratch, seed, base):
    title("2. Forty blind copies")
    folder = scratch/"copies"
    folder.mkdir()
    run("hide", APRIL, folder, 40, seed)
    print(f"  strengths sealed: {fingerprint(folder/'answers')[:16]}")
    found = run("find", APRIL, folder, 40)
    results = "\n".join(" ".join(w) for w in found)
    print(f"  results fixed:    {hashlib.sha256(results.encode()).hexdigest()[:16]}")
    answers = [line.split() for line in open(folder/"answers")]
    shutil.rmtree(folder)
    print(f"  opened. seed {answers[0][1]}")
    rows = []
    for (_, s), w in zip(answers[1:], found):
        s, p, top, m = float(s), float(w[3])**2, float(w[4]), int(w[5])+int(w[6])
        error = math.sqrt((s**4+2*s*s*base)/m)          # chance scatter of the hidden noise and of its cross term
        rows.append((s, math.sqrt(max(0, p-base)), (p-base-s*s)/error if s else 0, top, p, error))
    rows.sort()
    print("  hidden  recovered  difference     limit")
    for s, r, d, top, _, _ in rows:
        print(f"  {s:6.3f}   {r:6.3f}   {f'{d:+.1f} sigma' if s else '          '}   {top:7.3f}   {'above' if top >= s else 'BELOW'}")
    signal = [r for r in rows if r[0]]
    print(f"  limit above the hidden strength in {sum(r[3] >= r[0] for r in rows)} of {len(rows)} copies, {len(signal)} with a signal")
    rms = math.sqrt(sum(r[2]**2 for r in signal)/len(signal))
    print(f"  differences: mean {sum(r[2] for r in signal)/len(signal):+.2f} sigma, rms {rms:.2f} sigma")
    weight = sum(r[0]**4/r[5]**2 for r in signal)
    ratio = sum((r[4]-base)*r[0]**2/r[5]**2 for r in signal)/weight
    print(f"  recovered over hidden power, all copies together: {ratio:.3f} +- {1/math.sqrt(weight):.3f}")


def part3(base):
    title("3. Many hidden signals")
    rows = many({0: (APRIL, 3000, 960, (1, PAPER, 2, 4, 8, 40), ())})[0]
    table(rows, base)
    values = [mean((v[0]-base)/s**2 for v in r) for s, r in rows.items()]
    weight = sum(1/e**2 for _, e in values)
    print(f"  recovered power, all strengths together: {sum(v/e**2 for v, e in values)/weight:.4f} +- {1/math.sqrt(weight):.4f}")
    change = [mean(v[k] for v in rows[PAPER])[0] for k in (7, 8)]
    print(f"  a hidden signal of {PAPER} changes the recorded distance by {change[0]:.1f} pm rms and the control force by {change[1]:.2f} fN")


def part4():
    title("4. The same with three transients added at random, decay times 10 to 3000 s, impulses 0.3 to 30 pm/s")
    out = many({name: (APRIL, seed, 480, (0, PAPER, 4, 8), options) for name, seed, options in (
        ("cut out", 4000, ("pushes=3",)), ("fitted and subtracted", 4500, ("fit", "pushes=3")))})
    for name, rows in out.items():
        print(f"  {name}")
        table(rows, *mean(v[0] for v in rows[0]))


def part5():
    title("5. A wrong analysis: it also fits the laser reading and the control force")
    level = float(run("show", APRIL, "swallow")[0][5])
    print(f"  level of the untouched data {level:.3f}")
    table(many({0: (APRIL, 5000, 480, (2, 8), ("swallow",))})[0], level**2)


def part6():
    title("6. The quietest of nine stretches")
    print("  start (UTC)        length    2.143 mHz  3.572 mHz  together   windows  transients   limit   as the lowest of nine")
    with ThreadPoolExecutor(WORKERS) as pool:
        for s, lines in zip(STRETCHES, pool.map(lambda s: run("show", s), STRETCHES)):
            v = [float(x) for x in lines[0][1:]]
            cuts = sum(w[0] == "transient" for w in lines)
            print(f"  {day(s[0])}  {(s[1]-s[0])/86400:5.2f} d     {v[0]:.3f}      {v[2]:.3f}      {v[4]:.3f}       {v[1]+v[3]:3.0f}"
                  f"        {cuts}         {v[5]:.3f}   {v[6]:.3f}")
    count, s = 480, 40
    out = many({i: (stretch, 6000+100*i, count, (s,), ()) for i, stretch in enumerate(STRETCHES)})
    rows = [out[i][s] for i in range(len(STRETCHES))]
    low = [100*sum(v[1] < s*s for v in r)/count for r in rows]
    print(f"  the same noise, {s} fm s^-2 Hz^-1/2, hidden in all nine; {count} experiments")
    print(f"    one stretch at a time, limit too low in {', '.join(f'{v:.1f}' for v in low)} percent, on average {sum(low)/9:.1f}")
    for k, name in ((2, "for the lowest of nine"), (1, "for one stretch")):
        right = sum(min(r[t][k] for r in rows) >= s*s for t in range(count))/count
        print(f"    lowest limit quoted, computed {name}: above the hidden noise in {100*right:.1f} +- "
              f"{100*math.sqrt(right*(1-right)/count):.1f} percent")


def part7(base):
    title("7. The scale of the control force")
    for w in run("tone", TONE, 3.05):
        print(f"  test tone of {day(TONE[0])[:10]} at {float(w[1]):.3f} mHz, craft moving by {w[6]} micrometers: "
              f"true over recorded force {float(w[4]):.3f} +- {float(w[5]):.3f} if it acts {w[3]} s late")
    cases = {"9 percent stronger": ("gain=1.09",), "9 percent weaker": ("gain=0.91",), "1.3 s late": ("delay=1.3",)}
    out = many({name: (APRIL, 7000, 480, (PAPER, 8), options) for name, options in cases.items()})
    for name, rows in out.items():
        print(f"  true force {name} than recorded; the analysis does not know it" if "s late" not in name else
              f"  true force {name}; the analysis does not know it")
        table(rows, base)


def part8():
    title("8. The limit from these data alone")
    v = [float(x) for x in run("show", APRIL)[0][1:]]
    for name, a in (("one stretch", v[5]), ("lowest of nine", v[6]), ("the same with 1 percent for the calibration", v[6]*1.01)):
        print(f"  {name:44s} {a:.3f} fm s^-2 Hz^-1/2, power {a*a:.2f}: Lambda > {rate(a):.2e} per kg and s, lambda > {rate(a)*M0:.2e} per s")
    print(f"  {'the level itself':44s} {v[4]:.3f} fm s^-2 Hz^-1/2, power {v[4]**2:.2f}: Lambda = {rate(v[4]):.2e} per kg and s")


def column(code, stretch):
    """one reading a second of one channel; holes of up to five seconds are bridged with a straight line, as in the C program"""
    t0, t1, names = stretch
    out = [None]*(t1-t0+1)
    for name in names:
        with open(FOLDER/name, "rb") as f:
            start, cards = 0, {}
            while cards.get("EXTNAME") != "SCI_SCIENCE_1Hz":
                f.seek(start)
                cards = {}
                while "END" not in cards:
                    block = f.read(2880).decode("ascii")
                    for i in range(0, 2880, 80):
                        value = block[i+10:i+80].strip()
                        cards[block[i:i+8].strip()] = (value.split("'")[1] if value[:1] == "'" else value.split("/")[0]).strip()
                data, axes = f.tell(), [int(cards[f"NAXIS{i+1}"]) for i in range(int(cards["NAXIS"]))]
                size = abs(int(cards["BITPIX"]))//8*math.prod(axes) if axes else 0
                start = data+(size+2879)//2880*2880
            width, rows = axes
            at, place = 0, {}
            for i in range(1, int(cards["TFIELDS"])+1):
                form = cards[f"TFORM{i}"]
                place[cards[f"TTYPE{i}"]] = at, ">"+form[-1].lower().replace("e", "f")
                at += int(form[:-1] or 1)*{"D": 8, "E": 4, "J": 4, "I": 2}.get(form[-1], 1)
            (time_at, time_form), (value_at, value_form) = place["TIMSCI01"], place[code]
            f.seek(data)
            for first in range(0, rows, 4096):
                block = f.read(width*min(4096, rows-first))
                for row in range(0, len(block), width):
                    time = struct.unpack_from(time_form, block, row+time_at)[0]
                    if t0-.5 < time < t1+.5:
                        out[round(time-t0)] = struct.unpack_from(value_form, block, row+value_at)[0]
    known = [i for i, v in enumerate(out) if v is not None]
    for a, b in zip(known, known[1:]):
        if b-a > 6:
            sys.exit("part 9 needs a stretch without long gaps")
        for i in range(a+1, b):
            out[i] = out[a]+(out[b]-out[a])*(i-a)/(b-a)
    return out[known[0]:known[-1]+1]


def part9():
    title("9. Can the fit absorb flash noise through the motion of test mass 1?")
    x = column("DST11061", APRIL)
    middle = sum(x)/len(x)
    for f in (2.143e-3, 3.572e-3):
        n = round(8/f)
        window = [.35875-.48829*math.cos(a)+.14128*math.cos(2*a)-.01168*math.cos(3*a) for a in (2*math.pi*i/n for i in range(n))]
        c, s = ([w*g(16*math.pi*i/n) for i, w in enumerate(window)] for g in (math.cos, math.sin))
        powers = [sum(sum(a*(v-middle) for a, v in zip(wave, x[i:i+n]))**2 for wave in (c, s)) for i in range(0, len(x)-n+1, n//2)]
        moved = math.sqrt(sum(powers)/len(powers)*2/sum(w*w for w in window))
        # one mass has 1/sqrt(2) of the relative acceleration. An upper estimate: in truth the craft follows this mass
        flash = PAPER*1e-15/math.sqrt(2)/(2*math.pi*f)**2
        print(f"  {f*1e3:.3f} mHz: recorded motion {moved:.2e} m Hz^-1/2. Flashes at the limit of the paper would move it by "
              f"{flash:.2e}, {100*flash/moved:.2f} percent of that")


if __name__ == "__main__":
    main()
