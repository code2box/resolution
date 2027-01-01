#!/usr/bin/env python3
"""Numbers and curves for the paper "A lower bound on the collapse rate of Poissonian hybrid gravity from LISA Pathfinder". Those of
the test with injected signals and of the bound from raw telemetry come from hidden-signal.py and raw-bound.py.

The model (Piccione and Bassi 2025, Piccione 2026): flashes occur at random with the rate density (lambda/m0) mu(x), where mu is
the mass density smeared over r_C. A flash at x gives a particle of mass m at the distance d the momentum G m m0/(lambda d^2)
toward x, with the potential smeared over r_G. Below, Lambda = lambda/m0. All spectra are one-sided.

  1  the field of a cube and the noise of two cubes
  2  the same noise, simulated flash by flash
  3  smearing
  4  the spectra of 13 noise runs and the 95 percent limit
  5  the neutron star, X-rays, other profiles, the bound from raw telemetry and LIGO
  6  what was left out, and what the result assumes
  7  a sphere in two places
  8  the X-ray limit in matter made of atoms
  9  the GRW model with gravitating flashes
 10  the data of the two figures

Python 3, standard library. Reads spectra.csv. About 20 seconds with eight processes.
"""
import cmath
import csv
import math
from multiprocessing import Pool
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
G, HBAR, STEFAN = 6.67430e-11, 1.054571817e-34, 5.670374e-8
M0, SUN = 1.67262192e-27, 1.98841e30                  # proton mass, the reference mass of the model; mass of the Sun
MASS, EDGE, APART = 1.928, .046, .376                 # LISA Pathfinder's test masses: kg, m, m between their centers
UNIT = G*MASS/EDGE**2                                 # G times density times edge
FM = 1e-30                                            # (fm/s^2)^2 in (m/s^2)^2
RAW = 2.241                                            # limit from raw telemetry, fm s^-2 Hz^-1/2 (hidden-signal.txt, part 8)
ALLOY = .73*196.97+.27*195.08                         # nucleons per nucleus of the test masses, 73 percent gold and 27 percent platinum
NUCLEUS, BALL = ALLOY*1.66054e-27, 1.2e-15*ALLOY**(1/3)


def title(text):
    print(f"\n{'='*110}\n{text}\n{'='*110}")


def gauss(n):
    """Gauss-Legendre places and weights on (-1/2, 1/2)"""
    out = []
    for i in range(1, n+1):
        t = math.cos(math.pi*(i-.25)/(n+.5))
        for _ in range(100):
            p, q = 1., 0.
            for k in range(1, n+1):
                p, q = ((2*k-1)*t*p-(k-1)*q)/k, p
            slope = n*(t*p-q)/(t*t-1)
            t -= p/slope
            if abs(p/slope) < 1e-15:
                break
        out.append((t/2, 1/((1-t*t)*slope*slope)))
    return out


# 1 ----------------------------------------------------------------------------------------------------------------------------

CORNERS = [((i, j, k), (-1)**round(i+j+k+1.5)) for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)]


def field(x, y, z):
    """x component of the field of a uniform cube with unit edge, for G times density = 1"""
    out = 0.
    for (i, j, k), sign in CORNERS:
        a, b, c = i-x, j-y, k-z
        r = math.sqrt(a*a+b*b+c*c)
        out += sign*(b*math.log(c+r)+c*math.log(b+r)-(a*math.atan(b*c/(a*r)) if a else 0.))
    return out


def faces(x, y, z, m=300):
    """the same from the two faces across x: g_x = sum over the faces of the integral of 1/distance"""
    out = 0.
    for i in range(m):
        for j in range(m):
            s = ((i+.5)/m-.5-y)**2+((j+.5)/m-.5-z)**2
            out += 1/math.sqrt((.5+x)**2+s)-1/math.sqrt((.5-x)**2+s)
    return out/m/m


def mean(f, n=14):
    """average over the unit cube"""
    pts = gauss(n)
    return sum(a*b*c*f(x, y, z) for x, a in pts for y, b in pts for z, c in pts)


def part_1():
    title("1. The field of a cube and the noise of two cubes")
    gap = APART/EDGE
    own = mean(lambda x, y, z: field(x, y, z)**2)
    both = mean(lambda x, y, z: (field(x, y, z)-field(x-gap, y, z))**2)
    p = (.21, -.13, .37)
    print(f"  field at {p}: {field(*p):.5f} in closed form, {faces(*p):.5f} from the faces")
    print(f"  mean square along one axis: {own:.5f} (G density edge)^2, so {math.sqrt(own)*UNIT:.3e} m/s^2 rms; density {MASS/EDGE**3:.0f} kg/m^3")
    alone, pair = 4*own*UNIT**2/MASS, 4*both*UNIT**2/MASS
    print(f"  self-energy from the field, 3 <x g_x>: {3*mean(lambda x, y, z: x*field(x, y, z)):.5f} G density^2 edge^5; known value -0.94116")
    print(f"  S x Lambda: {alone:.4e} m^2 s^-4/kg from each cube's own flashes, {pair:.4e} with the pull on the other cube ({100*(pair/alone-1):+.2f} percent); S x lambda = {pair*M0:.4e} m^2 s^-4")
    print(f"  the scale: S = {4*own:.2f} G^2 density/(Lambda edge)")
    return own, pair


# 2 ----------------------------------------------------------------------------------------------------------------------------

def poisson(rng, m):
    n, p, stop = 0, rng.random(), math.exp(-m)
    while p > stop:
        n, p = n+1, p*rng.random()
    return n


def fft(a):
    n = len(a)
    if n == 1:
        return a
    even, odd = fft(a[::2]), fft(a[1::2])
    turned = [cmath.exp(-2j*math.pi*k/n)*odd[k] for k in range(n//2)]
    return [e+t for e, t in zip(even, turned)]+[e-t for e, t in zip(even, turned)]


BANDS = ((1, 10), (10, 100), (100, 500))              # mHz


def shake(seed, steps=2**15, each=5):
    """two free cubes with five flashes a second in each: spectrum of the relative acceleration times Lambda, in three bands"""
    rng, rate, gap, series = random.Random(f"cubes {seed}"), each/MASS, APART/EDGE, []
    for _ in range(steps):
        speed = 0.
        for side in (1, -1):
            for _ in range(poisson(rng, each)):
                x, y, z = rng.random()-.5, rng.random()-.5, rng.random()-.5
                speed += side*(field(x, y, z)-field(x-side*gap, y, z))
        series.append(speed*UNIT/(rate*MASS))         # relative speed gained in one second
    power = [2/steps*abs(a)**2*rate for a in fft(series)[:steps//2]]
    return [[p for k, p in enumerate(power) if lo <= 1e3*k/steps < hi] for lo, hi in BANDS]


def part_2(workers, pair):
    title("2. The same noise, simulated flash by flash")
    runs = workers.map(shake, range(8), chunksize=1)
    for i, (lo, hi) in enumerate(BANDS):
        band = [p for run in runs for p in run[i]]
        print(f"  {lo:3d} to {hi:3d} mHz: {sum(band)/len(band)/pair:.3f} +- {1/math.sqrt(len(band)):.3f} times the formula")


# 3 ----------------------------------------------------------------------------------------------------------------------------

def pieces(edges, n):
    pts = gauss(n)
    return [((a+b)/2+(b-a)*t, (b-a)*w) for a, b in zip(edges, edges[1:]) for t, w in pts]


def smeared(job):
    """mean square field of a cube, relative to no smearing: flashes smeared over c, the pull over g (both in edges, Gaussian)

    The smeared potential erf(r/(sqrt 2 g))/r is an integral of exp(-u^2 r^2) up to u = 1/(sqrt 2 g), so it factorizes."""
    c, g, own = job
    top = 1/(math.sqrt(2)*g)
    scale = [0.]+[s for s in (.5, 1.5, 4, 10, 30, 100, 300, 1000, 3000, 10000) if s < top]+[top]
    us = pieces(scale, 8)
    wide = min(6*c, .5) if c else 0.
    # near a face the field changes over the distance to the face, so the pieces narrow toward it
    inner = [0., .3, .42, .48]
    if c:
        inner = [e for e in inner if e < .5-wide*.999]
    places = pieces([*inner, .5-wide, .5, .5+6*c] if c and wide < .5 else [*inner, .5] if not c else [0., .25, .5, .5+3*c, .5+6*c], 8)
    rows = []
    for x, w in places:
        share = .5*(math.erf((.5-x)/(math.sqrt(2)*c))+math.erf((.5+x)/(math.sqrt(2)*c))) if c else 1.
        slope = [math.exp(-(u*(x+.5))**2)-math.exp(-(u*(x-.5))**2) for u, _ in us]
        flat = [math.sqrt(math.pi)/(2*u)*(math.erf(u*(.5-x))+math.erf(u*(.5+x))) for u, _ in us]
        rows.append((2*w*share, slope, flat))
    out = 0.
    for wx, slope, _ in rows:
        ahead = [2/math.sqrt(math.pi)*w*s for (_, w), s in zip(us, slope)]
        for wy, _, fy in rows:
            part = [a*b for a, b in zip(ahead, fy)]
            for wz, _, fz in rows:
                pull = sum(a*b for a, b in zip(part, fz))
                out += wx*wy*wz*pull*pull
    return out/own


SIZES = (1e-5, 5e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
CURVE = [10**(k/8) for k in range(-32, -15)]          # 0.1 mm to 10 mm


def part_3(workers, own):
    title("3. Smearing: the noise of a cube relative to no smearing")
    jobs = [(a*s/EDGE, b*s/EDGE if b else 1e-6, own) for a, b in ((1, 1), (1, 0), (0, 1)) for s in SIZES]
    found = workers.map(smeared, jobs, chunksize=1)
    print("  length            "+"".join(f"{s*1e3:>9g} mm" for s in SIZES))
    for i, name in enumerate(("both smeared", "flashes only", "pull only")):
        print(f"  {name:<18}"+"".join(f"{v:12.4f}" for v in found[i*len(SIZES):(i+1)*len(SIZES)]))
    return dict(zip(CURVE, workers.map(smeared, [(s/EDGE, s/EDGE, own) for s in CURVE], chunksize=1)))


# 4 ----------------------------------------------------------------------------------------------------------------------------
# The mission (Armano et al. 2024, appendix C) averages m periodograms, so m times the estimate P divided by the true spectrum S
# follows the gamma distribution with the shape m. Its plots show the median and the central 68.3 percent of the posterior for S.

def gamma_below(a, x):
    """regularized lower incomplete gamma function"""
    front = math.exp(-x+a*math.log(x)-math.lgamma(a))
    if x < a+1:
        t = total = 1/a
        n = a
        while t > total*1e-16:
            n += 1
            t *= x/n
            total += t
        return total*front
    b = x+1-a
    c, d = 1e300, 1/b
    h = d
    for i in range(1, 100000):
        step = -i*(i-a)
        b += 2
        d = 1/(step*d+b)
        c = b+step/c
        h *= d*c
        if abs(d*c-1) < 1e-15:
            break
    return 1-front*h


def normal(p):
    """quantile of the normal distribution"""
    x = 0.
    for _ in range(60):
        x -= (.5*(1+math.erf(x/math.sqrt(2)))-p)/(math.exp(-x*x/2)/math.sqrt(2*math.pi))
    return x


def quantile(a, p):
    """quantile of the gamma distribution with shape a and scale 1"""
    x = a*max(.05, 1-1/(9*a)+normal(p)/(3*math.sqrt(a)))**3
    for _ in range(50):
        step = (gamma_below(a, x)-p)/math.exp(-x+(a-1)*math.log(x)-math.lgamma(a))
        x = max(x/3, x-step)
        if abs(step) < 1e-12*x:
            break
    return x


LOW, HIGH = .5-.6826894921/2, .5+.6826894921/2


def recover(low, median, high):
    """number of periodograms m and estimate P from the plotted amplitudes"""
    want = 2*math.log(high/low)
    m = 4/want**2
    for _ in range(30):
        have = math.log(quantile(m, HIGH)/quantile(m, LOW))
        m, old = max(.6, m*(have/want)**2), m
        if abs(m/old-1) < 1e-10:
            break
    return m, median**2*quantile(m, .5)/m


def segments(days, hertz):
    """half-overlapping stretches of the length 8/f (4/f for the lowest frequency) that fit into the run"""
    return math.floor(2*days*86400*hertz/(4 if hertz < 2e-5 else 8))-1


def processed(job):
    """T/S for simulated runs of 4.3 days with white Gaussian noise: Blackman-Harris windows of the length 8/f, half overlapping,
    at the two frequencies of the plateau, both from the same data"""
    seed, tries = job
    rng, dt, sets, out = random.Random(f"windows {seed}"), 50., [], []
    for hertz in (2.143e-3, 3.572e-3):
        n = round(8/hertz/dt)
        w = [.35875-.48829*math.cos(2*math.pi*i/n)+.14128*math.cos(4*math.pi*i/n)-.01168*math.cos(6*math.pi*i/n) for i in range(n)]
        turn = [2*math.pi*hertz*dt*i for i in range(n)]
        sets.append((n, [a*math.cos(t) for a, t in zip(w, turn)], [a*math.sin(t) for a, t in zip(w, turn)], 2*dt/sum(a*a for a in w)))
    for _ in range(tries):
        data, total, count = [rng.gauss(0, math.sqrt(.5/dt)) for _ in range(int(4.3*86400/dt))], 0., 0
        for n, c, d, scale in sets:
            for k in range(0, len(data)-n+1, n//2):
                piece = data[k:k+n]
                total += scale*(sum(map(float.__mul__, piece, c))**2+sum(map(float.__mul__, piece, d))**2)
                count += 1
        out.append((count, total))
    return out


def transient(t, a, b):
    """force of a transient that rises and decays with the times a and b, unit impulse"""
    return 0. if t < 0 else t/a/a*math.exp(-t/a) if abs(a-b) < 1e-6*a else (math.exp(-t/a)-math.exp(-t/b))/(a-b)


def fitted(job):
    """share of white noise that goes with one fitted transient a day, whose size, start and two decay times are free

    A least-squares fit takes out the part of the noise along the four directions in which these numbers change the data."""
    a, b, hertz, length = job
    dt, eps, starts, total = 10., 1e-3, 60, 0.
    n, pad = int(length/dt), int(6*max(a, b)/dt)
    w = [.35875-.48829*math.cos(2*math.pi*k/n)+.14128*math.cos(4*math.pi*k/n)-.01168*math.cos(6*math.pi*k/n) for k in range(n)]
    norm = sum(x*x for x in w)
    for s in range(starts):
        t0 = (-pad+(n+pad)*(s+.5)/starts)*dt
        lo = min(0, int(t0/dt)-2)
        times = [k*dt for k in range(lo, max(n, int(t0/dt)+pad)+1)]
        ways = [[transient(t-t0, a, b) for t in times]]
        for (d, p, q), (e, r, u) in (((dt, a, b), (-dt, a, b)), ((0, a*(1+eps), b), (0, a*(1-eps), b)), ((0, a, b*(1+eps)), (0, a, b*(1-eps)))):
            ways.append([transient(t-t0-d, p, q)-transient(t-t0-e, r, u) for t in times])
        basis = []
        for x in ways:
            size = math.sqrt(sum(v*v for v in x))
            for _ in range(2):
                for y in basis:
                    c = sum(map(float.__mul__, x, y))
                    x = [v-c*z for v, z in zip(x, y)]
            left = math.sqrt(sum(v*v for v in x))
            if left > 1e-6*size:
                basis.append([v/left for v in x])
        for y in basis:
            total += abs(sum(y[k-lo]*w[k]*cmath.exp(2j*math.pi*hertz*k*dt) for k in range(n)))**2/norm
    return total/starts*(n+pad)*dt/86400


def part_4(workers, formula):
    title("4. The spectra of 13 noise runs and the 95 percent limit")
    runs = {}
    with open(HERE.parent/"data"/"spectra.csv") as f:
        for row in csv.DictReader(f):
            hertz, days = float(row["mHz"])/1e3, float(row["days"])
            if row["low"]:
                m, power = recover(float(row["low"]), float(row["median"]), float(row["high"]))
            else:                                     # run 10 is a bitmap, its error bars are hidden by the markers
                m = segments(days, hertz)
                power = float(row["median"])**2*quantile(m, .5)/m
            runs.setdefault(int(row["run"]), dict(start=row["start"], days=days, points=[]))["points"].append((hertz, m, power))
    print("  number of periodograms, read off the error bars, and from the length of the run")
    for n in (3, 11):
        print(f"    run {n}: "+", ".join(f"{m:.2f} ({segments(runs[n]['days'], h)})" for h, m, _ in runs[n]["points"][:12]))
    trials = 1-.95**(1/len(runs))
    print(f"  one run alone: level .05; the quietest of {len(runs)} runs: level {trials:.5f} in each")
    print("  run  start        days    periodograms   P at 2.1 and 3.6 mHz   pooled P   95% limit   as one of 13   Lambda (kg^-1 s^-1)   lambda (s^-1), one run")
    out = []
    for n, run in sorted(runs.items()):
        band = [(m, p) for h, m, p in run["points"] if 2e-3 <= h <= 5e-3]
        m, total = sum(m for m, _ in band), sum(m*p for m, p in band)
        single, joint = total/quantile(m, .05), total/quantile(m, trials)
        out.append((joint, single, n, m, total/m))
        print(f"  {n:3d}  {run['start']}  {run['days']:4.1f}  {band[0][0]:7.0f} {band[1][0]:6.0f}   {band[0][1]:9.3f} {band[1][1]:9.3f}   {total/m:9.3f}   {single:9.3f}   {joint:9.3f}        {formula/(single*FM):.2e}              {formula/(single*FM)*M0:.2e}")
    joint, single, n, m, power = min(out)
    ten = next(r for r in out if r[2] == 10)
    print(f"  spectra in (fm/s^2)^2/Hz. The least limit is that of run {n}: {joint:.3f}, or {math.sqrt(joint):.3f} fm/s^2/sqrt(Hz)")
    limit = joint*1.01**2
    rate = formula/(limit*FM)
    print(f"  with 1 percent for the calibration of the applied force: S < {limit:.3f}, or {math.sqrt(limit):.3f} fm/s^2/sqrt(Hz)")
    print(f"  RESULT, 95 percent: Lambda > {rate:.3e} per kg and s, lambda > {rate*M0:.3e} per s")
    for name, s in (("no trial factor", single*1.01**2), ("February 2017 alone", ten[1]*1.01**2), ("published 1.74 +- 0.05", (1.74+1.645*.05)**2)):
        print(f"    {name:<24} S < {s:.3f}, Lambda > {formula/(s*FM):.2e}, lambda > {formula/(s*FM)*M0:.2e}")
    best = [(m*p/quantile(m, .05/26)*1.01**2, h) for h, m, p in runs[n]["points"] if 2e-3 <= h <= 5e-3]
    for s, h in best:
        print(f"    {1e3*h:.2f} mHz alone, one of 26  S < {s:.3f}, Lambda > {formula/(s*FM):.2e}, lambda > {formula/(s*FM)*M0:.2e}")
    print("    amplitudes too small by 0, 1, 2, 3, 5, 10 percent: lambda > "+", ".join(f"{formula/(joint*(1+e)**2*FM)*M0:.2e}" for e in (0, .01, .02, .03, .05, .1)))
    print(f"    central value of run {n}: {power:.3f}, Lambda = {formula/(power*FM):.2e}; of February 2017: {ten[4]:.3f}, {formula/(ten[4]*FM):.2e}")
    # one fitted transient a day, for the two frequencies and lengths of the stretches of data in run 11
    times = ((10, 20), (40, 85), (85, 86), (100, 300), (300, 900), (20, 2000), (1000, 3000))
    lost = workers.map(fitted, [(a, b, h, 8/h) for a, b in times for h in (2.143e-3, 3.572e-3)], chunksize=1)
    print("  noise power that goes with one fitted transient a day, percent, at 2.1 and 3.6 mHz: "
          + ", ".join(f"{100*lost[2*i]:.2f} {100*lost[2*i+1]:.2f} ({a}, {b} s)" for i, (a, b) in enumerate(times)))
    # Eq. (force) is an average over many records. A single record shows this noise only if it contains flashes.
    per, days = 2*MASS/M0, sum(run["days"] for run in runs.values())
    print(f"  flashes in the two cubes: {per:.3e} lambda per second, {per*runs[11]['days']*86400:.2e} lambda in run 11, {per*days*86400:.2e} lambda in all {days:.1f} days")
    few, field = math.log(20)/(per*runs[11]["days"]*86400), math.sqrt(formula*MASS/4)
    print(f"    run 11 contains a flash with a probability of 95 percent for lambda > {few:.1e}; at that rate a flash changes the velocity of its cube by {100*M0/few*field/MASS:.1f} cm/s,")
    print(f"    and a mass of 10 kg flashes {10/M0*few*86400:.1f} times a day; the star's bound for r_G = 50 um is {star(5e-5):.2e}")
    # coverage: the estimates of all runs drawn at random, first with no other noise at all, then with the noise that was seen
    rng, tries = random.Random("coverage"), 20000
    shape = [(m, quantile(m, trials), p) for _, _, _, m, p in out]
    for name, others in (("no other noise in any run", 0.), ("other noise as seen", 1.)):
        true = 2.5
        good = sum(min(max(true, others*p)*rng.gammavariate(m, 1)/q for m, q, p in shape) >= true for _ in range(tries))
        print(f"  coverage, {name}: the limit lies above the true level in {100*good/tries:.1f} percent of {tries} trials")
    # the same for one run with the mission's windows, whose stretches overlap and whose two frequencies share the data
    done = [r for part in workers.imap(processed, [(i, 100) for i in range(200)]) for r in part]
    for level in (.05, trials):
        q = quantile(done[0][0], level)
        low = sum(t < q for _, t in done)
        print(f"  windows as in the mission, level {level:.5f}: the limit of one run lies below the true level in {100*low/len(done):.2f} +- {100*math.sqrt(low)/len(done):.2f} percent of {len(done)} trials")
    figure = ["mHz ten tenlow tenhigh eleven elevenlow elevenhigh"]
    for a, b in zip(runs[10]["points"], runs[11]["points"]):
        cells = [f"{a[0]*1e3:.4g}"]
        for _, m, p in (a, b):
            v = [math.sqrt(m*p/quantile(m, q)) for q in (.5, HIGH, LOW)]
            cells += [f"{v[0]:.4f}", f"{v[0]-v[1]:.4f}", f"{v[2]-v[0]:.4f}"]
        figure.append(" ".join(cells))
    return rate, figure


# 5 ----------------------------------------------------------------------------------------------------------------------------

def star(r):
    """lambda from the heat of PSR J2144-3933 (Piccione 2026, Eq. for lambda_-): 13 km, 1.4 suns, 42,000 K"""
    return .064*G**2*M0*(1.4*SUN)**2/(STEFAN*4.2e4**4*13e3**5*r)


# X-ray limits on lambda/r_C^2 of the CSL model, 95 percent, and the density of the emitter: Arnquist et al. 2022 (0.494 +- 0.015), Aprile et al. 2026
GERMANIUM, XENON = (.494, 5327.), (3.7e-3, 2860.)


def radiation(r, source=XENON):
    """largest lambda of this model, scaled from the limit on the CSL model as in Piccione and Bassi (2025b), for r_C above the atomic spacing

    In CSL a flash rate grows with the square of the mass within r_C, here with the mass, so the same matter radiates less by
    the factor 4 (density/m0) (4 pi r_C^2)^(3/2)."""
    limit, density = source
    return limit*r*r*4*density/M0*(4*math.pi*r*r)**1.5


def roughness(w, reach, n=20000):
    """integral of |grad w|^2 for the normalized radial profile w, times the fifth power of its standard deviation along one axis"""
    h, norm, second, steep = reach/n, 0., 0., 0.
    for i in range(n):
        s = (i+.5)*h
        shell = 4*math.pi*s*s*h
        norm, second, steep = norm+shell*w(s), second+shell*w(s)*s*s/3, steep+shell*((w(s+h/2)-w(s-h/2))/h)**2
    return steep/norm**2*(second/norm)**2.5


def disk(r, h, R, m=160):
    """integral of 1/distance over a disk of radius R, at the height h and the distance r from its axis"""
    out = 0.
    for i in range(m):
        c = r*math.cos(math.pi*(i+.5)/m)
        a, b = math.sqrt(r*r+h*h), math.sqrt(R*R-2*R*c+r*r+h*h)
        out += b-a+c*math.log((b+R-c)/(a-c))
    return 2*math.pi*out/m


def part_5(formula, rate, curve):
    title("5. The neutron star, X-rays and LIGO")
    lam = rate*M0
    print("  lambda (1/s) from the star:  "+", ".join(f"{star(r):.2e} at {r:g} m" for r in (1e-10, 1e-9, 1e-7, 1e-6, 5e-5)))
    print(f"  LISA Pathfinder / star:      {lam/star(1e-7):.0f} at 100 nm, {lam/star(1e-6):.0f} at 1 um, {lam/star(5e-5):.0f} at 50 um; equal at {1e-6*star(1e-6)/lam*1e9:.1f} nm")
    print(f"    if at most 1 percent of the star's light were this heat: {lam/(100*star(5e-5)):.0f} at 50 um; equal at {1e-6*100*star(1e-6)/lam*1e6:.1f} um")
    for r in (1e-7, 1e-6, 1e-5, 5e-5):
        print(f"    noise of the test masses if lambda sat at the star's bound for r_G = {r:g} m: {math.sqrt(formula/(star(r)/M0)/FM):6.1f} fm/s^2/sqrt(Hz)")
    for name, source in (("XENONnT", XENON), ("Majorana", GERMANIUM)):
        top = radiation(1e-9, source)
        print(f"  X-rays, {name}: lambda < {top:.2e} (r_C/nm)^5 per s; it meets the bound above at r_C = {(lam/top)**.2:.2f} nm, and the star's for r_G = r_C at {(star(1e-9)/top)**(1/6):.2f} nm")
    print("    window for lambda: "+", ".join(f"{lam:.1e} to {radiation(r):.1e} per s at r_C = {r*1e9:g} nm" for r in (1e-8, 1e-7, 1e-6)))
    # Piccione and Bassi (2025b) ask that a graphene disk with a radius of 10 um, 1e10 carbon atoms, localize over that distance within 10 ms
    seen = [1/(1e-2*1e10*12*(1-math.exp(-(1e-5/r)**2/8))) for r in (1e-8, 1e-6, 1e-5, 5e-5)]
    print(f"  requirement that a visible disk localize within 10 ms: lambda > {seen[0]:.2e}, {seen[1]:.2e}, {seen[2]:.2e}, {seen[3]:.2e} at r_C = 0.01, 1, 10, 50 um; {seen[0]/lam:.0f} times the bound above; with XENONnT r_C > {(seen[0]/radiation(1e-9))**.2:.1f} nm")
    single = (2*131.3*M0/(4*XENON[1]*(4*math.pi)**1.5))**(1/3)
    print(f"    below {single*1e9:.3f} nm, where the two limits meet, nuclei flash one by one: lambda < {2*131.3*XENON[0]:.2f} m^-2 s^-1 r_C^2, or {2*131.3*XENON[0]*1e-20:.0e} per s at 0.1 nm")
    # The radiation grows with the integral of |grad w|^2 over the profile w. For a given standard deviation r along each axis it is
    # least for w proportional to (1 - s^2/9r^2)^2 inside 3 r: -div grad w is a - b s^2 there and zero, thus more than that, outside.
    # Every v with the same norm and standard deviation then has a larger integral of grad w . grad v than w itself.
    raw = formula/(RAW**2*FM)*M0
    shapes = [("Gaussian", lambda s: math.exp(-s*s/2), 12.), ("least", lambda s: max(0., 1-s*s)**2, 1.), ("exponential", lambda s: math.exp(-s), 40.)]
    found = [(name, roughness(w, reach)) for name, w, reach in shapes]
    print(f"  shape of the profile, integral of |grad w|^2 in units of r^-5: " + ", ".join(f"{name} {v:.5f}" for name, v in found)
          + f"; closed forms {1.5/(4*math.pi)**1.5:.5f}, {35/(486*math.pi):.5f}, {1/(2*math.pi):.5f}")
    for name, v in found:
        less, top = found[0][1]/v, radiation(1e-9)
        print(f"    {name:<12} X-ray limit {less:.3f} times the Gaussian one, {top*less:.2e} (r_C/nm)^5 per s: r_C > {(lam/top/less)**.2:.2f} nm, with the bound from raw telemetry {(raw/top/less)**.2:.2f} nm;")
        print(f"    {'':<12} with the star and r_G = r_C {(star(1e-9)/top/less)**(1/6):.2f} nm; with germanium {(lam/radiation(1e-9, GERMANIUM)/less)**.2:.2f} nm; with the visible disk {(seen[0]/top/less)**.2:.1f} nm")
    print(f"  raw telemetry alone, {RAW} fm/s^2/sqrt(Hz): Lambda > {raw/M0:.3e}, lambda > {raw:.3e}, {lam/raw:.2f} times below the bound of part 4; equal to the star's at {1e-6*star(1e-6)/raw*1e9:.1f} nm;")
    print(f"    {raw/star(1e-7):.1f}, {raw/star(1e-6):.0f} and {raw/star(5e-5):.0f} times the star's at 100 nm, 1 um and 50 um")
    # LIGO: four mirrors of fused silica, 40 kg, radius 17 cm, 20 cm long, arms of 3994.5 m; strain from LIGO-T2000012-v2
    radius, long, mass = .17, .20, 40.
    pts, square = gauss(16), 0.
    for u, a in pts:
        r = radius*math.sqrt(u+.5)
        for z, b in pts:
            square += a*b*(disk(r, (.5-z)*long, radius)-disk(r, (.5+z)*long, radius))**2
    square *= (G*mass/(math.pi*radius**2*long))**2
    noise = 1.103e-23*3994.5*(2*math.pi*36.5)**2
    ligo = 8*square/(mass*noise**2)
    print(f"  LIGO Livingston, third run, 36.5 Hz: own field {math.sqrt(square):.2e} m/s^2 rms, noise {noise:.2e} m/s^2/sqrt(Hz): Lambda > {ligo:.1e}, lambda > {ligo*M0:.1e} ({rate/ligo:.0f} times below LISA Pathfinder)")
    return ["r pathfinder", f"1e-10 {lam:.4e}"]+[f"{r:.4e} {lam*share:.4e}" for r, share in curve.items()]


# 6 ----------------------------------------------------------------------------------------------------------------------------

def part_6(own, formula, rate):
    title("6. What was left out, and what the result assumes")
    lam = rate*M0
    # Two tungsten masses beside the cubes, 4 kg in all, pull them apart by 50.31 nm/s^2 (Armano et al. 2016). Their flashes give
    # a relative kick whose mean is fixed by that number, and the mean of a square is at least the square of the mean.
    tungsten = 2*(50.31e-9)**2/4.
    print(f"  tungsten beside the cubes: at least {tungsten:.2e}/Lambda, {100*tungsten/formula:.1f} percent more; with it Lambda > {rate*(1+tungsten/formula):.2e}, lambda > {lam*(1+tungsten/formula):.2e}")
    # The housings enclose the cubes with gaps of 3 to 4 mm (Armano et al. 2024). Example: walls of 5 mm with half the cubes' density, 4 mm away.
    a, b = .5+.004/EDGE, .5+.009/EDGE
    walls = 0.
    for box, share in (((b, b, b), 1), ((a, a, a), -1)):      # the box out to the outer faces minus the box out to the inner faces, without the cube
        edges = [[-v]+[e for e in (-a, -.5, 0., .5, a) if -v < e < v]+[v] for v in box]
        places = [pieces(e, 6) for e in edges]
        for x, u in places[0]:
            for y, v in places[1]:
                for z, w in places[2]:
                    if max(abs(x), abs(y), abs(z)) > .5:
                        walls += share*u*v*w*field(x, y, z)**2
    print(f"  housings, 5 mm thick, half as dense as the cubes, 4 mm away: {100*.5*walls/own:.0f} percent more")
    for r in (1e-10, 5e-9):
        print(f"  kick of the localization itself, at most hbar/(2 r_C) per flash: for r_C = {r:g} m {100*(HBAR/2/r)**2/(own*(UNIT/rate)**2):.1e} percent of the noise")
    atom = G*197*M0
    peak = max((math.erf(x/math.sqrt(2))-math.sqrt(2/math.pi)*x*math.exp(-x*x/2))/x/x for x in (k/1000 for k in range(500, 3000)))
    print(f"  a gold nucleus smeared over 0.1 nm: field up to {peak*atom/1e-20:.1e} m/s^2, against {math.sqrt(own)*UNIT:.1e} for the cube")
    bare = 4*(G*NUCLEUS/BALL**2)**2*NUCLEUS/(5*NUCLEUS*MASS)
    print(f"  bare nuclei without any smearing, balls of {BALL*1e15:.1f} fm, each pulled by its own flashes only: {bare/formula:.1f} times the noise of the whole cubes, so lambda > {lam*bare/formula:.1e}")
    # a local discrete model with the diffusion coefficient D has the noise of this one with m0/(2 lambda) = D l_P^3/m_P
    print(f"    earlier limits on this coefficient, for nuclei of 1 fm: 0.1 kg s (Oppenheim et al. 2023) is lambda > {M0/.2:.1e}, 1e-16 kg s (Janse et al. 2024) is lambda > {M0/2e-16:.1e}")
    near = 4*math.pi*(G*NUCLEUS)**2/BALL*1.2/3/(2*math.pi)**1.5
    print(f"    with the flashes smeared over r_C this part equals that of the whole cube at r_C = {(near/(own*UNIT**2))**(1/3):.1e} m")
    print(f"  flashes in one cube: {rate*MASS:.1e} per s; each gives it {math.sqrt(own)*UNIT/(rate*MASS):.1e} m/s")
    # Lee et al. 2020: spheres on a turntable, at 10/3 of the 0.0184 rad/s of the pendulum, gave (2.137 +- 0.009) fN m on the nominal
    # scale of the instrument, against (2.112 +- 0.005) fN m by Newton's law. This leaves no room for a loss of 2 percent.
    turn = 10/3*.0184
    lag = math.sqrt(1/.98**2-1)/turn
    print(f"  gravity that lags by an exponential time t: a torque at {1e3*turn/(2*math.pi):.1f} mHz loses 2 percent for t = {lag:.1f} s, and the noise at 3.6 mHz then falls by {100*(1-1/(1+(2*math.pi*3.572e-3*lag)**2)):.1f} percent; ten times less noise at 2 mHz needs t = {3/(2*math.pi*2e-3)/60:.0f} minutes")
    # If the matter that flashes took the recoil, each flash of a sphere on the ground would give it G m0/lambda times the field of the
    # Earth. Its flashes and those of the Earth would then pull with twice Newton's force, so that each pull has to be halved.
    ball, ground, quiet = .0172, 9.81, 1e-9           # sphere of a superconducting gravimeter in kg, m/s^2, m/s^2/sqrt(Hz) from 1 to 8 mHz
    shaken = math.sqrt(ground**2/(2*rate*ball))
    print(f"  recoil on the matter that flashes: a sphere of {1e3*ball:.1f} g on the ground gets {1e9*shaken:.0f} nm/s^2/sqrt(Hz) at the bound of part 4, {shaken/quiet:.0f} times the noise of a superconducting gravimeter; less than that needs lambda > {lam*(shaken/quiet)**2:.1e}")
    shares = []
    for n in (1, 2, 4, 8):                            # every small cell of the cube flashes like clockwork, at random places in it
        pts, inner = gauss(5 if n > 1 else 14), 0.
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    f = [(a*b*c, field((i+.5+x)/n-.5, (j+.5+y)/n-.5, (k+.5+z)/n-.5)) for x, a in pts for y, b in pts for z, c in pts]
                    m = sum(w*v for w, v in f)
                    inner += sum(w*(v-m)**2 for w, v in f)
        shares.append(inner/n**3/own)
    print("  flashes as regular as a clock in every cell: noise left with 1, 2, 4, 8 cells along the edge: "+", ".join(f"{s:.4f}" for s in shares)
          + f"; ten times less needs cells of {EDGE/math.sqrt(64*shares[3]*10)*1e3:.0f} mm")
    print("  coherence that a small object in two places loses with each of its flashes, at a distance of 1, 2, 3, 4, 5 r_C: "+", ".join(f"{1-math.exp(-d*d/8):.2f}" for d in (1, 2, 3, 4, 5)))
    print("  superpositions wider than the object and several r_C lose their coherence at the rate Lambda m")
    for name, m, t in (("1e-14 kg for 2.5 s", 1e-14, 2.5), ("1e10 u for 100 s", 1.6605e-17, 100.), ("170,000 u for 12 ms", 1.7e5*1.6605e-27, .012)):
        print(f"    {name:<20} Lambda m > {rate*m:.1e} per s, at least {rate*m*t:.1e} flashes on average")
    print(f"    one flash on average: mass x time = {1/rate:.1e} kg s")


# 7 ----------------------------------------------------------------------------------------------------------------------------

def sphere(x):
    """K_G: a uniform ball in two places x diameters apart loses coherence through its own pull at the rate G^2 m0 M^3 K/(lambda hbar^2 R^2)"""
    return x*x*(1-x)**4*(4+x)/10


def part_7():
    title("7. A sphere in two places")
    print("  shift/diameter    integral over the overlap    x^2 (1-x)^4 (4+x)/10    closed form as printed in 2025    ratio    integral with three slips")
    for x in (.001, .05, .1, .3, .6):
        n, total = 20000, 0.
        for i in range(n):                            # overlap of two unit balls at +-x along z: slices of radius^2 1 - (z + x)^2
            z = (i+.5)/n*(1-x)
            total += 2*z*z*math.pi*(1-(z+x)**2)*(1-x)/n
        k = 3/(8*math.pi)*4*x*x*total
        printed = x*x/2*((3+60*x*x)*math.acos(x)-x*math.sqrt(1-x*x)*(13+50*x*x))
        # The printed form is what its Eqs. (F10) and (F11) give with a prefactor twice too large, 2 z.D with the wrong sign,
        # and the factor rho of the volume element left out of the last step.
        top, total = math.sqrt(1-x*x), 0.
        for i in range(n):
            half = math.sqrt(1-((i+.5)/n*top)**2)
            total += ((x+half)**3-(3*x-half)**3)/3*top/n
        print(f"  {x:14.3f}    {k:24.4e}    {sphere(x):20.4e}    {printed:30.4e}    {printed/sphere(x):5.2f}    {6*x*x*total:25.4e}")
    print("  small shifts: K = (2/5) x^2, which is D^2 S_F/(4 hbar^2) with S_F = 2 M <g^2>/Lambda and <g^2> = (G M/R^2)^2/5")


# 8 ----------------------------------------------------------------------------------------------------------------------------
# With the localization alone, the master equation of this model contains -(lambda/2 m0) [sqrt(mu), [sqrt(mu), rho]], integrated over x.
# Where the density is nearly uniform, sqrt(mu) changes by d(mu)/(2 sqrt(density)), and this becomes the term of the CSL model.

# electrons and radius in angstrom for the shells of xenon, Aprile et al. 2026, table S1
SHELLS = [(2, .015), (2, .064), (6, .055), (2, .170), (6, .165), (10, .149), (2, .395), (6, .412), (10, .461), (2, 1.024), (6, 1.231)]
KEV = 1.973269804e-10                                 # hbar c in keV m


def atom(energy, r=None):
    """radiation of a xenon atom in the CSL model in units of a single charge, with the interference of all charges; r: collapse length"""
    def pair(d):
        x = d*energy/KEV
        fall = 1. if r is None else math.exp(-d*d/(4*r*r))*(1-d*d/(6*r*r))
        return (math.sin(x)/x if x else 1.)*fall
    shells = [(n, a*1e-10) for n, a in SHELLS]
    out = 54**2+54.
    for i, (n, a) in enumerate(shells):
        out += n*(n-1)*pair(1.25*a)-2*54*n*pair(a)+sum(2*n*k*pair(1.04*abs(a-b)) for k, b in shells[:i])
    return out


def lattice(s, d, n=600):
    """product of the gradients of sqrt(mu) for two atoms of a cubic lattice, d apart, relative to a uniform density; r_C = s spacings"""
    def bell(u):
        return math.exp(-u*u/(2*s*s))/(math.sqrt(2*math.pi)*s)
    reach, x, x0, y, y0 = int(9*s)+2, 0., 0., 0., 0.
    for k in range(n):
        u = 8*s*(2*(k+.5)/n-1)
        density = sum(bell(u-j) for j in range(-reach, reach+1))
        a, b = u*(u-d)*bell(u)*bell(u-d), bell(u)**2
        x, x0, y, y0 = x+a/density, x0+a, y+b/density, y0+b
    return x*y*y/(x0*y0*y0)


def part_8():
    title("8. The X-ray limit in matter made of atoms")
    spacing = (131.29*1.66054e-27/XENON[1])**(1/3)
    print(f"  cubic lattice with the density of liquid xenon, spacing {spacing*1e9:.2f} nm: exact product of the gradients of sqrt(mu) over that in a uniform density")
    for r in (1e-10, 2.1e-10, 4.2e-10, 1.8e-9, 5.4e-9):
        print(f"    r_C = {r*1e9:5.2f} nm: same atom {lattice(r/spacing, 0.):.6f}, atoms half a spacing apart {lattice(r/spacing, .5):.6f}, a spacing apart {lattice(r/spacing, 1.):.6f}")
    r = 5.4e-9
    count = (r/spacing)**3
    print(f"    at 5.4 nm one atom makes up {100/count/(2*math.pi)**1.5:.3f} percent of the density at its place; atoms placed at random would vary it by {100/math.sqrt(count*(4*math.pi)**1.5):.1f} percent")
    print("  spectrum of XENONnT, simplified for large r_C, against the full expression (Piscicchia et al. 2024), 1 to 140 keV")
    grid = [k/10 for k in range(10, 1401)]
    for r in (1.15e-8, 5.38e-9, 1.79e-9):
        off = max((abs(atom(e, r)/atom(e)-1), e) for e in grid)
        print(f"    r_C = {r*1e9:5.2f} nm: differs by at most {100*off[0]:.2f} percent, at {off[1]:.1f} keV")


# 9 ----------------------------------------------------------------------------------------------------------------------------
# Tilloy 2018: every particle, electrons included, flashes at the rate lambda. The operator exp(-(x - f)^2/(2 r_C^2)) spreads the
# flashes of a particle over r_C/sqrt(2) along each axis and changes its momentum with the variance hbar^2/(2 r_C^2) along each axis.

COUPLING, ELECTRON = 7.2973525693e-3, 9.1093837e-31   # fine structure constant, mass of the electron
EQUAL = 5.15e-6                                       # limit on lambda/r_C^2 for equal rates from radiated X rays, 95 percent, Arnquist et al. 2022
MEASURED = 15.8                                       # events per tonne, year and keV in liquid xenon, average between 1 and 30 keV, Aprile et al. 2022
ABSORBED = 2.465                                      # energy-absorption coefficient of xenon at 20 keV in m^2/kg, NIST database 126
EDGE_GE = ((11.1031, 19.81), (15., 9.152), (20., 4.222))   # attenuation coefficient of germanium above the K edge: keV, m^2/kg, NIST
SHARE_K = 1-2.811/19.81                               # share of the K shell, from the jump at the edge
HARTREE = ((11.1031, 5370), (12., 4000), (16., 1500)) # events per keV, kg and day from the K shell of germanium for lambda/r_C^2 = 0.01, Pearle et al. 1999
FITS = (30e-6, 44.34e-6)                              # largest Gaussian smearing of each body from tests of Newton's law, lower end in Caponi 2026, upper end in Vourc'h 2026
PATTERN = 120/26e-3                                   # least wave number of the 120-fold pattern of Lee et al. 2020, whose diameter is 52 mm


def ionized(k, absorption, energy):
    """events per keV, kg and day from electrons that flashes knock out of atoms; k is the flash rate of one electron over r_C^2

    A flash excites an electron through the same dipole matrix element as an X ray, so the photoelectric absorption gives the rate.
    With the sum rule for the absorption, 2 pi^2 alpha hbar^2/m per electron, all energies together give the heating of a free
    electron, 3 k hbar^2/(4 m)."""
    return 3*k*absorption/(8*math.pi**2*COUPLING*energy)*86400


def germanium(energy):
    (a, x), (b, y) = EDGE_GE[:2] if energy < EDGE_GE[1][0] else EDGE_GE[1:]
    return SHARE_K*x*(energy/a)**(math.log(y/x)/math.log(b/a))


def part_9(own, rate, formula):
    title("9. The GRW model with gravitating flashes")
    lam, raw, light = rate*M0, formula/(RAW**2*FM)*M0, 2.99792458e8
    # a sudden change of velocity by v radiates (2 alpha/3 pi) (v/c)^2 dE/E photons (soft-photon formula)
    each = 2*COUPLING/(3*math.pi)*3*HBAR**2/2/(ELECTRON*light)**2
    atoms = 1/((.88*75.92+.12*73.9)*1.66054e-27)
    print(f"  electrons: {each:.3e} (lambda/r_C^2) dE/E photons per second each; 30 for each atom of enriched germanium give {each*30*atoms*EQUAL*86400:.4f} /(kg day) at {EQUAL:.2e} (published limit 0.0368)")
    print(f"  the customary values, 1e-16 per s and 100 nm, exceed the limit from germanium {1e-2/EQUAL:.0f} times")
    print(f"    with the bound of part 4, equal rates: r_C > {1e3*math.sqrt(lam/EQUAL):.2f} mm; rates in proportion to the mass: r_C > {1e6*math.sqrt(lam/EQUAL*ELECTRON/M0):.0f} um")
    print("  electrons knocked out of atoms, K shell of germanium: this formula over the calculation of Pearle et al. " + ", ".join(f"{ionized(1e-2, germanium(e), e)/r:.2f} at {e:.1f} keV" for e, r in HARTREE))
    most = MEASURED/(1000*365.25)/ionized(1., ABSORBED, 20.)
    print(f"  all events in xenon at 20 keV from flashes: rate of one electron over r_C^2 < {most:.2e}; the customary values exceed this {1e-2/most:.1e} times")
    print(f"    with the bound of part 4, equal rates: r_C > {1e2*math.sqrt(lam/most):.1f} cm; rates in proportion to the mass: r_C > {1e3*math.sqrt(lam/most*ELECTRON/M0):.2f} mm")
    print(f"  the flash must be shorter than hbar/E: {HBAR/(20e3*1.602176634e-19):.1e} s at 20 keV")
    # the flashes of a particle are spread over r_C/sqrt(2) along each axis; this multiplies a signal of the wave number k by exp(-k^2 r_C^2/4)
    print(f"  smearing by s takes 2 percent from the finest pattern of Lee et al. for s = {1e6*math.sqrt(-2*math.log(.98))/PATTERN:.0f} um")
    print(f"  at r_C = {1e3*math.sqrt(lam/most*ELECTRON/M0):.2f} mm this pattern keeps {math.exp(-PATTERN**2*lam/most*ELECTRON/M0/4):.1e} of its signal; fits to the data allow r_C < {2e6*FITS[0]:.0f} to {2e6*FITS[1]:.0f} um")
    for name, share in (("equal rates", 1.), ("rates in proportion to the mass", ELECTRON/M0)):
        k = share*lam/(2*FITS[1])**2
        print(f"    {name}, r_C = {2e6*FITS[1]:.0f} um: {ionized(k, ABSORBED, 20.):.2g} events per keV, kg and day at 20 keV, {k/most:.3g} times the measured rate")
    print(f"    the same with the bound from raw telemetry: rates in proportion to the mass need r_C > {1e3*math.sqrt(raw/most*ELECTRON/M0):.2f} mm, where the pattern keeps {math.exp(-PATTERN**2*raw/most*ELECTRON/M0/4):.1e} of its signal")
    print(f"  the star in place of the bound of part 4: lambda > {star(1e-15):.1e} for a pull smeared over 1 fm; at 50 um equal rates still need r_C > {1e3*math.sqrt(star(5e-5)/most):.1f} mm,")
    print(f"    and rates in proportion to the mass leave no r_C below {2e6*FITS[1]:.0f} um if r_G < {1e6*star(1.)*ELECTRON/M0/(most*(2*FITS[1])**2):.1f} um")


if __name__ == "__main__":
    with Pool(8) as workers:
        own, pair = part_1()
        part_2(workers, pair)
        curve = part_3(workers, own)
        rate, spectra = part_4(workers, pair)
    bounds = part_5(pair, rate, curve)
    part_6(own, pair, rate)
    part_7()
    part_8()
    part_9(own, rate, pair)
    title("10. The data of the two figures")
    print("\n".join(["figure 1"]+spectra+["figure 2"]+bounds))
