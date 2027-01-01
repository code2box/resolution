/* Hidden flash noise in the telemetry of LISA Pathfinder.

   lower-bound-v3.tex takes its limit on the flash noise from published spectra of the relative acceleration of two test
   masses. This program tests whether an analysis of that kind finds a flash noise that is really there. It adds a known
   white noise to the recorded positions and forces and runs the whole analysis on the altered columns.

   The analysis, the same for untouched and altered data:
     1  acceleration: second difference of the laser reading of the distance between the test masses, plus the stiffness
        times that reading, minus the recorded control force over the mass. Nothing here is fitted.
     2  pickup: motions in the other directions leak into this acceleration. A least-squares fit on 30 series made of the
        other channels, at 1 to 30 mHz, removes them.
     3  transients: a filter looks for short pushes. They are cut out, or fitted and subtracted. Then back to 2, until the
        filter finds nothing new.
     4  level: the mean power in Blackman-Harris windows at 2.143 and 3.572 mHz, and from it the 95 percent upper limit.
        This is the method of the paper.

   The hidden signal: white Gaussian relative acceleration n(t). Its effect on the recorded columns follows from the
   control loop, x'' + w x = n + F/m with F/m = H x, where H is the measured response of the controller. The altered
   columns are rounded to 32 bits, as the telemetry is.

   hidden-signal show   [options]            t0 t1 file...    the data as they are
   hidden-signal tone   MHZ                  t0 t1 file...    how well the recorded force explains the motion at a test tone
   hidden-signal hide   DIR COUNT SEED       t0 t1 file...    altered copies with secret strengths; seed 0 draws one
   hidden-signal find   DIR COUNT [options]  t0 t1 file...    the analysis of altered copies; it does not read the strengths
   hidden-signal trials SEED COUNT STRENGTHS [options]  t0 t1 file...    many hidden signals, one line of numbers for each
   options: fit (fit and subtract transients), swallow (a wrong analysis that also fits the laser reading and the control
   force), series=N (only the first N pickup series), pushes=N (add N transients at random), gain=G and delay=S (true
   strength and lateness of the control force)

   Files: weekly telemetry files of the mission in the FITS format, from heasarc.gsfc.nasa.gov/FTP/lpf/data/fits/. Times in
   seconds since 2000-01-01 00:00 UTC, strengths in fm s^-2 Hz^-1/2. gcc -O3 -o hidden-signal hidden-signal.c -lm */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef double complex cplx;

#define MASS 1.928          /* kg, one test mass */
#define STIFFNESS (-4.5e-7) /* s^-2, of test mass 2 against the craft, measured by the mission */
#define LEVEL_A 2.143e-3    /* Hz, the two frequencies of the paper */
#define LEVEL_B 3.572e-3
#define PERIODS 8           /* a window of the level lasts this many periods */
#define FIT 8192            /* s, windows of the pickup fit */
#define FIT_LOW 1e-3        /* Hz, band of the pickup fit */
#define FIT_HIGH 3e-2
#define HAT 60              /* s, width of the filter for transients */
#define SIGMAS 5            /* its threshold */
#define BEFORE 900          /* s cut out before and after a transient */
#define AFTER 3000
#define STEP 10             /* s, raster of the search for transients and of their fit */
#define SMOOTH 10.          /* s, low-pass in front of the fit of a transient */
#define NINE 9              /* number of stretches from which the quietest is taken */
#define MAXK 34

static void die(const char *a, const char *b) { fprintf(stderr, "%s %s\n", a, b); exit(1); }
static void *room(size_t size) { void *p = calloc(size ? size : 1, 1); if (!p) die("out of", "memory"); return p; }
static double power(cplx z) { return creal(z)*creal(z)+cimag(z)*cimag(z); }
static double dot(const double *a, const double *b, long m) /* four sums side by side: fast, and the same on every computer */
{
  double s[4] = {0};
  long i = 0;
  for (; i+4 <= m; i += 4) for (int j = 0; j < 4; j++) s[j] += a[i+j]*b[i+j];
  for (; i < m; i++) s[0] += a[i]*b[i];
  return s[0]+s[1]+(s[2]+s[3]);
}

/* ------------------------------------------------------------------------------------------------------- telemetry --- */

enum { TIME, X1, Y1, Z1, TH1, ET1, PH1, X2, Y2, Z2, TH2, ET2, PH2, N1X, N1Y, N1Z, F2X, F2Y, F2Z, N2X, N2Y, N2Z, COLUMNS };
static const char *CODE[COLUMNS] = {
  "TIMSCI01",                                                             /* seconds since 2000 */
  "DST11061", "DST11062", "DST11063", "DST11064", "DST11065", "DST11066", /* test mass 1: three positions, three angles */
  "DST11067", "DST11068", "DST11069", "DST11070", "DST11071", "DST11072", /* test mass 2; its x is the laser reading of the distance */
  "DST11080", "DST11081", "DST11082",                                     /* torques on test mass 1 */
  "DST11083", "DST11084", "DST11085", "DST11086", "DST11087", "DST11088" }; /* forces and torques on test mass 2 */

typedef struct { off_t data; long rows, width, at[COLUMNS]; char form[COLUMNS]; } Table;
typedef struct { long n; double start; double *c[COLUMNS]; unsigned char *ok; } Run; /* one value a second; ok = 0 in gaps */

/* value of a header card, without quotes; 0 if there is no such card */
static int card(const char *head, long cards, const char *key, char *out)
{
  char want[9];
  snprintf(want, 9, "%-8s", key);
  for (long i = 0; i < cards; i++) {
    const char *c = head+80*i;
    if (strncmp(c, want, 8) || c[8] != '=') continue;
    int a = 10, n = 0;
    while (a < 79 && c[a] == ' ') a++;
    int quoted = c[a] == '\'';
    for (a += quoted; a < 80 && c[a] != (quoted ? '\'' : ' ') && c[a] != '/' && c[a] != ' '; a++) out[n++] = c[a];
    out[n] = 0;
    return 1;
  }
  return 0;
}

/* find the table of the readings taken once a second, and in it our columns */
static Table table_of(FILE *f, const char *path)
{
  off_t pos = 0;
  char v[81], key[24];
  for (;;) {
    char *head = 0;
    long cards = 0;
    int end = 0;
    if (fseeko(f, pos, SEEK_SET)) die("cannot read", path);
    while (!end) {
      head = realloc(head, 80*(cards+36));
      if (!head || cards > 100000 || fread(head+80*cards, 80, 36, f) != 36) die("no science table in", path);
      for (int i = 0; i < 36; i++) end |= !strncmp(head+80*(cards+i), "END     ", 8);
      cards += 36;
    }
    off_t data = ftello(f), size = card(head, cards, "BITPIX", v) ? labs(atol(v))/8 : 0;
    int axes = card(head, cards, "NAXIS", v) ? atoi(v) : 0;
    for (int i = 1; i <= axes; i++) { snprintf(key, 24, "NAXIS%d", i); if (card(head, cards, key, v)) size *= atol(v); }
    if (!axes) size = 0;
    if (card(head, cards, "EXTNAME", v) && !strcmp(v, "SCI_SCIENCE_1Hz")) {
      Table t = { .data = data };
      card(head, cards, "NAXIS1", v), t.width = atol(v);
      card(head, cards, "NAXIS2", v), t.rows = atol(v);
      for (int j = 0; j < COLUMNS; j++) t.at[j] = -1;
      long at = 0;
      for (int i = 1; snprintf(key, 24, "TFORM%d", i), card(head, cards, key, v); i++) {
        char form = v[strlen(v)-1], name[81] = "";
        long count = strlen(v) > 1 ? atol(v) : 1, bytes = form == 'D' ? 8 : form == 'E' || form == 'J' ? 4 : form == 'I' ? 2 : 1;
        snprintf(key, 24, "TTYPE%d", i), card(head, cards, key, name);
        for (int j = 0; j < COLUMNS; j++) if (!strcmp(name, CODE[j])) t.at[j] = at, t.form[j] = form;
        at += count*bytes;
      }
      for (int j = 0; j < COLUMNS; j++) if (t.at[j] < 0) die("a column is missing in", path);
      if (at != t.width) die("unexpected row length in", path);
      free(head);
      return t;
    }
    free(head);
    pos = data+(size+2879)/2880*2880;
  }
}

static double number(const unsigned char *p, char form) /* big-endian */
{
  int bytes = form == 'D' ? 8 : form == 'E' ? 4 : 0;
  uint64_t u = 0;
  for (int i = 0; i < bytes; i++) u = u<<8|p[i];
  if (bytes == 8) { double d; memcpy(&d, &u, 8); return d; }
  if (bytes == 4) { float e; uint32_t w = (uint32_t)u; memcpy(&e, &w, 4); return e; }
  die("unexpected number format", "");
  return 0;
}

/* put the rows from t0 to t1 on a raster of one second; bridge holes of up to five seconds with a straight line */
static Run load(double t0, double t1, int files, char **path)
{
  Run r = { .n = (long)floor(t1-t0)+1, .start = t0 };
  for (int j = 0; j < COLUMNS; j++) r.c[j] = room(r.n*sizeof(double));
  r.ok = room(r.n);
  for (int k = 0; k < files; k++) {
    FILE *f = fopen(path[k], "rb");
    if (!f) die("cannot open", path[k]);
    Table t = table_of(f, path[k]);
    long block = 4096;
    unsigned char *b = room(block*t.width);
    for (long a = 0; a < t.rows; a += block) {
      long m = t.rows-a < block ? t.rows-a : block;
      if (fseeko(f, t.data+a*t.width, SEEK_SET) || (long)fread(b, t.width, m, f) != m) die("file is cut short:", path[k]);
      if (number(b+(m-1)*t.width+t.at[TIME], 'D') < t0-.5 || number(b+t.at[TIME], 'D') > t1+.5) continue;
      for (long i = 0; i < m; i++) {
        double time = number(b+i*t.width+t.at[TIME], 'D');
        if (!(time > t0-.5 && time < t1+.5)) continue;
        long q = lround(time-t0);
        if (q < 0 || q >= r.n) continue;
        for (int j = 0; j < COLUMNS; j++) r.c[j][q] = number(b+i*t.width+t.at[j], t.form[j]);
        r.ok[q] = 1;
      }
    }
    free(b);
    fclose(f);
  }
  for (long i = 0; i < r.n; i++) if (!r.ok[i]) {
    long e = i;
    while (e < r.n && !r.ok[e]) e++;
    if (i > 0 && e < r.n && e-i <= 5) for (long q = i; q < e; q++) {
      double u = (double)(q-i+1)/(e-i+1);
      for (int j = 0; j < COLUMNS; j++) r.c[j][q] = (1-u)*r.c[j][i-1]+u*r.c[j][e];
      r.ok[q] = 1;
    }
    i = e;
  }
  return r;
}

/* ------------------------------------------------------------------------------------------------------ transforms --- */

static void fft(cplx *a, int n) /* n a power of 2 */
{
  static cplx *turns[32];
  cplx *turn = turns[__builtin_ctz(n)];
  if (!turn) {
    turn = turns[__builtin_ctz(n)] = room(n/2*sizeof(cplx));
    for (int i = 0; i < n/2; i++) turn[i] = cexp(-2*M_PI*I*i/n);
  }
  for (int i = 1, j = 0; i < n; i++) {
    int b = n>>1;
    for (; j&b; b >>= 1) j ^= b;
    j ^= b;
    if (i < j) { cplx t = a[i]; a[i] = a[j]; a[j] = t; }
  }
  for (int l = 2; l <= n; l <<= 1) for (int i = 0, h = l/2, s = n/l; i < n; i += l) for (int k = 0; k < h; k++) {
    cplx u = a[i+k], v = a[i+k+h]*turn[k*s];
    a[i+k] = u+v, a[i+k+h] = u-v;
  }
}

static double blackman_harris(int i, int n)
{
  double a = 2*M_PI*i/n;
  return .35875-.48829*cos(a)+.14128*cos(2*a)-.01168*cos(3*a);
}

/* windowed transforms of x, and of y if there is one, for the bins low to low+bins-1 of m windows of n seconds. The square
   of an entry is a one-sided spectral density */
static void transforms(const double *x, const double *y, const long *start, int m, int n, int low, int bins, cplx *X, cplx *Y)
{
  static double *w, sum;
  static int planned;
  static cplx *a;
  if (planned != n) {
    free(w), free(a), w = room(n*sizeof(double)), a = room(n*sizeof(cplx)), planned = n, sum = 0;
    for (int i = 0; i < n; i++) w[i] = blackman_harris(i, n), sum += w[i]*w[i];
  }
  double unit = sqrt(2/sum);
  for (int j = 0; j < m; j++) {
    const double *u = x+start[j], *v = y ? y+start[j] : 0;
    double mu = 0, mv = 0;
    for (int i = 0; i < n; i++) mu += u[i], mv += v ? v[i] : 0;
    for (int i = 0; i < n; i++) a[i] = w[i]*(u[i]-mu/n+(v ? I*(v[i]-mv/n) : 0));
    fft(a, n);
    for (int k = 0; k < bins; k++) { /* two real series share one transform */
      cplx p = a[low+k], q = conj(a[n-low-k]);
      X[j*bins+k] = unit*.5*(p+q);
      if (Y) Y[j*bins+k] = unit*-.5*I*(p-q);
    }
  }
}

/* ------------------------------------------------------------------------------------------------------ statistics --- */

static double gamma_below(double a, double x)
{
  double front = exp(-x+a*log(x)-lgamma(a));
  if (x < a+1) {
    double t = 1/a, s = t;
    for (double n = a+1; t > s*1e-16; n++) t *= x/n, s += t;
    return s*front;
  }
  double b = x+1-a, c = 1e300, d = 1/b, h = d;
  for (int i = 1; i < 100000; i++) {
    double e = -i*(i-a);
    b += 2, d = 1/(e*d+b), c = b+e/c, h *= d*c;
    if (fabs(d*c-1) < 1e-15) break;
  }
  return 1-front*h;
}

/* upper limit on a white noise after m periodograms with the mean power p, with the chance alpha of being too low */
static double limit(double p, int m, double alpha)
{
  double low = 0, high = 2*m+20;
  for (int i = 0; i < 100; i++) { double x = (low+high)/2; if (gamma_below(m, x) < alpha) low = x; else high = x; }
  return p*m/low;
}

/* ------------------------------------------------------------------------------------------------------ transients --- */

/* a push that starts at once and dies away: impulse in m/s, two decay times in s */
typedef struct { double start, a, b, impulse; } Push;

static double push_at(const Push *q, double t)
{
  double u = t-q->start;
  return u <= 0 ? 0 : q->impulse*(exp(-u/q->a)-exp(-u/q->b))/(q->a-q->b);
}

/* exp(-t/a) for t > 0, seen through a Gaussian low-pass of SMOOTH seconds */
static double tail(double t, double a)
{
  double u = SMOOTH/a, e = (u-t/SMOOTH)/M_SQRT2;
  return t < -8*SMOOTH ? 0 : exp(.5*u*u-t/a)*(e < -6.5 ? 1 : .5*erfc(e));
}
static double smooth_push(const Push *q, double t)
{
  return q->impulse*(tail(t-q->start, q->a)-tail(t-q->start, q->b))/(q->a-q->b);
}

#define PATCH ((3600+9000)/STEP+1)
#define TERMS 5 /* a slow drift under the transient: polynomial with this many terms, fitted with it but not subtracted */
typedef struct { int m; double t[PATCH], y[PATCH], poly[TERMS][PATCH]; } Patch;

/* by how much a shape lowers the sum of squares, and with which size */
static double gain_of(const Patch *p, double *shape, double *size)
{
  for (int d = 0; d < TERMS; d++) {
    double c = dot(shape, p->poly[d], p->m);
    for (int i = 0; i < p->m; i++) shape[i] -= c*p->poly[d][i];
  }
  double ss = dot(shape, shape, p->m), sy = dot(shape, p->y, p->m);
  *size = ss > 0 ? sy/ss : 0;
  return ss > 0 ? sy*sy/ss : 0;
}
static double try_push(const Patch *p, Push *q)
{
  double s[PATCH];
  Push unit = *q;
  unit.impulse = 1;
  for (int i = 0; i < p->m; i++) s[i] = smooth_push(&unit, p->t[i]);
  return gain_of(p, s, &q->impulse);
}

/* fit start, decay times and impulse to the low-passed residual y around a peak; first on a grid, then by steps that shrink */
static int fit_push(const double *y, const unsigned char *good, long m, double t0, double peak, Push *q, int fresh)
{
  static Patch p;
  p.m = 0;
  for (long i = (long)((peak-t0-3600)/STEP); i < m && p.m < PATCH && t0+STEP*i <= peak+9000; i++) if (i >= 0 && good[i])
    p.t[p.m] = t0+STEP*i, p.y[p.m++] = y[i];
  if (p.m < 300) return 0;
  for (int d = 0; d < TERMS; d++) {
    for (int i = 0; i < p.m; i++) p.poly[d][i] = d ? p.poly[d-1][i]*(p.t[i]-peak-2700)/6300 : 1;
    for (int turn = 0; turn < 2; turn++) for (int e = 0; e < d; e++) {
      double c = dot(p.poly[d], p.poly[e], p.m);
      for (int i = 0; i < p.m; i++) p.poly[d][i] -= c*p.poly[e][i];
    }
    double c = 1/sqrt(dot(p.poly[d], p.poly[d], p.m));
    for (int i = 0; i < p.m; i++) p.poly[d][i] *= c;
  }
  for (int d = 0; d < TERMS; d++) {
    double c = dot(p.y, p.poly[d], p.m);
    for (int i = 0; i < p.m; i++) p.y[i] -= c*p.poly[d][i];
  }
  double best = -1;
  if (fresh) {
    enum { TIMES = 8, SHIFTS = 37 };
    static double decay[TIMES], table[TIMES][PATCH+2*SHIFTS+200], s[PATCH];
    static int made;
    int zero = 2*SHIFTS+20; /* table index of the time 0 after the start */
    if (!made) for (int k = 0; k < TIMES; k++) {
      decay[k] = 10*pow(300, k/(TIMES-1.));
      for (int i = 0; i < PATCH+2*SHIFTS+200; i++) table[k][i] = tail((i-zero)*STEP, decay[k]);
    }
    made = 1;
    for (int k = 0; k < TIMES; k++) for (int l = 0; l < k; l++) for (int h = 0; h < SHIFTS; h++) {
      double from = peak-600+2*STEP*h, size;
      for (int i = 0; i < p.m; i++) {
        long at = lround((p.t[i]-from)/STEP)+zero;
        s[i] = at < 0 ? 0 : (table[k][at]-table[l][at])/(decay[k]-decay[l]);
      }
      double g = gain_of(&p, s, &size);
      if (g > best) best = g, *q = (Push){ from, decay[k], decay[l], size };
    }
  } else best = try_push(&p, q);
  double move[3] = { fresh ? 10 : 2, fresh ? .4 : .1, fresh ? .4 : .1 };
  while (move[0] > .05) {
    int better = 0;
    for (int j = 0; j < 3; j++) for (int sign = -1; sign <= 1; sign += 2) {
      Push r = *q;
      if (j == 0) r.start += sign*move[0];
      if (j == 1) r.a *= exp(sign*move[1]);
      if (j == 2) r.b *= exp(sign*move[2]);
      if (r.b < 3 || r.a > 2e4 || r.a < 1.02*r.b || fabs(r.start-peak) > 1500) continue;
      double g = try_push(&p, &r);
      if (g > best) best = g, *q = r, better = 1;
    }
    if (!better) for (int j = 0; j < 3; j++) move[j] /= 2;
  }
  return 1;
}

/* -------------------------------------------------------------------------------------------------------- analysis --- */

typedef struct { int n, m; long *start; double *c, *s, unit; } Level; /* m windows of n seconds at one frequency */
typedef struct {
  Run run;
  long n;
  int k, fixed;                                      /* number of pickup series, without those added by swallow() */
  double *series[MAXK];                              /* the series, with mean 0 and variance 1 */
  int nw, low, bins;                                 /* the fit: number of windows, first bin, number of bins */
  long *start;
  cplx *S[MAXK];                                     /* transforms of the series */
  Level a, b;
  unsigned char *gap;
} Setup;
typedef struct {
  double pa, pb, p;                                  /* mean power at the two frequencies and over all windows */
  double one, nine;                                  /* 95 percent limits: for one stretch, and for the lowest of nine */
  int ma, mb, found, fitted;                         /* windows; transients */
  double at[64], size[64];                           /* transients that were found: time, and height in sigmas */
  Push push[64];                                     /* transients that were fitted */
} Result;

static Level level_of(double f, long n)
{
  Level v = { .n = (int)lround(PERIODS/f) };
  v.c = room(v.n*sizeof(double)), v.s = room(v.n*sizeof(double));
  double sum = 0;
  for (int i = 0; i < v.n; i++) {
    double w = blackman_harris(i, v.n), a = 2*M_PI*PERIODS*i/v.n;
    v.c[i] = w*cos(a), v.s[i] = -w*sin(a), sum += w*w;
  }
  v.unit = 2/sum;
  v.start = room((n/(v.n/2)+1)*sizeof(long));
  for (long s = 1; s+v.n < n; s += v.n/2) v.start[v.m++] = s;
  return v;
}
static cplx tone_in(const Level *v, const double *x) { return dot(x, v->c, v->n)+I*dot(x, v->s, v->n); }

static double *second_difference(const Run *r, const double *x) /* 0 next to a gap */
{
  double *y = room(r->n*sizeof(double));
  for (long i = 1; i < r->n-1; i++) if (r->ok[i-1] && r->ok[i] && r->ok[i+1]) y[i] = x[i+1]-2*x[i]+x[i-1];
  return y;
}

static void acceleration(const Run *r, const double *x, const double *force, double *g)
{
  double *d = second_difference(r, x);
  for (long i = 0; i < r->n; i++) g[i] = r->ok[i] ? d[i]+STIFFNESS*x[i]-force[i]/MASS : 0;
  free(d);
}

static void add_series(Setup *p, const double *x)
{
  double mean = 0, var = 0, *y = p->series[p->k] = room(p->n*sizeof(double));
  long c = 0;
  for (long i = 0; i < p->n; i++) if (p->run.ok[i]) mean += x[i], c++;
  mean /= c;
  for (long i = 0; i < p->n; i++) if (p->run.ok[i]) var += (x[i]-mean)*(x[i]-mean);
  double unit = 1/sqrt(var/c);
  for (long i = 0; i < p->n; i++) y[i] = p->run.ok[i] ? (x[i]-mean)*unit : 0;
  if (var > 0) p->k++;
  else free(y); /* a channel that never changes */
}

static Setup *prepare(double t0, double t1, int files, char **path, int series)
{
  /* {column, 1 for its second difference}. The first two do most of the work */
  static const int list[30][2] = {
    { Z1, 1 }, { Z1, 0 }, { Y1, 1 }, { Y1, 0 }, { X1, 1 }, { X1, 0 }, { TH1, 1 }, { TH1, 0 }, { ET1, 1 }, { ET1, 0 },
    { PH1, 1 }, { PH1, 0 }, { Y2, 1 }, { Y2, 0 }, { Z2, 1 }, { Z2, 0 }, { TH2, 1 }, { TH2, 0 }, { ET2, 1 }, { ET2, 0 },
    { PH2, 1 }, { PH2, 0 }, { F2Y, 0 }, { F2Z, 0 }, { N1X, 0 }, { N1Y, 0 }, { N1Z, 0 }, { N2X, 0 }, { N2Y, 0 }, { N2Z, 0 } };
  Setup *p = room(sizeof *p);
  p->run = load(t0, t1, files, path);
  Run *r = &p->run;
  long n = p->n = r->n;
  p->gap = room(n);
  p->gap[0] = p->gap[n-1] = 1;
  for (long i = 0; i < n; i++) if (!r->ok[i]) for (long q = i-2; q <= i+2; q++) if (q >= 0 && q < n) p->gap[q] = 1;
  for (int j = 0; j < series; j++) {
    double *d = list[j][1] ? second_difference(r, r->c[list[j][0]]) : r->c[list[j][0]];
    add_series(p, d);
    if (list[j][1]) free(d);
  }
  p->fixed = p->k;
  p->low = (int)ceil(FIT_LOW*FIT), p->bins = (int)floor(FIT_HIGH*FIT)-p->low+1;
  p->start = room((n/(FIT/2)+1)*sizeof(long));
  for (long s = 1; s+FIT < n; s += FIT/2) p->start[p->nw++] = s;
  for (int j = 0; j < MAXK; j++) p->S[j] = room((size_t)p->nw*p->bins*sizeof(cplx));
  for (int j = 0; j < p->k; j++) transforms(p->series[j], 0, p->start, p->nw, FIT, p->low, p->bins, p->S[j], 0);
  p->a = level_of(LEVEL_A, n), p->b = level_of(LEVEL_B, n);
  return p;
}

/* the wrong analysis: the laser reading and the control force join the pickup series and can swallow the signal */
static void swallow(Setup *p, const double *x, const double *force)
{
  int k = p->fixed;
  while (p->k > k) free(p->series[--p->k]);
  add_series(p, x), add_series(p, force);
  transforms(p->series[k], p->series[k+1], p->start, p->nw, FIT, p->low, p->bins, p->S[k], p->S[k+1]);
}

static void solve(int k, double A[MAXK][MAXK], double *b, double *x) /* symmetric and positive: Cholesky */
{
  for (int i = 0; i < k; i++) for (int j = 0; j <= i; j++) {
    double s = A[i][j];
    for (int l = 0; l < j; l++) s -= A[i][l]*A[j][l];
    if (i == j && !(s > 0)) die("the pickup series", "are not independent");
    A[i][j] = i == j ? sqrt(s) : s/A[j][j];
  }
  for (int i = 0; i < k; i++) { x[i] = b[i]; for (int l = 0; l < i; l++) x[i] -= A[i][l]*x[l]; x[i] /= A[i][i]; }
  for (int i = k-1; i >= 0; i--) { for (int l = i+1; l < k; l++) x[i] -= A[l][i]*x[l]; x[i] /= A[i][i]; }
}

/* the sum of pickup series that explains the acceleration best. Each bin is weighted with the inverse of the power that is
   left over there, so the fit is repeated */
static void pickup(const Setup *p, const cplx *G, const unsigned char *use, double *x)
{
  int k = p->k, nb = p->bins, windows = 0;
  size_t all = (size_t)p->nw*nb;
  double (*A)[MAXK][nb] = room(k*sizeof *A), (*B)[nb] = room(k*sizeof *B);
  cplx *E = room(all*sizeof(cplx));
  for (int j = 0; j < p->nw; j++) if (use[j]) {
    windows++;
    for (int i = 0; i < k; i++) {
      const cplx *u = p->S[i]+(size_t)j*nb, *g = G+(size_t)j*nb;
      for (int b = 0; b < nb; b++) B[i][b] += creal(u[b])*creal(g[b])+cimag(u[b])*cimag(g[b]);
      for (int l = 0; l <= i; l++) {
        const cplx *v = p->S[l]+(size_t)j*nb;
        for (int b = 0; b < nb; b++) A[i][l][b] += creal(u[b])*creal(v[b])+cimag(u[b])*cimag(v[b]);
      }
    }
  }
  memcpy(E, G, all*sizeof(cplx));
  for (int turn = 0; turn < 4; turn++) {
    double left[nb], w[nb], M[MAXK][MAXK], R[MAXK];
    memset(left, 0, sizeof left);
    for (int j = 0; j < p->nw; j++) if (use[j]) for (int b = 0; b < nb; b++) left[b] += power(E[(size_t)j*nb+b]);
    for (int b = 0; b < nb; b++) {
      double s = 0;
      int c = 0;
      for (int e = b-6; e <= b+6; e++) if (e >= 0 && e < nb) s += left[e], c++;
      w[b] = c*windows/s;
    }
    for (int i = 0; i < k; i++) {
      R[i] = dot(w, B[i], nb);
      for (int l = 0; l <= i; l++) M[i][l] = dot(w, A[i][l], nb);
    }
    solve(k, M, R, x);
    memcpy(E, G, all*sizeof(cplx));
    for (int i = 0; i < k; i++) for (size_t q = 0; q < all; q++) E[q] -= x[i]*p->S[i][q];
  }
  free(A), free(B), free(E);
}

static double median(double *z, long c)
{
  long low = 0, high = c-1, half = c/2;
  while (low < high) {
    double pivot = z[(low+high)/2];
    long i = low, j = high;
    while (i <= j) {
      while (z[i] < pivot) i++;
      while (z[j] > pivot) j--;
      if (i <= j) { double s = z[i]; z[i++] = z[j]; z[j--] = s; }
    }
    if (half <= j) high = j; else if (half >= i) low = i; else break;
  }
  return z[half];
}

static long *count_masked(const unsigned char *mask, long n, long *sum) /* a window is clean if sum is the same at both ends */
{
  for (long i = 0; i < n; i++) sum[i+1] = sum[i]+mask[i];
  return sum;
}

/* steps 2 to 4 for the acceleration g. res: what is left after pickup and transients; mask: seconds that are not used */
static Result analyse(const Setup *p, const double *g, int fit, double *res, unsigned char *mask)
{
  long n = p->n, m = n/STEP;
  Result o;
  memset(&o, 0, sizeof o);
  double x[MAXK] = {0}, *work = room(n*sizeof(double));
  double *y = room(m*sizeof(double)), *z = room(m*sizeof(double)), *soft = room(m*sizeof(double));
  long *sum = room((n+1)*sizeof(long));
  unsigned char *use = room(p->nw), *good = room(m), *busy = room(m);
  cplx *G = room((size_t)p->nw*p->bins*sizeof(cplx));
  static double hat[10*HAT+1], bell[81];
  static int made;
  if (!made) {
    double s = 0;
    for (int i = 0; i <= 10*HAT; i++) { double u = (double)i/HAT-5; hat[i] = (1-u*u)*exp(-u*u/2), s += hat[i]; }
    for (int i = 0; i <= 10*HAT; i++) hat[i] -= s/(10*HAT+1); /* blind to a constant */
    s = 0;
    for (int i = 0; i <= 80; i++) { double u = (i-40)/SMOOTH; bell[i] = exp(-u*u/2), s += bell[i]; }
    for (int i = 0; i <= 80; i++) bell[i] /= s;
  }
  made = 1;
  memcpy(mask, p->gap, n);
  for (int round = 0; round < 12; round++) {
    count_masked(mask, n, sum);
    int windows = 0;
    for (int j = 0; j < p->nw; j++) windows += use[j] = sum[p->start[j]+FIT] == sum[p->start[j]];
    if (windows < 4) { o.p = o.one = o.nine = NAN; goto done; }
    memcpy(work, g, n*sizeof(double));
    for (int j = 0; j < o.fitted; j++)
      for (long i = 0; i < n; i++) if (p->run.ok[i]) work[i] -= push_at(&o.push[j], p->run.start+i);
    transforms(work, 0, p->start, p->nw, FIT, p->low, p->bins, G, 0);
    pickup(p, G, use, x);
    memcpy(res, work, n*sizeof(double));
    for (int j = 0; j < p->k; j++) for (long i = 0; i < n; i++) res[i] -= x[j]*p->series[j][i];
    if (fit) { /* the low-passed residual, and a second look at the transients that are known */
      for (long i = 0; i < m; i++) {
        long a = i*STEP+5-40;
        good[i] = a >= 0 && a+81 <= n && sum[a+81] == sum[a];
        soft[i] = good[i] ? dot(bell, res+a, 81) : 0;
      }
      for (int j = 0; j < o.fitted; j++) {
        Push *q = &o.push[j], old = *q;
        long at = (long)((q->start-p->run.start-5)/STEP);
        if (at < 0 || at >= m || !good[at]) continue;
        for (long i = 0; i < m; i++) soft[i] += smooth_push(&old, p->run.start+i*STEP+5);
        fit_push(soft, good, m, p->run.start+5, q->start, q, 0);
        for (long i = 0; i < m; i++) soft[i] -= smooth_push(q, p->run.start+i*STEP+5);
        for (long i = 0; i < n; i++) if (p->run.ok[i])
          res[i] += push_at(&old, p->run.start+i)-push_at(q, p->run.start+i);
      }
    }
    long c = 0;
    for (long i = 0; i < m; i++) { /* weights for every second: coarser ones would let the fast laser noise through */
      long a = i*STEP+5-5*HAT;
      busy[i] = a < 0 || a+10*HAT+1 > n || sum[a+10*HAT+1] != sum[a];
      if (busy[i]) continue;
      y[i] = dot(hat, res+a, 10*HAT+1), z[c++] = fabs(y[i]);
    }
    if (!c) break;
    double sigma = median(z, c)/.6744898;
    int fresh = 0;
    for (;;) {
      long top = -1;
      for (long i = 0; i < m; i++) if (!busy[i] && fabs(y[i]) > (top < 0 ? SIGMAS*sigma : fabs(y[top]))) top = i;
      if (top < 0) break;
      double peak = p->run.start+top*STEP+5;
      if (o.found < 64) o.at[o.found] = peak, o.size[o.found++] = fabs(y[top])/sigma;
      fresh++;
      int near = 0;
      for (int j = 0; j < o.fitted; j++) near += peak > o.push[j].start-BEFORE && peak < o.push[j].start+AFTER;
      if (fit && near < 2 && o.fitted < 64 && fit_push(soft, good, m, p->run.start+5, peak, &o.push[o.fitted], 1))
        o.fitted++;
      else for (long q = top*STEP-BEFORE; q < top*STEP+AFTER; q++) if (q >= 0 && q < n) mask[q] = 1;
      for (long i = top-(BEFORE+5*HAT)/STEP-1; i <= top+(AFTER+5*HAT)/STEP+1; i++) if (i >= 0 && i < m) busy[i] = 1;
    }
    if (!fresh) break;
  }
  count_masked(mask, n, sum);
  for (int v = 0; v < 2; v++) {
    const Level *l = v ? &p->b : &p->a;
    double s = 0;
    int c = 0;
    for (int j = 0; j < l->m; j++) if (sum[l->start[j]+l->n] == sum[l->start[j]])
      s += power(tone_in(l, res+l->start[j]))*l->unit, c++;
    if (v) o.pb = s/c, o.mb = c; else o.pa = s/c, o.ma = c;
  }
  o.p = (o.pa*o.ma+o.pb*o.mb)/(o.ma+o.mb);
  o.one = limit(o.p, o.ma+o.mb, .05), o.nine = limit(o.p, o.ma+o.mb, 1-pow(.95, 1./NINE));
done:
  free(work), free(y), free(z), free(soft), free(sum), free(use), free(good), free(busy), free(G);
  return o;
}

/* --------------------------------------------------------------------------------------------------- hidden signal --- */

static uint64_t state[4];
static uint64_t turned(uint64_t x, int k) { return x<<k|x>>(64-k); }
static uint64_t random_bits(void) /* xoshiro256** */
{
  uint64_t r = turned(state[1]*5, 7)*9, t = state[1]<<17;
  state[2] ^= state[0], state[3] ^= state[1], state[1] ^= state[2], state[0] ^= state[3];
  state[2] ^= t, state[3] = turned(state[3], 45);
  return r;
}
static void set_seed(uint64_t s) /* splitmix64 */
{
  for (int i = 0; i < 4; i++) {
    uint64_t z = s += 0x9e3779b97f4a7c15ull;
    z = (z^z>>30)*0xbf58476d1ce4e5b9ull, z = (z^z>>27)*0x94d049bb133111ebull, state[i] = z^z>>31;
  }
}
static double uniform(void) { return ((random_bits()>>11)+.5)*0x1p-53; }

typedef struct { int n; cplx *H; double gain, delay; } Loop;

/* the response of the controller, F/m = H x, from the recorded force and distance; zero above 10 mHz, where the force is */
static Loop loop_of(const Setup *p)
{
  Loop l = { .n = 1, .gain = 1 };
  while (l.n < p->n) l.n <<= 1;
  int w = p->n < 40000 ? 8192 : 16384, nb = w/100, m = 0;
  long *sum = count_masked(p->gap, p->n, room((p->n+1)*sizeof(long))), *start = room((p->n/(w/2)+1)*sizeof(long));
  for (long s = 1; s+w < p->n; s += w/2) if (sum[s+w] == sum[s]) start[m++] = s;
  double *f = room(p->n*sizeof(double));
  for (long i = 0; i < p->n; i++) f[i] = p->run.c[F2X][i]/MASS;
  cplx *X = room((size_t)m*nb*sizeof(cplx)), *F = room((size_t)m*nb*sizeof(cplx)), h[nb];
  transforms(p->run.c[X2], f, start, m, w, 2, nb, X, F);
  for (int b = 0; b < nb; b++) {
    cplx c = 0;
    double q = 0;
    for (int e = b-1; e <= b+1; e++) if (e >= 0 && e < nb)
      for (int j = 0; j < m; j++) c += F[j*nb+e]*conj(X[j*nb+e]), q += power(X[j*nb+e]);
    h[b] = c/q;
  }
  l.H = room((l.n/2+1)*sizeof(cplx));
  for (int i = 0; i <= l.n/2; i++) {
    double u = (double)i/l.n*w-2;
    int b = (int)u;
    l.H[i] = u < 0 ? creal(h[0]) : u >= nb-1 ? 0 : h[b]+(u-b)*(h[b+1]-h[b]);
  }
  free(sum), free(start), free(f), free(X), free(F);
  return l;
}

/* white noise of the one-sided density s^2, with a variance of s^2/2 at one value a second, plus some transients. What the
   craft would have recorded: changes dx of the distance and df of the force. noise: the white noise itself */
static void hidden(const Loop *l, double s, int pushes, double *noise, double *dx, double *df, long n, double t0)
{
  int N = l->n;
  cplx *a = room(N*sizeof(cplx));
  for (int i = 0; i < N; i += 2) {
    double r = s*sqrt(-log(uniform())), u = 2*M_PI*uniform();
    a[i] = r*cos(u), a[i+1] = r*sin(u);
  }
  for (long i = 0; i < n; i++) noise[i] = creal(a[i]);
  for (int k = 0; k < pushes; k++) {
    Push q = { .start = t0+n*uniform() };
    double u = 10*pow(300, uniform()), v = 10*pow(300, uniform());
    q.a = fmax(u, v)*1.0001, q.b = fmin(u, v);
    q.impulse = .3e-12*pow(100, uniform())*(uniform() < .5 ? -1 : 1);
    for (long i = 0; i < n; i++) a[i] += push_at(&q, t0+i);
  }
  fft(a, N);
  a[0] = a[N/2] = 0;
  for (int k = 1; k < N/2; k++) { /* x in the real part, F/m in the imaginary part of one series */
    double w = 2*M_PI*k/N;
    cplx x = -a[k]/(2-2*cos(w)-STIFFNESS+l->gain*cexp(-I*w*l->delay)*l->H[k]), f = l->H[k]*x;
    a[k] = conj(x+I*f), a[N-k] = x-I*f; /* conjugated, for the way back */
  }
  fft(a, N);
  for (long i = 0; i < n; i++) dx[i] = creal(a[i])/N, df[i] = -cimag(a[i])/N*MASS;
  free(a);
}

/* -------------------------------------------------------------------------------------------------------- commands --- */

typedef struct { int fit, swallow, pushes, series; double gain, delay; } Options;
static Options options_from(int *i, int count, char **v)
{
  Options o = { .gain = 1, .series = 30 };
  for (; *i < count; ++*i) {
    char *s = v[*i];
    if (!strcmp(s, "fit")) o.fit = 1;
    else if (!strcmp(s, "swallow")) o.swallow = 1;
    else if (!strncmp(s, "pushes=", 7)) o.pushes = atoi(s+7);
    else if (!strncmp(s, "series=", 7)) o.series = atoi(s+7) < 30 ? atoi(s+7) : 30;
    else if (!strncmp(s, "gain=", 5)) o.gain = atof(s+5);
    else if (!strncmp(s, "delay=", 6)) o.delay = atof(s+6);
    else break;
  }
  return o;
}
static double fm(double p) { return sqrt(p)*1e15; } /* density in (m/s^2)^2/Hz to amplitude in fm s^-2 Hz^-1/2 */
static double rms(const Run *r, const double *x) /* about the mean */
{
  double a = 0, b = 0;
  long c = 0;
  for (long i = 0; i < r->n; i++) if (r->ok[i]) a += x[i], c++;
  for (long i = 0; i < r->n; i++) if (r->ok[i]) b += (x[i]-a/c)*(x[i]-a/c);
  return sqrt(b/c);
}

static void show(Setup *p, Options o)
{
  long n = p->n, clean = 0, used = 0, *sum = room((n+1)*sizeof(long)), *start = room(n/4096*sizeof(long)+99);
  double *g = room(n*sizeof(double)), *res = room(n*sizeof(double));
  unsigned char *mask = room(n);
  if (o.swallow) swallow(p, p->run.c[X2], p->run.c[F2X]);
  acceleration(&p->run, p->run.c[X2], p->run.c[F2X], g);
  Result r = analyse(p, g, o.fit, res, mask);
  for (long i = 0; i < n; i++) clean += p->run.ok[i], used += !mask[i];
  printf("level %.4f %d %.4f %d %.4f %.4f %.4f\n", fm(r.pa), r.ma, fm(r.pb), r.mb, fm(r.p), fm(r.one), fm(r.nine));
  printf("time %ld %ld %ld\n", n, clean, used);
  printf("recorded %.1f %.1f\n", rms(&p->run, p->run.c[X2])*1e12, rms(&p->run, p->run.c[F2X])*1e15);
  for (int i = 0; i < r.found; i++) printf("transient %.0f %.1f\n", r.at[i], r.size[i]);
  for (int i = 0; i < r.fitted; i++) printf("push %.1f %.1f %.1f %.4f\n", r.push[i].start, r.push[i].a, r.push[i].b, r.push[i].impulse*1e12);
  /* spectra before and after the cleaning, in bands of a factor 5/3 */
  enum { N = 16384, LOW = 4, BINS = 1200 };
  int m = 0;
  count_masked(mask, n, sum);
  for (long s = 1; s+N < n; s += N/2) if (sum[s+N] == sum[s]) start[m++] = s;
  cplx *A = room((size_t)m*BINS*sizeof(cplx)), *B = room((size_t)m*BINS*sizeof(cplx));
  transforms(res, g, start, m, N, LOW, BINS, A, B);
  for (double f = .5535e-3; f < 60e-3 && m; f *= 5/3.) {
    double before = 0, after = 0;
    int c = 0;
    for (int b = 0; b < BINS; b++) if (fabs(log((LOW+b)/(double)N/f)) < log(5/3.)/2)
      for (int j = 0; j < m; j++) after += power(A[j*BINS+b]), before += power(B[j*BINS+b]), c++;
    printf("band %.3f %.3f %.3f\n", f*1e3, fm(before/c), fm(after/c));
  }
}

/* x2'' = G F/m + c x1 at the tone, window by window: two real unknowns, two equations. Then the delay with which G = 1 */
static void tone(const Setup *p, double f)
{
  long n = p->n, start[400];
  int m = 0, bin = (int)lround(f*FIT);
  double *d = second_difference(&p->run, p->run.c[X2]), *force = room(n*sizeof(double));
  for (long i = 0; i < n; i++) force[i] = p->run.c[F2X][i]/MASS;
  for (long s = 1; s+FIT < n && m < 400; s += FIT/2) start[m++] = s;
  cplx D[400], F[400], X[400];
  transforms(d, force, start, m, FIT, bin, 1, D, F), transforms(p->run.c[X1], 0, start, m, FIT, bin, 1, X, 0);
  for (int late = 0; late < 2; late++) {
    double delay = 0, g = 0, q = 0;
    for (double low = 0, high = 10; ; ) {
      if (late) delay = (low+high)/2;
      cplx turn = cexp(-2*M_PI*I*bin/FIT*delay);
      g = q = 0;
      for (int j = 0; j < m; j++) {
        cplx u = F[j]*turn, v = X[j];
        double one = (creal(D[j])*cimag(v)-cimag(D[j])*creal(v))/(creal(u)*cimag(v)-cimag(u)*creal(v));
        g += one/m, q += one*one/m;
      }
      if (!late || high-low < 1e-6) break;
      if (g > 1) low = delay; else high = delay;
    }
    double amount = 0;
    for (int j = 0; j < m; j++) amount += power(X[j])/m;
    printf("tone %.4f %d %.2f %.4f %.4f %.3f\n", bin*1e3/FIT, m, delay, g, sqrt(fmax(0, q-g*g)/m*2),
           sqrt(amount*2/FIT*2.0044)*1e6); /* 2.0044: noise bandwidth of the window, in bins */
  }
}

static FILE *copy_file(const char *dir, int j, const char *mode)
{
  char name[600];
  snprintf(name, 600, "%s/copy-%02d", dir, j);
  FILE *f = fopen(name, mode);
  if (!f) die("cannot open", name);
  return f;
}

/* one copy in four has no signal; the other strengths are spread evenly in the logarithm from 0.5 to 10 */
static void hide(const Setup *p, const char *dir, int count, uint64_t seed)
{
  long n = p->n;
  double *noise = room(n*sizeof(double)), *dx = room(n*sizeof(double)), *df = room(n*sizeof(double));
  Loop l = loop_of(p);
  char name[600];
  if (!seed) { FILE *u = fopen("/dev/urandom", "rb"); if (!u || fread(&seed, 8, 1, u) != 1) die("no random", "numbers"); fclose(u); }
  set_seed(seed);
  snprintf(name, 600, "%s/answers", dir);
  FILE *answers = fopen(name, "w");
  if (!answers) die("cannot write", name);
  fprintf(answers, "seed %llu\n", (unsigned long long)seed);
  for (int j = 0; j < count; j++) {
    double s = uniform() < .25 ? 0 : .5*pow(20, uniform());
    hidden(&l, s*1e-15, 0, noise, dx, df, n, p->run.start);
    fprintf(answers, "%d %.6f\n", j, s);
    FILE *f = copy_file(dir, j, "wb");
    for (long i = 0; i < n; i++) {
      float q[2] = { (float)(p->run.c[X2][i]+dx[i]), (float)(p->run.c[F2X][i]+df[i]) };
      fwrite(q, 4, 2, f);
    }
    fclose(f);
  }
  fclose(answers);
}

static void find(Setup *p, const char *dir, int count, Options o)
{
  long n = p->n;
  double *g = room(n*sizeof(double)), *res = room(n*sizeof(double)), *x = p->run.c[X2], *f = p->run.c[F2X];
  unsigned char *mask = room(n);
  for (int j = 0; j < count; j++) {
    for (long i = 0; i < n; i++) x[i] = f[i] = 0; /* the untouched columns are gone */
    FILE *in = copy_file(dir, j, "rb");
    for (long i = 0; i < n; i++) {
      float q[2];
      if (fread(q, 4, 2, in) != 2) die("copy is", "cut short");
      x[i] = q[0], f[i] = q[1];
    }
    fclose(in);
    acceleration(&p->run, x, f, g);
    Result r = analyse(p, g, o.fit, res, mask);
    printf("%d %.4f %.4f %.4f %.4f %d %d %d\n", j, fm(r.pa), fm(r.pb), fm(r.p), fm(r.one), r.ma, r.mb, r.found);
  }
}

/* prints: strength; power, limit for one stretch, limit for the lowest of nine, in fm^2 s^-4 Hz^-1; the share of the hidden noise
   that is left, which is the projection of the residual on the noise; windows; transients found and fitted; and by how much the
   hidden signal changes the recorded distance and force, rms in pm and fN */
static void trials(Setup *p, uint64_t seed, int count, char *strengths, Options o)
{
  long n = p->n, *sum = room((n+1)*sizeof(long));
  double s[16], *noise = room(n*sizeof(double)), *dx = room(n*sizeof(double)), *df = room(n*sizeof(double));
  double *x = room(n*sizeof(double)), *f = room(n*sizeof(double)), *g = room(n*sizeof(double)), *res = room(n*sizeof(double));
  unsigned char *mask = room(n);
  int ns = 0;
  for (char *q = strtok(strengths, ","); q && ns < 16; q = strtok(0, ",")) s[ns++] = atof(q);
  Loop l = loop_of(p);
  l.gain = o.gain, l.delay = o.delay;
  set_seed(seed);
  for (int t = 0; t < count; t++) for (int j = 0; j < ns; j++) {
    hidden(&l, s[j]*1e-15, o.pushes, noise, dx, df, n, p->run.start);
    for (long i = 0; i < n; i++) x[i] = (float)(p->run.c[X2][i]+dx[i]), f[i] = (float)(p->run.c[F2X][i]+df[i]);
    if (o.swallow) swallow(p, x, f);
    acceleration(&p->run, x, f, g);
    Result r = analyse(p, g, o.fit, res, mask);
    double num = 0, den = 0;
    count_masked(mask, n, sum);
    for (int v = 0; v < 2 && s[j] > 0; v++) {
      const Level *q = v ? &p->b : &p->a;
      for (int k = 0; k < q->m; k++) if (sum[q->start[k]+q->n] == sum[q->start[k]]) {
        cplx a = tone_in(q, res+q->start[k]), b = tone_in(q, noise+q->start[k]);
        num += creal(a*conj(b)), den += power(b);
      }
    }
    printf("%g %.6f %.6f %.6f %.6f %d %d %d %.2f %.3f\n", s[j], r.p*1e30, r.one*1e30, r.nine*1e30, den > 0 ? num/den : 0,
           r.ma+r.mb, r.found, r.fitted, rms(&p->run, dx)*1e12, rms(&p->run, df)*1e15);
  }
}

int main(int count, char **v)
{
  const char *task = count > 1 ? v[1] : "";
  int i = !strcmp(task, "show") ? 2 : !strcmp(task, "tone") ? 3 : !strcmp(task, "find") ? 4
        : !strcmp(task, "hide") || !strcmp(task, "trials") ? 5 : 0; /* where the options start */
  if (!i || count < i+3) die("usage: see the head of", "hidden-signal.c");
  Options o = options_from(&i, count, v);
  if (count < i+3) die("usage: see the head of", "hidden-signal.c");
  Setup *p = prepare(atof(v[i]), atof(v[i+1]), count-i-2, v+i+2, o.series);
  if (!strcmp(task, "show")) show(p, o);
  if (!strcmp(task, "tone")) tone(p, atof(v[2])*1e-3);
  if (!strcmp(task, "hide")) hide(p, v[2], atoi(v[3]), strtoull(v[4], 0, 10));
  if (!strcmp(task, "find")) find(p, v[2], atoi(v[3]), o);
  if (!strcmp(task, "trials")) trials(p, strtoull(v[2], 0, 10), atoi(v[3]), v[4], o);
  return 0;
}
