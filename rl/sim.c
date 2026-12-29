/* Batch copy of physics.py + run.py (career rules) for reinforcement learning.
 *
 * It follows the Python line by line, in the same order and with the same
 * doubles, so both give identical results; rl/tests/test_parity.py checks it.
 * Terrain, coins and cans are computed by the Python game and passed in.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DT (1.0 / 600.0)
#define DX 0.25
#define X_START (-40.0)
#define CHUNK 38.0
#define MAXW 4
#define MAXH 8
#define NTERR 25
#define NCOIN 4
#define NOBS 58
#define PI 3.14159265358979323846
#define TAU (2.0 * PI)

typedef struct {
    double mass, inertia, wheel_mass, torque, top_speed, spring, damping, travel;
    double grip, air_control, downforce, fuel, gravity, coin_factor;
    double wx[MAXW], wy[MAXW], wr[MAXW], wd[MAXW];
    double hx[MAXH], hy[MAXH];
    double head[3];
    double level[4]; /* engine, suspension, tyres, special */
    int32_t nw, nh;
} Spec;

typedef struct { double x, y, vx, vy, spin; int grounded; } Wheel;

typedef struct {
    const double *h, *cx, *cy, *cv, *fx, *fy;
    const int32_t *chunk; /* first coin at or after each chunk start */
    int32_t nh, nc, nf, nchunk;
} Road;

typedef struct {
    const Spec *s; /* this car with its upgrades */
    const Road *r;
    double x, y, vx, vy, angle, omega;
    Wheel w[MAXW];
    int hull_contact, head_hit;
    double fuel, time, distance, debt, empty_for, empty_mark, air_time, air_start;
    double earned[4]; /* coins, phases, air time, flips */
    int phase, flips, flips_paid, over; /* over: 1 crash, 2 fuel */
    double base_dt, noise, started;
    int cans;
    uint64_t rng;
} Env;

typedef struct {
    Spec *kits; /* the cars in play; each life drives one of them */
    int nkits, shuffle;
    Road *roads;
    int nroads, maxc, maxf, n, threads;
    Env *e;
    uint8_t *got_coin, *got_fuel;
} Sim;

/* ---------- terrain ---------- */
static inline double sample(const Road *R, int i) {
    if (i < 0) i = 0;
    if (i >= R->nh) i = R->nh - 1;
    return R->h[i];
}
static inline double height(const Road *R, double x) {
    double p = (x - X_START) / DX;
    int i = (int)floor(p);
    double a = sample(R, i);
    return a + (sample(R, i + 1) - a) * (p - i);
}
static inline double slope(const Road *R, double x) {
    int i = (int)floor((x - X_START) / DX);
    return (sample(R, i + 1) - sample(R, i)) / DX;
}
static inline void normal(const Road *R, double x, double *nx, double *ny) {
    double s = slope(R, x), k = 1.0 / sqrt(1.0 + s * s);
    *nx = -s * k; *ny = k;
}
static int circle(const Road *R, double x, double y, double r, double *nx, double *ny, double *pen) {
    int lo = (int)floor((x - r - X_START) / DX), hi = (int)floor((x + r - X_START) / DX);
    double top = sample(R, lo);
    for (int i = lo + 1; i <= hi + 1; i++) { double v = sample(R, i); if (v > top) top = v; }
    if (y - r > top) return 0;
    double ground = height(R, x);
    if (y <= ground) {
        normal(R, x, nx, ny);
        *pen = r + (ground - y) * *ny;
        return 1;
    }
    double best = r * r, bx = 0, by = 0;
    int found = 0;
    for (int k = lo; k <= hi; k++) {
        double ax = X_START + k * DX, ay = sample(R, k), ey = sample(R, k + 1) - ay;
        double t = ((x - ax) * DX + (y - ay) * ey) / (DX * DX + ey * ey);
        t = t < 0 ? 0.0 : t > 1 ? 1.0 : t;
        double dx = x - ax - t * DX, dy = y - ay - t * ey, d2 = dx * dx + dy * dy;
        if (d2 < best) { best = d2; bx = dx; by = dy; found = 1; }
    }
    if (!found) return 0;
    double d = sqrt(best);
    if (d == 0) d = 1e-9;
    *nx = bx / d; *ny = by / d; *pen = r - d;
    return 1;
}

/* ---------- car ---------- */
static inline double clamp(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline int airborne(const Sim *S, const Env *e) {
    if (e->hull_contact) return 0;
    for (int i = 0; i < e->s->nw; i++) if (e->w[i].grounded) return 0;
    return 1;
}
static void place(const Sim *S, Env *e, double x) {
    const Spec *s = e->s;
    double lowest = 1e9, half = 0, top = -1e18;
    for (int i = 0; i < s->nw; i++) {
        lowest = fmin(lowest, s->wy[i] - s->wr[i]);
        half = fmax(half, fabs(s->wx[i]));
    }
    half += 0.6;
    for (int d = -4; d < 5; d++) top = fmax(top, height(e->r, x + d * half / 4));
    e->x = x; e->y = top - lowest + 0.05;
    e->vx = e->vy = e->angle = e->omega = 0;
    for (int i = 0; i < s->nw; i++) e->w[i] = (Wheel){x + s->wx[i], e->y + s->wy[i], 0, 0, 0, 0};
    e->hull_contact = e->head_hit = 0;
}
static double pedal_tilt(const Sim *S, const Env *e, int gas, int brake) {
    const Spec *s = e->s;
    if (gas == brake) return 0.0;
    double way = gas ? 1.0 : -1.0, mx = s->wx[0];
    int rear = 0, front = 0;
    for (int i = 0; i < s->nw; i++) {
        if (e->w[i].grounded) { if (s->wx[i] < 0) rear = 1; if (s->wx[i] > 0) front = 1; }
        mx = fmax(mx, s->wx[i]);
    }
    double weight = s->mass * e->s->gravity * mx / s->inertia;
    if (e->hull_contact && cos(e->angle) < 0.35) return way * fmax(1.3 * weight, s->air_control);
    if (!rear && !front) return e->hull_contact ? 0.0 : way * s->air_control;
    if (rear && front) return 0.0;
    if (gas == front) return way * 0.7 * weight;
    double lift = fabs(e->angle - atan(slope(e->r, e->x)));
    return lift > 0.3 ? way * 0.3 * weight : 0.0;
}
static double brake_torque(const Sim *S, const Env *e, int i, double inertia) {
    const Spec *s = e->s;
    double spin = e->w[i].spin, r = s->wr[i];
    if (spin > 0.5) {
        double weight = (s->mass + s->wheel_mass * s->nw) * s->gravity;
        return -fmin(0.6 * weight * r / s->nw, spin * inertia / DT);
    }
    if (e->x < -5.0 + 0.5) return 0.0;
    double limit = s->top_speed * 0.45 / r;
    return -s->torque * 0.55 * s->wd[i] * fmax(0.0, 1.0 + spin / limit);
}
static void step(const Sim *S, Env *e, int gas, int brake) {
    const Spec *s = e->s;
    double in[MAXW];
    /* drive */
    double tilt = pedal_tilt(S, e, gas, brake);
    for (int i = 0; i < s->nw; i++) {
        Wheel *w = &e->w[i];
        double r = s->wr[i], tq;
        in[i] = 0.5 * s->wheel_mass * r * r;
        if (gas && !brake) {
            double limit = s->top_speed / r;
            tq = s->torque * s->wd[i] * fmax(0.0, w->spin > 0 ? 1.0 - pow(w->spin / limit, 3.0) : 1.0);
        } else if (brake && !gas) tq = brake_torque(S, e, i, in[i]);
        else tq = -0.12 * w->spin * in[i];
        w->spin += tq / in[i] * DT;
        w->spin = clamp(w->spin, -400.0, 400.0);
        e->omega += tq / s->inertia * DT;
    }
    e->omega += tilt * DT;
    /* suspension */
    double c = cos(e->angle), sn = sin(e->angle), fxs = 0, fys = 0, torque = 0;
    for (int i = 0; i < s->nw; i++) {
        Wheel *w = &e->w[i];
        double rx = w->x - e->x, ry = w->y - e->y;
        double along = rx * c + ry * sn - s->wx[i], comp = -rx * sn + ry * c - s->wy[i];
        double dvx = w->vx - (e->vx - e->omega * ry), dvy = w->vy - (e->vy + e->omega * rx);
        double up = -s->spring * comp - s->damping * (-dvx * sn + dvy * c);
        if (comp > s->travel) up -= s->spring * 9.0 * (comp - s->travel);
        else if (comp < -0.08) up -= s->spring * 9.0 * (comp + 0.08);
        double al = -26000.0 * along - 130.0 * (dvx * c + dvy * sn);
        double fx = al * c - up * sn, fy = al * sn + up * c;
        w->vx += fx / s->wheel_mass * DT;
        w->vy += (fy / s->wheel_mass - s->gravity) * DT;
        fxs -= fx; fys -= fy;
        torque -= rx * fy - ry * fx;
    }
    int any = 0;
    for (int i = 0; i < s->nw; i++) any |= e->w[i].grounded;
    if (s->downforce != 0 && any) {
        double push = s->downforce * fmin(e->vx * e->vx + e->vy * e->vy, 900.0);
        fxs += push * sn; fys -= push * c;
    }
    e->vx += fxs / s->mass * DT;
    e->vy += (fys / s->mass - s->gravity) * DT;
    e->omega += torque / s->inertia * DT;
    /* wheels on the road */
    for (int i = 0; i < s->nw; i++) {
        Wheel *w = &e->w[i];
        double nx, ny, pen, r = s->wr[i], m = s->wheel_mass;
        w->grounded = circle(e->r, w->x, w->y, r + 0.006, &nx, &ny, &pen);
        if (!w->grounded) continue;
        double push = fmax(0.0, pen - 0.006);
        w->x += nx * push; w->y += ny * push;
        double vn = w->vx * nx + w->vy * ny, jn = vn < 0 ? -vn * m : 0.0;
        double tx = ny, ty = -nx;
        double slip = w->vx * tx + w->vy * ty - w->spin * r;
        double jt = -slip / (1.0 / m + r * r / in[i]), cap = s->grip * jn;
        jt = clamp(jt, -cap, cap);
        w->vx += (nx * jn + tx * jt) / m;
        w->vy += (ny * jn + ty * jt) / m;
        w->spin -= jt * r / in[i];
    }
    /* integrate */
    double drag = 1.0 - 0.015 * DT;
    e->vx = clamp(e->vx * drag, -120.0, 120.0);
    e->vy = clamp(e->vy * drag, -120.0, 120.0);
    e->omega *= 1.0 - 0.6 * DT;
    e->omega = clamp(e->omega, -9.0, 9.0);
    e->x += e->vx * DT; e->y += e->vy * DT; e->angle += e->omega * DT;
    if (e->x < -5.0) {
        e->vx = fmax(0.0, e->vx);
        for (int i = 0; i < s->nw; i++) {
            e->w[i].vx = fmax(0.0, e->w[i].vx);
            e->w[i].spin = fmax(0.0, e->w[i].spin);
        }
    }
    for (int i = 0; i < s->nw; i++) { e->w[i].x += e->w[i].vx * DT; e->w[i].y += e->w[i].vy * DT; }
    /* hull */
    e->hull_contact = 0;
    for (int i = 0; i < s->nh; i++) {
        double cc = cos(e->angle), ss = sin(e->angle);
        double px = e->x + s->hx[i] * cc - s->hy[i] * ss, py = e->y + s->hx[i] * ss + s->hy[i] * cc;
        double depth = height(e->r, px) - py;
        if (depth <= 0) continue;
        e->hull_contact = 1;
        double nx, ny, rx = px - e->x, ry = py - e->y;
        normal(e->r, px, &nx, &ny);
        double vx = e->vx - e->omega * ry, vy = e->vy + e->omega * rx, vn = vx * nx + vy * ny;
        if (vn < 0) {
            double rn = rx * ny - ry * nx;
            double jn = -1.1 * vn / (1.0 / s->mass + rn * rn / s->inertia);
            double tx = ny, ty = -nx, rt = rx * ty - ry * tx;
            double jt = -(vx * tx + vy * ty) / (1.0 / s->mass + rt * rt / s->inertia);
            jt = clamp(jt, -0.35 * jn, 0.35 * jn);
            double jx = nx * jn + tx * jt, jy = ny * jn + ty * jt;
            e->vx += jx / s->mass; e->vy += jy / s->mass;
            e->omega += (rx * jy - ry * jx) / s->inertia;
        }
        e->x += nx * depth * ny * 0.2;
        e->y += ny * depth * ny * 0.2;
    }
    /* head */
    double cc = cos(e->angle), ss = sin(e->angle), nx, ny;
    double hx = e->x + s->head[0] * cc - s->head[1] * ss, hy = e->y + s->head[0] * ss + s->head[1] * cc;
    normal(e->r, hx, &nx, &ny);
    e->head_hit = (hy - height(e->r, hx)) * ny < s->head[2];
}

/* ---------- rules ---------- */
static double phase_start(int phase) { double n = phase - 1; return 50.0 * n + 25.0 * n * (n + 1); }

static double coin_value(double x) {
    static const double start[] = {0, 150, 400, 900, 1800, 3500, 7000};
    static const double value[] = {5, 10, 25, 50, 100, 250, 500};
    int i = 6;
    while (i > 0 && x < start[i]) i--;
    return value[i];
}

static void frame(const Sim *S, Env *e, int k, double dt, int gas, int brake) {
    const Spec *s = e->s;
    e->time += dt;
    if (e->fuel <= 0) gas = brake = 0;
    e->debt += dt;
    while (e->debt >= DT) {
        e->debt -= DT;
        step(S, e, gas, brake);
        if (e->head_hit) { e->over = 1; return; }
    }
    /* burn */
    e->fuel = fmax(0.0, e->fuel - dt * (gas ? 1.0 : 0.8));
    if (e->fuel > 0 || e->x > e->empty_mark + 0.3) {
        e->empty_for = 0; e->empty_mark = fmax(e->x, e->distance);
    } else if (!airborne(S, e)) {
        e->empty_for += dt;
        if (e->empty_for > 2.5) e->over = 2;
    }
    /* collect */
    uint8_t *gc = S->got_coin + (size_t)k * S->maxc, *gf = S->got_fuel + (size_t)k * S->maxf;
    int ch = (int)floor((e->x - 1.9) / CHUNK);
    ch = ch < 0 ? 0 : ch >= e->r->nchunk ? e->r->nchunk - 1 : ch;
    for (int i = e->r->chunk[ch]; i < e->r->nc && e->r->cx[i] - e->x < 1.9; i++)
        if (!gc[i] && fabs(e->r->cx[i] - e->x) < 1.9 && hypot(e->r->cx[i] - e->x, e->r->cy[i] - e->y) < 1.9) {
            gc[i] = 1;
            e->earned[0] += floor(e->r->cv[i] * s->coin_factor);
        }
    for (int i = 0; i < e->r->nf && e->r->fx[i] - e->x < 1.9; i++)
        if (!gf[i] && fabs(e->r->fx[i] - e->x) < 1.9 && fabs(e->r->fy[i] - e->y) < 16.0) {
            gf[i] = 1; e->fuel = s->fuel; e->cans++;
        }
    /* tricks */
    if (airborne(S, e)) {
        if (e->air_time == 0.0) { e->air_start = e->angle; e->flips_paid = 0; }
        e->air_time += dt;
        int flips = (int)((fabs(e->angle - e->air_start) + 30.0 * PI / 180.0) / TAU);
        if (flips > e->flips_paid) { e->flips_paid = flips; e->flips++; e->earned[3] += 1000; }
    } else if (e->air_time != 0) {
        double air = e->air_time;
        e->air_time = 0;
        if (air >= 0.9) e->earned[2] += floor(60 * air * air * s->coin_factor);
    }
    e->distance = fmax(e->distance, e->x);
    while (e->distance >= phase_start(e->phase + 1)) {
        e->phase++;
        e->earned[1] += floor(250 * (e->phase - 1) * s->coin_factor);
    }
}

/* ---------- learning interface ---------- */
static const double OFFS[NTERR] = {-4, -2, -1, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12,
                                   14, 17, 20, 24, 28, 33, 38, 44, 50, 58, 66, 75};

/* Keep in step with features.py. */
static void observe(const Sim *S, int k, float *o) {
    const Env *e = &S->e[k];
    const Spec *s = e->s;
    const uint8_t *gc = S->got_coin + (size_t)k * S->maxc, *gf = S->got_fuel + (size_t)k * S->maxf;
    double here = height(e->r, e->x), up = e->y - here, c = cos(e->angle), sn = sin(e->angle);
    int j = 0;
    for (int i = 0; i < NTERR; i++) o[j++] = (height(e->r, e->x + OFFS[i]) - here) / (fabs(OFFS[i]) + 1.0);
    o[j++] = fmin(up, 3.0) / 1.5; o[j++] = tanh(up / 10.0);
    o[j++] = e->vx / 15.0; o[j++] = e->vy / 10.0;
    o[j++] = sn; o[j++] = c; o[j++] = e->omega / 4.0;
    int air = e->air_time > 0;
    o[j++] = air ? clamp((e->angle - e->air_start) / PI, -4.0, 4.0) : 0.0;
    o[j++] = fmin(e->air_time, 4.0) / 2.0;
    o[j++] = e->hull_contact;
    for (int i = 0; i < s->nw; i += s->nw - 1) { /* rearmost and foremost wheel */
        const Wheel *w = &e->w[i];
        double rx = w->x - e->x, ry = w->y - e->y;
        o[j++] = w->grounded;
        o[j++] = clamp(w->spin * s->wr[i] / 15.0, -3.0, 3.0);
        o[j++] = (-rx * sn + ry * c - s->wy[i]) / s->travel;
    }
    o[j++] = e->fuel / s->fuel;
    o[j++] = e->fuel <= 0;
    int f = 0;
    while (f < e->r->nf - 1 && (gf[f] || e->r->fx[f] < e->x - 1.9)) f++;
    double to_can = e->r->fx[f] - e->x;
    o[j++] = to_can / 300.0;
    o[j++] = fmin(to_can / fmax(e->fuel, 1.0), 45.0) / 15.0;
    o[j++] = clamp(log(1.0 + fmax(e->x, 0.0) / 500.0), 0.0, 5.0);
    int ch = (int)floor((e->x - 1.0) / CHUNK);
    ch = ch < 0 ? 0 : ch >= e->r->nchunk ? e->r->nchunk - 1 : ch;
    int i = e->r->chunk[ch];
    for (int n = 0; n < NCOIN; n++, i++) {
        while (i < e->r->nc && (gc[i] || e->r->cx[i] < e->x - 1.0)) i++;
        double dx = i < e->r->nc ? e->r->cx[i] - e->x : 60.0;
        o[j++] = fmin(dx, 60.0) / 20.0;
        o[j++] = i < e->r->nc && dx < 60.0 ? (e->r->cy[i] - e->y) / (dx + 2.0) : 0.0;
    }
    for (int n = 0; n < 4; n++) o[j++] = s->level[n] / 10.0;
}

static double rnd(Env *e) {
    e->rng ^= e->rng << 13; e->rng ^= e->rng >> 7; e->rng ^= e->rng << 17;
    return (double)(e->rng >> 11) / 9007199254740992.0;
}

static void reset(Sim *S, int k, double near, double far, double p_start, int jitter) {
    Env *e = &S->e[k];
    uint64_t rng = e->rng;
    memset(e, 0, sizeof *e);
    e->rng = rng;
    e->s = &S->kits[(S->shuffle ? (int)(rnd(e) * S->nkits) : k) % S->nkits];
    e->r = &S->roads[(S->shuffle && S->nroads > 1 ? (int)(rnd(e) * S->nroads) : k / S->nkits) % S->nroads];
    memset(S->got_coin + (size_t)k * S->maxc, 0, S->maxc);
    memset(S->got_fuel + (size_t)k * S->maxf, 0, S->maxf);
    e->base_dt = 1.0 / 60.0;
    if (jitter) { e->base_dt = 1.0 / 62.0 + rnd(e) * (1.0 / 48.0 - 1.0 / 62.0); e->noise = 0.08; }
    double x = far > 0 && rnd(e) >= p_start ? near + rnd(e) * (far - near) : 0.0;
    if (x > 0 && rnd(e) < 0.4) /* start a leg: at a can */
        for (int i = 0; i < e->r->nf; i++) if (e->r->fx[i] >= x) { x = e->r->fx[i]; break; }
    place(S, e, x);
    e->phase = 1;
    e->fuel = e->s->fuel;
    if (x > 0) { /* practice start: rolling, with the fuel a decent driver would have left */
        while (x >= phase_start(e->phase + 1)) e->phase++;
        double last = 0;
        for (int i = 0; i < e->r->nf && e->r->fx[i] < x; i++) { last = e->r->fx[i]; }
        e->fuel = clamp(e->s->fuel - (x - last) / (9.0 + 8.0 * rnd(e)), 4.0, e->s->fuel);
        double v = rnd(e) * 14.0, m = slope(e->r, x), q = 1.0 / sqrt(1.0 + m * m);
        e->angle = 0;
        e->vx = v * q; e->vy = v * m * q;
        for (int i = 0; i < e->s->nw; i++) {
            e->w[i].vx = e->vx; e->w[i].vy = e->vy; e->w[i].spin = v / e->s->wr[i];
        }
    }
    e->distance = e->empty_mark = e->started = x;
}

/* With shuffle every life gets a random kit and road. Otherwise car k always
 * drives kit k % nkits on road (k / nkits) % nroads. */
Sim *sim_new(const Spec *kits, int nkits, int shuffle, const Road *roads, int nroads,
             int n, int threads, uint64_t seed) {
    Sim *S = calloc(1, sizeof *S);
    S->kits = malloc(nkits * sizeof(Spec));
    memcpy(S->kits, kits, nkits * sizeof(Spec));
    S->roads = malloc(nroads * sizeof(Road));
    memcpy(S->roads, roads, nroads * sizeof(Road));
    S->nkits = nkits; S->nroads = nroads; S->shuffle = shuffle;
    for (int i = 0; i < nroads; i++) {
        if (roads[i].nc > S->maxc) S->maxc = roads[i].nc;
        if (roads[i].nf > S->maxf) S->maxf = roads[i].nf;
    }
    S->n = n; S->threads = threads;
    S->e = calloc(n, sizeof(Env));
    S->got_coin = calloc((size_t)n * S->maxc, 1);
    S->got_fuel = calloc((size_t)n * S->maxf, 1);
    for (int k = 0; k < n; k++) S->e[k].rng = (seed + k + 1) * 0x9E3779B97F4A7C15ull;
    return S;
}
void sim_free(Sim *S) { free(S->kits); free(S->roads); free(S->e); free(S->got_coin); free(S->got_fuel); free(S); }

void sim_reset(Sim *S, double near, double far, double p_start, int jitter, float *obs) {
#pragma omp parallel for num_threads(S->threads)
    for (int k = 0; k < S->n; k++) {
        for (int i = 0; i < 5; i++) rnd(&S->e[k]);
        reset(S, k, near, far, p_start, jitter);
        memset(obs + (size_t)k * NOBS, 0, NOBS * sizeof(float));
        observe(S, k, obs + (size_t)k * NOBS);
    }
}

/* One decision: hold an action (0 coast, 1 gas, 2 brake) for `frames` frames.
 * done: 0 running, 1 crash, 2 fuel, 3 time limit. With auto != 0 finished
 * cars restart at once; otherwise they stay where they are. */
void sim_step(Sim *S, const int32_t *act, int frames, double limit, int autoreset, double near,
              double far, double p_start, int jitter, const double *rw, float *obs, float *rew, int32_t *done) {
#pragma omp parallel for schedule(dynamic, 16) num_threads(S->threads)
    for (int k = 0; k < S->n; k++) {
        Env *e = &S->e[k];
        rew[k] = 0;
        if (e->over) { done[k] = e->over; continue; }
        double d0 = e->distance, c0 = e->earned[0], a0 = e->earned[2], f0 = e->earned[3];
        int n0 = e->cans;
        for (int i = 0; i < frames && !e->over; i++) {
            double dt = e->noise > 0 ? e->base_dt * (1.0 + e->noise * (2.0 * rnd(e) - 1.0)) : e->base_dt;
            frame(S, e, k, dt, act[k] == 1, act[k] == 2);
        }
        double unit = coin_value(d0) * e->s->coin_factor;
        double r = rw[0] * (e->distance - d0) + rw[1] * (e->earned[0] - c0) / unit;
        r += fmin(rw[2], rw[1] * (e->earned[2] - a0 + e->earned[3] - f0) / unit);
        r += rw[5] * (e->cans - n0);
        done[k] = e->over ? e->over : e->time > limit ? 3 : 0;
        if (done[k] == 1) r -= rw[3];
        if (done[k] == 2) r -= rw[4];
        rew[k] = r;
        if (done[k] && autoreset) reset(S, k, near, far, p_start, jitter);
        observe(S, k, obs + (size_t)k * NOBS);
    }
}

/* Replay explicit pedals and frame times on car 0 (parity tests). */
void sim_frame(Sim *S, double dt, int gas, int brake) { if (!S->e[0].over) frame(S, &S->e[0], 0, dt, gas, brake); }
void sim_observe(Sim *S, float *obs) { memset(obs, 0, NOBS * 4); observe(S, 0, obs); }

/* x y angle vx vy omega fuel time distance coins phases air flips over started */
void sim_stats(const Sim *S, double *out) {
    for (int k = 0; k < S->n; k++) {
        const Env *e = &S->e[k];
        double v[15] = {e->x, e->y, e->angle, e->vx, e->vy, e->omega, e->fuel, e->time, e->distance,
                        e->earned[0], e->earned[1], e->earned[2], e->earned[3], e->over, e->started};
        memcpy(out + k * 15, v, sizeof v);
    }
}
