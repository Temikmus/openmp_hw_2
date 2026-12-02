// Ввод:  N, затем N строк "x y"
// Вывод: K, затем K строк "x y" (обход против часовой стрелки)
// Запуск: convex_min -i <in> -o <out> [-t threads] [-m par|seq] [-v vis] [-c]

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "timer.h"

typedef struct { double x, y; } Point;

// Оболочка: массив индексов вершин в порядке CCW
typedef struct {
    int *v;      // индексы вершин
    int n;       // число вершин
    int cap;     // емкость
} Hull;

#define BASE 64 // базовый случай рекурсии
#define TASK_THRESHOLD 256 // порог создания задачи

// Векторное произведение (b-a)x(c-a): >0 - c слева от прямой a->b
static inline double orient(const Point *a, const Point *b, const Point *c) {
    return (b->x - a->x) * (c->y - a->y) - (b->y - a->y) * (c->x - a->x);
}

// операции с Hull
static void h_init(Hull *h, int cap) {
    h->n = 0; h->cap = cap; h->v = malloc(sizeof(int) * (size_t)cap);
}
static void h_push(Hull *h, int idx) {
    if (h->n == h->cap) { h->cap *= 2; h->v = realloc(h->v, sizeof(int) * (size_t)h->cap); }
    h->v[h->n++] = idx;
}
static void h_copy(const Hull *src, Hull *dst) {
    h_init(dst, src->n);
    memcpy(dst->v, src->v, sizeof(int) * (size_t)src->n);
    dst->n = src->n;
}
static void h_free(Hull *h) { free(h->v); h->v = NULL; h->n = h->cap = 0; }

// сортировка по (x, y)
static int cmp_point(const void *pa, const void *pb) {
    const Point *a = pa, *b = pb;
    if (a->x < b->x) return -1;
    if (a->x > b->x) return 1;
    if (a->y < b->y) return -1;
    if (a->y > b->y) return 1;
    return 0;
}

static void merge_halves(Point *a, Point *tmp, int lo, int mid, int hi) {
    int i = lo, j = mid, k = lo;
    while (i < mid && j < hi)
        tmp[k++] = cmp_point(&a[i], &a[j]) <= 0 ? a[i++] : a[j++];
    while (i < mid) tmp[k++] = a[i++];
    while (j < hi)  tmp[k++] = a[j++];
    for (i = lo; i < hi; ++i) a[i] = tmp[i];
}

static void msort(Point *a, Point *tmp, int lo, int hi) {
    if (hi - lo <= 1) return;
    int mid = (lo + hi) / 2;
    msort(a, tmp, lo, mid);
    msort(a, tmp, mid, hi);
    merge_halves(a, tmp, lo, mid, hi);
}

static void pmsort(Point *a, Point *tmp, int lo, int hi) {
    if (hi - lo <= 1) return;
    int mid = (lo + hi) / 2;
    #pragma omp task shared(a, tmp) if (hi - lo > TASK_THRESHOLD)
    pmsort(a, tmp, lo, mid);
    #pragma omp task shared(a, tmp) if (hi - lo > TASK_THRESHOLD)
    pmsort(a, tmp, mid, hi);
    #pragma omp taskwait
    merge_halves(a, tmp, lo, mid, hi);
}

// Монотонная цепочка Эндрю на отсортированном диапазоне [lo,hi)
static void andrew_on_range(const Point *pts, int lo, int hi, Hull *out) {
    int m = hi - lo;
    h_init(out, m);
    if (m == 0) return;
    if (m == 1) { h_push(out, lo); return; }
    int *st = malloc(sizeof(int) * (size_t)(2 * m)); // до 2m: нижняя + верхняя части
    int top = 0, i;
    for (i = lo; i < hi; ++i) {
        while (top >= 2 && orient(&pts[st[top - 2]], &pts[st[top - 1]], &pts[i]) <= 0) top--;
        st[top++] = i;
    }
    int lower = top;
    for (i = hi - 2; i >= lo; --i) {
        while (top > lower && orient(&pts[st[top - 2]], &pts[st[top - 1]], &pts[i]) <= 0) top--;
        st[top++] = i;
    }
    top--;
    for (i = 0; i < top; ++i) h_push(out, st[i]);
    free(st);
}

// Эндрю по объединению двух оболочек (для вырожденного merge)
static void andrew_on_indices(const Point *pts, const Hull *hL, const Hull *hR, Hull *out) {
    int total = hL->n + hR->n;
    Point *sub = malloc(sizeof(Point) * (size_t)total);
    int *idx = malloc(sizeof(int) * (size_t)total);
    int m = 0, i;
    for (i = 0; i < hL->n; ++i) { sub[m] = pts[hL->v[i]]; idx[m] = hL->v[i]; m++; }
    for (i = 0; i < hR->n; ++i) { sub[m] = pts[hR->v[i]]; idx[m] = hR->v[i]; m++; }
    for (i = 0; i < m; ++i)
        for (int j = i + 1; j < m; ++j)
            if (cmp_point(&sub[j], &sub[i]) < 0) {
                Point tp = sub[i]; sub[i] = sub[j]; sub[j] = tp;
                int ti = idx[i]; idx[i] = idx[j]; idx[j] = ti;
            }
    h_init(out, m);
    if (m == 0) { free(sub); free(idx); return; }
    if (m == 1) { h_push(out, idx[0]); free(sub); free(idx); return; }
    int *st = malloc(sizeof(int) * (size_t)(2 * m));
    int top = 0;
    for (i = 0; i < m; ++i) {
        while (top >= 2 && orient(&sub[st[top - 2]], &sub[st[top - 1]], &sub[i]) <= 0) top--;
        st[top++] = i;
    }
    int lower = top;
    for (i = m - 2; i >= 0; --i) {
        while (top > lower && orient(&sub[st[top - 2]], &sub[st[top - 1]], &sub[i]) <= 0) top--;
        st[top++] = i;
    }
    top--;
    for (i = 0; i < top; ++i) h_push(out, idx[st[i]]);
    free(st); free(sub); free(idx);
}

// Удаление коллинеарных вершин (угол 180)
static void remove_collinear(const Point *pts, Hull *h) {
    int n = h->n;
    if (n <= 2) return;
    Hull tmp;
    h_init(&tmp, n);
    for (int i = 0; i < n; ++i) {
        int p0 = h->v[(i - 1 + n) % n];
        int p1 = h->v[i];
        int p2 = h->v[(i + 1) % n];
        if (orient(&pts[p0], &pts[p1], &pts[p2]) != 0.0)
            h_push(&tmp, p1);
    }
    memcpy(h->v, tmp.v, sizeof(int) * (size_t)tmp.n);
    h->n = tmp.n;
    h_free(&tmp);
}

// опорные прямые
static void find_upper(const Point *pts, const Hull *hL, const Hull *hR,
                       int *a_pos, int *b_pos) {
    int a = 0, b = 0, i;
    for (i = 1; i < hL->n; ++i)
        if (pts[hL->v[i]].x > pts[hL->v[a]].x ||
            (pts[hL->v[i]].x == pts[hL->v[a]].x && pts[hL->v[i]].y > pts[hL->v[a]].y)) a = i;
    for (i = 1; i < hR->n; ++i)
        if (pts[hR->v[i]].x < pts[hR->v[b]].x ||
            (pts[hR->v[i]].x == pts[hR->v[b]].x && pts[hR->v[i]].y < pts[hR->v[b]].y)) b = i;
    while (1) {
        int changed = 0;
        while (orient(&pts[hL->v[a]], &pts[hR->v[b]], &pts[hL->v[(a + 1) % hL->n]]) > 0) {
            a = (a + 1) % hL->n; changed = 1;
        }
        while (orient(&pts[hL->v[a]], &pts[hR->v[b]], &pts[hR->v[(b - 1 + hR->n) % hR->n]]) > 0) {
            b = (b - 1 + hR->n) % hR->n; changed = 1;
        }
        if (!changed) break;
    }
    *a_pos = a; *b_pos = b;
}

static void find_lower(const Point *pts, const Hull *hL, const Hull *hR,
                       int *a_pos, int *b_pos) {
    int a = 0, b = 0, i;
    for (i = 1; i < hL->n; ++i)
        if (pts[hL->v[i]].x > pts[hL->v[a]].x ||
            (pts[hL->v[i]].x == pts[hL->v[a]].x && pts[hL->v[i]].y > pts[hL->v[a]].y)) a = i;
    for (i = 1; i < hR->n; ++i)
        if (pts[hR->v[i]].x < pts[hR->v[b]].x ||
            (pts[hR->v[i]].x == pts[hR->v[b]].x && pts[hR->v[i]].y < pts[hR->v[b]].y)) b = i;
    while (1) {
        int changed = 0;
        while (orient(&pts[hL->v[a]], &pts[hR->v[b]], &pts[hL->v[(a - 1 + hL->n) % hL->n]]) < 0) {
            a = (a - 1 + hL->n) % hL->n; changed = 1;
        }
        while (orient(&pts[hL->v[a]], &pts[hR->v[b]], &pts[hR->v[(b + 1) % hR->n]]) < 0) {
            b = (b + 1) % hR->n; changed = 1;
        }
        if (!changed) break;
    }
    *a_pos = a; *b_pos = b;
}

// объединение двух оболочек
static void merge_hulls(const Point *pts, const Hull *hL, const Hull *hR, Hull *out) {
    if (hL->n == 0) { h_copy(hR, out); return; }
    if (hR->n == 0) { h_copy(hL, out); return; }
    if (hL->n <= 2 || hR->n <= 2) {   // вырожденный случай
        andrew_on_indices(pts, hL, hR, out);
        return;
    }
    int uL, uR, lL, lR;
    find_upper(pts, hL, hR, &uL, &uR);
    find_lower(pts, hL, hR, &lL, &lR);
    h_init(out, hL->n + hR->n);
    int i = lR;                        // R: от r_bottom до r_top (CCW)
    while (1) {
        h_push(out, hR->v[i]);
        if (i == uR) break;
        i = (i + 1) % hR->n;
    }
    int j = uL;                        // L: от l_top до l_bottom (CCW)
    while (1) {
        h_push(out, hL->v[j]);
        if (j == lL) break;
        j = (j + 1) % hL->n;
    }
    remove_collinear(pts, out);
}

// рекурсия
static void rec_seq(const Point *pts, int lo, int hi, Hull *out) {
    if (hi - lo <= BASE) { andrew_on_range(pts, lo, hi, out); return; }
    int mid = (lo + hi) / 2;
    Hull hL, hR;
    rec_seq(pts, lo, mid, &hL);
    rec_seq(pts, mid, hi, &hR);
    merge_hulls(pts, &hL, &hR, out);
    h_free(&hL); h_free(&hR);
}

static void rec_par(const Point *pts, int lo, int hi, Hull *out) {
    if (hi - lo <= BASE) { andrew_on_range(pts, lo, hi, out); return; }
    int mid = (lo + hi) / 2;
    Hull hL, hR;
    h_init(&hL, 8); h_init(&hR, 8);
    #pragma omp task shared(hL) if (hi - lo > TASK_THRESHOLD)
    rec_par(pts, lo, mid, &hL);
    #pragma omp task shared(hR) if (hi - lo > TASK_THRESHOLD)
    rec_par(pts, mid, hi, &hR);
    #pragma omp taskwait
    merge_hulls(pts, &hL, &hR, out);
    h_free(&hL); h_free(&hR);
}

// быстрый ввод чисел
typedef struct { const char *p; const char *end; } Scanner;
static int sc_next_double(Scanner *s, double *out) {
    while (s->p < s->end && (*s->p == ' ' || *s->p == '\n' || *s->p == '\t' || *s->p == '\r')) s->p++;
    if (s->p >= s->end) return 0;
    char *endp;
    *out = strtod(s->p, &endp);
    if (endp == s->p) return 0;
    s->p = endp;
    return 1;
}
static int sc_next_int(Scanner *s, int *out) {
    while (s->p < s->end && (*s->p == ' ' || *s->p == '\n' || *s->p == '\t' || *s->p == '\r')) s->p++;
    if (s->p >= s->end) return 0;
    int neg = 0;
    if (*s->p == '-') { neg = 1; s->p++; }
    long v = 0;
    while (s->p < s->end && *s->p >= '0' && *s->p <= '9') { v = v * 10 + (*s->p - '0'); s->p++; }
    *out = (int)(neg ? -v : v);
    return 1;
}

static int read_points(const char *fname, Point **out_pts, int *out_n) {
    FILE *f = fopen(fname, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", fname); return -1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    buf[got] = 0;
    fclose(f);
    Scanner sc = { buf, buf + got };
    int n;
    if (!sc_next_int(&sc, &n) || n < 0) { fprintf(stderr, "bad first line\n"); free(buf); return -1; }
    Point *pts = malloc(sizeof(Point) * (size_t)(n > 0 ? n : 1));
    double x, y;
    int cnt = 0;
    while (cnt < n && sc_next_double(&sc, &x) && sc_next_double(&sc, &y)) {
        pts[cnt].x = x; pts[cnt].y = y; cnt++;
    }
    if (cnt != n) {
        fprintf(stderr, "expected %d points, got %d\n", n, cnt);
        free(pts); free(buf); return -1;
    }
    free(buf);
    *out_pts = pts; *out_n = cnt;
    return 0;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s -i <in> -o <out> [-t threads] [-m par|seq] [-v visfile] [-c] [-h]\n"
        prog);
}

int main(int argc, char **argv) {
    const char *in = NULL, *out = NULL, *vis = NULL;
    int threads = 1, parallel = 1, check = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-i") && i + 1 < argc) in = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) parallel = !strcmp(argv[++i], "par");
        else if (!strcmp(argv[i], "-v") && i + 1 < argc) vis = argv[++i];
        else if (!strcmp(argv[i], "-c")) check = 1;
        else if (!strcmp(argv[i], "-h")) { usage(argv[0]); return 0; }
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); usage(argv[0]); return 1; }
    }
    if (!in || !out) { usage(argv[0]); return 1; }
    if (threads < 1) threads = 1;

    Point *pts;
    int n;
    if (read_points(in, &pts, &n) != 0) return 1;

    omp_set_num_threads(threads);

    double t0, t1, t_sort = 0, t_hull = 0;

    // сортировка
    Point *tmp = malloc(sizeof(Point) * (size_t)n);
    t0 = omp_get_wtime();
    #pragma omp parallel
    #pragma omp single
    {
        if (parallel) pmsort(pts, tmp, 0, n);
        else          msort(pts, tmp, 0, n);
    }
    t1 = omp_get_wtime();
    t_sort = t1 - t0;

    // построение оболочки
    Hull hull;
    h_init(&hull, 16);
    t0 = omp_get_wtime();
    #pragma omp parallel
    #pragma omp single
    {
        if (parallel) rec_par(pts, 0, n, &hull);
        else          rec_seq(pts, 0, n, &hull);
    }
    t1 = omp_get_wtime();
    t_hull = t1 - t0;

    free(tmp);

    // вывод результата
    FILE *fo = fopen(out, "w");
    if (!fo) { fprintf(stderr, "cannot write %s\n", out); return 1; }
    fprintf(fo, "%d\n", hull.n);
    for (int i = 0; i < hull.n; ++i)
        fprintf(fo, "%.10g %.10g\n", pts[hull.v[i]].x, pts[hull.v[i]].y);
    fclose(fo);

    // файл для визуализации
    if (vis) {
        FILE *fv = fopen(vis, "w");
        if (!fv) { fprintf(stderr, "cannot write %s\n", vis); return 1; }
        fprintf(fv, "%d\n", n);
        for (int i = 0; i < n; ++i)
            fprintf(fv, "%.10g %.10g\n", pts[i].x, pts[i].y);
        fprintf(fv, "%d\n", hull.n);
        for (int i = 0; i < hull.n; ++i)
            fprintf(fv, "%d %.10g %.10g\n", hull.v[i], pts[hull.v[i]].x, pts[hull.v[i]].y);
        fclose(fv);
    }

    // проверка корректности
    if (check) {
        Hull ref;
        h_init(&ref, 16);
        andrew_on_range(pts, 0, n, &ref);
        int ok = 1;
        if (ref.n != hull.n) ok = 0;
        else {
            for (int i = 0; i < ref.n && ok; ++i) {
                int found = 0;
                for (int j = 0; j < hull.n; ++j)
                    if (pts[ref.v[i]].x == pts[hull.v[j]].x && pts[ref.v[i]].y == pts[hull.v[j]].y) { found = 1; break; }
                if (!found) ok = 0;
            }
        }
        fprintf(stderr, "check: hull=%d ref=%d => %s\n",
                hull.n, ref.n, ok ? "OK" : "MISMATCH");
        h_free(&ref);
    }

    fprintf(stderr, "N=%d threads=%d mode=%s sort=%.6f hull=%.6f total=%.6f\n",
            n, threads, parallel ? "par" : "seq", t_sort, t_hull, t_sort + t_hull);

    h_free(&hull);
    free(pts);
    return 0;
}