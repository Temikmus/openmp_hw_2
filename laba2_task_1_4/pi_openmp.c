/*
 * Задание 1. Вычисление числа pi методом Монте-Карло с OpenMP.
 * N — количество случайных точек; THREADS — число потоков.
 * Запуск: ./pi_openmp 10000000 4 [seed] [--csv]
 */
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* SplitMix64 превращает ключ в псевдослучайное число.
 */
static uint64_t splitmix64(uint64_t x) {
    uint64_t z = (x += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

/* Получаем число от 0 до 1 (не включая 1). */
static double uniform01(uint64_t key) {
    return (double)(splitmix64(key) >> 11) * 0x1.0p-53;
}

/* Проверяем целочисленный аргумент командной строки. */
static int parse_u64(const char *s, uint64_t *out) {
    if (!s || s[0] == '-') return 0;
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno || end == s || *end != '\0') return 0;
    *out = (uint64_t)v;
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s N THREADS [SEED] [--csv]\n", argv[0]);
        return 1;
    }
    /* Читаем число точек, число потоков и начальный ключ генератора. */
    uint64_t n = 0, threads64 = 0, seed = 12345;
    if (!parse_u64(argv[1], &n) || n == 0 ||
        !parse_u64(argv[2], &threads64) || threads64 == 0 || threads64 > 1024 ||
        n > UINT64_MAX/2) {
        fprintf(stderr, "Invalid N/THREADS. Require N>0, THREADS in [1,1024].\n");
        return 1;
    }
    int csv = 0;
    if (argc >= 4) {
        if (strcmp(argv[3], "--csv") == 0) csv = 1;
        else if (!parse_u64(argv[3], &seed)) {
            fprintf(stderr, "Invalid SEED\n");
            return 1;
        }
    }
    if (argc >= 5 && strcmp(argv[4], "--csv") == 0) csv = 1;

    /* Отключаем автоматическое изменение числа потоков. */
    omp_set_dynamic(0);
    unsigned long long hits = 0;
    const double start = omp_get_wtime();
    /* Потоки делят точки между собой; reduction безопасно суммирует попадания. */
    #pragma omp parallel for num_threads((int)threads64) reduction(+:hits) schedule(static)
    for (uint64_t i = 0; i < n; ++i) {
        /* Для каждой точки создаём свой ключ. */
        uint64_t key = seed + 2 * i;
        /* Переводим координаты в диапазон от -1 до 1. */
        double x = 2.0 * uniform01(key) - 1.0;
        double y = 2.0 * uniform01(key + 1) - 1.0;
        /* Точка внутри круга радиуса 1? Тогда считаем попадание. */
        if (x*x + y*y <= 1.0) ++hits;
    }
    const double elapsed = omp_get_wtime() - start;
    /* Доля попаданий умножается на 4 — так получаем оценку pi. */
    const double estimate = 4.0 * (double)hits / (double)n;
    const double ref = acos(-1.0);
    /* Выводим результат: в CSV для графиков или обычным текстом. */
    if (csv) {
        /* n,threads,estimate,reference,absolute_error,total_time,hits,seed */
        printf("%" PRIu64 ",%" PRIu64 ",%.15g,%.15g,%.15g,%.9f,%llu,%" PRIu64 "\n",
               n, threads64, estimate, ref, fabs(estimate - ref), elapsed, hits, seed);
    } else {
        printf("Task 1: pi Monte Carlo (OpenMP)\n");
        printf("N: %" PRIu64 ", threads: %" PRIu64 ", seed: %" PRIu64 "\n", n, threads64, seed);
        printf("Hits in circle: %llu / %" PRIu64 "\n", hits, n);
        printf("pi estimate: %.12f\npi reference: %.12f\nabsolute error: %.12g\n",
               estimate, ref, fabs(estimate - ref));
        printf("Time: %.6f s\n", elapsed);
    }
    return 0;
}
