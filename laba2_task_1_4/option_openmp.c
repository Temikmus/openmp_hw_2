
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Параметры генератора MCG59. */
#define MCG59_MOD_MASK ((UINT64_C(1) << 59) - UINT64_C(1))
#define MCG59_MULT UINT64_C(302875106592253)  /* 13^13 */

/* Проверяем числовые параметры командной строки. */
static int parse_u64(const char *s, uint64_t *out) {
    if (!s || s[0] == '-') return 0;
    char *end = NULL;
    errno = 0;
    unsigned long long value = strtoull(s, &end, 10);
    if (errno || end == s || *end != '\0') return 0;
    *out = (uint64_t)value;
    return 1;
}
static int parse_double(const char *s, double *out) {
    char *end = NULL;
    errno = 0;
    double value = strtod(s, &end);
    if (errno || end == s || *end != '\0' || !isfinite(value)) return 0;
    *out = value;
    return 1;
}

/* MCG59: следующее число по рекуррентной формуле генератора.
 * 128-битный тип нужен, чтобы умножение не переполнило 64 бита.
 * Основа: Math.NET Numerics (MIT), спецификация Intel oneMKL.
 */
static uint64_t mcg59_next(uint64_t *state) {
    const __uint128_t product = (__uint128_t)(*state) * MCG59_MULT;
    *state = (uint64_t)product & MCG59_MOD_MASK;
    return *state;
}

/* Последовательность Соболя: равномерно распределённые точки в (0, 1).
 * Здесь используется один измеряемый параметр для каждого испытания.
 * Основа: Marc B. Reynolds, общественное достояние.
 * https://github.com/Marc-B-Reynolds/Stand-alone-junk/blob/master/src/SFH/Sobol.h
 * Первую точку (0) пропускаем, чтобы избежать бесконечности.
 */
typedef struct {
    uint64_t index;
    uint64_t bits;
} sobol_1d_t;

static uint64_t sobol_1d_next_bits(sobol_1d_t *s) {
    const uint64_t next_index = s->index + 1;
    const unsigned c = (unsigned)__builtin_ctzll(next_index);
    s->bits ^= UINT64_C(1) << (63 - c);
    s->index = next_index;
    return s->bits;
}

/* Преобразуем биты в число строго между 0 и 1. */
static double uniform_open01(uint64_t bits) {
    return ((double)(bits >> 11) + 0.5) * 0x1.0p-53;
}

/* Превращаем равномерное число в число нормального распределения.
 */

static double normal_ppf(double p) {
    const double a1=-3.969683028665376e+01, a2= 2.209460984245205e+02,
                 a3=-2.759285104469687e+02, a4= 1.383577518672690e+02,
                 a5=-3.066479806614716e+01, a6= 2.506628277459239e+00;
    const double b1=-5.447609879822406e+01, b2= 1.615858368580409e+02,
                 b3=-1.556989798598866e+02, b4= 6.680131188771972e+01,
                 b5=-1.328068155288572e+01;
    const double c1=-7.784894002430293e-03, c2=-3.223964580411365e-01,
                 c3=-2.400758277161838e+00, c4=-2.549732539343734e+00,
                 c5= 4.374664141464968e+00, c6= 2.938163982698783e+00;
    const double d1= 7.784695709041462e-03, d2= 3.224671290700398e-01,
                 d3= 2.445134137142996e+00, d4= 3.754408661907416e+00;
    const double plow=0.02425;
    if (p < plow) {
        double q = sqrt(-2.0*log(p));
        return (((((c1*q+c2)*q+c3)*q+c4)*q+c5)*q+c6) /
               ((((d1*q+d2)*q+d3)*q+d4)*q+1.0);
    }
    if (p > 1.0-plow) {
        double q = sqrt(-2.0*log(1.0-p));
        return -(((((c1*q+c2)*q+c3)*q+c4)*q+c5)*q+c6) /
                ((((d1*q+d2)*q+d3)*q+d4)*q+1.0);
    }
    double q = p-0.5, r = q*q;
    return (((((a1*r+a2)*r+a3)*r+a4)*r+a5)*r+a6)*q /
           (((((b1*r+b2)*r+b3)*r+b4)*r+b5)*r+1.0);
}

/* Функция распределения стандартного нормального закона. */
static double standard_normal_cdf(double x) {
    return 0.5 * erfc(-x / sqrt(2.0));
}

/* Аналитическая цена опциона call по формуле Блэка–Шоулса. */
static double black_scholes_call(double s0, double k, double r,
                                 double sigma, double maturity) {
    const double vol_sqrt_t = sigma * sqrt(maturity);
    const double d1 = (log(s0/k)+(r+0.5*sigma*sigma)*maturity)/vol_sqrt_t;
    const double d2 = d1-vol_sqrt_t;
    return s0*standard_normal_cdf(d1)-k*exp(-r*maturity)*standard_normal_cdf(d2);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr,"Usage: %s N THREADS mcg59|sobol [S0 K r sigma T] [--csv]\n",argv[0]);
        return 1;
    }
    /* Читаем число испытаний, потоки и выбранный генератор. */
    uint64_t n=0, threads64=0;
    if (!parse_u64(argv[1],&n) || n==0 || n>SIZE_MAX/sizeof(double) ||
        !parse_u64(argv[2],&threads64) || threads64<1 || threads64>1024) {
        fprintf(stderr,"Invalid N or THREADS\n"); return 1;
    }
    const int generator = strcmp(argv[3],"mcg59")==0 ? 0 :
                          strcmp(argv[3],"sobol")==0 ? 1 : -1;
    if (generator<0) { fprintf(stderr,"Generator must be mcg59 or sobol\n"); return 1; }
    /* S0 — цена акции, K — цена исполнения, r — ставка,
       sigma — волатильность, T (maturity) — срок опциона. */
    double s0=100.0,k=100.0,r=0.05,sigma=0.2,maturity=1.0;
    int csv=0;
    if (argc == 5 && strcmp(argv[4],"--csv")==0) csv=1;
    else if (argc>=9) {
        if (!parse_double(argv[4],&s0) || !parse_double(argv[5],&k) ||
            !parse_double(argv[6],&r) || !parse_double(argv[7],&sigma) ||
            !parse_double(argv[8],&maturity)) {
            fprintf(stderr,"Invalid financial parameter\n"); return 1;
        }
        if (argc>=10 && strcmp(argv[9],"--csv")==0) csv=1;
    } else if (argc != 4) {
        fprintf(stderr,"Provide either no financial parameters or all five: S0 K r sigma T\n");
        return 1;
    }
    if (s0<=0 || k<=0 || sigma<=0 || maturity<=0) {
        fprintf(stderr,"Require S0>0, K>0, sigma>0, T>0\n"); return 1;
    }

    /* Выделяем память под N случайных значений. */
    double *z = malloc((size_t)n * sizeof(double));
    if (!z) { fprintf(stderr,"Not enough memory for %" PRIu64 " doubles\n",n); return 1; }
    /* Эталонная цена для сравнения с методом Монте-Карло. */
    const double exact = black_scholes_call(s0,k,r,sigma,maturity);
    const double start = omp_get_wtime();

    /* Генерация случайных значений идёт последовательно, без OpenMP. */
    uint64_t state=12345; /* начальное состояние MCG59 */
    sobol_1d_t sobol = {0, 0};
    for (uint64_t i=0; i<n; ++i) {
        const uint64_t raw = generator==0 ? (mcg59_next(&state)<<5)
                                          : sobol_1d_next_bits(&sobol);
        /* Переводим число генератора в стандартное нормальное значение. */
        z[i] = normal_ppf(uniform_open01(raw));
    }
    const double after_generation = omp_get_wtime();

    /* По каждому испытанию находим будущую выплату по опциону. */
    double sum = 0.0;
    const double drift = (r - 0.5*sigma*sigma)*maturity;
    const double volatility = sigma*sqrt(maturity);
    omp_set_dynamic(0);
    /* OpenMP распределяет испытания; reduction собирает сумму выплат. */
    #pragma omp parallel for num_threads((int)threads64) reduction(+:sum) schedule(static)
    for (uint64_t i=0; i<n; ++i) {
        /* Моделируем будущую цену акции. */
        const double st = s0*exp(drift + volatility*z[i]);
        /* Выплата: разница цен, но не меньше нуля. */
        const double payoff = fmax(st-k, 0.0);
        sum += payoff;
    }
    const double end = omp_get_wtime();
    /* Среднюю выплату дисконтируем — получаем цену сегодня. */
    const double estimate = exp(-r*maturity)*sum/(double)n;
    /* Отдельно измеряем генерацию, расчёт выплат и общее время. */
    const double gen_time = after_generation-start;
    const double compute_time = end-after_generation;
    const double total_time = end-start;
    /* Выводим результаты текстом или строкой CSV для графиков. */
    if (csv) {
        /* generator,n,threads,estimate,exact,error,gen_time,compute_time,total_time,S0,K,r,sigma,T */
        printf("%s,%" PRIu64 ",%" PRIu64 ",%.15g,%.15g,%.15g,%.9f,%.9f,%.9f,%.9g,%.9g,%.9g,%.9g,%.9g\n",
               argv[3],n,threads64,estimate,exact,fabs(estimate-exact),
               gen_time,compute_time,total_time,s0,k,r,sigma,maturity);
    } else {
        printf("Task 4: European call option (OpenMP)\n");
        printf("Generator: %s, N: %" PRIu64 ", threads: %" PRIu64 "\n",argv[3],n,threads64);
        printf("S0=%.4f K=%.4f r=%.4f sigma=%.4f T=%.4f\n",s0,k,r,sigma,maturity);
        printf("Black-Scholes price: %.12f\n",exact);
        printf("Monte Carlo price:  %.12f\n",estimate);
        printf("Absolute error:     %.12g\n",fabs(estimate-exact));
        printf("Generation time: %.6f s\nCompute time: %.6f s\nTotal time: %.6f s\n",
               gen_time,compute_time,total_time);
    }
    free(z);
    return 0;
}
