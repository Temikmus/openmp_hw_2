#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <utility>
#include <omp.h>

struct Result {
    std::vector<double> u;
    int iterations;
    double seconds;
};

// Инициализация сетки
std::vector<double> init(int n, double c, double initial) {
    std::vector<double> u(n * n, initial);
    for (int i = 0; i < n; ++i) {
        u[i] = u[(n - 1) * n + i] = c;
        u[i * n] = u[i * n + n - 1] = c;
    }
    return u;
}

Result sequential(int n, double c, double initial, double f, double eps) {
    auto u = init(n, c, initial);
    const double h = 1.0 / (n - 1);
    const double rhs = h * h * f;
    int iterations = 0;
    double delta;
    const double start = omp_get_wtime();
    do {
        delta = 0.0;
        for (int i = 1; i < n - 1; ++i) {
            for (int j = 1; j < n - 1; ++j) {
                const int k = i * n + j;
                const double v = 0.25 * (u[k - n] + u[k + n] + u[k - 1] + u[k + 1] - rhs);
                delta = std::max(delta, std::abs(v - u[k]));
                u[k] = v;
            }
        }
        ++iterations;
    } while (delta >= eps);
    return {std::move(u), iterations, omp_get_wtime() - start};
}

Result parallel(int n, int block, int threads, double c, double initial, double f, double eps) {
    auto u = init(n, c, initial);
    const double h = 1.0 / (n - 1);
    const double rhs = h * h * f;
    const int blocks = (n - 2 + block - 1) / block;
    int iterations = 0;
    double delta = 0.0;
    bool done = false;
    const double start = omp_get_wtime();
    #pragma omp parallel num_threads(threads) shared(u, delta, done, iterations)
    {
        do {
            for (int wave = 0; wave < 2 * blocks - 1; ++wave) {
                const int first = std::max(0, wave - blocks + 1);
                const int last = std::min(blocks - 1, wave);
                // Обработка одной волны
                #pragma omp for schedule(static) reduction(max:delta)
                for (int bi = first; bi <= last; ++bi) {
                    const int bj = wave - bi;
                    const int i0 = 1 + bi * block;
                    const int j0 = 1 + bj * block;
                    const int i1 = std::min(n - 1, i0 + block);
                    const int j1 = std::min(n - 1, j0 + block);
                    for (int i = i0; i < i1; ++i) {
                        for (int j = j0; j < j1; ++j) {
                            const int k = i * n + j;
                            const double v = 0.25 * (u[k - n] + u[k + n] + u[k - 1] + u[k + 1] - rhs);
                            delta = std::max(delta, std::abs(v - u[k]));
                            u[k] = v;
                        }
                    }
                }
            }
            #pragma omp single
            {
                ++iterations;
                done = delta < eps;
                delta = 0.0;
            }
        } while (!done);
    }
    return {std::move(u), iterations, omp_get_wtime() - start};
}

int main(int argc, char** argv) {
    std::ifstream config(argc > 1 ? argv[1] : "config.txt");
    double c, initial, f, eps;
    int block;
    if (!(config >> c >> initial >> f >> eps >> block) || eps <= 0 || block <= 0) {
        std::cerr << "Invalid configuration\n";
        return 1;
    }
    std::string line;
    std::getline(config, line);
    std::getline(config, line);
    std::istringstream sizes_line(line);
    std::getline(config, line);
    std::istringstream threads_line(line);
    std::vector<int> sizes, counts;
    for (int n; sizes_line >> n;) sizes.push_back(n);
    for (int p; threads_line >> p;) counts.push_back(p);
    if (sizes.empty() || counts.empty() || *std::min_element(sizes.begin(), sizes.end()) < 3 ||
        *std::min_element(counts.begin(), counts.end()) < 1) return 1;

    omp_set_dynamic(0);
    std::ofstream out("benchmark.csv");
    out << "grid_size,block_size,threads,seq_iterations,iterations,sequential_time,parallel_time,speedup,efficiency,max_difference\n";
    out << std::setprecision(12);
    for (int n : sizes) {
        const Result seq = sequential(n, c, initial, f, eps);
        std::ofstream temperature("temperature_" + std::to_string(n) + ".csv");
        temperature << std::setprecision(12);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (j) temperature << ',';
                temperature << seq.u[i * n + j];
            }
            temperature << '\n';
        }
        for (int p : counts) {
            const Result par = parallel(n, block, p, c, initial, f, eps);
            double diff = 0.0;
            for (size_t i = 0; i < seq.u.size(); ++i)
                diff = std::max(diff, std::abs(seq.u[i] - par.u[i]));
            const double speedup = seq.seconds / par.seconds;
            out << n << ',' << block << ',' << p << ',' << seq.iterations << ',' << par.iterations << ','
                << seq.seconds << ',' << par.seconds << ',' << speedup << ',' << 100.0 * speedup / p << ',' << diff << std::endl;
            std::cout << "N=" << n << " p=" << p << " iterations=" << par.iterations
                      << " seq=" << seq.seconds << " s parallel=" << par.seconds
                      << " s difference=" << diff << std::endl;
        }
    }
}
