#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <random>
#include <iomanip>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <fstream>
#include <numeric>
#include <condition_variable>
#include <mutex>
using namespace std;
using Matrix = vector<vector<int64_t>>;
using Clock = chrono::steady_clock;

struct Result {
    double seconds;
    int64_t checksum;
};

Result multiply(const Matrix& A, const Matrix& B, int T) {
    int n = (int)A.size(), m = (int)B.size(), k = (int)B[0].size();
    Matrix C(n, vector<int64_t>(k, 0));
    atomic<int> done{0};
    vector<thread> workers;
    mutex progressMutex;
    condition_variable finished;
    auto work = [&](int begin, int end) {
        for (int i = begin; i < end; ++i) {
            for (int t = 0; t < m; ++t) {
                int64_t a = A[i][t];
                for (int j = 0; j < k; ++j)
                    C[i][j] += a * B[t][j];
            }
            if (done.fetch_add(1, memory_order_acq_rel) + 1 == n) {
                lock_guard<mutex> lock(progressMutex);
                finished.notify_one();
            }
        }
    };
    auto start = Clock::now();
    int begin = 0;
    for (int t = 0; t < T; ++t) {
        int count = n / T + (t < n % T ? 1 : 0);
        if (count > 0) workers.emplace_back(work, begin, begin + count);
        begin += count;
    }
    int last = -1;
    while (done.load(memory_order_relaxed) < n) {
        int percent = int(100LL * done.load(memory_order_relaxed) / n);
        if (percent != last) {
            cout << "\rProgress: " << setw(3) << percent << "%" << flush;
            last = percent;
        }
        unique_lock<mutex> lock(progressMutex);
        finished.wait_for(lock, chrono::milliseconds(200), [&] { return done.load(memory_order_acquire) == n; });
    }
    for (auto& w : workers) w.join();
    auto finish = Clock::now();
    cout << "\rProgress: 100%\n";
    int64_t sum = 0;
    for (const auto& row : C) for (auto x : row) sum += x;
    return {chrono::duration<double>(finish - start).count(), sum};
}

Matrix generate(int n, int m) {
    static mt19937 gen(42);
    uniform_int_distribution<int> dist(0, 9);
    Matrix a(n, vector<int64_t>(m));
    for (auto& row : a) for (auto& x : row) x = dist(gen);
    return a;
}

int main() {
    cout << "1 - Multiply matrices\n2 - Benchmark one size and thread count (5 runs)\n";
    int mode, n, m, k, T;
    cout << "Mode: ";
    if (!(cin >> mode) || (mode != 1 && mode != 2)) return 1;
    cout << "Enter n m k T: ";
    if (!(cin >> n >> m >> k >> T) || n < 1 || m < 1 || k < 1 || T < 1) {
        cout << "Invalid input\n"; return 1;
    }
    try {
        Matrix A = generate(n, m), B = generate(m, k);
        vector<double> times;
        int runs = mode == 2 ? 5 : 1;
        int64_t checksum = 0;
        for (int i = 0; i < runs; ++i) {
            Result r = multiply(A, B, T);
            times.push_back(r.seconds);
            checksum = r.checksum;
            cout << "Run " << i + 1 << ": " << fixed << setprecision(6)
                 << r.seconds << " s; checksum = " << checksum << "\n";
        }
        if (mode == 2) {
            sort(times.begin(), times.end());
            double avg = (times[1] + times[2] + times[3]) / 3;
            cout << "Trimmed mean: " << avg << " s\n";
            ofstream out("results.csv", ios::app);
            if (out) out << n << ',' << m << ',' << k << ',' << T << ','
                         << fixed << setprecision(6) << avg << ',' << checksum << '\n';
            else cerr << "Cannot open results.csv\n";
        }
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << '\n'; return 1;
    }
    return 0;
}
