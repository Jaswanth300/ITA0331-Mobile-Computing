#include <stdio.h>
#include <math.h>

double erlang_b(int C, double A) {
    if (C <= 0 || A <= 0.0) return 0.0;
    double inv_b = 1.0;
    for (int k = 1; k <= C; ++k) {
        inv_b = 1.0 + ((double)k / A) * inv_b;
    }
    return 1.0 / inv_b;
}

double max_traffic_erlang_b(int C, double target_gos) {
    double lo = 0.0, hi = (double)C * 2.0;
    for (int it = 0; it < 60; ++it) {
        double mid = 0.5 * (lo + hi);
        if (erlang_b(C, mid) <= target_gos) lo = mid;
        else hi = mid;
    }
    return lo;
}

double analytical_sir_db(int N, double n, int K) {
    double Q = sqrt(3.0 * (double)N);
    double sir_lin = pow(Q, n) / (double)K;
    return 10.0 * log10(sir_lin);
}

int main(void) {
    const int S = 336;
    const double target_gos = 0.02;
    const double n_base = 3.5;

    printf("=====================================================================\n");
    printf(" ITA0331 Mobile Computing - Assignment 1 Cellular Network Simulator\n");
    printf(" Student: Naga Jaswanth B (192424300) | S = 336 ch | GoS <= 2%%\n");
    printf("=====================================================================\n\n");

    printf("[Sanity Check] N=7, n=4.0, K=6 equidistant -> SIR = %.4f dB\n\n",
           analytical_sir_db(7, 4.0, 6));

    int Ns[] = {3, 4, 7, 12};
    printf("%-18s %-4s %-7s %-9s %-10s\n", "Strategy", "N", "Ch/Unit", "E/Cell", "SIR(n=3.5)");
    printf("---------------------------------------------------------------------\n");
    for (int i = 0; i < 4; ++i) {
        int N = Ns[i];
        int c_omni = S / N;
        double e_omni = max_traffic_erlang_b(c_omni, target_gos);
        printf("%-18s %-4d %-7d %-9.2f %-10.2f\n",
               "Omni Fixed", N, c_omni, e_omni, analytical_sir_db(N, n_base, 6));

        int c_sec = S / (3 * N);
        double e_sec = 3.0 * max_traffic_erlang_b(c_sec, target_gos);
        printf("%-18s %-4d %-7d %-9.2f %-10.2f\n",
               "120-deg Sector", N, c_sec, e_sec, analytical_sir_db(N, n_base, 2));
    }

    printf("\n[Day-4 Stadium Surge] 25,000 attendees x 0.05 E = 1250.0 E in 1 km^2\n");
    double orig_cap = 3.0 * max_traffic_erlang_b(28, target_gos);
    double orig_blk = erlang_b(28, 1250.0 / 3.0) * 100.0;
    double mod_cap  = 19.0 * 6.0 * max_traffic_erlang_b(18, target_gos);
    printf("  Original 1-site N=4 (120 deg): Cap = %.2f E, Blocking = %.2f%%\n", orig_cap, orig_blk);
    printf("  Modified 19-node N=3 (60 deg): Cap = %.2f E, SIR(n=3.5,K=1) = %.2f dB\n",
           mod_cap, analytical_sir_db(3, n_base, 1));
    return 0;
}
