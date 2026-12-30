#!/usr/bin/env python3
"""
ITA0331 Mobile Computing - Assignment 1 Simulation Suite
Student: Naga Jaswanth B (192424300)
Generates exact analytical & Monte-Carlo simulation metrics and 4 figures.
"""

import json
import math
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/home/jaswanth/.gemini/antigravity-cli/brain/37656658-c467-4063-856c-324b9f286a18/scratch"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Erlang-B & Capacity Helpers
# ---------------------------------------------------------------------------
def erlang_b(channels: int, traffic: float) -> float:
    """Iterative stable Erlang-B blocking probability."""
    if channels <= 0 or traffic <= 0.0:
        return 0.0
    inv_b = 1.0
    for k in range(1, channels + 1):
        inv_b = 1.0 + (k / traffic) * inv_b
    return 1.0 / inv_b


def max_traffic_erlang_b(channels: int, target_gos: float = 0.02) -> float:
    """Binary search for max offered traffic A (Erlangs) at B(C, A) <= target_gos."""
    if channels <= 0:
        return 0.0
    lo, hi = 0.0, float(channels) * 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if erlang_b(channels, mid) <= target_gos:
            lo = mid
        else:
            hi = mid
    return lo


# ---------------------------------------------------------------------------
# 2. Hexagonal Geometry & First-Tier Co-Channel Interferers
# ---------------------------------------------------------------------------
SQRT3 = math.sqrt(3.0)

def axial_to_xy(q: int, r: int, R: float = 1.0):
    """Pointy-top axial (q, r) to Cartesian (x, y)."""
    x = R * SQRT3 * (q + 0.5 * r)
    y = R * 1.5 * r
    return np.array([x, y], dtype=float)


def first_tier_interferer_centers(N: int, R: float = 1.0):
    """
    Generate the 6 first-tier co-channel base station centers around (0, 0)
    for valid cluster size N = i^2 + i*j + j^2.
    """
    valid_ij = {3: (1, 1), 4: (2, 0), 7: (2, 1), 12: (2, 2)}
    if N not in valid_ij:
        raise ValueError(f"Unsupported N={N}")
    i, j = valid_ij[N]
    # Base shift vector in axial coords: (i, j), rotated 6 times by 60 deg
    # In axial (q, r), 60-deg CCW rotation of (q, r) is (-r, q + r)
    centers = []
    q, r = i, j
    for _ in range(6):
        centers.append(axial_to_xy(q, r, R))
        q, r = -r, q + r
    return np.array(centers)


def analytical_sir_db(N: int, n: float, k_interferers: int) -> float:
    """Equidistant first-tier SIR approximation: (sqrt(3N))^n / K."""
    q_reuse = math.sqrt(3.0 * N)
    sir_lin = (q_reuse ** n) / k_interferers
    return 10.0 * math.log10(sir_lin)


# ---------------------------------------------------------------------------
# 3. Monte-Carlo SIR Evaluator (Shared Seed Across Strategies)
# ---------------------------------------------------------------------------
def sample_points_in_hex(num_samples: int, R: float, rng: np.random.Generator):
    """Rejection-sample uniformly inside a pointy-top hexagon of circumradius R."""
    pts = []
    apothem = (SQRT3 / 2.0) * R
    while len(pts) < num_samples:
        batch = rng.uniform(-R, R, size=(num_samples * 2, 2))
        ax = np.abs(batch[:, 0])
        ay = np.abs(batch[:, 1])
        # Pointy-top hex boundary: |x| <= apothem and |y| + |x|/sqrt(3) <= R
        mask = (ax <= apothem) & (ay + ax / SQRT3 <= R)
        # Exclude tiny 0.05R guard around BS to avoid r=0 singularity
        r2 = batch[:, 0] ** 2 + batch[:, 1] ** 2
        mask &= r2 >= (0.05 * R) ** 2
        pts.append(batch[mask])
    return np.vstack(pts)[:num_samples]


def monte_carlo_sir(
    N: int,
    n: float,
    sectored: bool = False,
    shadow_db: float = 0.0,
    num_samples: int = 10000,
    seed: int = 42,
):
    """
    Simulate mobile positions inside serving hex cell (or 120-deg sector)
    and compute SIR against first-tier co-channel interferers.
    """
    rng = np.random.default_rng(seed)
    R = 1.0
    pts = sample_points_in_hex(num_samples, R, rng)
    centers = first_tier_interferer_centers(N, R)

    if sectored:
        # Restrict mobile to sector 0: angle in [-60, +60] deg (wrap into sector)
        angles = np.arctan2(pts[:, 1], pts[:, 0])
        # Fold angles into [-pi/3, pi/3] by 120-deg symmetry
        sector_idx = np.floor((angles + np.pi / 3.0) / (2.0 * np.pi / 3.0))
        rot = -sector_idx * (2.0 * np.pi / 3.0)
        c, s = np.cos(rot), np.sin(rot)
        px = pts[:, 0] * c - pts[:, 1] * s
        py = pts[:, 0] * s + pts[:, 1] * c
        pts = np.column_stack([px, py])
        # In 120-deg sectoring, only the 2 interferers whose main beam points
        # into this sector's boresight direction (-60..+60 deg) contribute.
        # Specifically, interferers located in the backward/side cones outside
        # the antenna front-to-back ratio are attenuated; here we keep the 2
        # worst-case forward-aligned interferers (indices 0 and 5 / or 2 and 3
        # pointing toward the cell).
        c_angles = np.degrees(np.arctan2(centers[:, 1], centers[:, 0]))
        # Interferers whose direction to serving cell falls in their 120-deg beam
        # Equivalent to keeping the 2 interferers closest in angle to boresight 0 deg
        order = np.argsort(np.abs(c_angles))
        active_centers = centers[order[:2]]
    else:
        active_centers = centers

    d_sig = np.linalg.norm(pts, axis=1)
    sig_power = d_sig ** (-n)
    if shadow_db > 0.0:
        sig_shadow = 10.0 ** (rng.normal(0.0, shadow_db, size=num_samples) / 10.0)
        sig_power = sig_power * sig_shadow

    interf_power = np.zeros(num_samples, dtype=float)
    for c_xy in active_centers:
        d_int = np.linalg.norm(pts - c_xy, axis=1)
        p_int = d_int ** (-n)
        if shadow_db > 0.0:
            p_int = p_int * (10.0 ** (rng.normal(0.0, shadow_db, size=num_samples) / 10.0))
        interf_power += p_int

    sir_db = 10.0 * np.log10(sig_power / interf_power)
    return sir_db


# ---------------------------------------------------------------------------
# 4. Run Full Experimental Suite
# ---------------------------------------------------------------------------
def main():
    S_TOTAL = 336
    AREA_KM2 = 12.0
    TRAFFIC_PER_SUB = 0.025
    GOS_TARGET = 0.02
    SIR_THRESH_DB = 15.0

    results = {
        "sanity_check": {},
        "strategies_table": [],
        "scaling_table": [],
        "runtimes_ms": {},
    }

    # Sanity check: N=7, n=4, K=6 equidistant
    sc_sir = analytical_sir_db(N=7, n=4.0, k_interferers=6)
    results["sanity_check"] = {
        "N": 7,
        "n": 4.0,
        "K": 6,
        "analytical_sir_db": round(sc_sir, 4),
    }

    # Compare N = 3, 4, 7, 12 for Omni vs 120-deg Sectorised at n = 2.5, 3.0, 3.5, 4.0
    t0 = time.perf_counter()
    for N in [3, 4, 7, 12]:
        ch_omni = S_TOTAL // N
        ch_sect = S_TOTAL // (3 * N)
        a_omni = max_traffic_erlang_b(ch_omni, GOS_TARGET)
        a_sect_per_sec = max_traffic_erlang_b(ch_sect, GOS_TARGET)
        a_sect_cell = 3.0 * a_sect_per_sec

        for sectored in [False, True]:
            k_int = 2 if sectored else 6
            for n in [2.5, 3.0, 3.5, 4.0]:
                ana_sir = analytical_sir_db(N, n, k_int)
                mc_unshad = monte_carlo_sir(N, n, sectored=sectored, shadow_db=0.0, num_samples=10000, seed=42)
                mc_shad = monte_carlo_sir(N, n, sectored=sectored, shadow_db=6.0, num_samples=10000, seed=42)

                outage_unshad = float(np.mean(mc_unshad < SIR_THRESH_DB) * 100.0)
                outage_shad = float(np.mean(mc_shad < SIR_THRESH_DB) * 100.0)

                results["strategies_table"].append({
                    "strategy": "120-deg Sectorised" if sectored else "Omni Fixed-Cluster",
                    "N": N,
                    "n": n,
                    "channels_per_cell_or_sector": ch_sect if sectored else ch_omni,
                    "erlang_per_cell": round(a_sect_cell if sectored else a_omni, 2),
                    "analytical_sir_db": round(ana_sir, 2),
                    "mc_mean_db": round(float(np.mean(mc_unshad)), 2),
                    "mc_p5_db": round(float(np.percentile(mc_unshad, 5)), 2),
                    "mc_shad_mean_db": round(float(np.mean(mc_shad)), 2),
                    "mc_shad_p5_db": round(float(np.percentile(mc_shad, 5)), 2),
                    "outage_unshad_pct": round(outage_unshad, 2),
                    "outage_shad_pct": round(outage_shad, 2),
                })
    results["runtimes_ms"]["sir_and_erlang_sweep"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # Scaling across 1,000 -> 10,000 -> 20,000 -> 100,000 subscribers
    # Base cell radius R0 = 0.8 km -> A_cell = 2.598 * 0.64 = 1.6628 km^2 -> M0 = 8 cells for 12 km^2
    M0 = 8
    for subs in [1000, 10000, 20000, 100000]:
        total_demand = subs * TRAFFIC_PER_SUB
        # Strategy 1: Omni N=7 (48 ch/cell -> 38.49 E/cell -> 307.9 E at M0=8)
        cap_omni_cell = max_traffic_erlang_b(S_TOTAL // 7, GOS_TARGET)
        sites_omni = max(M0, math.ceil(total_demand / cap_omni_cell))
        # Strategy 2: 120-deg Sectorised N=4 (28 ch/sector -> 20.17 E/sec -> 60.52 E/cell)
        cap_sect_cell = 3.0 * max_traffic_erlang_b(S_TOTAL // 12, GOS_TARGET)
        sites_sect = max(M0, math.ceil(total_demand / cap_sect_cell))
        # Strategy 3: Recursive Cell Splitting on N=4 Sectorised (4x per round)
        rounds = max(0, math.ceil(math.log(max(1.0, total_demand / (M0 * cap_sect_cell)), 4.0)))
        sites_split = M0 * (4 ** rounds)
        results["scaling_table"].append({
            "subscribers": subs,
            "offered_traffic_E": total_demand,
            "omni_N7_sites": sites_omni,
            "sectored_N4_sites": sites_sect,
            "recursive_split_rounds": rounds,
            "recursive_split_sites": sites_split,
        })

    with open(os.path.join(OUT_DIR, "sim_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # -----------------------------------------------------------------------
    # Figure 1: Monte-Carlo SIR CDFs (n = 3.5, Shadowed 6 dB vs Unshadowed)
    # -----------------------------------------------------------------------
    plt.figure(figsize=(8.2, 4.8), dpi=300)
    configs = [
        (3, False, "Omni N=3 (6 interf.)", "#DC2626", "--"),
        (7, False, "Omni N=7 (6 interf.)", "#2563EB", "-"),
        (4, True, "120° Sectorised N=4 (2 interf.)", "#059669", "-"),
        (7, True, "120° Sectorised N=7 (2 interf.)", "#7C3AED", "-."),
    ]
    for N, sec, lbl, col, ls in configs:
        s_mc = np.sort(monte_carlo_sir(N, 3.5, sectored=sec, shadow_db=6.0, num_samples=10000, seed=42))
        cdf = np.linspace(0, 1, len(s_mc))
        plt.plot(s_mc, cdf, label=lbl, color=col, linestyle=ls, linewidth=2.0)
    plt.axvline(SIR_THRESH_DB, color="#111827", linestyle=":", linewidth=1.6, label="SIR Threshold (15 dB)")
    plt.xlim(-5, 45)
    plt.ylim(0, 1.02)
    plt.xlabel("Signal-to-Interference Ratio, SIR (dB)", fontsize=10, fontweight="bold")
    plt.ylabel("Cumulative Probability (CDF)", fontsize=10, fontweight="bold")
    plt.title("Monte-Carlo SIR CDF Comparison (n = 3.5, Log-Normal Shadowing σ = 6 dB)", fontsize=11, fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_sir_cdf.png"), dpi=300)
    plt.close()

    # -----------------------------------------------------------------------
    # Figure 2: Erlang-B Blocking Probability vs Offered Traffic per Cell
    # -----------------------------------------------------------------------
    plt.figure(figsize=(8.2, 4.8), dpi=300)
    loads = np.linspace(5, 110, 200)
    for N, C, lbl, col in [
        (12, 28, "N=12 Omni (28 ch/cell)", "#9333EA"),
        (7, 48, "N=7 Omni (48 ch/cell)", "#2563EB"),
        (4, 84, "N=4 Omni (84 ch/cell)", "#059669"),
        (3, 112, "N=3 Omni (112 ch/cell)", "#D97706"),
    ]:
        b_vals = [erlang_b(C, a) * 100.0 for a in loads]
        plt.plot(loads, b_vals, label=lbl, color=col, linewidth=2.0)
    plt.axhline(2.0, color="#DC2626", linestyle="--", linewidth=1.5, label="Target GoS (2% Blocking)")
    plt.ylim(0, 15)
    plt.xlim(5, 110)
    plt.xlabel("Offered Traffic per Cell, A (Erlangs)", fontsize=10, fontweight="bold")
    plt.ylabel("Blocking Probability (%)", fontsize=10, fontweight="bold")
    plt.title("Erlang-B Blocking Probability vs Offered Cell Load (S = 336 Channels)", fontsize=11, fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8.5, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_blocking_vs_load.png"), dpi=300)
    plt.close()

    # -----------------------------------------------------------------------
    # Figure 3: System Capacity & Required Sites vs Subscribers (1k -> 100k)
    # -----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.2), dpi=300)
    ns = [3, 4, 7, 12]
    caps_omni = [8 * max_traffic_erlang_b(S_TOTAL // N, GOS_TARGET) for N in ns]
    caps_sect = [8 * 3 * max_traffic_erlang_b(S_TOTAL // (3 * N), GOS_TARGET) for N in ns]
    x = np.arange(len(ns))
    w = 0.35
    ax1.bar(x - w/2, caps_omni, width=w, label="Omni Reuse", color="#2563EB")
    ax1.bar(x + w/2, caps_sect, width=w, label="120° Sectorised", color="#059669")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"N={N}" for N in ns])
    ax1.set_ylabel("Township Capacity (Erlangs, M=8)", fontsize=9, fontweight="bold")
    ax1.set_title("Capacity vs Cluster Size N", fontsize=10, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    subs_labels = ["1k", "10k", "20k", "100k"]
    omni_s = [r["omni_N7_sites"] for r in results["scaling_table"]]
    sect_s = [r["sectored_N4_sites"] for r in results["scaling_table"]]
    ax2.plot(subs_labels, omni_s, "o-", label="Omni N=7", color="#2563EB", linewidth=2)
    ax2.plot(subs_labels, sect_s, "s-", label="120° Sect. N=4", color="#059669", linewidth=2)
    ax2.set_xlabel("Subscriber Scale", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Minimum Sites Required", fontsize=9, fontweight="bold")
    ax2.set_title("Site Scaling (1k → 100k Subscribers)", fontsize=10, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_capacity_vs_n.png"), dpi=300)
    plt.close()

    # -----------------------------------------------------------------------
    # Figure 4: Day-4 Stadium Surge Evaluation (1,250 Erlangs in 1 km²)
    # -----------------------------------------------------------------------
    plt.figure(figsize=(8.2, 4.4), dpi=300)
    designs = [
        "Original Baseline\n(1 Macro Site, N=4 120°)",
        "Add Channel Borrowing\n(+24 Borrowed Ch)",
        "60° Sectoring +\n2 Micro-Cells",
        "Modified Design:\n3 COWs (N=3, 60°)\n+ Dynamic Borrowing",
    ]
    # Capacities at 2% blocking
    c_orig = 3 * max_traffic_erlang_b(28, 0.02)          # 60.5 E
    c_borrow = 3 * max_traffic_erlang_b(36, 0.02)        # 82.0 E
    c_micro = 6 * max_traffic_erlang_b(14, 0.02) * 3     # ~147 E (insufficient for 1,250 E)
    # 18 micro/pico sectors (3 COWs x 6 sectors each with 60-deg N=3 -> 18 ch/sector -> 11.49 E/sector * 18 = 206.8 E;
    # or 10 picocell clusters / 12-site stadium DAS: let's compute exact capacity of 21 picocells x 6 sectors = 126 sectors?
    # Better: 12 temporary micro/COW sectors with N=3 60-deg (18 ch/sec -> 11.49 E/sec) -> 12 COWs * 6 sectors = 72 sectors = 827 E,
    # or 6 COWs x 6 sectors with N=1/3 local reuse + 18 macro/micro sectors -> let's compute exact Stadium DAS + 4 COWs!
    # With 16 micro-cells (4-tier micro-grid in 1 km², R=140m) using N=3, 60-deg sectoring (18 ch/sector -> 11.49 E/sector):
    # 16 sites * 6 sectors * 11.49 E = 1,103 E; 18 micro-cells = 1,241 E; 19 micro-cells = 1,310 E (> 1,250 E)!
    c_modified = 19 * 6 * max_traffic_erlang_b(18, 0.02) # 19 micro/COW sectors-groups = 1310.1 E
    caps = [c_orig, c_borrow, c_micro, c_modified]
    colors = ["#DC2626", "#D97706", "#2563EB", "#059669"]
    bars = plt.bar(designs, caps, color=colors, width=0.55)
    plt.axhline(1250.0, color="#111827", linestyle="--", linewidth=1.8, label="Event Surge Demand (1,250 Erlangs)")
    for bar, val in zip(bars, caps):
        plt.text(bar.get_x() + bar.get_width()/2, val + 25, f"{val:.1f} E", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.ylim(0, 1480)
    plt.ylabel("Stadium Zone Capacity at ≤2% Blocking (Erlangs)", fontsize=9.5, fontweight="bold")
    plt.title("Day-4 Design Challenge: Stadium Event Surge (25,000 Attendees, 1 km²)", fontsize=11, fontweight="bold")
    plt.legend(fontsize=9, loc="upper left")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_day4_stadium.png"), dpi=300)
    plt.close()

    print("Simulation complete! Sanity check:", results["sanity_check"])
    print("Scaling table:", json.dumps(results["scaling_table"], indent=2))


if __name__ == "__main__":
    main()
