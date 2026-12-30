# ITA0331 Mobile Computing - Assignment 1 Native R Plots
# Run via RStudio or Rscript

out_dir <- "/home/jaswanth/.gemini/antigravity-cli/brain/37656658-c467-4063-856c-324b9f286a18/scratch"

erlang_b <- function(C, A) {
  if (C <= 0 || A <= 0) return(0)
  inv_b <- 1.0
  for (k in 1:C) {
    inv_b <- 1.0 + (k / A) * inv_b
  }
  1.0 / inv_b
}

max_traffic <- function(C, gos = 0.02) {
  lo <- 0.0
  hi <- C * 2.0
  for (i in 1:60) {
    mid <- 0.5 * (lo + hi)
    if (erlang_b(C, mid) <= gos) lo <- mid else hi <- mid
  }
  lo
}

# ---------------------------------------------------------------------------
# R Figure 0: 7-Cell Hexagonal Reuse Cluster & 120-deg Sectorised Diagram
# ---------------------------------------------------------------------------
png(file.path(out_dir, "r_fig0_hex_cluster.png"), width = 2200, height = 1150, res = 260)
par(mfrow = c(1, 2), mar = c(2, 2, 3.5, 2), family = "serif")

draw_hex <- function(cx, cy, R, col, lbl) {
  ang <- seq(pi/6, 2*pi + pi/6, length.out = 7)
  x <- cx + R * cos(ang)
  y <- cy + R * sin(ang)
  polygon(x, y, col = col, border = "#1E293B", lwd = 1.8)
  points(cx, cy, pch = 19, col = "#DC2626", cex = 1.2)
  text(cx, cy + 0.38*R, lbl, font = 2, cex = 0.9, col = "#0F172A")
}

# Left: N = 7 Omni Cluster
plot(NA, xlim = c(-3.4, 3.4), ylim = c(-3.2, 3.2), asp = 1, axes = FALSE, xlab = "", ylab = "",
     main = "N = 7 Hexagonal Cluster (Omni Reuse, K = 6)")
R <- 1.0
s3 <- sqrt(3)
offsets <- list(
  c(0, 0, "#DBEAFE", "Cell 1\n(f1)"),
  c(s3/2, 1.5, "#DCFCE7", "Cell 2\n(f2)"),
  c(s3, 0, "#FFEDD5", "Cell 3\n(f3)"),
  c(-s3/2, 1.5, "#EDE9FE", "Cell 4\n(f4)"),
  c(-s3, 0, "#FCE7F3", "Cell 5\n(f5)"),
  c(-s3/2, -1.5, "#CCFBF1", "Cell 6\n(f6)"),
  c(s3/2, -1.5, "#FEF9C3", "Cell 7\n(f7)")
)
for (o in offsets) {
  draw_hex(as.numeric(o[1]), as.numeric(o[2]), R, o[3], o[4])
}

# Right: 120-deg Sectorised Cell
plot(NA, xlim = c(-1.6, 1.6), ylim = c(-1.5, 1.5), asp = 1, axes = FALSE, xlab = "", ylab = "",
     main = "120-deg Sectorised Site (N = 4, K = 2 Interferers)")
ang <- seq(pi/6, 2*pi + pi/6, length.out = 7)
polygon(1.25 * cos(ang), 1.25 * sin(ang), col = "#F8FAFC", border = "#1E293B", lwd = 2)
for (a_deg in c(30, 150, 270)) {
  ar <- a_deg * pi / 180
  segments(0, 0, 1.25 * cos(ar), 1.25 * sin(ar), col = "#0F766E", lwd = 2, lty = 2)
}
points(0, 0, pch = 19, col = "#DC2626", cex = 1.6)
text(0, 0.68, "Sector A\n(28 ch)", font = 2, cex = 0.9, col = "#1E3A5F")
text(0.58, -0.35, "Sector B\n(28 ch)", font = 2, cex = 0.9, col = "#1E3A5F")
text(-0.58, -0.35, "Sector C\n(28 ch)", font = 2, cex = 0.9, col = "#1E3A5F")
dev.off()

# ---------------------------------------------------------------------------
# R Figure 1: Monte-Carlo SIR CDF (n = 3.5, sigma = 6 dB)
# ---------------------------------------------------------------------------
set.seed(42)
mc_sir <- function(N, n = 3.5, sectored = FALSE, shadow_db = 6.0, num = 10000) {
  R <- 1.0
  pts <- matrix(0, nrow = 0, ncol = 2)
  ap <- (sqrt(3)/2) * R
  while (nrow(pts) < num) {
    cand <- matrix(runif(num * 4, -R, R), ncol = 2)
    ax <- abs(cand[,1]); ay <- abs(cand[,2])
    ok <- (ax <= ap) & (ay + ax / sqrt(3) <= R) & ((cand[,1]^2 + cand[,2]^2) >= (0.05*R)^2)
    pts <- rbind(pts, cand[ok, , drop = FALSE])
  }
  pts <- pts[1:num, ]
  ij_map <- list("3" = c(1,1), "4" = c(2,0), "7" = c(2,1), "12" = c(2,2))
  ij <- ij_map[[as.character(N)]]
  q <- ij[1]; r <- ij[2]
  centers <- matrix(0, nrow = 6, ncol = 2)
  for (k in 1:6) {
    centers[k, 1] <- R * sqrt(3) * (q + 0.5 * r)
    centers[k, 2] <- R * 1.5 * r
    nq <- -r; nr <- q + r; q <- nq; r <- nr
  }
  if (sectored) {
    ang <- atan2(pts[,2], pts[,1])
    sec <- floor((ang + pi/3) / (2*pi/3))
    rot <- -sec * (2*pi/3)
    px <- pts[,1]*cos(rot) - pts[,2]*sin(rot)
    py <- pts[,1]*sin(rot) + pts[,2]*cos(rot)
    pts <- cbind(px, py)
    c_ang <- abs(atan2(centers[,2], centers[,1]))
    centers <- centers[order(c_ang)[1:2], , drop = FALSE]
  }
  d_sig <- sqrt(pts[,1]^2 + pts[,2]^2)
  p_sig <- (d_sig^(-n)) * (10^(rnorm(num, 0, shadow_db) / 10))
  p_int <- rep(0, num)
  for (k in 1:nrow(centers)) {
    d_i <- sqrt((pts[,1] - centers[k,1])^2 + (pts[,2] - centers[k,2])^2)
    p_int <- p_int + (d_i^(-n)) * (10^(rnorm(num, 0, shadow_db) / 10))
  }
  10 * log10(p_sig / p_int)
}

png(file.path(out_dir, "r_fig1_sir_cdf.png"), width = 2200, height = 1300, res = 260)
par(mar = c(4.5, 4.5, 3, 1.5), family = "serif")
s3 <- sort(mc_sir(3, 3.5, FALSE))
s7 <- sort(mc_sir(7, 3.5, FALSE))
s4s <- sort(mc_sir(4, 3.5, TRUE))
s7s <- sort(mc_sir(7, 3.5, TRUE))
y <- seq(0, 1, length.out = length(s3))
plot(s3, y, type = "l", col = "#DC2626", lwd = 2.2, lty = 2, xlim = c(-5, 45), ylim = c(0, 1.02),
     xlab = "Signal-to-Interference Ratio, SIR (dB)", ylab = "Cumulative Probability (CDF)",
     main = "R Studio Plot: Monte-Carlo SIR CDF (n = 3.5, Log-Normal Shadowing = 6 dB)")
lines(s7, y, col = "#2563EB", lwd = 2.2, lty = 1)
lines(s4s, y, col = "#059669", lwd = 2.2, lty = 1)
lines(s7s, y, col = "#7C3AED", lwd = 2.2, lty = 4)
abline(v = 15, col = "#111827", lty = 3, lwd = 2)
grid(col = "gray85")
legend("bottomright",
       legend = c("Omni N=3 (K=6)", "Omni N=7 (K=6)", "120-deg Sect. N=4 (K=2)", "120-deg Sect. N=7 (K=2)", "SIR Threshold (15 dB)"),
       col = c("#DC2626", "#2563EB", "#059669", "#7C3AED", "#111827"),
       lty = c(2, 1, 1, 4, 3), lwd = 2, cex = 0.85, bg = "white")
dev.off()

# ---------------------------------------------------------------------------
# R Figure 2: Erlang-B Blocking Probability
# ---------------------------------------------------------------------------
png(file.path(out_dir, "r_fig2_blocking.png"), width = 2200, height = 1300, res = 260)
par(mar = c(4.5, 4.5, 3, 1.5), family = "serif")
loads <- seq(5, 110, length.out = 200)
b12 <- sapply(loads, function(a) erlang_b(28, a) * 100)
b7  <- sapply(loads, function(a) erlang_b(48, a) * 100)
b4  <- sapply(loads, function(a) erlang_b(84, a) * 100)
b3  <- sapply(loads, function(a) erlang_b(112, a) * 100)
plot(loads, b12, type = "l", col = "#9333EA", lwd = 2.2, ylim = c(0, 15), xlim = c(5, 110),
     xlab = "Offered Traffic per Cell, A (Erlangs)", ylab = "Blocking Probability (%)",
     main = "R Studio Plot: Erlang-B Blocking vs Offered Cell Load (S = 336 Channels)")
lines(loads, b7, col = "#2563EB", lwd = 2.2)
lines(loads, b4, col = "#059669", lwd = 2.2)
lines(loads, b3, col = "#D97706", lwd = 2.2)
abline(h = 2.0, col = "#DC2626", lty = 2, lwd = 2)
grid(col = "gray85")
legend("topleft",
       legend = c("N=12 Omni (28 ch)", "N=7 Omni (48 ch)", "N=4 Omni (84 ch)", "N=3 Omni (112 ch)", "Target GoS (2%)"),
       col = c("#9333EA", "#2563EB", "#059669", "#D97706", "#DC2626"),
       lty = c(1, 1, 1, 1, 2), lwd = 2, cex = 0.85, bg = "white")
dev.off()

# ---------------------------------------------------------------------------
# R Figure 3: Capacity & Site Scaling (1k -> 100k)
# ---------------------------------------------------------------------------
png(file.path(out_dir, "r_fig3_scaling.png"), width = 2300, height = 1150, res = 260)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1.5), family = "serif")
Ns <- c(3, 4, 7, 12)
cap_omni <- sapply(Ns, function(N) 8 * max_traffic(floor(336 / N)))
cap_sect <- sapply(Ns, function(N) 8 * 3 * max_traffic(floor(336 / (3 * N))))
mat <- rbind(cap_omni, cap_sect)
barplot(mat, beside = TRUE, names.arg = paste0("N=", Ns), col = c("#2563EB", "#059669"),
        ylab = "Township Capacity (Erlangs, M=8)", main = "Capacity vs Cluster Size N", ylim = c(0, 880))
grid(nx = NA, ny = NULL, col = "gray85")
legend("topright", legend = c("Omni Reuse", "120-deg Sect."), fill = c("#2563EB", "#059669"), cex = 0.85, bg = "white")

subs <- c(1000, 10000, 20000, 100000)
s_omni <- pmax(8, ceiling((subs * 0.025) / max_traffic(48)))
s_sect <- pmax(8, ceiling((subs * 0.025) / (3 * max_traffic(28))))
plot(1:4, s_omni, type = "b", pch = 19, col = "#2563EB", lwd = 2.2, xaxt = "n", ylim = c(0, 72),
     xlab = "Subscriber Scale", ylab = "Minimum Sites Required", main = "Site Scaling (1k -> 100k Subs)")
axis(1, at = 1:4, labels = c("1k", "10k", "20k", "100k"))
lines(1:4, s_sect, type = "b", pch = 15, col = "#059669", lwd = 2.2)
grid(col = "gray85")
legend("topleft", legend = c("Omni N=7", "120-deg Sect. N=4"), col = c("#2563EB", "#059669"), pch = c(19, 15), lwd = 2, cex = 0.85, bg = "white")
dev.off()

# ---------------------------------------------------------------------------
# R Figure 4: Day-4 Stadium Surge
# ---------------------------------------------------------------------------
png(file.path(out_dir, "r_fig4_stadium.png"), width = 2200, height = 1250, res = 260)
par(mar = c(5.5, 4.5, 3, 1.5), family = "serif")
caps <- c(3 * max_traffic(28), 3 * max_traffic(36), 6 * 3 * max_traffic(14), 19 * 6 * max_traffic(18))
lbls <- c("Original\n(1 Macro N=4)", "Channel\nBorrowing (+24)", "60-deg Sect.\n+ 2 Micro", "Modified:\n19 COW/Micro\n(N=3, 60-deg)")
cols <- c("#DC2626", "#D97706", "#2563EB", "#059669")
bp <- barplot(caps, names.arg = lbls, col = cols, ylim = c(0, 1500),
              ylab = "Stadium Capacity at <= 2% Blocking (Erlangs)",
              main = "R Studio Plot: Day-4 Stadium Event Surge (25,000 Attendees, 1 km^2)")
abline(h = 1250, col = "#111827", lty = 2, lwd = 2.2)
text(bp, caps + 45, labels = sprintf("%.1f E", caps), font = 2, cex = 0.9)
legend("topleft", legend = "Event Surge Demand (1,250 Erlangs)", lty = 2, col = "#111827", lwd = 2.2, cex = 0.9, bg = "white")
grid(nx = NA, ny = NULL, col = "gray85")
dev.off()

cat("R plots generated successfully.\n")
