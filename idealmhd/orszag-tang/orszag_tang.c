/*
 * Orszag-Tang vortex driver for lanyonai/IdealMHD
 * (https://github.com/lanyonai/IdealMHD)
 *
 * IdealMHD provides formally verified kernels (fluxes, wave speeds, HLL
 * fluctuations, minmod reconstruction, SSP-RK3 stages) but no simulation
 * driver. This file is that driver: it includes the unmodified
 * implementations/hyperbolic_ideal_mhd_2d.c (2nd-order finite volume with
 * Dedner/GLM hyperbolic divergence cleaning) and calls its kernels for the
 * numerics, with ONE deviation (see "HLL speeds" below).
 *
 * Why this variant and this deviation:
 *   - The plain ideal_mhd_2d.c scheme has no divergence control; on this
 *     problem at 512^2, |div B| dx grows to O(|B|) and the pressure goes
 *     negative at t ~ 0.16 (run aborts at t ~ 0.21).
 *   - The GLM variant's verified HLL speed kernel bounds only the MHD fast
 *     waves (s1 = min(u - c_f), s2 = max(u + c_f)), not the cleaning waves at
 *     +/- ch. In Orszag-Tang |u| ~ 1, so ~80% of interfaces have s1 > -ch or
 *     s2 < ch; HLL is then anti-diffusive for the psi-B_n subsystem and psi
 *     grows exponentially (run aborts at t ~ 0.06 for any ch > 0).
 *   - HLL speeds: the driver therefore builds the HLL fluctuations itself from
 *     the verified flux and speed kernels, with the speeds widened to
 *     s1' = min(s1, -ch), s2' = max(s2, ch). The HLL formula is the same one
 *     as in the verified fluctuation kernel. Compile with
 *     -DUSE_VERIFIED_FLUCTUATIONS to use the unmodified kernel (unstable).
 *
 * Scheme (method of lines, dimensionally unsplit):
 *   - minmod reconstruction of conserved variables to cell faces
 *   - interface flux  F_hat = F(U_L) + A^- dU(U_L, U_R)   (HLL fluctuations,
 *     speeds widened to include +/- ch)
 *   - dU/dt = -(F_hat_{i+1/2} - F_hat_{i-1/2})/dx - (G_hat_{j+1/2} - G_hat_{j-1/2})/dy + S(U)
 *     with the GLM damping source S_psi = -(ch^2/cp^2) psi (unsplit)
 *   - SSP-RK3 time integration, dt = CFL / (max|lambda_x|/dx + max|lambda_y|/dy)
 *   - GLM constants: ch = 1 (largest value the verified spec allows),
 *     cp^2 = 0.18 ch (Dedner et al. 2002 damping, c_r = 0.18)
 *
 * Problem: 512^2 cells on [0,1]^2, periodic, gamma = 5/3, t_end = 0.5.
 *
 * Usage: ./orszag_tang [N] [CFL] [output.bin] [ch] [cp]
 * Output: N*N doubles of rho, x-major (rho[i*N + j], i = x index).
 */

#include <stdio.h>
#include <string.h>
#include <time.h>

/* the verified implementation ships an empty main(); rename it away */
#define main idealmhd_unused_main
#include "../IdealMHD/implementations/hyperbolic_ideal_mhd_2d.c"
#undef main

#define NG 2 /* ghost cells */

typedef hyperbolic_ideal_mhd_2d_state state_t;

static int N, NT; /* interior cells per side, total incl. ghosts */

static inline int idx(int i, int j) { return (i + NG) * NT + (j + NG); }

static void fill_ghosts(state_t *U)
{
  for (int i = -NG; i < N + NG; i++) {
    int ii = (i + N) % N;
    for (int j = -NG; j < N + NG; j++) {
      if (i >= 0 && i < N && j >= 0 && j < N) continue;
      int jj = (j + N) % N;
      U[idx(i, j)] = U[idx(ii, jj)];
    }
  }
}

static inline void axpy_state(state_t *r, double a, const hyperbolic_ideal_mhd_2d_flux *f)
{
  r->rho += a * f->flux_rho;
  r->momx += a * f->flux_momx;
  r->momy += a * f->flux_momy;
  r->momz += a * f->flux_momz;
  r->Bx += a * f->flux_Bx;
  r->By += a * f->flux_By;
  r->Bz += a * f->flux_Bz;
  r->energy += a * f->flux_energy;
  r->psi += a * f->flux_psi;
}

static inline void rec_to_state(const hyperbolic_ideal_mhd_2d_minmod_reconstruction *r, state_t *s)
{
  s->rho = r->reconstruction_rho;
  s->momx = r->reconstruction_momx;
  s->momy = r->reconstruction_momy;
  s->momz = r->reconstruction_momz;
  s->Bx = r->reconstruction_Bx;
  s->By = r->reconstruction_By;
  s->Bz = r->reconstruction_Bz;
  s->energy = r->reconstruction_energy;
  s->psi = r->reconstruction_psi;
}

#ifndef USE_VERIFIED_FLUCTUATIONS
/*
 * HLL left fluctuation A^- dU = min(s1,0) W1 + min(s2,0) W2 with
 * W1 = (s2 dQ - dF)/(s2 - s1), W2 = dQ - W1 (identical to the verified
 * hll_{x,y}_left_fluctuation kernels), but with the verified HLL speeds
 * widened to bound the GLM cleaning waves +/- ch.
 */
static inline void widened_hll_left_fluctuation(int dir, const hyperbolic_ideal_mhd_2d_coordinates *C,
  const hyperbolic_ideal_mhd_2d_parameters *P, const state_t *UL, const state_t *UR,
  const hyperbolic_ideal_mhd_2d_flux *FL, hyperbolic_ideal_mhd_2d_hll_fluctuation *am)
{
  hyperbolic_ideal_mhd_2d_hll_speed_family sp;
  hyperbolic_ideal_mhd_2d_flux FR;
  if (dir == 0) {
    hyperbolic_ideal_mhd_2d_hll_x_speed_family(C, C, UL, UR, P, &sp);
    hyperbolic_ideal_mhd_2d_x_flux(C, P, UR, &FR);
  } else {
    hyperbolic_ideal_mhd_2d_hll_y_speed_family(C, C, UL, UR, P, &sp);
    hyperbolic_ideal_mhd_2d_y_flux(C, P, UR, &FR);
  }
  const double s1 = fmin(sp.speed1, -P->ch);
  const double s2 = fmax(sp.speed2, P->ch);
  const double s1m = fmin(s1, 0.0), s2m = fmin(s2, 0.0), inv = 1.0 / (s2 - s1);
#define HLL_COMPONENT(q, f, a) do { \
    double dq = UR->q - UL->q, df = FR.f - FL->f; \
    double w1 = (s2 * dq - df) * inv; \
    am->a = s1m * w1 + s2m * (dq - w1); \
  } while (0)
  HLL_COMPONENT(rho, flux_rho, fluctuation_rho);
  HLL_COMPONENT(momx, flux_momx, fluctuation_momx);
  HLL_COMPONENT(momy, flux_momy, fluctuation_momy);
  HLL_COMPONENT(momz, flux_momz, fluctuation_momz);
  HLL_COMPONENT(Bx, flux_Bx, fluctuation_Bx);
  HLL_COMPONENT(By, flux_By, fluctuation_By);
  HLL_COMPONENT(Bz, flux_Bz, fluctuation_Bz);
  HLL_COMPONENT(energy, flux_energy, fluctuation_energy);
  HLL_COMPONENT(psi, flux_psi, fluctuation_psi);
#undef HLL_COMPONENT
}
#endif

/* interface flux from left/right face states: F(U_L) + A^- dU */
static inline void x_interface_flux(const hyperbolic_ideal_mhd_2d_coordinates *C, const hyperbolic_ideal_mhd_2d_parameters *P,
  const state_t *UL, const state_t *UR, hyperbolic_ideal_mhd_2d_flux *F)
{
  hyperbolic_ideal_mhd_2d_hll_fluctuation am;
  hyperbolic_ideal_mhd_2d_x_flux(C, P, UL, F);
#ifdef USE_VERIFIED_FLUCTUATIONS
  hyperbolic_ideal_mhd_2d_hll_x_left_fluctuation(C, C, UL, UR, P, &am);
#else
  widened_hll_left_fluctuation(0, C, P, UL, UR, F, &am);
#endif
  F->flux_rho += am.fluctuation_rho;
  F->flux_momx += am.fluctuation_momx;
  F->flux_momy += am.fluctuation_momy;
  F->flux_momz += am.fluctuation_momz;
  F->flux_Bx += am.fluctuation_Bx;
  F->flux_By += am.fluctuation_By;
  F->flux_Bz += am.fluctuation_Bz;
  F->flux_energy += am.fluctuation_energy;
  F->flux_psi += am.fluctuation_psi;
}

static inline void y_interface_flux(const hyperbolic_ideal_mhd_2d_coordinates *C, const hyperbolic_ideal_mhd_2d_parameters *P,
  const state_t *UL, const state_t *UR, hyperbolic_ideal_mhd_2d_flux *F)
{
  hyperbolic_ideal_mhd_2d_hll_fluctuation am;
  hyperbolic_ideal_mhd_2d_y_flux(C, P, UL, F);
#ifdef USE_VERIFIED_FLUCTUATIONS
  hyperbolic_ideal_mhd_2d_hll_y_left_fluctuation(C, C, UL, UR, P, &am);
#else
  widened_hll_left_fluctuation(1, C, P, UL, UR, F, &am);
#endif
  F->flux_rho += am.fluctuation_rho;
  F->flux_momx += am.fluctuation_momx;
  F->flux_momy += am.fluctuation_momy;
  F->flux_momz += am.fluctuation_momz;
  F->flux_Bx += am.fluctuation_Bx;
  F->flux_By += am.fluctuation_By;
  F->flux_Bz += am.fluctuation_Bz;
  F->flux_energy += am.fluctuation_energy;
  F->flux_psi += am.fluctuation_psi;
}

/* dU/dt for the interior cells; U must have ghosts filled */
static void compute_rhs(state_t *U, state_t *R, const hyperbolic_ideal_mhd_2d_parameters *P, double dx, double dy)
{
  const hyperbolic_ideal_mhd_2d_coordinates C = {0.0, 0.0}; /* kernels do not depend on position */
  memset(R, 0, sizeof(state_t) * NT * NT);

  /* x-interfaces: between (i-1,j) and (i,j), i = 0..N */
  for (int i = 0; i <= N; i++) {
    for (int j = 0; j < N; j++) {
      hyperbolic_ideal_mhd_2d_minmod_reconstruction rr, rl;
      state_t UL, UR;
      hyperbolic_ideal_mhd_2d_flux F;
      hyperbolic_ideal_mhd_2d_minmod_x_right_reconstruction(&C, &C, &C, &U[idx(i - 2, j)], &U[idx(i - 1, j)], &U[idx(i, j)], P, &rr);
      hyperbolic_ideal_mhd_2d_minmod_x_left_reconstruction(&C, &C, &C, &U[idx(i - 1, j)], &U[idx(i, j)], &U[idx(i + 1, j)], P, &rl);
      rec_to_state(&rr, &UL);
      rec_to_state(&rl, &UR);
      x_interface_flux(&C, P, &UL, &UR, &F);
      axpy_state(&R[idx(i - 1, j)], -1.0 / dx, &F);
      axpy_state(&R[idx(i, j)], 1.0 / dx, &F);
    }
  }

  /* y-interfaces: between (i,j-1) and (i,j), j = 0..N */
  for (int i = 0; i < N; i++) {
    for (int j = 0; j <= N; j++) {
      hyperbolic_ideal_mhd_2d_minmod_reconstruction rr, rl;
      state_t UL, UR;
      hyperbolic_ideal_mhd_2d_flux F;
      hyperbolic_ideal_mhd_2d_minmod_y_right_reconstruction(&C, &C, &C, &U[idx(i, j - 2)], &U[idx(i, j - 1)], &U[idx(i, j)], P, &rr);
      hyperbolic_ideal_mhd_2d_minmod_y_left_reconstruction(&C, &C, &C, &U[idx(i, j - 1)], &U[idx(i, j)], &U[idx(i, j + 1)], P, &rl);
      rec_to_state(&rr, &UL);
      rec_to_state(&rl, &UR);
      y_interface_flux(&C, P, &UL, &UR, &F);
      axpy_state(&R[idx(i, j - 1)], -1.0 / dy, &F);
      axpy_state(&R[idx(i, j)], 1.0 / dy, &F);
    }
  }

  /* GLM damping source */
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      hyperbolic_ideal_mhd_2d_source S;
      hyperbolic_ideal_mhd_2d_source_term(&C, P, &U[idx(i, j)], &S);
      state_t *r = &R[idx(i, j)];
      r->rho += S.source_rho;
      r->momx += S.source_momx;
      r->momy += S.source_momy;
      r->momz += S.source_momz;
      r->Bx += S.source_Bx;
      r->By += S.source_By;
      r->Bz += S.source_Bz;
      r->energy += S.source_energy;
      r->psi += S.source_psi;
    }
  }
}

static double compute_dt(const state_t *U, const hyperbolic_ideal_mhd_2d_parameters *P, double dx, double dy, double cfl)
{
  const hyperbolic_ideal_mhd_2d_coordinates C = {0.0, 0.0};
  double ax = 0.0, ay = 0.0;
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      hyperbolic_ideal_mhd_2d_wavespeed wx, wy;
      hyperbolic_ideal_mhd_2d_x_wavespeed(&C, P, &U[idx(i, j)], &wx);
      hyperbolic_ideal_mhd_2d_y_wavespeed(&C, P, &U[idx(i, j)], &wy);
      /* max over all characteristic speeds, including the cleaning speed ch */
      const double mx[9] = {wx.mu1, wx.mu2, wx.mu3, wx.mu4, wx.mu5, wx.mu6, wx.mu7, wx.mu8, wx.mu9};
      const double my[9] = {wy.mu1, wy.mu2, wy.mu3, wy.mu4, wy.mu5, wy.mu6, wy.mu7, wy.mu8, wy.mu9};
      for (int k = 0; k < 9; k++) {
        ax = fmax(ax, fabs(mx[k]));
        ay = fmax(ay, fabs(my[k]));
      }
    }
  }
  return cfl / (ax / dx + ay / dy);
}

static inline void copy_stage(const hyperbolic_ideal_mhd_2d_ssp_rk3_stage *s, state_t *U)
{
  U->rho = s->stage_rho;
  U->momx = s->stage_momx;
  U->momy = s->stage_momy;
  U->momz = s->stage_momz;
  U->Bx = s->stage_Bx;
  U->By = s->stage_By;
  U->Bz = s->stage_Bz;
  U->energy = s->stage_energy;
  U->psi = s->stage_psi;
}

/* SSP-RK3 stage k (1,2,3) using the verified stage family */
static void rk_stage(int k, const state_t *U0, const state_t *U1, const state_t *U2, const state_t *R,
  state_t *Uout, const hyperbolic_ideal_mhd_2d_parameters *P, double dt)
{
  const hyperbolic_ideal_mhd_2d_coordinates C = {0.0, 0.0};
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      int n = idx(i, j);
      hyperbolic_ideal_mhd_2d_ssp_rk3_stage_family sf;
      /* stage k only reads U_{k-1} and R_{k-1}; pass R in every RHS slot */
      hyperbolic_ideal_mhd_2d_ssp_rk3_x_stage_family(&C, &C, &C, &U0[n], &U1[n], &U2[n], &R[n], &R[n], &R[n], P, dt, &sf);
      if (k == 1) copy_stage(&sf.stage1, &Uout[n]);
      else if (k == 2) copy_stage(&sf.stage2, &Uout[n]);
      else copy_stage(&sf.stage3, &Uout[n]);
    }
  }
}

static int check_valid(const state_t *U, const hyperbolic_ideal_mhd_2d_parameters *P)
{
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
      if (!hyperbolic_ideal_mhd_2d_state_valid(&U[idx(i, j)]) || isnan(U[idx(i, j)].energy)) return 0;
  return 1;
}

static double now(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int main(int argc, char *argv[])
{
  N = (argc > 1) ? atoi(argv[1]) : 512;
  double cfl = (argc > 2) ? atof(argv[2]) : 0.8;
  const char *outfile = (argc > 3) ? argv[3] : "rho.bin";
  NT = N + 2 * NG;

  const double gamma = 5.0 / 3.0;
  const double t_end = 0.5;
  const double L = 1.0;
  const double dx = L / N, dy = L / N;
  const double ch = (argc > 4) ? atof(argv[4]) : 1.0;
  const double cp = (argc > 5) ? atof(argv[5]) : sqrt(0.18 * ch);
  hyperbolic_ideal_mhd_2d_parameters P = {gamma, ch, cp};
  if (!hyperbolic_ideal_mhd_2d_parameters_valid(&P)) { fprintf(stderr, "invalid parameters\n"); return 1; }

  size_t sz = sizeof(state_t) * NT * NT;
  state_t *U0 = calloc(1, sz), *U1 = calloc(1, sz), *U2 = calloc(1, sz), *R = calloc(1, sz);

  /* Orszag-Tang initial conditions (cell-center point values) */
  const double pi = M_PI;
  const double B0 = 1.0 / sqrt(4.0 * pi);
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      double x = (i + 0.5) * dx, y = (j + 0.5) * dy;
      double rho = gamma * gamma / (4.0 * pi);
      double p = gamma / (4.0 * pi);
      double vx = -sin(2.0 * pi * y);
      double vy = sin(2.0 * pi * x);
      double Bx = -B0 * sin(2.0 * pi * y);
      double By = B0 * sin(4.0 * pi * x);
      state_t *s = &U0[idx(i, j)];
      s->rho = rho;
      s->momx = rho * vx;
      s->momy = rho * vy;
      s->momz = 0.0;
      s->Bx = Bx;
      s->By = By;
      s->Bz = 0.0;
      s->energy = p / (gamma - 1.0) + 0.5 * rho * (vx * vx + vy * vy) + 0.5 * (Bx * Bx + By * By);
      s->psi = 0.0;
    }
  }

  double t = 0.0;
  long nstep = 0;
  double t0 = now();
  while (t < t_end) {
    double dt = compute_dt(U0, &P, dx, dy, cfl);
    if (t + dt > t_end) dt = t_end - t;

    fill_ghosts(U0);
    compute_rhs(U0, R, &P, dx, dy);
    rk_stage(1, U0, U0, U0, R, U1, &P, dt);

    fill_ghosts(U1);
    compute_rhs(U1, R, &P, dx, dy);
    rk_stage(2, U0, U1, U1, R, U2, &P, dt);

    fill_ghosts(U2);
    compute_rhs(U2, R, &P, dx, dy);
    rk_stage(3, U0, U1, U2, R, U1, &P, dt);

    state_t *tmp = U0; U0 = U1; U1 = tmp;
    t += dt;
    nstep++;

    if (!check_valid(U0, &P)) {
      fprintf(stderr, "invalid state at step %ld, t = %g\n", nstep, t);
      return 2;
    }
  }
  double elapsed = now() - t0;

  FILE *fp = fopen(outfile, "wb");
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
      fwrite(&U0[idx(i, j)].rho, sizeof(double), 1, fp);
  fclose(fp);

  printf("n_timesteps %ld\n", nstep);
  printf("t_final %.10f\n", t);
  printf("loop_runtime_seconds %.3f\n", elapsed);

  free(U0); free(U1); free(U2); free(R);
  return 0;
}
