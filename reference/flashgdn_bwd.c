#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

/*
 * GDN-C v0.3 — backward della forma ricorrente (i gradienti, per il training), una testa.
 *
 * FORWARD, per ogni token t (S è la memoria [K×V], α = e^g):
 *   A   = α · S_prec                 decadimento
 *   p   = Aᵀ k                       cosa la memoria "predice" per questa chiave      [V]
 *   e   = β · (v − p)                errore pesato                                    [V]
 *   S   = A + k ⊗ e                  scrittura
 *   o   = scale · Sᵀ q               lettura                                          [V]
 *
 * BACKWARD: dato dO (= ∂Loss/∂o per ogni token), si va dall'ULTIMO token al PRIMO portandosi dietro
 * dS = ∂Loss/∂S (quanto la loss dipende dalla memoria). Per ogni token si "smontano" i passi del forward
 * al contrario, ognuno con la sua regola della catena:
 *   da  o = scale·Sᵀq :   dS += scale · q ⊗ dO          dq  = scale · S dO
 *   da  S = A + k⊗e   :   dA  = dS                      dk  = dS e        de = dSᵀ k
 *   da  e = β(v − p)  :   dv  = β de                    dβ  = de·(v − p)  dp = −β de
 *   da  p = Aᵀk       :   dA += k ⊗ dp                  dk += A dp
 *   da  A = α S_prec  :   dg  = α · Σ(dA ⊙ S_prec)      dS_prec = α dA     ← questo va al token prima
 * Serve S_prec di ogni token: il forward li salva tutti (in CUDA si potranno ricalcolare a pezzi).
 *
 * VERIFICA: confronta i gradienti con le differenze finite, (L(x+h) − L(x−h)) / 2h, cambiando un numero
 * alla volta. Tutto in double, così l'errore atteso è ~1e-8 e un bug salta subito all'occhio.
 */

#define T 10
#define K 4
#define V 3

typedef double real;

/* forward: riempie o[T×V], S_all[(T+1)×K×V] (S_all[0] = S0, S_all[t+1] = stato dopo il token t) */
static void forward(const real *q, const real *k, const real *v, const real *beta, const real *g,
                    const real *S0, real *o, real *S_all) {
    const real scale = 1.0 / sqrt((real)K);
    memcpy(S_all, S0, sizeof(real) * K * V);
    for (int t = 0; t < T; t++) {
        const real *Sp = S_all + t * K * V;
        real *S = S_all + (t + 1) * K * V;
        const real *qt = q + t * K, *kt = k + t * K, *vt = v + t * V;
        real alpha = exp(g[t]);

        for (int i = 0; i < K * V; i++) S[i] = alpha * Sp[i];                    /* A */
        for (int j = 0; j < V; j++) {
            real p = 0;
            for (int i = 0; i < K; i++) p += kt[i] * S[i * V + j];               /* p = Aᵀk */
            real e = beta[t] * (vt[j] - p);
            for (int i = 0; i < K; i++) S[i * V + j] += kt[i] * e;               /* S = A + k⊗e */
        }
        for (int j = 0; j < V; j++) {
            real s = 0;
            for (int i = 0; i < K; i++) s += qt[i] * S[i * V + j];
            o[t * V + j] = scale * s;
        }
    }
}

/* backward: dati dO, calcola dq, dk, dv, dbeta, dg e dS0 */
static void backward(const real *q, const real *k, const real *v, const real *beta, const real *g,
                     const real *S_all, const real *dO,
                     real *dq, real *dk, real *dv, real *dbeta, real *dg, real *dS0) {
    const real scale = 1.0 / sqrt((real)K);
    real dS[K * V] = {0}, dA[K * V], A[K * V], e[V], de[V], dp[V], pv[V];

    for (int t = T - 1; t >= 0; t--) {
        const real *Sp = S_all + t * K * V, *S = S_all + (t + 1) * K * V;
        const real *qt = q + t * K, *kt = k + t * K, *vt = v + t * V, *dOt = dO + t * V;
        real alpha = exp(g[t]);

        /* ricalcolo di A, p, e del forward (servono per le derivate) */
        for (int i = 0; i < K * V; i++) A[i] = alpha * Sp[i];
        for (int j = 0; j < V; j++) {
            real p = 0;
            for (int i = 0; i < K; i++) p += kt[i] * A[i * V + j];
            pv[j] = p;
            e[j] = beta[t] * (vt[j] - p);
        }

        /* o = scale · Sᵀ q */
        for (int i = 0; i < K; i++) {
            real s = 0;
            for (int j = 0; j < V; j++) {
                dS[i * V + j] += scale * qt[i] * dOt[j];
                s += S[i * V + j] * dOt[j];
            }
            dq[t * K + i] = scale * s;
        }

        /* S = A + k ⊗ e */
        for (int i = 0; i < K; i++) {
            real s = 0;
            for (int j = 0; j < V; j++) s += dS[i * V + j] * e[j];
            dk[t * K + i] = s;
        }
        for (int j = 0; j < V; j++) {
            real s = 0;
            for (int i = 0; i < K; i++) s += dS[i * V + j] * kt[i];
            de[j] = s;
        }
        memcpy(dA, dS, sizeof(dA));

        /* e = β (v − p) */
        dbeta[t] = 0;
        for (int j = 0; j < V; j++) {
            dv[t * V + j] = beta[t] * de[j];
            dbeta[t] += de[j] * (vt[j] - pv[j]);
            dp[j] = -beta[t] * de[j];
        }

        /* p = Aᵀ k */
        for (int i = 0; i < K; i++) {
            real s = 0;
            for (int j = 0; j < V; j++) {
                dA[i * V + j] += kt[i] * dp[j];
                s += A[i * V + j] * dp[j];
            }
            dk[t * K + i] += s;
        }

        /* A = α · S_prec   →   dg e il dS da passare al token precedente */
        real s = 0;
        for (int i = 0; i < K * V; i++) s += dA[i] * Sp[i];
        dg[t] = alpha * s;
        for (int i = 0; i < K * V; i++) dS[i] = alpha * dA[i];
    }
    memcpy(dS0, dS, sizeof(dS));
}

/* ── verifica con le differenze finite ──────────────────────────────────────────────────── */

static unsigned rng = 777u;
static real rnd(void) {
    rng = rng * 1664525u + 1013904223u;
    return (real)(rng >> 8) / (real)(1u << 24) * 2.0 - 1.0;
}

static real q[T * K], k[T * K], v[T * V], beta[T], g[T], S0[K * V], dO[T * V];

/* la "loss" di prova: L = Σ dO · o  (così ∂L/∂o = dO esattamente) */
static real loss(void) {
    static real o[T * V], S_all[(T + 1) * K * V];
    forward(q, k, v, beta, g, S0, o, S_all);
    real L = 0;
    for (int i = 0; i < T * V; i++) L += dO[i] * o[i];
    return L;
}

/* errore relativo massimo tra gradiente analitico e differenze finite su un array */
static real check(const char *name, real *x, const real *grad, int n) {
    const real h = 1e-6;
    real worst = 0;
    for (int i = 0; i < n; i++) {
        real keep = x[i];
        x[i] = keep + h; real Lp = loss();
        x[i] = keep - h; real Lm = loss();
        x[i] = keep;
        real num = (Lp - Lm) / (2 * h);
        real err = fabs(num - grad[i]) / (fabs(num) + fabs(grad[i]) + 1e-12);
        if (err > worst) worst = err;
    }
    printf("  %-6s %3d valori | errore relativo max %.1e  %s\n", name, n, worst, worst < 1e-6 ? "✓" : "✗");
    return worst;
}

int main(void) {
    for (int i = 0; i < T * K; i++) { q[i] = rnd(); k[i] = rnd(); }
    for (int t = 0; t < T; t++) {                          /* q e k normalizzate come nel modello */
        real nq = 0, nk = 0;
        for (int i = 0; i < K; i++) { nq += q[t * K + i] * q[t * K + i]; nk += k[t * K + i] * k[t * K + i]; }
        for (int i = 0; i < K; i++) { q[t * K + i] /= sqrt(nq); k[t * K + i] /= sqrt(nk); }
        beta[t] = 1.0 / (1.0 + exp(-2.0 * rnd()));
        g[t] = -0.05 - 0.3 * (rnd() * 0.5 + 0.5);
    }
    for (int i = 0; i < T * V; i++) { v[i] = rnd(); dO[i] = rnd(); }
    for (int i = 0; i < K * V; i++) S0[i] = 0.3 * rnd();

    real o[T * V], S_all[(T + 1) * K * V];
    real dq[T * K], dk[T * K], dv[T * V], dbeta[T], dg[T], dS0[K * V];
    forward(q, k, v, beta, g, S0, o, S_all);
    backward(q, k, v, beta, g, S_all, dO, dq, dk, dv, dbeta, dg, dS0);

    printf("GDN-C v0.3 — backward ricorrente, %d token, K=%d V=%d\n", T, K, V);
    printf("gradienti analitici vs differenze finite:\n");
    real worst = 0;
    worst = fmax(worst, check("dq", q, dq, T * K));
    worst = fmax(worst, check("dk", k, dk, T * K));
    worst = fmax(worst, check("dv", v, dv, T * V));
    worst = fmax(worst, check("dbeta", beta, dbeta, T));
    worst = fmax(worst, check("dg", g, dg, T));
    worst = fmax(worst, check("dS0", S0, dS0, K * V));
    printf("%s\n", worst < 1e-6 ? "✓ OK: il backward è giusto" : "✗ SBAGLIATO");
    return 0;
}
