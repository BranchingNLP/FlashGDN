#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

/*
 * GDN-C v0.2 — Gated DeltaNet in C puro, una testa.
 *
 * Due modi di calcolare la STESSA cosa:
 *   1. ricorrente: un token alla volta (semplice, lento su GPU, perfetto per la generazione)
 *   2. a blocchi (chunk): C token alla volta con matrici (veloce su GPU, serve per prefill/training)
 * Il main li esegue entrambi sugli stessi dati e controlla che output e stato finale coincidano.
 *
 * Dimensioni:
 *   NT = token totali, C = token per blocco (NT multiplo di C), K = dimensione di q/k, V = dimensione di v.
 * Matrici row-major: M[i * colonne + j].
 */

#define C  4
#define NC 3            /* numero di blocchi */
#define NT (C * NC)     /* token totali */
#define K  3
#define V  2

/* ── utilità ───────────────────────────────────────────────────────────────────────────── */

/* O[M×P] = A[M×N] @ B[N×P] */
static void matmul(const float *A, const float *B, float *O, int M, int N, int P) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < P; j++) {
            float sum = 0.0f;
            for (int n = 0; n < N; n++)
                sum += A[i * N + n] * B[n * P + j];
            O[i * P + j] = sum;
        }
}

/* Calcola T = (I - A)^-1 per A strettamente triangolare inferiore [n×n].
 * Sostituzione in avanti: T = I + A @ T, riga per riga (ogni riga usa solo quelle sopra). */
static void inv_unit_lower(const float *A, float *T, int n) {
    memset(T, 0, n * n * sizeof(float));
    for (int i = 0; i < n; i++) {
        T[i * n + i] = 1.0f;
        for (int j = 0; j < i; j++) {
            float sum = 0.0f;
            for (int m = j; m < i; m++)
                sum += A[i * n + m] * T[m * n + j];
            T[i * n + j] = sum;
        }
    }
}

/* x ← x / ||x||  (nel modello vero q e k sono normalizzati così) */
static void l2norm(float *x, int n) {
    float s = 1e-6f;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    float r = 1.0f / sqrtf(s);
    for (int i = 0; i < n; i++) x[i] *= r;
}

/* numeri pseudo-casuali riproducibili in [-1, 1] */
static unsigned rng_state = 12345u;
static float rnd(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return (float)(rng_state >> 8) / (float)(1u << 24) * 2.0f - 1.0f;
}

/* ── 1. forma ricorrente ───────────────────────────────────────────────────────────────── */

/*
 * Un token: S ← αS + β·k ⊗ (v − kᵀ·αS),   poi   o = scale · Sᵀ q
 * S è [K×V]: "memoria" che associa chiavi (K) a valori (V).
 */
static void gdn_recurrent(const float *q, const float *k, const float *v,
                          const float *beta, const float *g,
                          float *S, float *o, int nt) {
    const float scale = 1.0f / sqrtf((float)K);
    for (int t = 0; t < nt; t++) {
        const float *qt = q + t * K, *kt = k + t * K, *vt = v + t * V;
        float alpha = expf(g[t]);

        /* decadimento */
        for (int i = 0; i < K * V; i++) S[i] *= alpha;

        /* errore = v − kᵀS  (cosa la memoria NON sa già di questa chiave) */
        float err[V];
        for (int j = 0; j < V; j++) {
            float pred = 0.0f;
            for (int i = 0; i < K; i++) pred += kt[i] * S[i * V + j];
            err[j] = vt[j] - pred;
        }

        /* scrittura: S += β · k ⊗ errore */
        for (int i = 0; i < K; i++)
            for (int j = 0; j < V; j++)
                S[i * V + j] += beta[t] * kt[i] * err[j];

        /* lettura: o = scale · Sᵀ q */
        for (int j = 0; j < V; j++) {
            float s = 0.0f;
            for (int i = 0; i < K; i++) s += qt[i] * S[i * V + j];
            o[t * V + j] = scale * s;
        }
    }
}

/* ── 2. forma a blocchi ────────────────────────────────────────────────────────────────── */

/*
 * Per ogni blocco di C token, con S0 = stato all'inizio del blocco:
 *   γ_i      = g_0 + … + g_i                         decadimento cumulato nel blocco
 *   L[i][j]  = exp(γ_i − γ_j)  per j ≤ i, 0 sopra    quanto il token j "sbiadisce" arrivando al token i
 *   A        = −(kβ @ kᵀ) ⊙ L, solo sotto la diagonale
 *   T        = (I − A)^-1
 *   u        = T @ (v·β)                             valori "corretti" tenendo conto dei token prima nel blocco
 *   w        = T @ (k·β·e^γ)
 *   v_new    = u − w @ S0                            togli quello che lo stato S0 sapeva già
 *   o        = scale · [ (q·e^γ) @ S0  +  ((q @ kᵀ) ⊙ L) @ v_new ]
 *                         ↑ dallo stato vecchio       ↑ dai token dentro il blocco (diagonale inclusa)
 *   S_fine   = e^(γ_ultimo) · S0 + Σ_i e^(γ_ultimo − γ_i) · k_i ⊗ v_new_i
 */
static void gdn_chunk(const float *q, const float *k, const float *v,
                      const float *beta, const float *g,
                      float *S, float *o, int nt) {
    const float scale = 1.0f / sqrtf((float)K);

    for (int c0 = 0; c0 < nt; c0 += C) {
        const float *qc = q + c0 * K, *kc = k + c0 * K, *vc = v + c0 * V;
        const float *bc = beta + c0, *gc = g + c0;

        float gamma[C], L[C * C] = {0}, A[C * C] = {0}, T[C * C];
        float vb[C * V], kbe[C * K], u[C * V], w[C * K], wS[C * V], vnew[C * V];

        /* γ e L */
        gamma[0] = gc[0];
        for (int i = 1; i < C; i++) gamma[i] = gamma[i - 1] + gc[i];
        for (int i = 0; i < C; i++)
            for (int j = 0; j <= i; j++)
                L[i * C + j] = expf(gamma[i] - gamma[j]);

        /* A = −(kβ @ kᵀ) ⊙ L, strettamente sotto la diagonale */
        for (int i = 0; i < C; i++)
            for (int j = 0; j < i; j++) {
                float dot = 0.0f;
                for (int d = 0; d < K; d++) dot += kc[i * K + d] * bc[i] * kc[j * K + d];
                A[i * C + j] = -dot * L[i * C + j];
            }
        inv_unit_lower(A, T, C);

        /* u = T @ (v·β),   w = T @ (k·β·e^γ) */
        for (int i = 0; i < C; i++) {
            for (int j = 0; j < V; j++) vb[i * V + j] = vc[i * V + j] * bc[i];
            for (int j = 0; j < K; j++) kbe[i * K + j] = kc[i * K + j] * bc[i] * expf(gamma[i]);
        }
        matmul(T, vb, u, C, C, V);
        matmul(T, kbe, w, C, C, K);

        /* v_new = u − w @ S0 */
        matmul(w, S, wS, C, K, V);
        for (int i = 0; i < C * V; i++) vnew[i] = u[i] - wS[i];

        /* output */
        for (int i = 0; i < C; i++) {
            for (int j = 0; j < V; j++) {
                float from_state = 0.0f, from_chunk = 0.0f;
                for (int d = 0; d < K; d++)                         /* (q_i · e^γ_i) @ S0 */
                    from_state += qc[i * K + d] * expf(gamma[i]) * S[d * V + j];
                for (int m = 0; m <= i; m++) {                      /* Σ_{m≤i} (q_i·k_m) L[i][m] v_new_m */
                    float qk = 0.0f;
                    for (int d = 0; d < K; d++) qk += qc[i * K + d] * kc[m * K + d];
                    from_chunk += qk * L[i * C + m] * vnew[m * V + j];
                }
                o[(c0 + i) * V + j] = scale * (from_state + from_chunk);
            }
        }

        /* nuovo stato per il blocco successivo */
        float last = gamma[C - 1];
        for (int i = 0; i < K * V; i++) S[i] *= expf(last);
        for (int m = 0; m < C; m++) {
            float dec = expf(last - gamma[m]);
            for (int a = 0; a < K; a++)
                for (int b = 0; b < V; b++)
                    S[a * V + b] += dec * kc[m * K + a] * vnew[m * V + b];
        }
    }
}

/* ── test: le due forme devono dare lo stesso risultato ───────────────────────────────── */

int main(void) {
    float q[NT * K], k[NT * K], v[NT * V], beta[NT], g[NT];

    for (int t = 0; t < NT; t++) {
        for (int i = 0; i < K; i++) { q[t * K + i] = rnd(); k[t * K + i] = rnd(); }
        for (int j = 0; j < V; j++) v[t * V + j] = rnd();
        l2norm(q + t * K, K);
        l2norm(k + t * K, K);
        beta[t] = 1.0f / (1.0f + expf(-2.0f * rnd()));     /* β ∈ (0, 1), come una sigmoide */
        g[t] = -0.05f - 0.3f * (rnd() * 0.5f + 0.5f);       /* g < 0: log del decadimento */
    }

    float S_rec[K * V] = {0}, S_chk[K * V] = {0};
    float o_rec[NT * V], o_chk[NT * V];

    gdn_recurrent(q, k, v, beta, g, S_rec, o_rec, NT);
    gdn_chunk(q, k, v, beta, g, S_chk, o_chk, NT);

    float d_out = 0.0f, d_state = 0.0f;
    for (int i = 0; i < NT * V; i++) d_out = fmaxf(d_out, fabsf(o_rec[i] - o_chk[i]));
    for (int i = 0; i < K * V; i++) d_state = fmaxf(d_state, fabsf(S_rec[i] - S_chk[i]));

    printf("GDN-C v0.2 — %d token in %d blocchi da %d, K=%d V=%d\n\n", NT, NC, C, K, V);
    printf(" t   output ricorrente      output a blocchi\n");
    for (int t = 0; t < NT; t++)
        printf("%2d   % .6f % .6f    % .6f % .6f\n", t, o_rec[t * V], o_rec[t * V + 1], o_chk[t * V], o_chk[t * V + 1]);

    printf("\ndifferenza massima output: %.2e\n", d_out);
    printf("differenza massima stato:  %.2e\n", d_state);
    printf("%s\n", (d_out < 1e-5f && d_state < 1e-5f) ? "✓ OK: le due forme coincidono" : "✗ SBAGLIATO");
    return 0;
}
