/* Compiled C99 Critical-Path BS-Hosted Residual MAPPO Slot Controller (v5).
 *
 * Implements the exact same FP32/FP64 blind SVD co-phasing, LayerNorm+Tanh 2x64 MLP forward,
 * residual heuristic anchor addition, coupled-phase projection + 4-bit LUT quantization,
 * closed-form 2x2 Hermitian RZF, and two-sided [alpha_min, alpha_max] QoS projection as
 * FastSlotController in scripts/benchmark_latency.py without Python interpreter dispatch overhead.
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

#define PI_F 3.14159265358979323846f
#define TWO_PI_F 6.28318530717958647692f

typedef struct {
    int in_dim;
    int h1;
    int h2;
    int out_dim;
    const float *w1; const float *b1;
    const float *ln1_w; const float *ln1_b; float ln1_eps;
    const float *w2; const float *b2;
    const float *ln2_w; const float *ln2_b; float ln2_eps;
    const float *w3; const float *b3;
    float res_bound;
} MLP2Layer;

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-clampf(x, -8.0f, 8.0f)));
}

void mlp2_forward_c(const MLP2Layer *m, const float *x, float *out) {
    float h1[128], h2[128];
    const int d0 = m->in_dim, d1 = m->h1, d2 = m->h2, dout = m->out_dim;

    /* Layer 1: Linear + LayerNorm + Tanh */
    float mu = 0.0f;
    for (int i = 0; i < d1; ++i) {
        const float *row = m->w1 + i * d0;
        float s = m->b1[i];
        for (int j = 0; j < d0; ++j) s += row[j] * x[j];
        h1[i] = s;
        mu += s;
    }
    mu /= (float)d1;
    float var = 0.0f;
    for (int i = 0; i < d1; ++i) {
        float df = h1[i] - mu;
        var += df * df;
    }
    float inv_std = 1.0f / sqrtf(var / (float)d1 + m->ln1_eps);
    for (int i = 0; i < d1; ++i) {
        h1[i] = tanhf((h1[i] - mu) * inv_std * m->ln1_w[i] + m->ln1_b[i]);
    }

    /* Layer 2: Linear + LayerNorm + Tanh */
    mu = 0.0f;
    for (int i = 0; i < d2; ++i) {
        const float *row = m->w2 + i * d1;
        float s = m->b2[i];
        for (int j = 0; j < d1; ++j) s += row[j] * h1[j];
        h2[i] = s;
        mu += s;
    }
    mu /= (float)d2;
    var = 0.0f;
    for (int i = 0; i < d2; ++i) {
        float df = h2[i] - mu;
        var += df * df;
    }
    inv_std = 1.0f / sqrtf(var / (float)d2 + m->ln2_eps);
    for (int i = 0; i < d2; ++i) {
        h2[i] = tanhf((h2[i] - mu) * inv_std * m->ln2_w[i] + m->ln2_b[i]);
    }

    /* Mean head + optional bounded residual tanh */
    for (int i = 0; i < dout; ++i) {
        const float *row = m->w3 + i * d2;
        float s = m->b3[i];
        for (int j = 0; j < d2; ++j) s += row[j] * h2[j];
        if (m->res_bound > 0.0f) {
            s = m->res_bound * tanhf(s / m->res_bound);
        }
        out[i] = s;
    }
}

void run_nn_only_c(
    const MLP2Layer *ris0, const MLP2Layer *ris1, const MLP2Layer *bs,
    const float *obs_r0, const float *obs_r1, const float *obs_bs,
    float *out_r0, float *out_r1, float *out_bs
) {
    mlp2_forward_c(ris0, obs_r0, out_r0);
    mlp2_forward_c(ris1, obs_r1, out_r1);
    mlp2_forward_c(bs, obs_bs, out_bs);
}

void compute_blind_u_bs_c(
    int N,
    const float *HR_re, const float *HR_im,
    const float *HT_re, const float *HT_im,
    float *u_bs_re, float *u_bs_im
) {
    for (int k = 0; k < 2; ++k) {
        double mk0 = 0.0, mk1 = 0.0, br = 0.0, bi = 0.0;
        const int base = k * 4 * N * 2;
        const int cnt = 4 * N;
        for (int idx = 0; idx < cnt; ++idx) {
            int i0 = base + 2 * idx;
            int i1 = i0 + 1;
            double hr0r = HR_re[i0], hr0i = HR_im[i0], hr1r = HR_re[i1], hr1i = HR_im[i1];
            double ht0r = HT_re[i0], ht0i = HT_im[i0], ht1r = HT_re[i1], ht1i = HT_im[i1];
            mk0 += hr0r*hr0r + hr0i*hr0i + ht0r*ht0r + ht0i*ht0i;
            mk1 += hr1r*hr1r + hr1i*hr1i + ht1r*ht1r + ht1i*ht1i;
            br  += (hr0r*hr1r + hr0i*hr1i) + (ht0r*ht1r + ht0i*ht1i);
            bi  += (hr0r*hr1i - hr0i*hr1r) + (ht0r*ht1i - ht0i*ht1r);
        }
        double ba = sqrt(br*br + bi*bi);
        if (ba < 1e-24) {
            u_bs_re[2*k]   = (mk0 >= mk1) ? 1.0f : 0.0f;
            u_bs_im[2*k]   = 0.0f;
            u_bs_re[2*k+1] = (mk0 >= mk1) ? 0.0f : 1.0f;
            u_bs_im[2*k+1] = 0.0f;
        } else {
            double dm = mk0 - mk1;
            double lmax = 0.5 * (mk0 + mk1) + sqrt(0.25 * dm * dm + ba * ba);
            double v1 = lmax - mk0;
            double inv_vn = 1.0 / sqrt(ba * ba + v1 * v1);
            u_bs_re[2*k]   = (float)(br * inv_vn);
            u_bs_im[2*k]   = (float)(bi * inv_vn);
            u_bs_re[2*k+1] = (float)(v1 * inv_vn);
            u_bs_im[2*k+1] = 0.0f;
        }
    }
}

void run_slot_c(
    int N,
    float inv_sigma,
    float inv_sig2,
    float sigma2,
    float Pmax_w,
    float c0,
    float gam_min,
    float gam_fac,
    int use_residual,
    float res_bound,
    float nu_base,
    int q_levels,
    const float *q_lut_re,
    const float *q_lut_im,
    const MLP2Layer *ris0,
    const MLP2Layer *ris1,
    const MLP2Layer *bs,
    const float *h_d_re,   /* (4, 2) */
    const float *h_d_im,   /* (4, 2) */
    const float *HR_re,    /* (2, 4, N, 2) */
    const float *HR_im,    /* (2, 4, N, 2) */
    const float *HT_re,    /* (2, 4, N, 2) */
    const float *HT_im,    /* (2, 4, N, 2) */
    const float *u_bs_re,  /* (2, 2) */
    const float *u_bs_im,  /* (2, 2) */
    double *W_out_re,      /* (2, 2) */
    double *W_out_im,      /* (2, 2) */
    double *alphas_out,    /* (2, 2) */
    float *phiT_out_re,    /* (2, N) */
    float *phiT_out_im,    /* (2, N) */
    float *phiR_out_re,    /* (2, N) */
    float *phiR_out_im     /* (2, N) */
) {
    const float third = 1.0f / 3.0f;
    const float inv_qs = q_levels > 0 ? ((float)q_levels / TWO_PI_F) : 0.0f;
    const int q_mask = q_levels - 1;
    const float snr_scale = Pmax_w / sigma2;
    const int tri_r[6] = {0, 0, 0, 1, 1, 2};
    const int tri_c[6] = {1, 2, 3, 2, 3, 3};

    float snr_dir[4];
    for (int u = 0; u < 4; ++u) {
        float dp = h_d_re[2*u]*h_d_re[2*u] + h_d_im[2*u]*h_d_im[2*u]
                 + h_d_re[2*u+1]*h_d_re[2*u+1] + h_d_im[2*u+1]*h_d_im[2*u+1];
        snr_dir[u] = log10f(dp * inv_sig2 + c0) * third;
    }

    float ris_H_re[8] = {0}, ris_H_im[8] = {0};
    float vR_re[4][128], vR_im[4][128], vT_re[4][128], vT_im[4][128];
    float v_act_re[4][128], v_act_im[4][128];

    const MLP2Layer *ris_mlps[2] = {ris0, ris1};

    for (int k = 0; k < 2; ++k) {
        float uk0_r = u_bs_re[2*k], uk0_i = u_bs_im[2*k];
        float uk1_r = u_bs_re[2*k+1], uk1_i = u_bs_im[2*k+1];

        float nR2[4], nT2[4], wR[4], wT[4], obs_r[32];
        for (int u = 0; u < 4; ++u) {
            /* d_proj = h_d[u]^H u_k */
            float dpr = h_d_re[2*u]*uk0_r + h_d_im[2*u]*uk0_i + h_d_re[2*u+1]*uk1_r + h_d_im[2*u+1]*uk1_i;
            float dpi = h_d_re[2*u]*uk0_i - h_d_im[2*u]*uk0_r + h_d_re[2*u+1]*uk1_i - h_d_im[2*u+1]*uk1_r;
            float da = sqrtf(dpr*dpr + dpi*dpi);
            float du_r = da > 1e-18f ? dpr / da : 1.0f;
            float du_i = da > 1e-18f ? dpi / da : 0.0f;

            const float *hr_r = HR_re + ((k*4 + u)*N)*2;
            const float *hr_i = HR_im + ((k*4 + u)*N)*2;
            const float *ht_r = HT_re + ((k*4 + u)*N)*2;
            const float *ht_i = HT_im + ((k*4 + u)*N)*2;

            float sR = 0.0f, sT = 0.0f;
            for (int n = 0; n < N; ++n) {
                float qr_r = hr_r[2*n]*uk0_r - hr_i[2*n]*uk0_i + hr_r[2*n+1]*uk1_r - hr_i[2*n+1]*uk1_i;
                float qr_i = hr_r[2*n]*uk0_i + hr_i[2*n]*uk0_r + hr_r[2*n+1]*uk1_i + hr_i[2*n+1]*uk1_r;
                float qt_r = ht_r[2*n]*uk0_r - ht_i[2*n]*uk0_i + ht_r[2*n+1]*uk1_r - ht_i[2*n+1]*uk1_i;
                float qt_i = ht_r[2*n]*uk0_i + ht_i[2*n]*uk0_r + ht_r[2*n+1]*uk1_i + ht_i[2*n+1]*uk1_r;
                sR += qr_r*qr_r + qr_i*qr_i;
                sT += qt_r*qt_r + qt_i*qt_i;
                /* conj(q) * d_unit */
                vR_re[u][n] = qr_r*du_r + qr_i*du_i;
                vR_im[u][n] = qr_r*du_i - qr_i*du_r;
                vT_re[u][n] = qt_r*du_r + qt_i*du_i;
                vT_im[u][n] = qt_r*du_i - qt_i*du_r;
            }
            nR2[u] = sR;
            nT2[u] = sT;
            float nR = sqrtf(sR), nT = sqrtf(sT);
            float inv_d = 1.0f / (nR + nT > 1e-18f ? (nR + nT) : 1e-18f);
            wR[u] = nR * inv_d;
            wT[u] = nT * inv_d;
            float inv_nR = nR > 1e-18f ? (1.0f / nR) : 0.0f;
            float inv_nT = nT > 1e-18f ? (1.0f / nT) : 0.0f;
            for (int n = 0; n < N; ++n) {
                vR_re[u][n] *= inv_nR; vR_im[u][n] *= inv_nR;
                vT_re[u][n] *= inv_nT; vT_im[u][n] *= inv_nT;
                v_act_re[u][n] = wR[u]*vR_re[u][n] + wT[u]*vT_re[u][n];
                v_act_im[u][n] = wR[u]*vR_im[u][n] + wT[u]*vT_im[u][n];
            }
            obs_r[u]      = log10f(sR * inv_sig2 + c0) * third;
            obs_r[4 + u]  = log10f(sT * inv_sig2 + c0) * third;
            obs_r[8 + u]  = snr_dir[u];
            obs_r[12 + u] = wR[u];
            obs_r[16 + u] = wT[u];
        }
        for (int p = 0; p < 6; ++p) {
            int a = tri_r[p], b = tri_c[p];
            float gr = 0.0f, gi = 0.0f;
            for (int n = 0; n < N; ++n) {
                gr += v_act_re[a][n]*v_act_re[b][n] + v_act_im[a][n]*v_act_im[b][n];
                gi += v_act_im[a][n]*v_act_re[b][n] - v_act_re[a][n]*v_act_im[b][n];
            }
            obs_r[20 + p] = gr;
            obs_r[26 + p] = gi;
        }

        float raw[7];
        mlp2_forward_c(ris_mlps[k], obs_r, raw);

        int u0 = k << 1, u1 = u0 + 1;
        int o0 = (1 - k) << 1, o1 = o0 + 1;
        float r0 = raw[0], r1 = raw[1], r2 = raw[2], r3 = raw[3], r4 = raw[4], r5 = raw[5], r6 = raw[6];
        if (use_residual) {
            float eT = nT2[u0] + nT2[u1], eR = nR2[u0] + nR2[u1];
            float fT = clampf(eT / (eT + eR > 1e-30f ? (eT + eR) : 1e-30f), 0.002f, 0.998f);
            float b_h = logf(fT / (1.0f - fT));
            r0 = b_h + clampf(r0, -res_bound, res_bound);
            r1 = clampf(r1, -res_bound, res_bound);
            r2 = clampf(r2, -res_bound, res_bound);
            r3 = nu_base + clampf(r3, -res_bound, res_bound);
            r4 = clampf(r4, -res_bound, res_bound);
            r5 = clampf(r5, -res_bound, res_bound);
            r6 = nu_base + clampf(r6, -res_bound, res_bound);
        }

        float bT   = sigmoidf_fast(r0);
        float etaT = sigmoidf_fast(r1);
        float delT = PI_F * tanhf(r2);
        float nuT  = sigmoidf_fast(r3);
        float etaR = sigmoidf_fast(r4);
        float delR = PI_F * tanhf(r5);
        float nuR  = sigmoidf_fast(r6);

        float aT0 = etaT * wT[u0];
        float aT1_r = (1.0f - etaT) * wT[u1] * cosf(delT);
        float aT1_i = (1.0f - etaT) * wT[u1] * sinf(delT);
        float aR0 = etaR * wR[u0];
        float aR1_r = (1.0f - etaR) * wR[u1] * cosf(delR);
        float aR1_i = (1.0f - etaR) * wR[u1] * sinf(delR);

        float cT_r[128], cT_i[128], cR_r[128], cR_i[128];
        for (int n = 0; n < N; ++n) {
            cT_r[n] = aT0*vT_re[u0][n] + aT1_r*vT_re[u1][n] - aT1_i*vT_im[u1][n];
            cT_i[n] = aT0*vT_im[u0][n] + aT1_r*vT_im[u1][n] + aT1_i*vT_re[u1][n];
            cR_r[n] = aR0*vR_re[u0][n] + aR1_r*vR_re[u1][n] - aR1_i*vR_im[u1][n];
            cR_i[n] = aR0*vR_im[u0][n] + aR1_r*vR_im[u1][n] + aR1_i*vR_re[u1][n];
        }

        if (nuT > 1e-4f) {
            float ni2 = 0.0f, pr = 0.0f, pi = 0.0f;
            float vi_r[128], vi_i[128];
            for (int n = 0; n < N; ++n) {
                vi_r[n] = wT[o0]*vT_re[o0][n] + wT[o1]*vT_re[o1][n];
                vi_i[n] = wT[o0]*vT_im[o0][n] + wT[o1]*vT_im[o1][n];
                ni2 += vi_r[n]*vi_r[n] + vi_i[n]*vi_i[n];
                pr  += vi_r[n]*cT_r[n] + vi_i[n]*cT_i[n];
                pi  += vi_r[n]*cT_i[n] - vi_i[n]*cT_r[n];
            }
            if (ni2 > 1e-12f) {
                float sc = nuT / ni2;
                float cr = sc * pr, ci = sc * pi;
                for (int n = 0; n < N; ++n) {
                    cT_r[n] -= cr*vi_r[n] - ci*vi_i[n];
                    cT_i[n] -= cr*vi_i[n] + ci*vi_r[n];
                }
            }
        }
        if (nuR > 1e-4f) {
            float ni2 = 0.0f, pr = 0.0f, pi = 0.0f;
            float vi_r[128], vi_i[128];
            for (int n = 0; n < N; ++n) {
                vi_r[n] = wR[o0]*vR_re[o0][n] + wR[o1]*vR_re[o1][n];
                vi_i[n] = wR[o0]*vR_im[o0][n] + wR[o1]*vR_im[o1][n];
                ni2 += vi_r[n]*vi_r[n] + vi_i[n]*vi_i[n];
                pr  += vi_r[n]*cR_r[n] + vi_i[n]*cR_i[n];
                pi  += vi_r[n]*cR_i[n] - vi_i[n]*cR_r[n];
            }
            if (ni2 > 1e-12f) {
                float sc = nuR / ni2;
                float cr = sc * pr, ci = sc * pi;
                for (int n = 0; n < N; ++n) {
                    cR_r[n] -= cr*vi_r[n] - ci*vi_i[n];
                    cR_i[n] -= cr*vi_i[n] + ci*vi_r[n];
                }
            }
        }

        float s_bT = sqrtf(bT), s_bR = sqrtf(1.0f - bT);
        float *pTr = phiT_out_re + k*N, *pTi = phiT_out_im + k*N;
        float *pRr = phiR_out_re + k*N, *pRi = phiR_out_im + k*N;

        if (bT >= 0.5f) {
            for (int n = 0; n < N; ++n) {
                float ed_r, ed_i;
                if (q_levels > 0) {
                    int idx = ((int)lrintf(atan2f(cT_i[n], cT_r[n]) * inv_qs)) & q_mask;
                    ed_r = q_lut_re[idx]; ed_i = q_lut_im[idx];
                } else {
                    float a = sqrtf(cT_r[n]*cT_r[n] + cT_i[n]*cT_i[n]);
                    ed_r = a > 1e-12f ? cT_r[n]/a : 1.0f;
                    ed_i = a > 1e-12f ? cT_i[n]/a : 0.0f;
                }
                float sgn = (cR_r[n]*ed_i - cR_i[n]*ed_r) >= 0.0f ? 1.0f : -1.0f;
                pTr[n] = s_bT * ed_r;
                pTi[n] = s_bT * ed_i;
                pRr[n] = -s_bR * sgn * ed_i;
                pRi[n] =  s_bR * sgn * ed_r;
            }
        } else {
            for (int n = 0; n < N; ++n) {
                float ed_r, ed_i;
                if (q_levels > 0) {
                    int idx = ((int)lrintf(atan2f(cR_i[n], cR_r[n]) * inv_qs)) & q_mask;
                    ed_r = q_lut_re[idx]; ed_i = q_lut_im[idx];
                } else {
                    float a = sqrtf(cR_r[n]*cR_r[n] + cR_i[n]*cR_i[n]);
                    ed_r = a > 1e-12f ? cR_r[n]/a : 1.0f;
                    ed_i = a > 1e-12f ? cR_i[n]/a : 0.0f;
                }
                float sgn = (cT_r[n]*ed_i - cT_i[n]*ed_r) >= 0.0f ? 1.0f : -1.0f;
                pRr[n] = s_bR * ed_r;
                pRi[n] = s_bR * ed_i;
                pTr[n] = -s_bT * sgn * ed_i;
                pTi[n] =  s_bT * sgn * ed_r;
            }
        }

        for (int u = 0; u < 4; ++u) {
            const float *hr_r = HR_re + ((k*4 + u)*N)*2;
            const float *hr_i = HR_im + ((k*4 + u)*N)*2;
            const float *ht_r = HT_re + ((k*4 + u)*N)*2;
            const float *ht_i = HT_im + ((k*4 + u)*N)*2;
            float s0r = 0.0f, s0i = 0.0f, s1r = 0.0f, s1i = 0.0f;
            for (int n = 0; n < N; ++n) {
                s0r += hr_r[2*n]*pRr[n] - hr_i[2*n]*pRi[n] + ht_r[2*n]*pTr[n] - ht_i[2*n]*pTi[n];
                s0i += hr_r[2*n]*pRi[n] + hr_i[2*n]*pRr[n] + ht_r[2*n]*pTi[n] + ht_i[2*n]*pTr[n];
                s1r += hr_r[2*n+1]*pRr[n] - hr_i[2*n+1]*pRi[n] + ht_r[2*n+1]*pTr[n] - ht_i[2*n+1]*pTi[n];
                s1i += hr_r[2*n+1]*pRi[n] + hr_i[2*n+1]*pRr[n] + ht_r[2*n+1]*pTi[n] + ht_i[2*n+1]*pTr[n];
            }
            ris_H_re[2*u]   += s0r; ris_H_im[2*u]   += s0i;
            ris_H_re[2*u+1] += s1r; ris_H_im[2*u+1] += s1i;
        }
    }

    /* Effective channel h_eff = h_d_hat + conj(ris_H) & BS observation ob[52] */
    float he_r[8], he_i[8], hu_r[8], hu_i[8], h_norms[4], ob[52];
    for (int u = 0; u < 4; ++u) {
        he_r[2*u]   = h_d_re[2*u]   + ris_H_re[2*u];
        he_i[2*u]   = h_d_im[2*u]   - ris_H_im[2*u];
        he_r[2*u+1] = h_d_re[2*u+1] + ris_H_re[2*u+1];
        he_i[2*u+1] = h_d_im[2*u+1] - ris_H_im[2*u+1];
        float hp = he_r[2*u]*he_r[2*u] + he_i[2*u]*he_i[2*u]
                 + he_r[2*u+1]*he_r[2*u+1] + he_i[2*u+1]*he_i[2*u+1];
        float hn = sqrtf(hp);
        h_norms[u] = hn;
        float inv_n = 1.0f / (hn > 1e-18f ? hn : 1e-18f);
        hu_r[2*u]   = he_r[2*u]   * inv_n; hu_i[2*u]   = he_i[2*u]   * inv_n;
        hu_r[2*u+1] = he_r[2*u+1] * inv_n; hu_i[2*u+1] = he_i[2*u+1] * inv_n;
        ob[44 + u] = log10f(hp * inv_sig2 + c0) * third;
        ob[48 + u] = snr_dir[u];
    }
    for (int i = 0; i < 8; ++i) {
        float sr = he_r[i] * inv_sigma, si = he_i[i] * inv_sigma;
        float mg = sqrtf(sr*sr + si*si);
        float fac = log1pf(mg) / (mg > 1e-12f ? mg : 1e-12f);
        ob[i] = sr * fac; ob[8 + i] = si * fac;

        float dr = h_d_re[i] * inv_sigma, di = h_d_im[i] * inv_sigma;
        float md = sqrtf(dr*dr + di*di);
        float fdc = log1pf(md) / (md > 1e-12f ? md : 1e-12f);
        ob[16 + i] = dr * fdc; ob[24 + i] = di * fdc;
    }
    for (int p = 0; p < 6; ++p) {
        int a = tri_r[p], b = tri_c[p];
        float gr = hu_r[2*a]*hu_r[2*b] + hu_i[2*a]*hu_i[2*b] + hu_r[2*a+1]*hu_r[2*b+1] + hu_i[2*a+1]*hu_i[2*b+1];
        float gi = hu_i[2*a]*hu_r[2*b] - hu_r[2*a]*hu_i[2*b] + hu_i[2*a+1]*hu_r[2*b+1] - hu_r[2*a+1]*hu_i[2*b+1];
        ob[32 + p] = gr; ob[38 + p] = gi;
    }

    float raw_bs[11];
    mlp2_forward_c(bs, ob, raw_bs);
    if (use_residual) {
        for (int i = 0; i < 11; ++i) raw_bs[i] = clampf(raw_bs[i], -res_bound, res_bound);
    }

    double p0_frac = 0.15 + 0.70 / (1.0 + exp(-(double)clampf(raw_bs[8], -6.0f, 6.0f)));
    double p_alloc[2] = {Pmax_w * p0_frac, Pmax_w * (1.0 - p0_frac)};
    double aw_sigs[2] = {
        1.0 / (1.0 + exp(-(double)clampf(raw_bs[9], -8.0f, 8.0f))),
        1.0 / (1.0 + exp(-(double)clampf(raw_bs[10], -8.0f, 8.0f)))
    };

    int us_list[2];
    for (int g = 0; g < 2; ++g) {
        double mu0 = exp((double)clampf(raw_bs[2*g], -4.0f, 4.0f)) * snr_scale;
        double mu1 = exp((double)clampf(raw_bs[2*g+1], -4.0f, 4.0f)) * snr_scale;
        double om  = 0.05 + 0.93 / (1.0 + exp(-(double)clampf(raw_bs[4+g], -8.0f, 8.0f)));
        double ph  = (double)PI_F * tanh((double)raw_bs[6+g]);

        int u0 = g << 1, u1 = u0 + 1;
        int us = (h_norms[u0] >= h_norms[u1]) ? u0 : u1;
        int uw = (us == u0) ? u1 : u0;
        us_list[g] = us;

        double hus0r = hu_r[2*us], hus0i = hu_i[2*us], hus1r = hu_r[2*us+1], hus1i = hu_i[2*us+1];
        double huw0r = hu_r[2*uw], huw0i = hu_i[2*uw], huw1r = hu_r[2*uw+1], huw1i = hu_i[2*uw+1];
        double ipr = hus0r*huw0r + hus0i*huw0i + hus1r*huw1r + hus1i*huw1i;
        double ipi = hus0r*huw0i - hus0i*huw0r + hus1r*huw1i - hus1i*huw1r;
        double ipa = sqrt(ipr*ipr + ipi*ipi);
        double alr = ipa > 1e-12 ? ipr / ipa : 1.0;
        double ali = ipa > 1e-12 ? -ipi / ipa : 0.0;
        double cpr = cos(ph), cpi = sin(ph);
        double cwr = (1.0 - om) * (cpr*alr - cpi*ali);
        double cwi = (1.0 - om) * (cpr*ali + cpi*alr);

        double v0r = om*hus0r + cwr*huw0r - cwi*huw0i;
        double v0i = om*hus0i + cwr*huw0i + cwi*huw0r;
        double v1r = om*hus1r + cwr*huw1r - cwi*huw1i;
        double v1i = om*hus1i + cwr*huw1i + cwi*huw1r;

        int o0 = (1 - g) << 1, o1 = o0 + 1;
        double h00r = he_r[2*o0], h00i = he_i[2*o0], h01r = he_r[2*o0+1], h01i = he_i[2*o0+1];
        double h10r = he_r[2*o1], h10i = he_i[2*o1], h11r = he_r[2*o1+1], h11i = he_i[2*o1+1];
        double a = 1.0 + mu0*(h00r*h00r + h00i*h00i) + mu1*(h10r*h10r + h10i*h10i);
        double d = 1.0 + mu0*(h01r*h01r + h01i*h01i) + mu1*(h11r*h11r + h11i*h11i);
        double br = mu0*(h00r*h01r + h00i*h01i) + mu1*(h10r*h11r + h10i*h11i);
        double bi = mu0*(h00i*h01r - h00r*h01i) + mu1*(h10i*h11r - h10r*h11i);

        double det = a*d - (br*br + bi*bi);
        double inv_det = 1.0 / (det > 1e-30 ? det : 1e-30);
        double w0r = (d*v0r - (br*v1r - bi*v1i)) * inv_det;
        double w0i = (d*v0i - (br*v1i + bi*v1r)) * inv_det;
        double w1r = (-(br*v0r + bi*v0i) + a*v1r) * inv_det;
        double w1i = (-(br*v0i - bi*v0r) + a*v1i) * inv_det;
        double wn = sqrt(w0r*w0r + w0i*w0i + w1r*w1r + w1i*w1i);
        double sc = sqrt(p_alloc[g]) / (wn > 1e-12 ? wn : 1e-12);
        W_out_re[2*g]   = w0r * sc; W_out_im[2*g]   = w0i * sc;
        W_out_re[2*g+1] = w1r * sc; W_out_im[2*g+1] = w1i * sc;
    }

    /* Two-sided [alpha_min,g, alpha_max,g] QoS projection */
    double gains[4][2];
    for (int u = 0; u < 4; ++u) {
        for (int g = 0; g < 2; ++g) {
            double ir = he_r[2*u]*W_out_re[2*g] + he_i[2*u]*W_out_im[2*g]
                      + he_r[2*u+1]*W_out_re[2*g+1] + he_i[2*u+1]*W_out_im[2*g+1];
            double ii = he_r[2*u]*W_out_im[2*g] - he_i[2*u]*W_out_re[2*g]
                      + he_r[2*u+1]*W_out_im[2*g+1] - he_i[2*u+1]*W_out_re[2*g+1];
            gains[u][g] = ir*ir + ii*ii;
        }
    }
    for (int g = 0; g < 2; ++g) {
        int u0 = g << 1, u1 = u0 + 1, og = 1 - g;
        double g0 = gains[u0][g] > 1e-30 ? gains[u0][g] : 1e-30, i0 = gains[u0][og];
        double g1 = gains[u1][g] > 1e-30 ? gains[u1][g] : 1e-30, i1 = gains[u1][og];
        double r0 = 1.0 + (i0 + sigma2) / g0, r1 = 1.0 + (i1 + sigma2) / g1;
        double req_w = gam_fac * (r0 > r1 ? r0 : r1);
        double gs = (us_list[g] == u0) ? g0 : g1;
        double is_i = (us_list[g] == u0) ? i0 : i1;
        double a_max_raw = (gs - gam_min * (is_i + sigma2)) / gs;
        double a_lo = 1.015 * req_w; if (a_lo < 0.50) a_lo = 0.50; if (a_lo > 0.98) a_lo = 0.98;
        double a_hi = 0.985 * a_max_raw; if (a_hi > 0.98) a_hi = 0.98;
        double aw_raw = 0.50 + 0.48 * aw_sigs[g];
        double aw = (a_lo <= a_hi) ? (aw_raw < a_lo ? a_lo : (aw_raw > a_hi ? a_hi : aw_raw)) : aw_raw;
        alphas_out[2*g] = 1.0 - aw;
        alphas_out[2*g+1] = aw;
    }
}
