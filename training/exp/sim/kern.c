// Lexicon-decoding kernels (compiled by common.py with gcc -O3 -shared).
#include <stdlib.h>
#include <string.h>
#include <math.h>

// span[(j*E+e)*(K+1)+k] = weighted edit cost of entry e against stream[j:j+k] (k=1..K), INF if j+k>L.
// sub[a*NV+b]: cost of true a observed as b (a==b is the match cost); del[a]; ins[b].
void span_costs(const int *stream, int L, const int *ent, const int *off, const int *len, int E, int K, int NV,
                const float *sub, const float *del, const float *ins, float *span)
{
    const float INF = 1e30f;
    float D[64][40];
    for (int j = 0; j < L; j++) {
        int Kj = (L - j < K) ? (L - j) : K;
        for (int e = 0; e < E; e++) {
            int n = len[e];
            const int *w = ent + off[e];
            D[0][0] = 0;
            for (int c = 1; c <= Kj; c++) D[0][c] = D[0][c - 1] + ins[stream[j + c - 1]];
            for (int r = 1; r <= n; r++) {
                int a = w[r - 1];
                D[r][0] = D[r - 1][0] + del[a];
                for (int c = 1; c <= Kj; c++) {
                    int b = stream[j + c - 1];
                    float x = D[r - 1][c - 1] + sub[a * NV + b];
                    float y = D[r - 1][c] + del[a];
                    float z = D[r][c - 1] + ins[b];
                    if (y < x) x = y;
                    if (z < x) x = z;
                    D[r][c] = x;
                }
            }
            float *o = span + ((size_t)j * E + e) * (K + 1);
            o[0] = INF;
            for (int k = 1; k <= K; k++) o[k] = (k <= Kj) ? D[n][k] : INF;
        }
    }
}

// Beam search over segmentations. Hypotheses at stream position i live in slots [i*B, (i+1)*B).
// lm==NULL -> unigram NLL vector uni[word]; else lm[(prev)*V + word] with prev==V meaning BOS.
// Outputs hyp_score/hyp_ent/hyp_pj/hyp_pb for backtracking; hyp_n[i] = number of hyps at i.
void beam(int L, int E, int V, int K, int B, const float *span, const int *ent2word, const float *lm, const float *uni,
          float lmw, float wip, const float *bcost,
          float *hs, int *he, int *hpj, int *hpb, int *hn)
{
    for (int i = 0; i <= L; i++) hn[i] = 0;
    hs[0] = 0; he[0] = -1; hpj[0] = -1; hpb[0] = -1; hn[0] = 1;
    for (int i = 1; i <= L; i++) {
        float *S = hs + (size_t)i * B;
        int *Ee = he + (size_t)i * B, *PJ = hpj + (size_t)i * B, *PB = hpb + (size_t)i * B;
        int n = 0; float worst = 1e30f; int wi = -1;
        float bc = (i < L) ? bcost[i] : 0.f;
        int kmax = (i < K) ? i : K;
        for (int k = 1; k <= kmax; k++) {
            int j = i - k;
            for (int h = 0; h < hn[j]; h++) {
                float base = hs[(size_t)j * B + h] + wip + bc;
                int pe = he[(size_t)j * B + h];
                int pw = (pe < 0) ? V : ent2word[pe];
                const float *lrow = lm ? lm + (size_t)pw * V : NULL;
                const float *sp = span + (size_t)j * E * (K + 1) + k;
                for (int e = 0; e < E; e++) {
                    float sc = sp[(size_t)e * (K + 1)];
                    if (sc > 1e29f) continue;
                    int w = ent2word[e];
                    float s = base + sc + lmw * (lrow ? lrow[w] : uni[w]);
                    if (n < B) {
                        S[n] = s; Ee[n] = e; PJ[n] = j; PB[n] = h; n++;
                        if (n == B) { worst = -1e30f; for (int q = 0; q < B; q++) if (S[q] > worst) { worst = S[q]; wi = q; } }
                    } else if (s < worst) {
                        S[wi] = s; Ee[wi] = e; PJ[wi] = j; PB[wi] = h;
                        worst = -1e30f; for (int q = 0; q < B; q++) if (S[q] > worst) { worst = S[q]; wi = q; }
                    }
                }
            }
        }
        hn[i] = n;
    }
}
