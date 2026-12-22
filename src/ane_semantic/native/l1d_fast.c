/* Native C99 fastpath for FNV-1a hashing, 64-bit SimHash, BM25, and Top-K selection.
 * Caller validates contiguous array bounds.
 */
#include <stddef.h>
#include <stdint.h>

#pragma STDC FP_CONTRACT OFF

uint64_t fnv1a_hash64(const uint8_t *data, size_t len) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < len; ++i)
        h = (h ^ data[i]) * UINT64_C(1099511628211);
    return h;
}

uint64_t simhash64_tokens(const uint64_t *token_hashes, size_t n) {
    size_t votes[64] = {0};
    uint64_t result = 0;
    for (size_t i = 0; i < n; ++i)
        for (unsigned j = 0; j < 64; ++j)
            votes[j] += (token_hashes[i] >> j) & 1;
    for (unsigned j = 0; j < 64; ++j)
        result |= (uint64_t)(votes[j] > n / 2) << j;
    return result;
}

int32_t popcount64_xor(uint64_t a, uint64_t b) {
    return __builtin_popcountll(a ^ b);
}

void bm25_accumulate(const int32_t *doc_ids, const float *tfs, int32_t count,
                     float idf, const float *doc_lens, float avgdl, float k1,
                     float b, float *scores) {
    if (avgdl <= 0.0f) return;
    for (int32_t i = 0; i < count; ++i) {
        int32_t d = doc_ids[i];
        float norm = k1 * (1.0f - b + b * doc_lens[d] / avgdl);
        scores[d] += idf * tfs[i] * (k1 + 1.0f) / (tfs[i] + norm);
    }
}

static int worse(float a, int32_t i, float b, int32_t j) {
    return a < b || (a == b && i > j);
}

static void sift(int32_t *ids, float *values, int32_t n,
                 int32_t id, float score) {
    int32_t i = 0;
    while (i < n / 2) {
        int32_t j = 2 * i + 1;
        if (j + 1 < n && worse(values[j + 1], ids[j + 1], values[j], ids[j]))
            ++j;
        if (!worse(values[j], ids[j], score, id)) break;
        values[i] = values[j];
        ids[i] = ids[j];
        i = j;
    }
    values[i] = score;
    ids[i] = id;
}

int32_t topk_indices(const float *scores, int32_t n_docs, int32_t k,
                     int32_t *out_ids, float *out_scores) {
    if (k <= 0 || n_docs <= 0) return 0;
    if (k > n_docs) k = n_docs;
    for (int32_t i = 0; i < k; ++i) {
        int32_t j = i;
        while (j > 0) {
            int32_t p = (j - 1) / 2;
            if (!worse(scores[i], i, out_scores[p], out_ids[p])) break;
            out_ids[j] = out_ids[p];
            out_scores[j] = out_scores[p];
            j = p;
        }
        out_ids[j] = i;
        out_scores[j] = scores[i];
    }
    for (int32_t i = k; i < n_docs; ++i)
        if (scores[i] > out_scores[0])
            sift(out_ids, out_scores, k, i, scores[i]);
    for (int32_t i = k - 1; i > 0; --i) {
        float score = out_scores[0];
        int32_t id = out_ids[0];
        sift(out_ids, out_scores, i, out_ids[i], out_scores[i]);
        out_scores[i] = score;
        out_ids[i] = id;
    }
    return k;
}
