// MSA Pairformer's input: an A3M read, filtered and subsampled to the model's depth, tokenised. Host C++, no CUDA.
//
// The reference (MSA_Pairformer.dataset.MSA) removes insertions (lowercase, '.', '*'), keeps the query first, then
// subsamples with hhfilter -id 90 -diff N -cov 70 -qid 30 -qsc -20 and greedily to N by the mean Hamming distance
// to the rows already chosen. Here filterRows adapts msa-tools' coverage and query identity filter
// (github.com/sokrypton/msa-tools) with inclusive thresholds, and greedyRows runs the exact mean-Hamming greedy
// selection on the host via Minoux lazy lower-bound evaluation.
#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#ifndef LF_MSAP_AVX2
#define LF_MSAP_AVX2 1
#endif

#if LF_MSAP_AVX2 && defined(__x86_64__) && !defined(__CUDA_ARCH__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define LF_MSAP_HAVE_AVX2 1
#else
#define LF_MSAP_HAVE_AVX2 0
#endif

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDA_ARCH__)
#define LF_MSAP_HOST_O3 __attribute__((optimize("O3")))
#else
#define LF_MSAP_HOST_O3
#endif

struct Alignment {
  std::vector<std::string> rows;      // insertions removed, every row the query's length
  std::vector<int> chainBreaks;       // the residue each chain after the first starts at (an A3M's '#' header)
};

namespace msap_detail {

inline constexpr std::array<uint8_t, 256> makeTokLut() {
  std::array<uint8_t, 256> lut{};
  for (size_t i = 0; i < 256; ++i) lut[i] = 20;  // default: 'X'
  const char alphabet[27] = "ARNDCEQGHILKMFPSTWYVXBZUO-";
  for (uint8_t tok = 0; tok < 26; ++tok) {
    lut[(unsigned char)alphabet[tok]] = tok;
  }
  return lut;
}

inline constexpr std::array<uint8_t, 256> kTokLut = makeTokLut();

struct GreedyNode {
  uint64_t score;
  int32_t idx;
  int32_t ver;
};
static_assert(sizeof(GreedyNode) == 16, "GreedyNode must remain 16 bytes (4 per 64B cache line)");

struct DupSlot {
  uint64_t hash;
  int32_t head;
  int32_t tail;
};

// 4-aligned 4-ary min-heap storing packed 64-bit keys ((score << 32) | (uint32_t)idx) in SoA form.
// Slots 0..2 are unused padding so root sits at index 3 and every sibling quartet sits at indices
// (p - 2) * 4 .. +3 (32B aligned when base is 32B aligned), enabling branchless 4-way tournaments.
struct PackedMinHeap {
  std::vector<uint64_t> keys;
  std::vector<int32_t> vers;
  size_t end = 3;

  inline void init(size_t cap) {
    keys.clear();
    vers.clear();
    keys.reserve(cap + 3);
    vers.reserve(cap + 3);
    keys.resize(3, 0);
    vers.resize(3, 0);
    end = 3;
  }

  inline void pushRaw(uint64_t key, int32_t ver) {
    keys.push_back(key);
    vers.push_back(ver);
    end = keys.size();
  }

  LF_MSAP_HOST_O3 inline bool siftDownAt(size_t p) {
    const uint64_t curKey = keys[p];
    const int32_t curVer = vers[p];
    const size_t start = p;
    const size_t hEnd = end;
    for (;;) {
      const size_t c0 = (p - 2) << 2;
      if (c0 >= hEnd) break;
      size_t best;
      uint64_t bestKey;
      if (c0 + 4 <= hEnd) {
        const uint64_t k0 = keys[c0 + 0];
        const uint64_t k1 = keys[c0 + 1];
        const uint64_t k2 = keys[c0 + 2];
        const uint64_t k3 = keys[c0 + 3];
        const size_t b01 = (k1 < k0) ? (c0 + 1) : (c0 + 0);
        const uint64_t m01 = (k1 < k0) ? k1 : k0;
        const size_t b23 = (k3 < k2) ? (c0 + 3) : (c0 + 2);
        const uint64_t m23 = (k3 < k2) ? k3 : k2;
        best = (m23 < m01) ? b23 : b01;
        bestKey = (m23 < m01) ? m23 : m01;
      } else {
        best = c0;
        bestKey = keys[c0];
        for (size_t c = c0 + 1; c < hEnd; ++c) {
          if (keys[c] < bestKey) {
            bestKey = keys[c];
            best = c;
          }
        }
      }
      if (curKey <= bestKey) break;
      keys[p] = bestKey;
      vers[p] = vers[best];
      p = best;
    }
    if (p != start) {
      keys[p] = curKey;
      vers[p] = curVer;
      return true;
    }
    return false;
  }

  LF_MSAP_HOST_O3 inline void build() {
    if (end <= 4) return;
    for (size_t p = ((end - 1) >> 2) + 2; p >= 3; --p) {
      siftDownAt(p);
    }
  }

  LF_MSAP_HOST_O3 inline void popRoot() {
    if (end <= 4) {
      end = 3;
      return;
    }
    --end;
    keys[3] = keys[end];
    vers[3] = vers[end];
    siftDownAt(3);
  }
};

// Wide-key 4-ary min-heap fallback used only when (uint64_t)(depth - 1) * L > UINT32_MAX.
struct WideMinHeap {
  std::vector<GreedyNode> nodes;

  static inline bool better(const GreedyNode& a, const GreedyNode& b) {
    return a.score < b.score || (a.score == b.score && a.idx < b.idx);
  }

  LF_MSAP_HOST_O3 inline bool siftDownAt(size_t p) {
    const size_t n = nodes.size();
    const GreedyNode cur = nodes[p];
    const size_t start = p;
    for (;;) {
      const size_t c0 = (p << 2) + 1;
      if (c0 >= n) break;
      size_t best = c0;
      const size_t cEnd = std::min(c0 + 4, n);
      for (size_t c = c0 + 1; c < cEnd; ++c) {
        if (better(nodes[c], nodes[best])) best = c;
      }
      if (!better(nodes[best], cur)) break;
      nodes[p] = nodes[best];
      p = best;
    }
    if (p != start) {
      nodes[p] = cur;
      return true;
    }
    return false;
  }

  LF_MSAP_HOST_O3 inline void build() {
    const size_t n = nodes.size();
    if (n <= 1) return;
    for (size_t i = (n - 2) >> 2; ; --i) {
      siftDownAt(i);
      if (i == 0) break;
    }
  }

  LF_MSAP_HOST_O3 inline void popRoot() {
    if (nodes.size() <= 1) {
      nodes.clear();
      return;
    }
    nodes[0] = nodes.back();
    nodes.pop_back();
    siftDownAt(0);
  }
};

LF_MSAP_HOST_O3 inline uint64_t hashTokens(const uint8_t* p, int L) {
  uint64_t h = 0xcbf29ce484222325ULL ^ (uint64_t)(uint32_t)L;
  int i = 0;
  for (; i + 8 <= L; i += 8) {
    uint64_t w = 0;
    std::memcpy(&w, p + i, 8);
    h ^= w;
    h *= 0x9e3779b97f4a7c15ULL;
    h ^= h >> 32;
  }
  for (; i < L; ++i) {
    h ^= p[i];
    h *= 0x100000001b3ULL;
  }
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return h;
}

// Returns true iff row k is a token-exact duplicate of an earlier candidate (appended to its ascending nextDup chain).
LF_MSAP_HOST_O3 inline bool insertDupClass(std::vector<DupSlot>& dupTable,
                                           size_t hashMask,
                                           std::vector<int32_t>& nextDup,
                                           const uint8_t* tokBase,
                                           size_t stride,
                                           const uint8_t* rowTok,
                                           int L,
                                           int k) {
  const uint64_t h = hashTokens(rowTok, L);
  size_t slot = (size_t)h & hashMask;
  for (;;) {
    DupSlot& e = dupTable[slot];
    if (e.head == -1) {
      e.hash = h;
      e.head = k;
      e.tail = k;
      return false;
    }
    if (e.hash == h && std::memcmp(tokBase + (size_t)e.head * stride, rowTok, (size_t)L) == 0) {
      nextDup[(size_t)e.tail] = k;
      e.tail = k;
      return true;
    }
    slot = (slot + 1) & hashMask;
  }
}

LF_MSAP_HOST_O3 inline void tokenizeRowScalar(const char* src, uint8_t* dst, int L) {
  for (int i = 0; i < L; ++i) {
    dst[i] = kTokLut[(unsigned char)src[i]];
  }
}

LF_MSAP_HOST_O3 inline uint64_t tokenizeAndMatchScalar(const char* src, const uint8_t* qTok, uint8_t* dst, int L) {
  uint64_t matches = 0;
  for (int i = 0; i < L; ++i) {
    const uint8_t t = kTokLut[(unsigned char)src[i]];
    dst[i] = t;
    matches += (uint64_t)(t == qTok[i]);
  }
  return matches;
}

template <class ProfileT>
LF_MSAP_HOST_O3 inline uint64_t profileScore(const ProfileT* c, const uint8_t* row, int L) {
  uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  int i = 0;
  for (; i + 8 <= L; i += 8, c += 8 * 26) {
    s0 += (uint64_t)c[0 * 26 + row[i + 0]] + (uint64_t)c[4 * 26 + row[i + 4]];
    s1 += (uint64_t)c[1 * 26 + row[i + 1]] + (uint64_t)c[5 * 26 + row[i + 5]];
    s2 += (uint64_t)c[2 * 26 + row[i + 2]] + (uint64_t)c[6 * 26 + row[i + 6]];
    s3 += (uint64_t)c[3 * 26 + row[i + 3]] + (uint64_t)c[7 * 26 + row[i + 7]];
  }
  uint64_t sum = s0 + s1 + s2 + s3;
  for (; i < L; ++i, c += 26) {
    sum += (uint64_t)c[row[i]];
  }
  return sum;
}

#if LF_MSAP_HAVE_AVX2
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2")
#define LF_MSAP_AVX2_FN __attribute__((target("avx2"), optimize("O3"), noinline))
#define LF_MSAP_AVX2_INLINE __attribute__((target("avx2"), optimize("O3"), always_inline)) inline
#else
#define LF_MSAP_AVX2_FN __attribute__((target("avx2"), noinline))
#define LF_MSAP_AVX2_INLINE __attribute__((target("avx2"), always_inline)) inline
#endif

LF_MSAP_AVX2_INLINE uint64_t hsumSadAvx2(__m256i acc, __m256i vZero) {
  const __m256i sad = _mm256_sad_epu8(acc, vZero);
  const __m128i lo128 = _mm256_castsi256_si128(sad);
  const __m128i hi128 = _mm256_extracti128_si256(sad, 1);
  const __m128i sum128 = _mm_add_epi64(lo128, hi128);
  return (uint64_t)_mm_cvtsi128_si64(sum128) + (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(sum128, 8));
}

LF_MSAP_AVX2_INLINE __m256i tokenizeVecAvx2(__m256i vc, __m256i vA, __m256i v25, __m256i v20,
                                            __m256i vDash, __m256i v0F, __m256i vZero,
                                            __m256i lutLo, __m256i lutHi) {
  const __m256i u = _mm256_sub_epi8(vc, vA);
  const __m256i idx = _mm256_and_si256(u, v0F);
  const __m256i tokAz = _mm256_blendv_epi8(_mm256_shuffle_epi8(lutLo, idx),
                                           _mm256_shuffle_epi8(lutHi, idx),
                                           _mm256_slli_epi16(u, 3));
  const __m256i inAz = _mm256_cmpeq_epi8(_mm256_subs_epu8(u, v25), vZero);
  const __m256i tokX = _mm256_blendv_epi8(v20, tokAz, inAz);
  return _mm256_blendv_epi8(tokX, v25, _mm256_cmpeq_epi8(vc, vDash));
}

LF_MSAP_AVX2_INLINE void tokenizeRowAvx2Impl(const char* src, uint8_t* dst, int L,
                                             __m256i vA, __m256i v25, __m256i v20, __m256i vDash,
                                             __m256i v0F, __m256i vZero, __m256i lutLo, __m256i lutHi) {
  int i = 0;
  for (; i + 32 <= L; i += 32) {
    const __m256i vc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m256i tk = tokenizeVecAvx2(vc, vA, v25, v20, vDash, v0F, vZero, lutLo, lutHi);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), tk);
  }
  for (; i < L; ++i) dst[i] = kTokLut[(unsigned char)src[i]];
}

LF_MSAP_AVX2_INLINE uint64_t tokenizeAndMatchAvx2Impl(const char* src, const uint8_t* qTok, uint8_t* dst, int L,
                                                      __m256i vA, __m256i v25, __m256i v20, __m256i vDash,
                                                      __m256i v0F, __m256i vZero, __m256i lutLo, __m256i lutHi) {
  uint64_t total = 0;
  int i = 0;
  while (i + 32 <= L) {
    __m256i acc = vZero;
    const int blockEnd = std::min(L, i + 255 * 32);
    for (; i + 32 <= blockEnd; i += 32) {
      const __m256i vc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
      const __m256i tk = tokenizeVecAvx2(vc, vA, v25, v20, vDash, v0F, vZero, lutLo, lutHi);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), tk);
      acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(tk, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qTok + i))));
    }
    total += hsumSadAvx2(acc, vZero);
  }
  for (; i < L; ++i) {
    const uint8_t t = kTokLut[(unsigned char)src[i]];
    dst[i] = t;
    total += (uint64_t)(t == qTok[i]);
  }
  return total;
}

LF_MSAP_AVX2_FN inline uint64_t tokenizeAndMatchAvx2(const char* src, const uint8_t* qTok, uint8_t* dst, int L) {
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i v25 = _mm256_set1_epi8(25);
  const __m256i v20 = _mm256_set1_epi8(20);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i v0F = _mm256_set1_epi8(0x0F);
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i lutLo = _mm256_setr_epi8(
      0, 21, 4, 3, 5, 13, 7, 8, 9, 20, 11, 10, 12, 2, 24, 14,
      0, 21, 4, 3, 5, 13, 7, 8, 9, 20, 11, 10, 12, 2, 24, 14);
  const __m256i lutHi = _mm256_setr_epi8(
      6, 1, 15, 16, 23, 19, 17, 20, 18, 22, 20, 20, 20, 20, 20, 20,
      6, 1, 15, 16, 23, 19, 17, 20, 18, 22, 20, 20, 20, 20, 20, 20);
  return tokenizeAndMatchAvx2Impl(src, qTok, dst, L, vA, v25, v20, vDash, v0F, vZero, lutLo, lutHi);
}

LF_MSAP_AVX2_INLINE uint64_t match1PaddedAvx2(const uint8_t* a, const uint8_t* b, size_t stride, __m256i vZero) {
  uint64_t total = 0;
  size_t i = 0;
  while (i < stride) {
    __m256i acc = vZero;
    const size_t end = std::min(stride, i + (size_t)255 * 32);
    for (; i < end; i += 32) {
      acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))));
    }
    total += hsumSadAvx2(acc, vZero);
  }
  return total;
}

LF_MSAP_AVX2_INLINE void match4CandsAvx2(const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                                         const uint8_t* sel, size_t stride, __m256i vZero,
                                         uint64_t& m0, uint64_t& m1, uint64_t& m2, uint64_t& m3) {
  m0 = m1 = m2 = m3 = 0;
  size_t i = 0;
  while (i < stride) {
    __m256i a0 = vZero, a1 = vZero, a2 = vZero, a3 = vZero;
    const size_t end = std::min(stride, i + (size_t)255 * 32);
    for (; i < end; i += 32) {
      const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sel + i));
      a0 = _mm256_sub_epi8(a0, _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + i)), vs));
      a1 = _mm256_sub_epi8(a1, _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + i)), vs));
      a2 = _mm256_sub_epi8(a2, _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + i)), vs));
      a3 = _mm256_sub_epi8(a3, _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + i)), vs));
    }
    m0 += hsumSadAvx2(a0, vZero);
    m1 += hsumSadAvx2(a1, vZero);
    m2 += hsumSadAvx2(a2, vZero);
    m3 += hsumSadAvx2(a3, vZero);
  }
}

LF_MSAP_AVX2_INLINE uint64_t matchDeltaPaddedAvx2(const uint8_t* row, const uint8_t* selBase,
                                                  int delta, size_t stride, __m256i vZero) {
  uint64_t total = 0;
  int s = 0;
  for (; s + 4 <= delta; s += 4) {
    const uint8_t* p0 = selBase + (size_t)(s + 0) * stride;
    const uint8_t* p1 = selBase + (size_t)(s + 1) * stride;
    const uint8_t* p2 = selBase + (size_t)(s + 2) * stride;
    const uint8_t* p3 = selBase + (size_t)(s + 3) * stride;
    size_t i = 0;
    while (i < stride) {
      __m256i acc = vZero;
      const size_t end = std::min(stride, i + (size_t)60 * 32);
      for (; i < end; i += 32) {
        const __m256i vr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i));
        acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(vr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i))));
        acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(vr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i))));
        acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(vr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i))));
        acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(vr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i))));
      }
      total += hsumSadAvx2(acc, vZero);
    }
  }
  if (s + 2 <= delta) {
    const uint8_t* p0 = selBase + (size_t)(s + 0) * stride;
    const uint8_t* p1 = selBase + (size_t)(s + 1) * stride;
    size_t i = 0;
    while (i < stride) {
      __m256i acc = vZero;
      const size_t end = std::min(stride, i + (size_t)120 * 32);
      for (; i < end; i += 32) {
        const __m256i vr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i));
        acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(vr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i))));
        acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(vr, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i))));
      }
      total += hsumSadAvx2(acc, vZero);
    }
    s += 2;
  }
  if (s < delta) {
    total += match1PaddedAvx2(row, selBase + (size_t)s * stride, stride, vZero);
  }
  return total;
}

// Whole-function AVX2 packed-key core (eliminates per-call vzeroupper/call overhead):
// - 32B-padded rows: tok pads [L..stride) with 0xFF and selTok pads [L..stride) with 0xFE (valid tokens are 0..25),
//   so padded lanes never match (0xFF != 0xFE) and all AVX2 match loops run tail-free.
// - Short linear AVX2 warmup (up to min(128, depth / 4) steps) builds tight exact bounds before heapifying.
// - 4-aligned SoA branchless 4-ary min-heap + hybrid AVX2 delta-match (delta <= 16) / L1 column profile C_t.
template <class ProfileT>
LF_MSAP_AVX2_FN inline std::vector<int> greedyRowsPackedAvx2(const std::vector<std::string>& rows,
                                                             const std::vector<int>& from,
                                                             int depth,
                                                             int L) {
  const int n = (int)from.size();
  const size_t stride = (size_t)((L + 31) & ~31);
  std::vector<uint8_t> tok((size_t)n * stride, 0xFF);
  std::vector<uint8_t> selTok((size_t)depth * stride, 0xFE);
  std::vector<ProfileT> profile((size_t)L * 26, ProfileT(0));

  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i v25 = _mm256_set1_epi8(25);
  const __m256i v20 = _mm256_set1_epi8(20);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i v0F = _mm256_set1_epi8(0x0F);
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i lutLo = _mm256_setr_epi8(
      0, 21, 4, 3, 5, 13, 7, 8, 9, 20, 11, 10, 12, 2, 24, 14,
      0, 21, 4, 3, 5, 13, 7, 8, 9, 20, 11, 10, 12, 2, 24, 14);
  const __m256i lutHi = _mm256_setr_epi8(
      6, 1, 15, 16, 23, 19, 17, 20, 18, 22, 20, 20, 20, 20, 20, 20,
      6, 1, 15, 16, 23, 19, 17, 20, 18, 22, 20, 20, 20, 20, 20, 20);

  uint8_t* qTok = tok.data();
  tokenizeRowAvx2Impl(rows[from[0]].data(), qTok, L, vA, v25, v20, vDash, v0F, vZero, lutLo, lutHi);
  std::memcpy(selTok.data(), qTok, (size_t)L);
  for (int i = 0; i < L; ++i) {
    profile[(size_t)i * 26 + qTok[i]] = ProfileT(1);
  }

  size_t hashCap = 1;
  while (hashCap < (size_t)n * 2) hashCap <<= 1;
  const size_t hashMask = hashCap - 1;
  std::vector<DupSlot> dupTable(hashCap, {0ULL, -1, -1});
  std::vector<int32_t> nextDup((size_t)n, -1);

  PackedMinHeap heap;
  heap.init((size_t)(n - 1));

  for (int k = 1; k < n; ++k) {
    uint8_t* dst = tok.data() + (size_t)k * stride;
    const uint64_t m1 = tokenizeAndMatchAvx2Impl(
        rows[from[(size_t)k]].data(), qTok, dst, L, vA, v25, v20, vDash, v0F, vZero, lutLo, lutHi);
    if (!insertDupClass(dupTable, hashMask, nextDup, tok.data(), stride, dst, L, k)) {
      heap.pushRaw((m1 << 32) | (uint32_t)k, 1);
    }
  }

  std::vector<int> picks((size_t)depth, 0);
  const size_t uniqueCount = heap.end - 3;
  const int warmupSteps = (uniqueCount > 64) ? std::min(128, depth / 4) : 0;
  const int wEnd = std::min(depth, warmupSteps + 1);
  int t = 1;

  // Phase 1: Linear AVX2 warmup for t = 1 .. wEnd - 1 (sequential 4-row batched scans eliminate early heap churn).
  if (wEnd > 1) {
    uint64_t* keys = heap.keys.data();
    for (; t < wEnd; ++t) {
      size_t bestPos = 3;
      uint64_t bestKey = ~0ULL;
      const size_t hEnd = heap.end;
      if (t == 1) {
        bestKey = keys[3];
        for (size_t u = 4; u < hEnd; ++u) {
          if (keys[u] < bestKey) {
            bestKey = keys[u];
            bestPos = u;
          }
        }
      } else {
        const uint8_t* prevSel = selTok.data() + (size_t)(t - 1) * stride;
        size_t u = 3;
        for (; u + 4 <= hEnd; u += 4) {
          const uint64_t ku0 = keys[u + 0];
          const uint64_t ku1 = keys[u + 1];
          const uint64_t ku2 = keys[u + 2];
          const uint64_t ku3 = keys[u + 3];
          uint64_t m0, m1, m2, m3;
          match4CandsAvx2(tok.data() + (size_t)(uint32_t)ku0 * stride,
                          tok.data() + (size_t)(uint32_t)ku1 * stride,
                          tok.data() + (size_t)(uint32_t)ku2 * stride,
                          tok.data() + (size_t)(uint32_t)ku3 * stride,
                          prevSel, stride, vZero, m0, m1, m2, m3);
          const uint64_t n0 = ku0 + (m0 << 32);
          const uint64_t n1 = ku1 + (m1 << 32);
          const uint64_t n2 = ku2 + (m2 << 32);
          const uint64_t n3 = ku3 + (m3 << 32);
          keys[u + 0] = n0;
          keys[u + 1] = n1;
          keys[u + 2] = n2;
          keys[u + 3] = n3;
          if (n0 < bestKey) { bestKey = n0; bestPos = u + 0; }
          if (n1 < bestKey) { bestKey = n1; bestPos = u + 1; }
          if (n2 < bestKey) { bestKey = n2; bestPos = u + 2; }
          if (n3 < bestKey) { bestKey = n3; bestPos = u + 3; }
        }
        for (; u < hEnd; ++u) {
          const uint64_t ku = keys[u];
          const uint64_t add = match1PaddedAvx2(tok.data() + (size_t)(uint32_t)ku * stride, prevSel, stride, vZero);
          const uint64_t nk = ku + (add << 32);
          keys[u] = nk;
          if (nk < bestKey) {
            bestKey = nk;
            bestPos = u;
          }
        }
      }

      const int32_t picked = (int32_t)(uint32_t)bestKey;
      const uint64_t pickedScore = bestKey >> 32;
      picks[(size_t)t] = picked;
      if (t + 1 < depth) {
        const uint8_t* pickedRow = tok.data() + (size_t)picked * stride;
        std::memcpy(selTok.data() + (size_t)t * stride, pickedRow, (size_t)L);
        ProfileT* c = profile.data();
        for (int i = 0; i < L; ++i, c += 26) {
          c[pickedRow[i]] = ProfileT(c[pickedRow[i]] + 1);
        }
        const int32_t dup = nextDup[(size_t)picked];
        if (dup != -1) {
          // Score remains M_t[dup] = pickedScore; next step (warmup or heap) adds matches(dup, picked) = L.
          keys[bestPos] = (pickedScore << 32) | (uint32_t)dup;
        } else {
          --heap.end;
          keys[bestPos] = keys[heap.end];
        }
      }
    }
    // Every remaining entry in keys[3..heap.end) holds exact score M_{t-1}.
    std::fill(heap.vers.begin() + 3, heap.vers.begin() + (ptrdiff_t)heap.end, t - 1);
  }

  // Phase 2: Minoux lazy lower-bound 4-ary min-heap for t .. depth - 1.
  if (t < depth) {
    heap.build();
  }
  constexpr int kAvx2DeltaThresh = 16;
  for (; t < depth; ++t) {
    for (;;) {
      const int32_t v = heap.vers[3];
      if (v == t) break;
      const uint64_t rootKey = heap.keys[3];
      const int32_t k = (int32_t)(uint32_t)rootKey;
      const int32_t delta = t - v;
      const uint8_t* row = tok.data() + (size_t)k * stride;
      uint64_t newScore;
      if (delta <= kAvx2DeltaThresh) {
        newScore = (rootKey >> 32) + matchDeltaPaddedAvx2(row, selTok.data() + (size_t)v * stride, delta, stride, vZero);
      } else {
        newScore = profileScore<ProfileT>(profile.data(), row, L);
      }
      heap.keys[3] = (newScore << 32) | (uint32_t)k;
      heap.vers[3] = t;
      if (!heap.siftDownAt(3)) break;
    }

    const uint64_t rootKey = heap.keys[3];
    const int32_t picked = (int32_t)(uint32_t)rootKey;
    const uint64_t pickedScore = rootKey >> 32;
    picks[(size_t)t] = picked;

    if (t + 1 < depth) {
      const uint8_t* pickedRow = tok.data() + (size_t)picked * stride;
      std::memcpy(selTok.data() + (size_t)t * stride, pickedRow, (size_t)L);
      ProfileT* c = profile.data();
      for (int i = 0; i < L; ++i, c += 26) {
        c[pickedRow[i]] = ProfileT(c[pickedRow[i]] + 1);
      }
      const int32_t dup = nextDup[(size_t)picked];
      if (dup != -1) {
        heap.keys[3] = ((pickedScore + (uint64_t)L) << 32) | (uint32_t)dup;
        heap.vers[3] = t + 1;
        heap.siftDownAt(3);
      } else {
        heap.popRoot();
      }
    }
  }

  std::sort(picks.begin(), picks.end());
  std::vector<int> out;
  out.reserve((size_t)depth);
  for (int k : picks) out.push_back(from[(size_t)k]);
  return out;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#undef LF_MSAP_AVX2_FN
#undef LF_MSAP_AVX2_INLINE

inline bool cpuSupportsAvx2() {
  static const bool supported = [] { return __builtin_cpu_supports("avx2") != 0; }();
  return supported;
}
#else
inline bool cpuSupportsAvx2() { return false; }
#endif

// Portable scalar packed-key path (also used when -DLF_MSAP_AVX2=0 or on non-AVX2 CPUs).
template <class ProfileT>
LF_MSAP_HOST_O3 inline std::vector<int> greedyRowsPackedScalar(const std::vector<std::string>& rows,
                                                               const std::vector<int>& from,
                                                               int depth,
                                                               int L) {
  const int n = (int)from.size();
  std::vector<uint8_t> tok((size_t)n * (size_t)L);
  std::vector<ProfileT> profile((size_t)L * 26, ProfileT(0));

  uint8_t* qTok = tok.data();
  tokenizeRowScalar(rows[from[0]].data(), qTok, L);
  for (int i = 0; i < L; ++i) {
    profile[(size_t)i * 26 + qTok[i]] = ProfileT(1);
  }

  size_t hashCap = 1;
  while (hashCap < (size_t)n * 2) hashCap <<= 1;
  const size_t hashMask = hashCap - 1;
  std::vector<DupSlot> dupTable(hashCap, {0ULL, -1, -1});
  std::vector<int32_t> nextDup((size_t)n, -1);

  PackedMinHeap heap;
  heap.init((size_t)(n - 1));

  for (int k = 1; k < n; ++k) {
    uint8_t* dst = tok.data() + (size_t)k * (size_t)L;
    const uint64_t m1 = tokenizeAndMatchScalar(rows[from[(size_t)k]].data(), qTok, dst, L);
    if (!insertDupClass(dupTable, hashMask, nextDup, tok.data(), (size_t)L, dst, L, k)) {
      heap.pushRaw((m1 << 32) | (uint32_t)k, 1);
    }
  }
  heap.build();

  std::vector<int> picks((size_t)depth, 0);
  for (int t = 1; t < depth; ++t) {
    for (;;) {
      const int32_t v = heap.vers[3];
      if (v == t) break;
      const int32_t k = (int32_t)(uint32_t)heap.keys[3];
      const uint8_t* row = tok.data() + (size_t)k * (size_t)L;
      const uint64_t newScore = profileScore<ProfileT>(profile.data(), row, L);
      heap.keys[3] = (newScore << 32) | (uint32_t)k;
      heap.vers[3] = t;
      if (!heap.siftDownAt(3)) break;
    }

    const uint64_t rootKey = heap.keys[3];
    const int32_t picked = (int32_t)(uint32_t)rootKey;
    const uint64_t pickedScore = rootKey >> 32;
    picks[(size_t)t] = picked;

    if (t + 1 < depth) {
      const uint8_t* pickedRow = tok.data() + (size_t)picked * (size_t)L;
      ProfileT* c = profile.data();
      for (int i = 0; i < L; ++i, c += 26) {
        c[pickedRow[i]] = ProfileT(c[pickedRow[i]] + 1);
      }
      const int32_t dup = nextDup[(size_t)picked];
      if (dup != -1) {
        heap.keys[3] = ((pickedScore + (uint64_t)L) << 32) | (uint32_t)dup;
        heap.vers[3] = t + 1;
        heap.siftDownAt(3);
      } else {
        heap.popRoot();
      }
    }
  }

  std::sort(picks.begin(), picks.end());
  std::vector<int> out;
  out.reserve((size_t)depth);
  for (int k : picks) out.push_back(from[(size_t)k]);
  return out;
}

// Wide-key (64-bit score) fallback used only when (uint64_t)(depth - 1) * L > UINT32_MAX.
template <class ProfileT>
LF_MSAP_HOST_O3 inline std::vector<int> greedyRowsWide(const std::vector<std::string>& rows,
                                                       const std::vector<int>& from,
                                                       int depth,
                                                       int L) {
  const int n = (int)from.size();
  std::vector<uint8_t> tok((size_t)n * (size_t)L);
  std::vector<ProfileT> profile((size_t)L * 26, ProfileT(0));

  uint8_t* qTok = tok.data();
  tokenizeRowScalar(rows[from[0]].data(), qTok, L);
  for (int i = 0; i < L; ++i) {
    profile[(size_t)i * 26 + qTok[i]] = ProfileT(1);
  }

  size_t hashCap = 1;
  while (hashCap < (size_t)n * 2) hashCap <<= 1;
  const size_t hashMask = hashCap - 1;
  std::vector<DupSlot> dupTable(hashCap, {0ULL, -1, -1});
  std::vector<int32_t> nextDup((size_t)n, -1);

  WideMinHeap heap;
  heap.nodes.reserve((size_t)(n - 1));

  for (int k = 1; k < n; ++k) {
    uint8_t* dst = tok.data() + (size_t)k * (size_t)L;
    const uint64_t m1 = tokenizeAndMatchScalar(rows[from[(size_t)k]].data(), qTok, dst, L);
    if (!insertDupClass(dupTable, hashMask, nextDup, tok.data(), (size_t)L, dst, L, k)) {
      heap.nodes.push_back({m1, k, 1});
    }
  }
  heap.build();

  std::vector<int> picks((size_t)depth, 0);
  for (int t = 1; t < depth; ++t) {
    for (;;) {
      GreedyNode& top = heap.nodes[0];
      if (top.ver == t) break;
      const uint8_t* row = tok.data() + (size_t)top.idx * (size_t)L;
      top.score = profileScore<ProfileT>(profile.data(), row, L);
      top.ver = t;
      if (!heap.siftDownAt(0)) break;
    }

    const int32_t picked = heap.nodes[0].idx;
    const uint64_t pickedScore = heap.nodes[0].score;
    picks[(size_t)t] = picked;

    if (t + 1 < depth) {
      const uint8_t* pickedRow = tok.data() + (size_t)picked * (size_t)L;
      ProfileT* c = profile.data();
      for (int i = 0; i < L; ++i, c += 26) {
        c[pickedRow[i]] = ProfileT(c[pickedRow[i]] + 1);
      }
      const int32_t dup = nextDup[(size_t)picked];
      if (dup != -1) {
        heap.nodes[0] = {pickedScore + (uint64_t)L, dup, t + 1};
        heap.siftDownAt(0);
      } else {
        heap.popRoot();
      }
    }
  }

  std::sort(picks.begin(), picks.end());
  std::vector<int> out;
  out.reserve((size_t)depth);
  for (int k : picks) out.push_back(from[(size_t)k]);
  return out;
}

template <class ProfileT>
inline std::vector<int> greedyRowsCore(const std::vector<std::string>& rows,
                                       const std::vector<int>& from,
                                       int depth,
                                       int L) {
  const uint64_t maxScore = (uint64_t)(depth - 1) * (uint64_t)L;
  if (maxScore > 0xFFFFFFFFULL) {
    return greedyRowsWide<ProfileT>(rows, from, depth, L);
  }
#if LF_MSAP_HAVE_AVX2
  if (cpuSupportsAvx2()) {
    return greedyRowsPackedAvx2<ProfileT>(rows, from, depth, L);
  }
#endif
  return greedyRowsPackedScalar<ProfileT>(rows, from, depth, L);
}

}  // namespace msap_detail

// the reference's tokens (aa2tok_d): 20 amino acids, X B Z U O, '-'; anything else reads as X
inline int msapToken(char c) {
  return (int)msap_detail::kTokLut[(unsigned char)c];
}
inline Alignment readA3m(const std::string& path) {
  std::ifstream in(path);
  if (!in) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
  Alignment a; std::string line, cur; bool inRecord = false, sawHeader = false;
  std::vector<int> lens, cards;
  auto flush = [&]() {
    if (!inRecord) return;
    if (!a.rows.empty() && cur.size() != a.rows[0].size()) {
      fprintf(stderr, "%s: row %zu is %zu columns against the query's %zu\n", path.c_str(), a.rows.size(), cur.size(), a.rows[0].size());
      lfExit(1);
    }
    a.rows.push_back(cur); cur.clear();
  };
  while (std::getline(in, line)) {
    line.erase(std::remove(line.begin(), line.end(), '\0'), line.end());     // (MMseqs2 ends an alignment with a NUL)
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (line[0] == '#') {               // ColabFold's paired header: "#len1,len2[\t ]card1,card2"
      if (a.rows.empty() && !inRecord && !sawHeader) {
        sawHeader = true;
        auto parsePosList = [](const char*& p, std::vector<int>& out) -> bool {
          out.clear();
          for (;;) {
            if (*p < '0' || *p > '9') return false;
            errno = 0;
            char* end = nullptr;
            long val = strtol(p, &end, 10);
            if (end == p || errno == ERANGE || val <= 0 || val > INT_MAX) return false;
            out.push_back((int)val);
            p = end;
            if (*p == ',') { ++p; continue; }
            return *p == '\0' || *p == ' ' || *p == '\t';
          }
        };
        const char* p = line.c_str() + 1;
        bool ok = parsePosList(p, lens);
        if (ok) {
          while (*p == ' ' || *p == '\t') ++p;
          if (*p) {
            ok = parsePosList(p, cards) && cards.size() == lens.size();
            while (ok && (*p == ' ' || *p == '\t')) ++p;
            if (*p) ok = false;
          }
        }
        if (!ok) { lens.clear(); cards.clear(); }
      }
      continue;
    }
    if (line[0] == '>') { flush(); inRecord = true; continue; }
    if (!inRecord) continue;
    for (char c : line)
      if (!(c >= 'a' && c <= 'z') && c != '.' && c != '*' && !std::isspace((unsigned char)c))
        cur.push_back((char)toupper((unsigned char)c));
  }
  flush();
  if (a.rows.empty() || a.rows[0].empty()) { fprintf(stderr, "%s holds no non-empty query sequence\n", path.c_str()); lfExit(1); }
  // Where each chain after the first starts. ColabFold's own rows hold every distinct chain once whatever the header's copies
  // say (msa_to_str); an alignment written out copy by copy is told by its length
  const size_t L = a.rows[0].size();
  if (!lens.empty()) {
    auto checkedAdd = [](size_t& acc, size_t v) {
      if (v > std::numeric_limits<size_t>::max() - acc) return false;
      acc += v;
      return true;
    };
    auto checkedMul = [](size_t x, size_t y, size_t& out) {
      if (x != 0 && y > std::numeric_limits<size_t>::max() / x) return false;
      out = x * y;
      return true;
    };
    size_t singleSum = 0, whole = 0;
    bool singleOk = true, wholeOk = !cards.empty();
    for (size_t i = 0; i < lens.size(); ++i) {
      const size_t len = (size_t)lens[i];
      singleOk = singleOk && checkedAdd(singleSum, len);
      if (wholeOk) {
        size_t prod = 0;
        wholeOk = checkedMul(len, (size_t)cards[i], prod) && checkedAdd(whole, prod);
      }
    }
    const bool copied = wholeOk && whole == L;
    const bool distinct = singleOk && singleSum == L;
    if (copied || distinct) {
      size_t at = 0;
      for (size_t i = 0; i < lens.size(); ++i) {
        const int reps = copied ? cards[i] : 1;
        for (int k = 0; k < reps; ++k) {
          if (at > 0 && at < L && at <= (size_t)INT_MAX) a.chainBreaks.push_back((int)at);
          at += (size_t)lens[i];
        }
      }
    }
  }
  return a;
}

// Borrow the decimal digits from argv or a literal for exact comparisons at the cutoff.
struct RowPercent {
  const char* text;
  int64_t whole = 0;
  const char* fraction;

  explicit RowPercent(const char* value) : text(value) {
    const char* start = *value == '+' ? value + 1 : value;
    const char* p = start;
    while (*p >= '0' && *p <= '9' && whole <= 100) whole = 10 * whole + (*p++ - '0');
    fraction = *p == '.' ? p + 1 : p;
    const size_t n = strspn(fraction, "0123456789");
    if ((p == start && !n) || fraction[n] || whole > 100 || (whole == 100 && strspn(fraction, "0") != n)) {
      fprintf(stderr, "--cov and --qid take decimal percentages from 0 to 100, got '%s'\n", value);
      lfExit(1);
    }
  }

  bool accepts(int count, int total) const {
    int64_t margin = 100LL * count - whole * total;
    // Extend the cross product one digit at a time. Only a margin in [0, total) can still change sign,
    // so the intermediate stays bounded even for a long decimal.
    for (const char* p = fraction; *p && margin >= 0 && margin < total; ++p)
      margin = 10 * margin - int64_t(*p - '0') * total;
    return margin >= 0;
  }
};

// The rows the greedy stage chooses from: coverage of the query's columns and identity to the query over the row's own
// residues (a query gap a difference), the query always first. The authors' notebook
// (MSA_Pairformer_with_MMseqs2.ipynb) defaults to 70 and 15, the README's example to 70 and 30. hhfilter's -id 90 and
// -diff are left out: measured with the reference model on 5CAJ, 1TIM and 5K9P (Cb contacts, top-L long range against
// the crystal) the reference's subsample reads 0.885 / 0.891 / 0.853 and this one with the greedy stage after it
// 0.858 / 0.895 / 0.813 before exact thresholding, where the alignment's first 512 rows read 0.724 / 0.781 / 0.240 - the
// greedy stage does the selecting, and a redundancy cut before it is quadratic in the depth (10,836 rows of 1TIM's
// 16,469 kept, 134 s in numpy)
inline std::vector<int> filterRows(const std::vector<std::string>& rows, RowPercent cov, RowPercent qid) {
  if (rows.empty()) return {};
  const int n = (int)rows.size(), L = (int)rows[0].size();
  const std::string& q = rows[0];
  std::vector<int> keep{0};
  for (int k = 1; k < n; ++k) {
    const std::string& s = rows[k];
    if (s.size() != q.size()) continue;
    int nongap = 0, same = 0;
    for (int i = 0; i < L; ++i) {
      if (s[i] == '-') continue;
      ++nongap; same += s[i] == q[i];
    }
    if (!cov.accepts(nongap, L) || !qid.accepts(same, std::max(nongap, 1))) continue;
    keep.push_back(k);
  }
  return keep;
}

// Exact greedy subsampling by maximum mean Hamming distance to previously chosen rows (with smallest candidate index
// tie-breaking, identical to the reference's numpy.argmax). Uses Minoux lazy lower-bound evaluation on the dual
// monotonically non-decreasing match sum M_t[k] = t * L - sum_t[k] with token-exact duplicate collapsing.
inline std::vector<int> greedyRows(const std::vector<std::string>& rows, const std::vector<int>& from, int depth) {
  if (depth <= 0) return {};
  const int n = (int)from.size();
  if (n <= depth) return from;
  if (depth == 1) return {from[0]};
  const int L = (int)rows[0].size();
  if (L <= 0) {
    return std::vector<int>(from.begin(), from.begin() + depth);
  }
  if (depth <= 65535) {
    return msap_detail::greedyRowsCore<uint16_t>(rows, from, depth, L);
  }
  return msap_detail::greedyRowsCore<uint32_t>(rows, from, depth, L);
}
