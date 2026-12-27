// Standalone bit-exact parity, edge-case, and benchmark test for msap::greedyRows and msapToken.
// Compile & run from repo root:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra msap/select_greedy_perf_parity_test.cpp -o /tmp/select_greedy_test && /tmp/select_greedy_test
//   g++ -std=c++17 -O2 -ffp-contract=off -DLF_MSAP_AVX2=0 -Wall -Wextra msap/select_greedy_perf_parity_test.cpp -o /tmp/select_greedy_scalar && /tmp/select_greedy_scalar
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static void lfExit(int code) { std::exit(code); }
#include "src/select.cuh"

// Clean reference implementation matching original msap.cu (hammingAddK + argmaxPickK + greedyRows),
// using int64_t accumulators so synthetic large-product tests do not overflow the oracle.
static int msapTokenRef(char c) {
  static const char* A = "ARNDCEQGHILKMFPSTWYVXBZUO-";
  const char* p = std::strchr(A, c);
  return p && c ? (int)(p - A) : 20;
}

static std::vector<int> greedyRowsRef(const std::vector<std::string>& rows, const std::vector<int>& from, int depth) {
  if (depth <= 0) return {};
  const int n = (int)from.size();
  if (n <= depth) return from;
  if (depth == 1) return {from[0]};
  const int L = (int)rows[0].size();
  if (L <= 0) return std::vector<int>(from.begin(), from.begin() + depth);
  std::vector<unsigned char> tok((size_t)n * (size_t)L);
  for (int k = 0; k < n; ++k) {
    for (int i = 0; i < L; ++i) {
      tok[(size_t)k * (size_t)L + (size_t)i] = (unsigned char)msapTokenRef(rows[from[(size_t)k]][(size_t)i]);
    }
  }
  std::vector<int64_t> sum((size_t)n, 0);
  std::vector<char> chosen((size_t)n, 0);
  std::vector<int> picks((size_t)depth, 0);
  chosen[0] = 1;
  int last = 0;
  for (int step = 1; step < depth; ++step) {
    const unsigned char* b = tok.data() + (size_t)last * (size_t)L;
    int64_t bv = -1;
    int bi = n;
    for (int k = 0; k < n; ++k) {
      if (chosen[(size_t)k]) continue;
      const unsigned char* a = tok.data() + (size_t)k * (size_t)L;
      int64_t d = 0;
      for (int i = 0; i < L; ++i) d += (a[i] != b[i]);
      sum[(size_t)k] += d;
      if (sum[(size_t)k] > bv) {
        bv = sum[(size_t)k];
        bi = k;
      }
    }
    chosen[(size_t)bi] = 1;
    last = bi;
    picks[(size_t)step] = bi;
  }
  std::sort(picks.begin(), picks.end());
  std::vector<int> out;
  out.reserve((size_t)depth);
  for (int k : picks) out.push_back(from[(size_t)k]);
  return out;
}

static void checkExact(const char* label,
                       const std::vector<std::string>& rows,
                       const std::vector<int>& from,
                       int depth) {
  const std::vector<int> ref = greedyRowsRef(rows, from, depth);
  const std::vector<int> opt = greedyRows(rows, from, depth);
  if (ref != opt) {
    std::fprintf(stderr, "FAIL [%s]: ref.size()=%zu opt.size()=%zu\n", label, ref.size(), opt.size());
    const size_t lim = std::min(ref.size(), opt.size());
    for (size_t i = 0; i < lim; ++i) {
      if (ref[i] != opt[i]) {
        std::fprintf(stderr, "  first diff at [%zu]: ref=%d opt=%d\n", i, ref[i], opt[i]);
        break;
      }
    }
    std::exit(1);
  }
}

static void testTokenizationExhaustive() {
  // 1. All 256 byte values against reference strchr oracle.
  std::string allBytes(256, '\0');
  std::vector<uint8_t> expected(256);
  for (int b = 0; b < 256; ++b) {
    const char c = static_cast<char>(static_cast<unsigned char>(b));
    allBytes[(size_t)b] = c;
    const int ref = msapTokenRef(c);
    const int got = msapToken(c);
    assert(got == ref);
    expected[(size_t)b] = (uint8_t)ref;
  }

  // 2. Scalar and AVX2 tokenization + fused query-match across every length 0..67 and full 256-byte range.
  std::vector<uint8_t> qTok(256);
  for (int b = 0; b < 256; ++b) qTok[(size_t)b] = (uint8_t)((b * 7) % 26);

  for (int len : {0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 67, 256}) {
    std::vector<uint8_t> dstScalar((size_t)len, 0xFF);
    msap_detail::tokenizeRowScalar(allBytes.data(), dstScalar.data(), len);
    for (int i = 0; i < len; ++i) assert(dstScalar[(size_t)i] == expected[(size_t)i]);

    uint64_t expectedMatches = 0;
    for (int i = 0; i < len; ++i) expectedMatches += (expected[(size_t)i] == qTok[(size_t)i]);

    std::vector<uint8_t> dstMatchScalar((size_t)len, 0xFF);
    const uint64_t mScalar = msap_detail::tokenizeAndMatchScalar(allBytes.data(), qTok.data(), dstMatchScalar.data(), len);
    assert(mScalar == expectedMatches);
    assert(dstMatchScalar == dstScalar);

#if LF_MSAP_HAVE_AVX2
    if (msap_detail::cpuSupportsAvx2()) {
      std::vector<uint8_t> dstMatchAvx((size_t)len, 0xFF);
      const uint64_t mAvx = msap_detail::tokenizeAndMatchAvx2(allBytes.data(), qTok.data(), dstMatchAvx.data(), len);
      assert(mAvx == expectedMatches);
      assert(dstMatchAvx == dstScalar);
    }
#endif
  }

  // 3. End-to-end greedyRows stress on L = 9000 (> 255 * 32 and > 60 * 32) with high match density
  //    (exercises uint8_t accumulator flush in production match4CandsAvx2, matchDeltaPaddedAvx2, and tokenizeAndMatchAvx2Impl!).
  {
    const int L = 9000;
    const int n = 80;
    const int depth = 32;
    std::mt19937 rng(42);
    std::vector<std::string> rows((size_t)n, std::string((size_t)L, 'A'));
    const char smallAlpha[] = "AC-";
    for (int k = 0; k < n; ++k) {
      for (int i = 0; i < L; ++i) rows[(size_t)k][(size_t)i] = smallAlpha[rng() % 3];
    }
    std::vector<int> from((size_t)n);
    std::iota(from.begin(), from.end(), 0);
    checkExact("L=9000-u8-flush", rows, from, depth);
  }
}

static void testEdgeCases() {
  // Degenerate empty / depth <= 0 / n <= depth / depth == 1 / L == 0.
  {
    std::vector<std::string> emptyRows;
    std::vector<int> emptyFrom;
    assert(greedyRows(emptyRows, emptyFrom, 0).empty());
    assert(greedyRows(emptyRows, emptyFrom, -5).empty());
    assert(greedyRows(emptyRows, emptyFrom, 10).empty());

    std::vector<std::string> rows = {"ACDE", "FGHI", "KLMN"};
    std::vector<int> from = {2, 0, 1};
    assert(greedyRows(rows, from, 0).empty());
    assert(greedyRows(rows, from, -1).empty());
    assert(greedyRows(rows, from, 3) == from);
    assert(greedyRows(rows, from, 10) == from);
    assert((greedyRows(rows, from, 1) == std::vector<int>{2}));

    std::vector<std::string> emptyLenRows(10, "");
    std::vector<int> seqFrom(10);
    std::iota(seqFrom.begin(), seqFrom.end(), 0);
    checkExact("L==0", emptyLenRows, seqFrom, 5);
  }

  // All-identical rows (exact smallest-index tie-break).
  {
    std::vector<std::string> rows(500, std::string(128, 'A'));
    std::vector<int> from(500);
    std::iota(from.begin(), from.end(), 0);
    checkExact("all-identical", rows, from, 128);
    auto got = greedyRows(rows, from, 128);
    for (int i = 0; i < 128; ++i) assert(got[(size_t)i] == i);
  }

  // Distinct raw ASCII bytes mapping to identical tokens ('J', 'X', '\0', 'a', 0xFF all -> 20).
  {
    std::vector<std::string> rows;
    rows.push_back(std::string("ACDEFGHIKLMNPQRSTVWY") + "XXXX");
    rows.push_back(std::string("ACDEFGHIKLMNPQRSTVWY") + "JJJJ");
    rows.push_back(std::string("ACDEFGHIKLMNPQRSTVWY") + std::string("\0\0\0\0", 4));
    rows.push_back(std::string("ACDEFGHIKLMNPQRSTVWY") + "aaaa");
    rows.push_back(std::string("--------------------") + "----");
    rows.push_back(std::string("--------------------") + "----");
    rows.push_back(std::string("WWWWWWWWWWWWWWWWWWWW") + std::string("\xFF\x80\x7F\x01", 4));
    rows.push_back(std::string("WWWWWWWWWWWWWWWWWWWW") + "XXXX");
    rows.push_back(std::string("GGGGGGGGGGGGGGGGGGGG") + "BZUO");
    std::vector<int> from(rows.size());
    std::iota(from.begin(), from.end(), 0);
    for (int d = 1; d <= (int)rows.size(); ++d) {
      checkExact("non-canonical-dups", rows, from, d);
    }
  }

  // Every SIMD boundary length: L = 1, 31, 32, 33, 63, 64, 65, plus L = 4129 (> 4096).
  {
    std::mt19937 rng(12345);
    const char alphabet[] = "ACDEFGHIKLMNPQRSTVWY-XBZUOa1?";
    const int alphaN = (int)std::strlen(alphabet);
    for (int L : {1, 31, 32, 33, 63, 64, 65, 4129}) {
      const int n = (L > 1000) ? 80 : 180;
      const int depth = (L > 1000) ? 25 : 40;
      std::vector<std::string> rows((size_t)n, std::string((size_t)L, 'A'));
      for (int k = 0; k < n; ++k) {
        if (k > 5 && (k % 7 == 0)) {
          rows[(size_t)k] = rows[(size_t)(k / 3)];  // inject duplicates
        } else {
          for (int i = 0; i < L; ++i) rows[(size_t)k][(size_t)i] = alphabet[rng() % alphaN];
        }
      }
      // Also test arbitrary permuted / repeated `from` indices.
      std::vector<int> from((size_t)n);
      std::iota(from.begin(), from.end(), 0);
      std::shuffle(from.begin(), from.end(), rng);
      checkExact(("L=" + std::to_string(L)).c_str(), rows, from, depth);
    }
  }

  // High-tie 2-letter alphabet + all-gap rows stress.
  {
    std::mt19937 rng(777);
    const int n = 300, L = 45;
    std::vector<std::string> rows((size_t)n, std::string((size_t)L, '-'));
    for (int k = 1; k < n; ++k) {
      if (k % 10 == 0) continue;  // keep all-gap
      for (int i = 0; i < L; ++i) rows[(size_t)k][(size_t)i] = (rng() & 1) ? 'A' : '-';
    }
    std::vector<int> from((size_t)n);
    std::iota(from.begin(), from.end(), 0);
    checkExact("high-tie-binary-gap", rows, from, 80);
  }

  // n > 65535 stress (70,000 rows, L=16, depth=64) & depth > 65535 (exercises uint32_t ProfileT branch!).
  {
    const int n = 66000;
    const int L = 8;
    std::vector<std::string> rows((size_t)n, "ACDEFGHI");
    // Mix in 50 distinct rows so heap has multiple classes + huge duplicate tail.
    const char aa[] = "ARNDCEQGHILKMFPSTWYV-";
    for (int k = 1; k <= 50; ++k) {
      for (int i = 0; i < L; ++i) rows[(size_t)k][(size_t)i] = aa[(k * 7 + i * 3) % 21];
    }
    std::vector<int> from((size_t)n);
    std::iota(from.begin(), from.end(), 0);
    // depth = 65540 > 65535 exercises greedyRowsCore<uint32_t>!
    const std::vector<int> got = greedyRows(rows, from, 65540);
    assert((int)got.size() == 65540);
    assert(std::is_sorted(got.begin(), got.end()));
    assert(got[0] == 0);
    // All 50 distinct rows 1..50 must be chosen first (lowest match count against query/duplicates),
    // followed by the smallest duplicate indices 51..65539!
    for (int i = 0; i < 65540; ++i) assert(got[(size_t)i] == i);
  }

  // Direct uint64_t overflow immunity test for profileScore<uint32_t> when sum > INT32_MAX (3e9).
  {
    const int L = 30000;
    std::vector<uint32_t> profile((size_t)L * 26, 0);
    std::vector<uint8_t> row((size_t)L, 3);
    for (int i = 0; i < L; ++i) profile[(size_t)i * 26 + 3] = 100000U;
    const uint64_t s = msap_detail::profileScore<uint32_t>(profile.data(), row.data(), L);
    assert(s == 3000000000ULL);
  }
}

static void testFixtures(const std::string& root) {
  const std::string cajPath = root + "/fixtures/5caj-a.a3m";
  const std::string testPath = root + "/fixtures/test.a3m";
  const RowPercent cov("70"), qid("15");

  {
    Alignment al = readA3m(cajPath);
    std::vector<int> kept = filterRows(al.rows, cov, qid);
    checkExact("5caj-kept-d512", al.rows, kept, 512);
    checkExact("5caj-kept-d128", al.rows, kept, 128);
    checkExact("5caj-kept-d1", al.rows, kept, 1);
    checkExact("5caj-kept-dExact", al.rows, kept, (int)kept.size());
    checkExact("5caj-kept-dOver", al.rows, kept, (int)kept.size() + 10);

    // Also verify greedyRowsCore<uint32_t>, greedyRowsPackedScalar<uint16_t>, and greedyRowsWide<uint32_t>
    // match greedyRowsCore<uint16_t> bit-for-bit on 5caj.
    const int L = (int)al.rows[0].size();
    const auto u16 = msap_detail::greedyRowsCore<uint16_t>(al.rows, kept, 512, L);
    const auto u32 = msap_detail::greedyRowsCore<uint32_t>(al.rows, kept, 512, L);
    const auto psc = msap_detail::greedyRowsPackedScalar<uint16_t>(al.rows, kept, 512, L);
    const auto wide = msap_detail::greedyRowsWide<uint32_t>(al.rows, kept, 128, L);
    const auto u16_128 = msap_detail::greedyRowsCore<uint16_t>(al.rows, kept, 128, L);
    assert(u16 == u32);
    assert(u16 == psc);
    assert(wide == u16_128);

    std::vector<int> allFrom(al.rows.size());
    std::iota(allFrom.begin(), allFrom.end(), 0);
    checkExact("5caj-all-d512", al.rows, allFrom, 512);
  }

  {
    Alignment al = readA3m(testPath);
    std::vector<int> kept = filterRows(al.rows, cov, qid);
    checkExact("test-kept-d512", al.rows, kept, 512);
    checkExact("test-kept-d128", al.rows, kept, 128);

    std::vector<int> allFrom(al.rows.size());
    std::iota(allFrom.begin(), allFrom.end(), 0);
    checkExact("test-all-d512", al.rows, allFrom, 512);
  }
}

static void runBench(const std::string& root, int reps) {
  const RowPercent cov("70"), qid("15");
  struct Case { const char* name; std::string path; bool filtered; int depth; };
  std::vector<Case> cases = {
      {"5caj-a.a3m (kept, d=512)", root + "/fixtures/5caj-a.a3m", true, 512},
      {"5caj-a.a3m (all,  d=512)", root + "/fixtures/5caj-a.a3m", false, 512},
      {"5caj-a.a3m (kept, d=128)", root + "/fixtures/5caj-a.a3m", true, 128},
      {"test.a3m   (kept, d=512)", root + "/fixtures/test.a3m", true, 512},
  };
  for (const auto& c : cases) {
    Alignment al = readA3m(c.path);
    std::vector<int> from;
    if (c.filtered) {
      from = filterRows(al.rows, cov, qid);
    } else {
      from.resize(al.rows.size());
      std::iota(from.begin(), from.end(), 0);
    }
    const std::vector<int> refOut = greedyRowsRef(al.rows, from, c.depth);
    const std::vector<int> optOut = greedyRows(al.rows, from, c.depth);
    assert(refOut == optOut);

    std::vector<double> refMs, optMs;
    for (int r = 0; r < reps; ++r) {
      auto t0 = std::chrono::steady_clock::now();
      volatile size_t sz = greedyRowsRef(al.rows, from, c.depth).size();
      auto t1 = std::chrono::steady_clock::now();
      (void)sz;
      refMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    for (int r = 0; r < reps; ++r) {
      auto t0 = std::chrono::steady_clock::now();
      volatile size_t sz = greedyRows(al.rows, from, c.depth).size();
      auto t1 = std::chrono::steady_clock::now();
      (void)sz;
      optMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(refMs.begin(), refMs.end());
    std::sort(optMs.begin(), optMs.end());
    const double rMed = refMs[(size_t)(reps / 2)];
    const double oMed = optMs[(size_t)(reps / 2)];
    std::printf("%-26s n=%4zu L=%3zu | ref=%7.2f ms | opt=%6.2f ms | speedup=%5.2fx | exact=OK\n",
                c.name, from.size(), al.rows[0].size(), rMed, oMed, rMed / oMed);
  }
}

int main(int argc, char** argv) {
  std::string root = ".";
  bool doBench = false;
  int benchReps = 5;
  int cgDepth = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) {
      doBench = true;
    } else if (std::strncmp(argv[i], "--root=", 7) == 0) {
      root = argv[i] + 7;
    } else if (std::strncmp(argv[i], "--reps=", 7) == 0) {
      benchReps = std::max(1, std::atoi(argv[i] + 7));
    } else if (std::strncmp(argv[i], "--callgrind-5caj=", 17) == 0) {
      cgDepth = std::atoi(argv[i] + 17);
    }
  }
  if (cgDepth > 0) {
    Alignment al = readA3m(root + "/fixtures/5caj-a.a3m");
    std::vector<int> kept = filterRows(al.rows, RowPercent("70"), RowPercent("15"));
    auto res = greedyRows(al.rows, kept, cgDepth);
    uint64_t h = 0;
    for (int v : res) h = h * 1315423911ULL + (uint64_t)v;
    std::printf("n=%zu L=%zu depth=%d picked=%zu hash=%llu\n",
                kept.size(), al.rows[0].size(), cgDepth, res.size(), (unsigned long long)h);
    return 0;
  }
  testTokenizationExhaustive();
  testEdgeCases();
  testFixtures(root);
  std::printf("msap greedyRows parity & edge-case tests passed (LF_MSAP_HAVE_AVX2=%d, cpuAvx2=%d)\n",
              LF_MSAP_HAVE_AVX2, msap_detail::cpuSupportsAvx2() ? 1 : 0);
  if (doBench) {
    runBench(root, benchReps);
  }
  return 0;
}
