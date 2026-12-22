#include "frontend/zh_g2p.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string_view>

#if defined(_WIN32)
#include <fstream>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifndef NORMALISER_ZH_G2P_DATA_DIR
#error "NORMALISER_ZH_G2P_DATA_DIR must be defined (top-level CMakeLists.txt does this)"
#endif
#if defined(__FAST_MATH__)
#error "zh_g2p.cpp must not be built with -ffast-math: jieba/HMM scores must be bit-exact"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "zh_g2p.cpp needs FLT_EVAL_METHOD == 0 (e.g. SSE2 math on 32-bit x86: -msse2 -mfpmath=sse)"
#endif
static_assert(std::endian::native == std::endian::little, "zh_g2p.bin is little-endian");

namespace normaliser::frontend::zh {

namespace {

constexpr char kMagic[8] = {'Z', 'H', 'G', '2', 'P', 'D', 'A', 'T'};
constexpr uint32_t kVersion = 1;
constexpr size_t kHeaderSize = 40;

enum Section : uint32_t {
  kSecInfo = 1,
  kSecF64 = 2,
  kSecU32 = 3,
  kSecBmpFlags = 4,
  kSecAstralHans = 5,
  kSecSylOffsets = 6,
  kSecSylBytes = 7,
  kSecCharSylBmp = 8,
  kSecCharAstralCp = 9,
  kSecCharAstralSyl = 10,
  kSecJiebaFirstChild = 11,
  kSecJiebaLabel = 12,
  kSecJiebaWidx = 13,
  kSecJiebaWeights = 14,
  kSecPhraseFirstChild = 15,
  kSecPhraseLabel = 16,
  kSecPhraseSylStart = 17,
  kSecPhraseSyls = 18,
  kSecHmmEmit = 19,
  kNumSections = 19,
};

constexpr uint8_t kFlagJiebaHan = 1;
constexpr uint8_t kFlagFinalsegHan = 2;
constexpr uint8_t kFlagHans = 4;
constexpr uint8_t kFlagSpace = 8;

constexpr uint16_t kNoSyl = 0xFFFF;
constexpr uint32_t kNoPhrase = 0xFFFFFFFF;

enum State : uint8_t { kB = 0, kE = 1, kM = 2, kS = 3 };

constexpr uint8_t kPrev[4][2] = {{kE, kS}, {kB, kM}, {kM, kB}, {kS, kE}};

[[noreturn]] void Fail(const std::string& path, const std::string& why) {
  throw std::runtime_error(
      "normaliser: Chinese G2P data file '" + path + "' " + why +
      ". It is extracted from resources/zh_g2p/zh_g2p.bin.xz at CMake configure time "
      "(regenerate with src/frontend/gen_zh_g2p_data.py); when deploying, ship zh_g2p.bin and "
      "point NORMALISER_ZH_G2P_DATA_DIR at its directory.");
}

uint64_t Load64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return v;
}
uint32_t Load32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

uint64_t Rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

uint64_t Checksum(const uint8_t* p, size_t n) {
  constexpr uint64_t kPrime = 0x100000001B3ULL;
  constexpr uint64_t kOffset = 0xCBF29CE484222325ULL;
  uint64_t l0 = kOffset ^ 0, l1 = kOffset ^ 1, l2 = kOffset ^ 2, l3 = kOffset ^ 3;
  const size_t words = n / 8;
  size_t i = 0;
  for (; i + 4 <= words; i += 4) {
    l0 = (l0 ^ Load64(p + 8 * i)) * kPrime;
    l1 = (l1 ^ Load64(p + 8 * i + 8)) * kPrime;
    l2 = (l2 ^ Load64(p + 8 * i + 16)) * kPrime;
    l3 = (l3 ^ Load64(p + 8 * i + 24)) * kPrime;
  }
  uint64_t* lanes[4] = {&l0, &l1, &l2, &l3};
  for (; i < words; ++i) *lanes[i & 3] = (*lanes[i & 3] ^ Load64(p + 8 * i)) * kPrime;
  return l0 ^ Rotl(l1, 16) ^ Rotl(l2, 32) ^ Rotl(l3, 48);
}

struct Trie {
  const uint32_t* first_child = nullptr;
  const uint32_t* label = nullptr;
  uint32_t n = 0;

  uint32_t Child(uint32_t node, char32_t c) const {
    const uint32_t* b = label + first_child[node];
    const uint32_t* e = label + first_child[node + 1];
    const uint32_t* it = std::lower_bound(b, e, static_cast<uint32_t>(c));
    return (it != e && *it == c) ? static_cast<uint32_t>(it - label) : 0;
  }
};

struct Data {
  double w_unknown = 0;
  double start[4] = {};
  double trans[4][4] = {};
  uint32_t emit_lo = 0, emit_hi = 0;
  const double* emit = nullptr;

  const uint8_t* bmp_flags = nullptr;
  const uint32_t* astral_hans = nullptr;
  size_t astral_hans_n = 0;

  const uint32_t* syl_off = nullptr;
  const char* syl_bytes = nullptr;
  uint32_t nsyl = 0;

  const uint16_t* char_bmp = nullptr;
  const uint32_t* char_astral_cp = nullptr;
  const uint16_t* char_astral_syl = nullptr;
  size_t char_astral_n = 0;

  Trie jieba;
  const uint16_t* jieba_widx = nullptr;
  const double* jieba_weights = nullptr;

  Trie phrase;
  const uint32_t* phrase_syl_start = nullptr;
  const uint16_t* phrase_syls = nullptr;
  size_t phrase_syls_n = 0;

  uint8_t Flags(char32_t c) const {
    if (c < 0x10000) return bmp_flags[c];
    const uint32_t* b = astral_hans;
    size_t lo = 0, hi = astral_hans_n;
    while (lo < hi) {
      size_t mid = (lo + hi) / 2;
      if (b[2 * mid] <= c) lo = mid + 1; else hi = mid;
    }
    return (lo > 0 && c <= b[2 * (lo - 1) + 1]) ? kFlagHans : 0;
  }

  uint16_t CharSyl(char32_t c) const {
    if (c < 0x10000) return char_bmp[c];
    const uint32_t* e = char_astral_cp + char_astral_n;
    const uint32_t* it = std::lower_bound(char_astral_cp, e, static_cast<uint32_t>(c));
    return (it != e && *it == c) ? char_astral_syl[it - char_astral_cp] : kNoSyl;
  }

  std::string_view Syl(uint16_t id) const {
    return {syl_bytes + syl_off[id], syl_off[id + 1] - syl_off[id]};
  }

  double Emit(uint8_t state, char32_t c) const { return emit[(c - emit_lo) * 4 + state]; }
};

struct Mapping {
  const uint8_t* base = nullptr;
  size_t size = 0;
};

Mapping MapFile(const std::string& path) {
#if defined(_WIN32)
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) Fail(path, "cannot be opened");
  std::streamoff size = f.tellg();
  if (size <= 0) Fail(path, "is empty");

  auto* buf = new uint64_t[(static_cast<size_t>(size) + 7) / 8];
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(buf), size)) Fail(path, "cannot be read");
  return {reinterpret_cast<const uint8_t*>(buf), static_cast<size_t>(size)};
#else
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) Fail(path, std::string("cannot be opened (") + std::strerror(errno) + ")");
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    Fail(path, "cannot be stat'ed");
  }
  if (st.st_size <= 0) {
    ::close(fd);
    Fail(path, "is empty");
  }
  void* p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) Fail(path, std::string("cannot be mapped (") + std::strerror(errno) + ")");
  return {static_cast<const uint8_t*>(p), static_cast<size_t>(st.st_size)};
#endif
}

void Unmap(const Mapping& m) {
#if defined(_WIN32)
  delete[] reinterpret_cast<const uint64_t*>(m.base);
#else
  ::munmap(const_cast<uint8_t*>(m.base), m.size);
#endif
}

struct SectionView {
  const uint8_t* ptr = nullptr;
  uint64_t count = 0;
};

std::unique_ptr<Data> Parse(const std::string& path, const Mapping& m) {
  const uint8_t* b = m.base;
  if (m.size < kHeaderSize) Fail(path, "is truncated (no header)");
  if (std::memcmp(b, kMagic, 8) != 0) Fail(path, "is not a zh_g2p data file (bad magic)");
  if (Load32(b + 8) != kVersion)
    Fail(path, "has format version " + std::to_string(Load32(b + 8)) + ", expected " +
                   std::to_string(kVersion));
  const uint32_t nsec = Load32(b + 12);
  if (Load64(b + 16) != m.size)
    Fail(path, "is truncated or padded (size " + std::to_string(m.size) + ", header says " +
                   std::to_string(Load64(b + 16)) + ")");
  if (nsec != kNumSections) Fail(path, "has an unexpected section count");
  if (m.size % 8 != 0 || kHeaderSize + 24ull * nsec > m.size) Fail(path, "is malformed");
  if (Checksum(b + kHeaderSize, m.size - kHeaderSize) != Load64(b + 24))
    Fail(path, "is corrupt (checksum mismatch)");

  SectionView sec[kNumSections + 1];
  const uint32_t want_esize[kNumSections + 1] = {0, 1, 8, 4, 1, 4, 4, 1, 2, 4, 2, 4, 4, 2, 8, 4, 4, 4, 2, 8};
  for (uint32_t i = 0; i < nsec; ++i) {
    const uint8_t* e = b + kHeaderSize + 24 * i;
    const uint32_t id = Load32(e), esize = Load32(e + 4);
    const uint64_t off = Load64(e + 8), count = Load64(e + 16);
    if (id == 0 || id > kNumSections || sec[id].ptr != nullptr || esize != want_esize[id] ||
        off % 8 != 0 || off > m.size || count > (m.size - off) / esize)
      Fail(path, "has a malformed section table (section " + std::to_string(id) + ")");
    sec[id] = {b + off, count};
  }
  auto need = [&](bool ok, const char* what) {
    if (!ok) Fail(path, std::string("is inconsistent: ") + what);
  };

  auto d = std::make_unique<Data>();
  const double* f64 = reinterpret_cast<const double*>(sec[kSecF64].ptr);
  need(sec[kSecF64].count == 23, "f64 constants");
  d->w_unknown = f64[1];
  for (int s = 0; s < 4; ++s) d->start[s] = f64[3 + s];
  for (int a = 0; a < 4; ++a)
    for (int s = 0; s < 4; ++s) d->trans[a][s] = f64[7 + 4 * a + s];
  need(sec[kSecU32].count == 2, "u32 constants");
  d->emit_lo = Load32(sec[kSecU32].ptr);
  d->emit_hi = Load32(sec[kSecU32].ptr + 4);
  need(d->emit_lo <= d->emit_hi && d->emit_hi < 0x10000, "emit range");
  need(sec[kSecHmmEmit].count == (d->emit_hi - d->emit_lo + 1ull) * 4, "HMM emit table size");
  d->emit = reinterpret_cast<const double*>(sec[kSecHmmEmit].ptr);

  need(sec[kSecBmpFlags].count == 65536, "BMP flag table size");
  d->bmp_flags = sec[kSecBmpFlags].ptr;
  for (uint32_t c = 0; c < 0x10000; ++c)
    if (d->bmp_flags[c] & kFlagFinalsegHan)
      need(c >= d->emit_lo && c <= d->emit_hi, "finalseg han char outside the HMM table");
  need(sec[kSecAstralHans].count % 2 == 0, "astral RE_HANS ranges");
  d->astral_hans = reinterpret_cast<const uint32_t*>(sec[kSecAstralHans].ptr);
  d->astral_hans_n = sec[kSecAstralHans].count / 2;
  for (size_t i = 0; i < d->astral_hans_n; ++i)
    need(d->astral_hans[2 * i] <= d->astral_hans[2 * i + 1] &&
             (i == 0 || d->astral_hans[2 * i - 1] < d->astral_hans[2 * i]),
         "astral RE_HANS ranges unsorted");

  need(sec[kSecSylOffsets].count >= 1 && sec[kSecSylOffsets].count - 1 < kNoSyl, "syllable count");
  d->syl_off = reinterpret_cast<const uint32_t*>(sec[kSecSylOffsets].ptr);
  d->nsyl = static_cast<uint32_t>(sec[kSecSylOffsets].count - 1);
  d->syl_bytes = reinterpret_cast<const char*>(sec[kSecSylBytes].ptr);
  need(d->syl_off[0] == 0 && d->syl_off[d->nsyl] == sec[kSecSylBytes].count, "syllable offsets");
  for (uint32_t i = 0; i < d->nsyl; ++i) need(d->syl_off[i] < d->syl_off[i + 1], "syllable offsets");
  auto syl_ok = [&](uint16_t id) { return id < d->nsyl; };

  need(sec[kSecCharSylBmp].count == 65536, "per-char table size");
  d->char_bmp = reinterpret_cast<const uint16_t*>(sec[kSecCharSylBmp].ptr);
  for (uint32_t c = 0; c < 0x10000; ++c) need(d->char_bmp[c] == kNoSyl || syl_ok(d->char_bmp[c]), "per-char syllable id");
  need(sec[kSecCharAstralCp].count == sec[kSecCharAstralSyl].count, "astral per-char tables");
  d->char_astral_cp = reinterpret_cast<const uint32_t*>(sec[kSecCharAstralCp].ptr);
  d->char_astral_syl = reinterpret_cast<const uint16_t*>(sec[kSecCharAstralSyl].ptr);
  d->char_astral_n = sec[kSecCharAstralCp].count;
  for (size_t i = 0; i < d->char_astral_n; ++i)
    need(syl_ok(d->char_astral_syl[i]) && (i == 0 || d->char_astral_cp[i - 1] < d->char_astral_cp[i]),
         "astral per-char entries");

  auto load_trie = [&](Trie& t, Section first, Section label, const char* what) {
    const uint64_t n = sec[label].count;
    need(n >= 1 && n < kNoPhrase && sec[first].count == n + 1, what);
    t.first_child = reinterpret_cast<const uint32_t*>(sec[first].ptr);
    t.label = reinterpret_cast<const uint32_t*>(sec[label].ptr);
    t.n = static_cast<uint32_t>(n);
    need(t.first_child[0] == 1 && t.first_child[n] == n, what);
    for (uint64_t i = 0; i < n; ++i) {
      need(t.first_child[i] <= t.first_child[i + 1], what);
      for (uint32_t c = t.first_child[i] + 1; c < t.first_child[i + 1]; ++c)
        need(t.label[c - 1] < t.label[c], what);
    }
  };
  load_trie(d->jieba, kSecJiebaFirstChild, kSecJiebaLabel, "jieba trie");
  need(sec[kSecJiebaWidx].count == d->jieba.n, "jieba weight index size");
  d->jieba_widx = reinterpret_cast<const uint16_t*>(sec[kSecJiebaWidx].ptr);
  d->jieba_weights = reinterpret_cast<const double*>(sec[kSecJiebaWeights].ptr);
  for (uint32_t i = 0; i < d->jieba.n; ++i) need(d->jieba_widx[i] < sec[kSecJiebaWeights].count, "jieba weight index");

  load_trie(d->phrase, kSecPhraseFirstChild, kSecPhraseLabel, "phrase trie");
  need(sec[kSecPhraseSylStart].count == d->phrase.n, "phrase syllable start size");
  d->phrase_syl_start = reinterpret_cast<const uint32_t*>(sec[kSecPhraseSylStart].ptr);
  d->phrase_syls = reinterpret_cast<const uint16_t*>(sec[kSecPhraseSyls].ptr);
  d->phrase_syls_n = sec[kSecPhraseSyls].count;
  for (uint32_t i = 0; i < d->phrase.n; ++i)
    need(d->phrase_syl_start[i] == kNoPhrase || d->phrase_syl_start[i] < d->phrase_syls_n, "phrase syllable start");
  for (size_t i = 0; i < d->phrase_syls_n; ++i) need(syl_ok(d->phrase_syls[i]), "phrase syllable id");
  return d;
}

const Data* LoadOrThrow() {
  const std::string path = DataPath();
  const Mapping m = MapFile(path);
  try {

    return Parse(path, m).release();
  } catch (...) {
    Unmap(m);
    throw;
  }
}

const Data& Instance() {

  static const Data* d = LoadOrThrow();
  return *d;
}

void Decode(const std::string& in, std::vector<char32_t>& out) {
  out.clear();
  const auto* s = reinterpret_cast<const unsigned char*>(in.data());
  const size_t n = in.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char b0 = s[i];
    if (b0 < 0x80) {
      out.push_back(b0);
      ++i;
      continue;
    }
    int len;
    char32_t cp;
    unsigned char lo = 0x80, hi = 0xBF;
    if (b0 >= 0xC2 && b0 <= 0xDF) { len = 2; cp = b0 & 0x1F; }
    else if (b0 >= 0xE0 && b0 <= 0xEF) {
      len = 3; cp = b0 & 0x0F;
      if (b0 == 0xE0) lo = 0xA0;
      if (b0 == 0xED) hi = 0x9F;
    } else if (b0 >= 0xF0 && b0 <= 0xF4) {
      len = 4; cp = b0 & 0x07;
      if (b0 == 0xF0) lo = 0x90;
      if (b0 == 0xF4) hi = 0x8F;
    } else {
      out.push_back(0xFFFD);
      ++i;
      continue;
    }
    size_t k = 1;
    for (; k < static_cast<size_t>(len) && i + k < n; ++k) {
      const unsigned char bk = s[i + k];
      if (k == 1 ? (bk < lo || bk > hi) : (bk < 0x80 || bk > 0xBF)) break;
      cp = (cp << 6) | (bk & 0x3F);
    }
    if (k == static_cast<size_t>(len)) {
      out.push_back(cp);
    } else {
      out.push_back(0xFFFD);
    }
    i += k;
  }
}

void Encode(char32_t c, std::string& out) {
  if (c < 0x80) {
    out += static_cast<char>(c);
  } else if (c < 0x800) {
    out += static_cast<char>(0xC0 | (c >> 6));
    out += static_cast<char>(0x80 | (c & 0x3F));
  } else if (c < 0x10000) {
    out += static_cast<char>(0xE0 | (c >> 12));
    out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (c & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (c >> 18));
    out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (c & 0x3F));
  }
}

std::string EncodeRange(const char32_t* b, const char32_t* e) {
  std::string out;
  for (; b != e; ++b) Encode(*b, out);
  return out;
}

bool IsAsciiDigit(char32_t c) { return c >= U'0' && c <= U'9'; }
bool IsAsciiAlnum(char32_t c) {
  return IsAsciiDigit(c) || (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z');
}

struct Scratch {
  std::vector<char32_t> cps;
  std::vector<uint32_t> dag_off, dag_end;
  std::vector<double> dag_w;
  std::vector<double> route_p;
  std::vector<uint32_t> route_x;
  std::vector<std::array<double, 4>> v;
  std::vector<std::array<uint8_t, 4>> back;
  std::vector<uint8_t> path;
};

Scratch& ThreadScratch() {
  thread_local Scratch sc;
  return sc;
}

class G2pEngine {
 public:
  G2pEngine(const Data& d, Scratch& sc) : d_(d), sc_(sc), s_(sc.cps.data()) {}

  template <class Tok>
  void Cut(size_t n, Tok&& tok) {
    size_t i = 0;
    while (i < n) {
      const bool han = d_.Flags(s_[i]) & kFlagJiebaHan;
      size_t j = i + 1;
      while (j < n && static_cast<bool>(d_.Flags(s_[j]) & kFlagJiebaHan) == han) ++j;
      if (han) {
        CutDag(i, j, tok);
      } else {

        for (size_t k = i; k < j;) {
          const size_t w = (s_[k] == U'\r' && k + 1 < j && s_[k + 1] == U'\n') ? 2 : 1;
          tok(k, k + w);
          k += w;
        }
      }
      i = j;
    }
  }

  template <class Out>
  void LazyPinyin(size_t a, size_t b, Out& out) {
    size_t i = a;
    while (i < b) {
      const bool hans = d_.Flags(s_[i]) & kFlagHans;
      size_t j = i + 1;
      while (j < b && static_cast<bool>(d_.Flags(s_[j]) & kFlagHans) == hans) ++j;
      if (hans) {
        Mmseg(i, j, out);
      } else {
        out.Raw(i, j);
      }
      i = j;
    }
  }

 private:

  template <class Tok>
  void CutDag(size_t a, size_t b, Tok& tok) {
    const size_t n = b - a;
    const char32_t* s = s_ + a;
    const Trie& t = d_.jieba;

    auto& off = sc_.dag_off;
    auto& end = sc_.dag_end;
    auto& w = sc_.dag_w;
    off.resize(n + 1);
    end.clear();
    w.clear();
    for (size_t k = 0; k < n; ++k) {
      off[k] = static_cast<uint32_t>(end.size());
      uint32_t node = 0;
      for (size_t i = k; i < n; ++i) {
        node = t.Child(node, s[i]);
        if (node == 0) break;
        if (const uint16_t wi = d_.jieba_widx[node]) {
          end.push_back(static_cast<uint32_t>(i));
          w.push_back(d_.jieba_weights[wi]);
        }
      }
      if (end.size() == off[k]) {
        end.push_back(static_cast<uint32_t>(k));
        w.push_back(d_.w_unknown);
      }
    }
    off[n] = static_cast<uint32_t>(end.size());

    auto& rp = sc_.route_p;
    auto& rx = sc_.route_x;
    rp.resize(n + 1);
    rx.resize(n + 1);
    rp[n] = 0.0;
    rx[n] = 0;
    for (size_t idx = n; idx-- > 0;) {
      double best_p = 0.0;
      uint32_t best_x = 0;
      for (uint32_t e = off[idx]; e < off[idx + 1]; ++e) {
        const uint32_t x = end[e];
        const double p = w[e] + rp[x + 1];

        if (e == off[idx] || p >= best_p) {
          best_p = p;
          best_x = x;
        }
      }
      rp[idx] = best_p;
      rx[idx] = best_x;
    }

    size_t x = 0;
    size_t buf = SIZE_MAX;
    while (x < n) {
      const size_t y = rx[x] + 1;
      if (y - x == 1) {
        if (buf == SIZE_MAX) buf = x;
      } else {
        if (buf != SIZE_MAX) {
          FlushBuf(a + buf, a + x, tok);
          buf = SIZE_MAX;
        }
        tok(a + x, a + y);
      }
      x = y;
    }
    if (buf != SIZE_MAX) FlushBuf(a + buf, a + n, tok);
  }

  template <class Tok>
  void FlushBuf(size_t a, size_t b, Tok& tok) {
    if (b - a == 1) {
      tok(a, b);
    } else if (!FreqNonzero(a, b)) {
      FinalsegCut(a, b, tok);
    } else {
      for (size_t k = a; k < b; ++k) tok(k, k + 1);
    }
  }

  bool FreqNonzero(size_t a, size_t b) const {
    uint32_t node = 0;
    for (size_t k = a; k < b; ++k) {
      node = d_.jieba.Child(node, s_[k]);
      if (node == 0) return false;
    }
    return d_.jieba_widx[node] != 0;
  }

  template <class Tok>
  void FinalsegCut(size_t a, size_t b, Tok& tok) {
    size_t i = a;
    while (i < b) {
      const bool han = d_.Flags(s_[i]) & kFlagFinalsegHan;
      size_t j = i + 1;
      while (j < b && static_cast<bool>(d_.Flags(s_[j]) & kFlagFinalsegHan) == han) ++j;
      if (han) {
        Viterbi(i, j, tok);
      } else {
        ReSkip(i, j, tok);
      }
      i = j;
    }
  }

  template <class Tok>
  void ReSkip(size_t a, size_t b, Tok& tok) {
    size_t piece = a, p = a;
    while (p < b) {
      if (!IsAsciiAlnum(s_[p])) {
        ++p;
        continue;
      }
      size_t m = p;
      while (m < b && IsAsciiAlnum(s_[m])) ++m;
      if (m + 1 < b && s_[m] == U'.' && IsAsciiDigit(s_[m + 1])) {
        m += 2;
        while (m < b && IsAsciiDigit(s_[m])) ++m;
      }
      if (m < b && s_[m] == U'%') ++m;
      if (piece < p) tok(piece, p);
      tok(p, m);
      p = piece = m;
    }
    if (piece < b) tok(piece, b);
  }

  template <class Tok>
  void Viterbi(size_t a, size_t b, Tok& tok) {
    const size_t n = b - a;
    auto& v = sc_.v;
    auto& back = sc_.back;
    v.resize(n);
    back.resize(n);
    for (uint8_t y = 0; y < 4; ++y) v[0][y] = d_.start[y] + d_.Emit(y, s_[a]);
    for (size_t t = 1; t < n; ++t) {
      const char32_t c = s_[a + t];
      for (uint8_t y = 0; y < 4; ++y) {
        const double em = d_.Emit(y, c);
        const uint8_t y0a = kPrev[y][0], y0b = kPrev[y][1];

        const double pa = v[t - 1][y0a] + d_.trans[y0a][y] + em;
        const double pb = v[t - 1][y0b] + d_.trans[y0b][y] + em;
        const bool take_a = pa > pb || (pa == pb && y0a > y0b);
        v[t][y] = take_a ? pa : pb;
        back[t][y] = take_a ? y0a : y0b;
      }
    }

    uint8_t state = v[n - 1][kE] > v[n - 1][kS] ? kE : kS;
    auto& path = sc_.path;
    path.resize(n);
    for (size_t t = n; t-- > 0;) {
      path[t] = state;
      if (t > 0) state = back[t][state];
    }

    size_t begin = 0, nexti = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint8_t pos = path[i];
      if (pos == kB) {
        begin = i;
      } else if (pos == kE) {
        tok(a + begin, a + i + 1);
        nexti = i + 1;
      } else if (pos == kS) {
        tok(a + i, a + i + 1);
        nexti = i + 1;
      }
    }
    if (nexti < n) tok(a + nexti, b);
  }

  template <class Out>
  void Mmseg(size_t a, size_t b, Out& out) {
    size_t pos = a;
    while (pos < b) {
      uint32_t node = 0, last_node = 0;
      size_t last_len = 0;
      bool missed = false;
      for (size_t k = pos; k < b; ++k) {
        const uint32_t next = d_.phrase.Child(node, s_[k]);
        if (next == 0) {
          if (last_len) {
            Phrase(last_node, last_len, out);
            pos += last_len;
          } else {
            Char(s_[pos], pos, out);
            pos += 1;
          }
          missed = true;
          break;
        }
        node = next;
        if (d_.phrase_syl_start[node] != kNoPhrase) {
          last_node = node;
          last_len = k - pos + 1;
        }
      }
      if (missed) continue;
      if (last_len) {
        Phrase(last_node, last_len, out);
        pos += last_len;
      } else {
        for (size_t k = pos; k < b; ++k) Char(s_[k], k, out);
        pos = b;
      }
    }
  }

  template <class Out>
  void Phrase(uint32_t node, size_t len, Out& out) const {
    const uint32_t start = d_.phrase_syl_start[node];
    if (start + len > d_.phrase_syls_n) throw std::runtime_error("normaliser: corrupt zh_g2p phrase table");
    for (size_t i = 0; i < len; ++i) out.Dict(d_.Syl(d_.phrase_syls[start + i]));
  }

  template <class Out>
  void Char(char32_t c, size_t at, Out& out) const {
    const uint16_t id = d_.CharSyl(c);
    if (id != kNoSyl) {
      out.Dict(d_.Syl(id));
    } else {
      out.Raw(at, at + 1);
    }
  }

  const Data& d_;
  Scratch& sc_;
  const char32_t* s_;
};

class JoinSink {
 public:
  JoinSink(const Data& d, const char32_t* s, std::string& out) : d_(d), s_(s), out_(out) {}

  void Dict(std::string_view syl) {
    if (!out_.empty()) out_ += ' ';
    out_.append(syl);
  }

  void Raw(size_t b, size_t e) {
    while (b < e && (d_.Flags(s_[b]) & kFlagSpace)) ++b;
    while (e > b && (d_.Flags(s_[e - 1]) & kFlagSpace)) --e;
    if (b == e) return;
    const char32_t c = s_[b];
    const bool punct = e - b == 1 && (c == U',' || c == U'.' || c == U'!' || c == U'?' || c == U':' || c == U';');
    if (!out_.empty() && !punct) out_ += ' ';
    for (size_t i = b; i < e; ++i) Encode(s_[i], out_);
  }

 private:
  const Data& d_;
  const char32_t* s_;
  std::string& out_;
};

class ListSink {
 public:
  ListSink(const char32_t* s, std::vector<std::string>& out) : s_(s), out_(out) {}
  void Dict(std::string_view syl) { out_.emplace_back(syl); }
  void Raw(size_t b, size_t e) { out_.push_back(EncodeRange(s_ + b, s_ + e)); }

 private:
  const char32_t* s_;
  std::vector<std::string>& out_;
};

}

std::string DataPath() { return std::string(NORMALISER_ZH_G2P_DATA_DIR) + "/zh_g2p.bin"; }

void EnsureLoaded() { (void)Instance(); }

std::string G2p(const std::string& utf8) {
  const Data& d = Instance();
  Scratch& sc = ThreadScratch();
  Decode(utf8, sc.cps);
  std::string out;
  out.reserve(utf8.size() * 2);
  G2pEngine eng(d, sc);
  JoinSink sink(d, sc.cps.data(), out);
  eng.Cut(sc.cps.size(), [&](size_t b, size_t e) { eng.LazyPinyin(b, e, sink); });
  return out;
}

std::vector<std::string> JiebaCut(const std::string& utf8) {
  const Data& d = Instance();
  Scratch& sc = ThreadScratch();
  Decode(utf8, sc.cps);
  std::vector<std::string> out;
  G2pEngine eng(d, sc);
  eng.Cut(sc.cps.size(), [&](size_t b, size_t e) {
    out.push_back(EncodeRange(sc.cps.data() + b, sc.cps.data() + e));
  });
  return out;
}

std::vector<std::string> LazyPinyin(const std::string& utf8) {
  const Data& d = Instance();
  Scratch& sc = ThreadScratch();
  Decode(utf8, sc.cps);
  std::vector<std::string> out;
  G2pEngine eng(d, sc);
  ListSink sink(sc.cps.data(), out);
  eng.LazyPinyin(0, sc.cps.size(), sink);
  return out;
}

}
