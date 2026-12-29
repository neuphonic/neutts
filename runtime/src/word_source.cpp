#include "word_source.h"

#include "ja_words.h"
#include "written_text.h"

#include "normaliser/base/Normaliser.h"
#ifdef NEUTTS_HAVE_CHINESE
#include "frontend/zh_g2p.h"
#endif

#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/uscript.h>
#include <unicode/unistr.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace neutts_source {
namespace {

struct Cp {
    uint32_t c;
    size_t b, e;   // its bytes
};

// A byte that starts no valid UTF-8 sequence is a character of its own, unequal to any real one.
std::vector<Cp> decode(const std::string & s) {
    std::vector<Cp> out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char b0 = (unsigned char) s[i];
        const int n = b0 < 0x80 ? 1 : (b0 >> 5) == 6 ? 2 : (b0 >> 4) == 14 ? 3 : (b0 >> 3) == 30 ? 4 : 0;
        uint32_t c = n == 1 ? b0 : n == 2 ? b0 & 0x1Fu : n == 3 ? b0 & 0x0Fu : b0 & 0x07u;
        bool ok = n > 0 && i + n <= s.size();
        for (int k = 1; ok && k < n; ++k) {
            const unsigned char bk = (unsigned char) s[i + k];
            ok = (bk & 0xC0) == 0x80;
            c = c << 6 | (bk & 0x3Fu);
        }
        ok = ok && !(n == 2 && c < 0x80) && !(n == 3 && c < 0x800) && !(n == 4 && (c < 0x10000 || c > 0x10FFFF)) &&
             !(c >= 0xD800 && c <= 0xDFFF);
        if (!ok) {
            out.push_back({0x110000u + b0, i, i + 1});
            ++i;
        } else {
            out.push_back({c, i, i + (size_t) n});
            i += (size_t) n;
        }
    }
    return out;
}

// The engine's whitespace (Python's str.split)
bool is_ws(uint32_t c) {
    return c == ' ' || (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x1F) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// Maximal runs without whitespace: [first, second) indices into cps
std::vector<std::pair<int, int>> tokens(const std::vector<Cp> & cps) {
    std::vector<std::pair<int, int>> out;
    int start = -1;
    for (int i = 0; i <= (int) cps.size(); ++i) {
        const bool ws = i == (int) cps.size() || is_ws(cps[(size_t) i].c);
        if (ws && start >= 0) {
            out.emplace_back(start, i);
            start = -1;
        } else if (!ws && start < 0) {
            start = i;
        }
    }
    return out;
}

std::string quote_map(const std::string & text) {   // the engine's
    std::string out;
    for (size_t i = 0; i < text.size();) {
        if (text.compare(i, 3, "\xE2\x80\x98") == 0 || text.compare(i, 3, "\xE2\x80\x99") == 0) {
            out += '\'';
            i += 3;
        } else if (text.compare(i, 3, "\xE2\x80\x9C") == 0 || text.compare(i, 3, "\xE2\x80\x9D") == 0) {
            out += '"';
            i += 3;
        } else {
            out += text[i++];
        }
    }
    return out;
}

// Text compared as the front-end would write it: NFKC and case-folded
std::u32string fold(const std::u32string & s) {
    UErrorCode status = U_ZERO_ERROR;
    static const icu::Normalizer2 * nfkc = icu::Normalizer2::getNFKCInstance(status);
    if (!nfkc || s.empty()) return s;
    icu::UnicodeString u = icu::UnicodeString::fromUTF32(reinterpret_cast<const UChar32 *>(s.data()), (int32_t) s.size());
    status = U_ZERO_ERROR;
    icu::UnicodeString n = nfkc->normalize(u, status);
    if (U_FAILURE(status)) return s;
    n.foldCase();
    std::u32string out((size_t) n.countChar32(), U'\0');
    status = U_ZERO_ERROR;
    n.toUTF32(reinterpret_cast<UChar32 *>(&out[0]), (int32_t) out.size(), status);
    return U_FAILURE(status) ? s : out;
}

class Keys {
  public:
    int id(const std::u32string & k) { return ids_.emplace(k, (int) ids_.size()).first->second; }
    int unique() { return -2 - next_++; }   // equal to nothing
  private:
    std::unordered_map<std::u32string, int> ids_;
    int next_ = 0;
};

// Without accents: English's front-end writes "café" as "cafe"
std::u32string no_accents(const std::u32string & s) {
    UErrorCode status = U_ZERO_ERROR;
    static const icu::Normalizer2 * nfd = icu::Normalizer2::getNFDInstance(status);
    if (!nfd || s.empty()) return s;
    icu::UnicodeString u = icu::UnicodeString::fromUTF32(reinterpret_cast<const UChar32 *>(s.data()), (int32_t) s.size());
    status = U_ZERO_ERROR;
    const icu::UnicodeString n = nfd->normalize(u, status);
    if (U_FAILURE(status)) return s;
    std::u32string out;
    for (int32_t i = 0; i < n.length(); i = n.moveIndex32(i, 1)) {
        const UChar32 c = n.char32At(i);
        if (u_charType(c) != U_NON_SPACING_MARK) out += (char32_t) c;
    }
    return out;
}

// A word's key: folded, without accents, with curly quotes as the engine writes them (straight), and without the
// marks at its ends ("May." is "may")
int word_key(Keys & keys, const std::vector<Cp> & cps, std::pair<int, int> t) {
    std::u32string s;
    for (int i = t.first; i < t.second; ++i) {
        const uint32_t c = cps[(size_t) i].c;
        s += c == 0x2018 || c == 0x2019 ? U'\'' : c == 0x201C || c == 0x201D ? U'"' : (char32_t) c;
    }
    const std::u32string f = no_accents(fold(s));
    size_t a = 0, b = f.size();
    while (a < b && !u_isalnum((UChar32) f[a])) ++a;
    while (b > a && !u_isalnum((UChar32) f[b - 1])) --b;
    return keys.id(a < b ? f.substr(a, b - a) : f);
}

enum class Script { kOther, kChinese, kJapanese };

// Per character keys. Chinese: the front-end's sentence marks, and a mark inside a number matches nothing (the number
// is read out). Japanese: katakana as hiragana, as readings are written.
std::vector<int> char_keys(Keys & keys, const std::vector<Cp> & cps, Script script) {
    std::vector<int> out(cps.size());
    for (size_t i = 0; i < cps.size(); ++i) {
        uint32_t c = cps[i].c;
        if (script == Script::kChinese) {
            static const std::pair<uint32_t, uint32_t> marks[] = {{0x3001, ','}, {0x3002, '.'}, {0xFF01, '!'},
                                                                  {0xFF1F, '?'}, {0xFF1A, ','}, {0xFF1B, ','},
                                                                  {0x2026, '.'}, {':', ','},    {';', ','}};
            const bool alnum = c < 0x110000 && u_isalnum((UChar32) c);
            if (!alnum && i > 0 && i + 1 < cps.size() && cps[i - 1].c < 0x110000 && u_isdigit((UChar32) cps[i - 1].c) &&
                cps[i + 1].c < 0x110000 && u_isdigit((UChar32) cps[i + 1].c)) {
                out[i] = keys.unique();
                continue;
            }
            for (const auto & m : marks)
                if (c == m.first) c = m.second;
            // brackets and quotes are read as pauses: ","
            static const uint32_t pauses[] = {'(', ')', '[', ']', '"', 0xFF08, 0xFF09, 0x3010, 0x3011, 0x300C,
                                              0x300D, 0x300E, 0x300F, 0x201C, 0x201D, 0x00AB, 0x00BB};
            for (const uint32_t m : pauses)
                if (c == m) c = ',';
        }
        if (is_ws(c)) {   // spaces move around (", 2025 " for "，2025 "): no anchor
            out[i] = keys.unique();
            continue;
        }
        if (c >= 0x110000) {
            out[i] = keys.id(std::u32string(1, (char32_t) c));
            continue;
        }
        std::u32string f = fold(std::u32string(1, (char32_t) c));
        if (script == Script::kJapanese)
            for (char32_t & k : f)
                if (k >= 0x30A1 && k <= 0x30F6) k -= 0x60;
        out[i] = keys.id(f);
    }
    return out;
}

// Pairs (i, j) with a[i] == b[j] of a longest common subsequence, in order. Past a size where that costs too much, a
// greedy match within a window.
std::vector<std::pair<int, int>> common(const std::vector<int> & a, const std::vector<int> & b) {
    std::vector<std::pair<int, int>> out;
    const int na = (int) a.size(), nb = (int) b.size();
    int lo = 0;
    while (lo < na && lo < nb && a[(size_t) lo] == b[(size_t) lo]) {
        out.emplace_back(lo, lo);
        ++lo;
    }
    int ha = na, hb = nb;
    std::vector<std::pair<int, int>> tail;
    while (ha > lo && hb > lo && a[(size_t) ha - 1] == b[(size_t) hb - 1]) tail.emplace_back(--ha, --hb);
    const int n = ha - lo, m = hb - lo;
    constexpr int64_t kCells = 4'000'000;
    if (n > 0 && m > 0 && (int64_t) (n + 1) * (m + 1) <= kCells) {
        // L[i][j]: the longest common subsequence of a[lo + i..ha) and b[lo + j..hb)
        std::vector<uint16_t> L((size_t) (n + 1) * (size_t) (m + 1), 0);
        auto at = [&](int i, int j) -> uint16_t & { return L[(size_t) i * (size_t) (m + 1) + (size_t) j]; };
        for (int i = n - 1; i >= 0; --i)
            for (int j = m - 1; j >= 0; --j)
                at(i, j) = a[(size_t) (lo + i)] == b[(size_t) (lo + j)] ? (uint16_t) (at(i + 1, j + 1) + 1)
                                                                        : std::max(at(i + 1, j), at(i, j + 1));
        for (int i = 0, j = 0; i < n && j < m;) {
            if (a[(size_t) (lo + i)] == b[(size_t) (lo + j)]) {
                out.emplace_back(lo + i, lo + j);
                ++i, ++j;
            } else if (at(i + 1, j) >= at(i, j + 1)) {
                ++i;
            } else {
                ++j;
            }
        }
    } else if (n > 0 && m > 0) {
        constexpr int kWindow = 64;
        int i = lo;
        for (int j = lo; j < hb && i < ha; ++j) {
            for (int k = i; k < ha && k < i + kWindow; ++k) {
                if (a[(size_t) k] == b[(size_t) j]) {
                    out.emplace_back(k, j);
                    i = k + 1;
                    break;
                }
            }
        }
    }
    out.insert(out.end(), tail.rbegin(), tail.rend());
    return out;
}

// Moves the matches of words that b also has elsewhere between the matches around them (Spanish "35 y su" read "treinta
// y cinco y su"): next to a match of the neighbouring word of a, else to where b is about as far on as a.
void settle(const std::vector<int> & a, const std::vector<int> & b, std::vector<std::pair<int, int>> & matches) {
    for (int m = (int) matches.size() - 1; m >= 0; --m) {
        const auto [i, j] = matches[(size_t) m];
        const auto [pi, pj] = m > 0 ? matches[(size_t) m - 1] : std::pair<int, int>{-1, -1};
        const auto [qi, qj] = m + 1 < (int) matches.size() ? matches[(size_t) m + 1]
                                                           : std::pair<int, int>{(int) a.size(), (int) b.size()};
        const double at = pj + (double) (i - pi) * (qj - pj) / (qi - pi);
        const auto off = [&](int k) {
            return (qi == i + 1 && qj == k + 1) || (pi == i - 1 && pj == k - 1) ? -1.0 : std::fabs(k - at);
        };
        int best = j;
        for (int k = pj + 1; k < qj; ++k)
            if (b[(size_t) k] == a[(size_t) i] && off(k) < off(best)) best = k;
        matches[(size_t) m].second = best;
    }
}

// Per element of b, the elements of a it came from [first, second], or {-1, -1}. A matched element comes from its
// match; a changed run from the whole run of a it replaced; an added run from the element of a before it (or the first).
std::vector<std::pair<int, int>> block_map(int na, int nb, const std::vector<std::pair<int, int>> & matches) {
    std::vector<std::pair<int, int>> out((size_t) nb, {-1, -1});
    int pi = -1, pj = -1;
    auto fill = [&](int qi, int qj) {
        if (qj - pj <= 1) return;
        std::pair<int, int> r{-1, -1};
        if (qi - pi > 1) r = {pi + 1, qi - 1};
        else if (pi >= 0) r = {pi, pi};
        else if (na > 0) r = {0, 0};
        for (int j = pj + 1; j < qj; ++j) out[(size_t) j] = r;
    };
    for (const auto & [i, j] : matches) {
        fill(i, j);
        out[(size_t) j] = {i, i};
        pi = i, pj = j;
    }
    fill(na, nb);
    return out;
}

// Pieces of p that are read as one: a number (with the marks inside it), a word in Latin letters, else a character
// other than a space. [first, second) characters of p, per piece.
std::vector<std::pair<int, int>> pieces(const std::vector<Cp> & p) {
    auto digit = [](uint32_t c) { return c < 0x110000 && u_isdigit((UChar32) c); };
    auto latin = [](uint32_t c) {
        UErrorCode status = U_ZERO_ERROR;
        return c < 0x110000 && u_isalpha((UChar32) c) && uscript_getScript((UChar32) c, &status) == USCRIPT_LATIN &&
               U_SUCCESS(status);
    };
    std::vector<std::pair<int, int>> out;
    const int n = (int) p.size();
    for (int i = 0; i < n;) {
        int j = i + 1;
        if (is_ws(p[(size_t) i].c)) {
            i = j;
            continue;
        }
        if (digit(p[(size_t) i].c)) {
            while (j < n && (digit(p[(size_t) j].c) ||
                             ((p[(size_t) j].c == '.' || p[(size_t) j].c == ',') && j + 1 < n && digit(p[(size_t) j + 1].c))))
                ++j;
        } else if (latin(p[(size_t) i].c)) {
            while (j < n && latin(p[(size_t) j].c)) ++j;
        }
        out.emplace_back(i, j);
        i = j;
    }
    return out;
}

// Per unit, the characters of p it reads, [first, second) (empty: none). r is the units' characters in order, unit_of[k]
// the unit of r[k], matches the equal characters (p, r). Matched characters anchor a unit to their pieces of p. The
// pieces between two anchors go to the units around and between them, by where they fall in those units' unmatched
// characters; a piece at a border goes to both units.
std::vector<std::pair<int, int>> spread(const std::vector<int> & unit_of, int n_units,
                                        const std::vector<std::pair<int, int>> & matches, const std::vector<Cp> & p) {
    const std::vector<std::pair<int, int>> pcs = pieces(p);
    std::vector<int> piece_of(p.size(), -1);
    std::vector<double> size(pcs.size());   // about how long each piece takes to read, in kana
    std::vector<char> readable(pcs.size(), 0);
    for (size_t k = 0; k < pcs.size(); ++k) {
        for (int i = pcs[k].first; i < pcs[k].second; ++i) {
            piece_of[(size_t) i] = (int) k;
            const uint32_t c = p[(size_t) i].c;
            const bool wide = c < 0x110000 && (u_hasBinaryProperty((UChar32) c, UCHAR_IDEOGRAPHIC) || u_isdigit((UChar32) c));
            size[k] += wide ? 2.0 : 1.0;
            readable[k] = readable[k] || wide || (c < 0x110000 && u_isalnum((UChar32) c));
        }
    }
    const size_t nu = (size_t) n_units;
    std::vector<int> first(nu, -1), last(nu, -1), lead(nu, 0), tail(nu, 0), len(nu, 0);
    std::vector<int> matched_at(unit_of.size(), -1);
    for (const auto & [i, j] : matches) matched_at[(size_t) j] = piece_of[(size_t) i];   // -1: a space
    for (size_t k = 0; k < unit_of.size(); ++k) {
        const size_t u = (size_t) unit_of[k];
        ++len[u];
        if (matched_at[k] >= 0) {
            if (first[u] < 0) first[u] = matched_at[k];
            last[u] = matched_at[k];
            tail[u] = 0;
        } else if (first[u] < 0) {
            ++lead[u];
        } else {
            ++tail[u];
        }
    }
    std::vector<std::pair<int, int>> got(nu, {-1, -1});   // pieces [first, last]
    auto take = [&](size_t u, int lo, int hi) {
        if (lo > hi) return;
        got[u] = got[u].first < 0 ? std::pair<int, int>{lo, hi}
                                  : std::pair<int, int>{std::min(got[u].first, lo), std::max(got[u].second, hi)};
    };
    for (size_t u = 0; u < nu; ++u)
        if (first[u] >= 0) take(u, first[u], last[u]);
    // between anchored units a and b (-1 and n_units: the text's ends), the unanchored units a+1..b-1
    const int np = (int) pcs.size();
    for (int a = -1; a < n_units;) {
        int b = a + 1;
        while (b < n_units && first[(size_t) b] < 0) ++b;
        const int g0 = a >= 0 ? last[(size_t) a] + 1 : 0, g1 = b < n_units ? first[(size_t) b] : np;
        const int gap = g1 - g0;
        std::vector<std::pair<int64_t, int>> w;   // (weight, unit): a's tail, the units between, b's lead
        if (a >= 0) w.emplace_back(tail[(size_t) a], a);
        for (int u = a + 1; u < b; ++u) w.emplace_back(len[(size_t) u], u);
        if (b < n_units) w.emplace_back(lead[(size_t) b], b);
        int64_t total = 0;
        for (const auto & x : w) total += x.first;
        if (gap > 0 && total == 0 && (a >= 0 || b < n_units)) {   // read by the unit after them (or before)
            int lo = -1, hi = -1;
            for (int k = g0; k < g1; ++k)
                if (readable[(size_t) k]) hi = k, lo = lo < 0 ? k : lo;
            if (lo >= 0) take((size_t) (b < n_units ? b : a), b < n_units ? lo : g0, b < n_units ? g1 - 1 : hi);
        } else if (gap > 0 && total > 0) {
            // the units' unmatched characters and the gap's pieces laid end to end, each scaled to the same length
            std::vector<double> edge(1, 0.0);
            for (int k = g0; k < g1; ++k) edge.push_back(edge.back() + size[(size_t) k]);
            const double scale = edge.back() / (double) total;
            int64_t at = 0;
            int from = 0;
            for (const auto & [weight, u] : w) {
                if (weight > 0) {
                    const double x0 = at * scale, x1 = (at + weight) * scale;
                    int lo = -1, hi = -1;
                    while (from < gap && edge[(size_t) from + 1] <= x0) ++from;
                    for (int k = from; k < gap && edge[(size_t) k] < x1; ++k) {
                        const double overlap = std::min(x1, edge[(size_t) k + 1]) - std::max(x0, edge[(size_t) k]);
                        if (overlap > 1e-9 * edge.back()) {
                            if (lo < 0) lo = k;
                            hi = k;
                        }
                    }
                    if (lo >= 0) take((size_t) u, g0 + lo, g0 + hi);
                }
                at += weight;
            }
        }
        a = b;
    }
    std::vector<std::pair<int, int>> out(nu, {0, 0});
    for (size_t u = 0; u < nu; ++u)
        if (got[u].first >= 0) out[u] = {pcs[(size_t) got[u].first].first, pcs[(size_t) got[u].second].second};
    return out;
}

// p's characters [first, second) -> bytes of raw, through map (per character of p: characters of raw); {0, 0}: none
Range to_raw(std::pair<int, int> span, const std::vector<std::pair<int, int>> & map, const std::vector<Cp> & raw) {
    int lo = -1, hi = -1;
    for (int k = span.first; k < span.second && k < (int) map.size(); ++k) {
        const auto [a, b] = map[(size_t) k];
        if (a < 0) continue;
        lo = lo < 0 ? a : std::min(lo, a);
        hi = std::max(hi, b);
    }
    while (lo >= 0 && lo < hi && is_ws(raw[(size_t) lo].c)) ++lo;
    while (hi > lo && is_ws(raw[(size_t) hi].c)) --hi;
    if (lo < 0 || is_ws(raw[(size_t) lo].c)) return {0, 0};   // nothing, or only spaces
    return {raw[(size_t) lo].b, raw[(size_t) hi].e};
}

// Units (token ranges of `text`) spread over the characters of `p`
std::vector<std::pair<int, int>> spread_units(Keys & keys, const std::vector<Cp> & text_cps,
                                              const std::vector<std::pair<int, int>> & units, const std::vector<Cp> & p,
                                              const std::vector<int> & p_keys, Script script) {
    std::vector<Cp> r;
    std::vector<int> unit_of;
    for (size_t u = 0; u < units.size(); ++u)
        for (int k = units[u].first; k < units[u].second; ++k) {
            r.push_back(text_cps[(size_t) k]);
            unit_of.push_back((int) u);
        }
    std::vector<int> r_keys = char_keys(keys, r, script);
    if (script == Script::kJapanese) {   // the particles は, へ and を, read わ, え and お
        static const std::pair<char32_t, char32_t> particles[] = {{U'\u308F', U'\u306F'}, {U'\u3048', U'\u3078'},
                                                                  {U'\u304A', U'\u3092'}};
        for (size_t u = 0, k = 0; u < units.size(); ++u) {
            const int n = units[u].second - units[u].first;
            for (const auto & [read, written] : particles)
                if (n == 1 && r[k].c == read) r_keys[k] = keys.id(std::u32string(1, written));
            k += (size_t) n;
        }
    }
    return spread(unit_of, (int) units.size(), common(p_keys, r_keys), p);
}

#if defined(NEUTTS_HAVE_CHINESE) || defined(NEUTTS_HAVE_JAPANESE)
// Text put together from pieces, each read from characters [first, second) of another text.
struct Joined {
    std::string text;
    std::vector<std::pair<int, int>> from;   // per byte of text

    void put(const std::string & s, std::pair<int, int> src) {
        text += s;
        from.insert(from.end(), s.size(), src);
    }
    // per whitespace unit of text, the characters it is read from
    std::vector<std::pair<int, int>> units() const {
        const std::vector<Cp> j = decode(text);
        std::vector<std::pair<int, int>> out;
        for (const auto & t : tokens(j)) {
            int lo = -1, hi = -1;
            for (size_t byte = j[(size_t) t.first].b; byte < j[(size_t) t.second - 1].e; ++byte) {
                lo = lo < 0 ? from[byte].first : std::min(lo, from[byte].first);
                hi = std::max(hi, from[byte].second);
            }
            out.emplace_back(lo, hi);
        }
        return out;
    }
};
#endif

#ifdef NEUTTS_HAVE_JAPANESE
// The readings of `pre`, each with the characters of pre it reads, from the dictionary's words (ja_words); false if
// they aren't `norm`.
bool japanese_units(const std::string & pre, const std::vector<int> & pre_keys, const std::string & norm, Keys & keys,
                    std::vector<std::pair<int, int>> & out) {
    const JaWords ja = ja_words(pre);
    // the words as the dictionary cut them, and as they are read: "2025" is cut 2|0|2|5 and read 二|千|二|十|五
    std::string cut, read;
    for (const std::string & w : ja.cut) cut += w;
    for (const JaWord & w : ja.read) read += w.written;
    const std::vector<Cp> cut_cps = decode(cut), read_cps = decode(read);
    const auto to_pre = block_map((int) pre_keys.size(), (int) cut_cps.size(),
                                  common(pre_keys, char_keys(keys, cut_cps, Script::kJapanese)));
    const auto digit = [](uint32_t c) { return c >= 0xFF10 && c <= 0xFF19; };
    const auto number_keys = [&](const std::vector<Cp> & cps) {
        static const char32_t kanji[] = U"〇一二三四五六七八九";
        std::vector<int> k;
        for (const Cp & c : cps) k.push_back(keys.id(std::u32string(1, digit(c.c) ? kanji[c.c - 0xFF10] : (char32_t) c.c)));
        return k;
    };
    const auto to_cut = block_map((int) cut_cps.size(), (int) read_cps.size(),
                                  common(number_keys(cut_cps), number_keys(read_cps)));
    // a number in digits is read as a whole
    std::vector<std::pair<int, int>> whole;
    for (int i = 0; i < (int) cut_cps.size(); ++i) whole.emplace_back(i, i);
    for (int i = 0; i < (int) cut_cps.size();) {
        int j = i;
        while (j < (int) cut_cps.size() &&
               (digit(cut_cps[(size_t) j].c) || (j > i && (cut_cps[(size_t) j].c == 0xFF0E || cut_cps[(size_t) j].c == 0xFF0C) &&
                                                 j + 1 < (int) cut_cps.size() && digit(cut_cps[(size_t) j + 1].c))))
            ++j;
        for (int k = i; k < j; ++k) whole[(size_t) k] = {i, j - 1};
        i = std::max(j, i + 1);
    }
    Joined joined;
    size_t at = 0;
    for (const JaWord & w : ja.read) {
        const size_t n = decode(w.written).size();
        std::pair<int, int> src{-1, -1};
        for (size_t k = at; k < at + n; ++k) {
            const auto [a, b] = to_cut[k];
            if (a < 0) continue;
            for (int i = whole[(size_t) a].first; i <= whole[(size_t) b].second; ++i) {
                const auto [c, d] = to_pre[(size_t) i];
                if (c < 0) continue;
                src = {src.first < 0 ? c : std::min(src.first, c), std::max(src.second, d + 1)};
            }
        }
        at += n;
        if (w.reading.empty()) continue;
        if (src.first < 0) return false;
        if (!joined.text.empty() && !w.joins) joined.put(" ", src);
        joined.put(w.reading, src);
    }
    if (joined.text != norm) return false;
    out = joined.units();
    return true;
}
#endif

#ifdef NEUTTS_HAVE_CHINESE
// The pinyin of `pre` as the front-end joins it, each syllable with the characters of pre it reads; false if that
// isn't `norm`.
bool chinese_units(const std::string & pre, const std::string & norm, std::vector<std::pair<int, int>> & out) {
    const std::vector<Cp> p = decode(pre);
    Joined joined;
    int at = 0;
    for (const std::string & word : normaliser::frontend::zh::JiebaCut(pre)) {
        const std::vector<Cp> w = decode(word);
        if (at + (int) w.size() > (int) p.size()) return false;
        for (size_t k = 0; k < w.size(); ++k)
            if (w[k].c != p[(size_t) at + k].c) return false;
        int c = 0;
        for (const std::string & item : normaliser::frontend::zh::LazyPinyin(word)) {
            const std::vector<Cp> it = decode(item);
            bool same = c + (int) it.size() <= (int) w.size() && !it.empty();
            for (size_t k = 0; same && k < it.size(); ++k) same = it[k].c == w[(size_t) c + k].c;
            if (!same) {   // a syllable: one character
                if (c >= (int) w.size()) return false;
                if (!joined.text.empty()) joined.put(" ", {at + c, at + c + 1});
                joined.put(item, {at + c, at + c + 1});
                ++c;
                continue;
            }
            int b = 0, e = (int) it.size();
            while (b < e && is_ws(it[(size_t) b].c)) ++b;
            while (e > b && is_ws(it[(size_t) e - 1].c)) --e;
            if (b < e) {
                const uint32_t c0 = it[(size_t) b].c;
                const bool mark = e - b == 1 && (c0 == ',' || c0 == '.' || c0 == '!' || c0 == '?' || c0 == ':' || c0 == ';');
                if (!joined.text.empty() && !mark) joined.put(" ", {at + c + b, at + c + b + 1});
                for (int k = b; k < e; ++k)
                    joined.put(item.substr(it[(size_t) k].b, it[(size_t) k].e - it[(size_t) k].b), {at + c + k, at + c + k + 1});
            }
            c += (int) it.size();
        }
        if (c != (int) w.size()) return false;
        at += (int) w.size();
    }
    if (at != (int) p.size() || joined.text != norm) return false;
    out = joined.units();
    return true;
}
#endif

}  // namespace

std::vector<Range> word_sources(const std::string & raw, const std::string & norm, const std::string & iso,
                                const normaliser::Normaliser * n, const std::vector<std::string> & words) noexcept {
    try {
        Keys keys;
        const std::vector<Cp> raw_cps = decode(raw), norm_cps = decode(norm);
        const std::vector<std::pair<int, int>> raw_tok = tokens(raw_cps);
        std::vector<std::pair<int, int>> units = tokens(norm_cps);

        // each word's units: the engine joins them with a space
        std::vector<std::pair<int, int>> word_units;
        bool aligned = true;
        for (size_t w = 0, u = 0; w < words.size(); ++w) {
            const size_t u0 = u;
            size_t from = 0;
            for (;;) {
                const size_t sp = words[w].find(' ', from);
                const std::string piece = words[w].substr(from, sp == std::string::npos ? std::string::npos : sp - from);
                aligned = aligned && u < units.size() &&
                          quote_map(norm.substr(norm_cps[(size_t) units[u].first].b,
                                                norm_cps[(size_t) units[u].second - 1].e -
                                                    norm_cps[(size_t) units[u].first].b)) == piece;
                ++u;
                if (sp == std::string::npos) break;
                from = sp + 1;
            }
            word_units.emplace_back((int) u0, (int) u);
        }

        // per unit, the bytes of raw it reads ({0, 0}: none found)
        std::vector<Range> unit_raw;
        const bool cjk = iso == "zh" || iso == "ja";
        if (!aligned) {   // the words themselves, spread over raw
            std::string text;
            for (const std::string & w : words) text += (text.empty() ? "" : " ") + w;
            const std::vector<Cp> t = decode(text);
            units = tokens(t);
            const Script s = iso == "ja" ? Script::kJapanese : iso == "zh" ? Script::kChinese : Script::kOther;
            const auto spans = spread_units(keys, t, units, raw_cps, char_keys(keys, raw_cps, s), s);
            std::vector<std::pair<int, int>> self(raw_cps.size());
            for (size_t k = 0; k < raw_cps.size(); ++k) self[k] = {(int) k, (int) k};
            for (const auto & sp : spans) unit_raw.push_back(to_raw(sp, self, raw_cps));
            word_units.clear();
            for (size_t w = 0, u = 0; w < words.size(); ++w) {
                const size_t k = (size_t) std::count(words[w].begin(), words[w].end(), ' ') + 1;
                word_units.emplace_back((int) u, (int) (u + k));
                u += k;
            }
        } else if (!cjk) {   // word by word, as the front-end rewrites whole words
            std::vector<int> a, b;
            for (const auto & t : raw_tok) a.push_back(word_key(keys, raw_cps, t));
            for (const auto & t : units) b.push_back(word_key(keys, norm_cps, t));
            auto matches = common(a, b);
            settle(a, b, matches);
            auto map = block_map((int) a.size(), (int) b.size(), matches);
            std::vector<char> equal(b.size(), 0), covered(a.size(), 0);
            std::vector<int> match_of(a.size(), -1);
            for (const auto & m : matches) {
                equal[(size_t) m.second] = 1;
                match_of[(size_t) m.first] = m.second;
            }
            // Words added just before a kept word that starts with a symbol go with it ("+-key" read "plus key").
            for (size_t m = 1; m < matches.size(); ++m) {
                const auto [pi, pj] = matches[m - 1];
                const auto [qi, qj] = matches[m];
                if (qi != pi + 1 || qj - pj <= 1) continue;
                const uint32_t c = raw_cps[(size_t) raw_tok[(size_t) qi].first].c;
                if (c >= 0x110000 || u_isalnum((UChar32) c)) continue;
                const int8_t type = (int8_t) u_charType((UChar32) c);
                if (type != U_MATH_SYMBOL && type != U_CURRENCY_SYMBOL && type != U_MODIFIER_SYMBOL &&
                    type != U_OTHER_SYMBOL && c != '#' && c != '%' && c != '&' && c != '@' && c != '*')
                    continue;
                for (int j = pj + 1; j < qj; ++j) map[(size_t) j] = {qi, qi};
            }
            // A word left out between a kept one and one the front-end added ("3 May." read "May third.") goes with
            // them.
            for (const auto & [lo, hi] : map)
                for (int i = std::max(lo, 0); i <= hi; ++i) covered[(size_t) i] = 1;
            for (int s0 = 0; s0 < (int) a.size();) {
                if (covered[(size_t) s0]) {
                    ++s0;
                    continue;
                }
                int e0 = s0;
                bool spoken = false, marks = true, number = false;
                for (; e0 < (int) a.size() && !covered[(size_t) e0]; ++e0) {
                    for (int k = raw_tok[(size_t) e0].first; k < raw_tok[(size_t) e0].second; ++k) {
                        const uint32_t c = raw_cps[(size_t) k].c;
                        spoken = spoken || (c < 0x110000 && u_isalnum((UChar32) c));
                        number = number || (c < 0x110000 && u_isdigit((UChar32) c));
                        marks = marks && c < 0x110000 && u_ispunct((UChar32) c);
                    }
                }
                // Marks on their own ("oui !") go with the word before them, as the front-end reads them.
                const int sides[2] = {marks ? s0 - 1 : e0, marks ? e0 : s0 - 1};
                for (const int side : sides) {
                    if (!(spoken || marks) || side < 0 || side >= (int) a.size()) continue;
                    bool added = marks;
                    for (size_t j = 0; j < map.size(); ++j)
                        added = added || (!equal[j] && map[j].first <= side && side <= map[j].second);
                    if (!added && number && !marks && side == e0) {
                        // The kept word is followed by a changed run read from later words ("1 May, Dr." read "May
                        // first, Doctor"): the left-out number, the kept one and that run are one part. Further kept
                        // words with the same pattern join too when the chain ends at a word with an added reading
                        // ("3 May, 4 May, 5 May." read "May third, May fourth, May fifth.").
                        int hi = -1, first_hi = -1;
                        bool closed = false;
                        for (int k = side; k < (int) a.size(); ++k) {
                            const int j = match_of[(size_t) k];
                            if (j < 0 || j + 1 >= (int) b.size() || equal[(size_t) j + 1] || map[(size_t) j + 1].first < k)
                                break;
                            const auto next = map[(size_t) j + 1];
                            hi = std::max(hi, next.second);
                            if (first_hi < 0) first_hi = hi;
                            if (next.first == k) {
                                closed = true;
                                break;
                            }
                            k = next.second;
                        }
                        if (!closed) hi = first_hi;
                        if (hi > side) {
                            const std::pair<int, int> R{s0, hi};
                            for (auto & r : map)
                                if (r.first >= 0 && r.first <= R.second && r.second >= R.first)
                                    r = {std::min(r.first, R.first), std::max(r.second, R.second)};
                            for (int k = R.first; k <= R.second; ++k) covered[(size_t) k] = 1;
                            break;
                        }
                    }
                    if (!added) continue;
                    for (auto & r : map)
                        if (r.first <= side && side <= r.second) r = {std::min(r.first, s0), std::max(r.second, e0 - 1)};
                    break;
                }
                s0 = e0;
            }
            for (const auto & [lo, hi] : map) {
                unit_raw.push_back(lo < 0 ? Range{0, 0}
                                          : Range{raw_cps[(size_t) raw_tok[(size_t) lo].first].b,
                                                  raw_cps[(size_t) raw_tok[(size_t) hi].second - 1].e});
            }
        } else {   // character by character, through the front-end's text before its readings
            const Script s = iso == "ja" ? Script::kJapanese : Script::kChinese;
            std::string pre = raw;
            bool have_pre = false;
            if (n) {
                try {
                    pre = n->Process(neutts_written_text(raw, iso), false);
                    have_pre = true;
                } catch (...) {
                    pre = raw;
                }
            }
            const std::vector<Cp> pre_cps = decode(pre);
            const std::vector<int> pre_keys = char_keys(keys, pre_cps, s);
            std::vector<std::pair<int, int>> unit_pre;
            bool exact = false;
#ifdef NEUTTS_HAVE_CHINESE
            if (iso == "zh" && have_pre) {
                try {
                    exact = chinese_units(pre, norm, unit_pre) && unit_pre.size() == units.size();
                } catch (...) {
                    exact = false;
                }
            }
#endif
#ifdef NEUTTS_HAVE_JAPANESE
            if (iso == "ja" && have_pre) {
                try {
                    exact = japanese_units(pre, pre_keys, norm, keys, unit_pre) && unit_pre.size() == units.size();
                } catch (...) {
                    exact = false;
                }
            }
#endif
            (void) have_pre;
            if (!exact) unit_pre = spread_units(keys, norm_cps, units, pre_cps, pre_keys, s);
            const auto pre_map = block_map((int) raw_cps.size(), (int) pre_cps.size(),
                                           common(char_keys(keys, raw_cps, s), pre_keys));
            for (const auto & sp : unit_pre) unit_raw.push_back(to_raw(sp, pre_map, raw_cps));
        }

        // per word: its units' bytes; a word without any takes the one before's (or after's)
        std::vector<Range> out(words.size(), {0, 0});
        std::vector<char> found(words.size(), 0);
        for (size_t w = 0; w < words.size(); ++w) {
            for (int u = word_units[w].first; u < word_units[w].second && u < (int) unit_raw.size(); ++u) {
                const Range r = unit_raw[(size_t) u];
                if (r.second <= r.first) continue;
                out[w] = found[w] ? Range{std::min(out[w].first, r.first), std::max(out[w].second, r.second)} : r;
                found[w] = 1;
            }
        }
        int prev = -1, first = -1;
        for (size_t w = 0; w < words.size(); ++w) {
            if (found[w]) {
                prev = (int) w;
                if (first < 0) first = (int) w;
            } else if (prev >= 0) {
                out[w] = out[(size_t) prev];
            }
        }
        for (int w = 0; w < first; ++w) out[(size_t) w] = out[(size_t) first];
        if (first < 0 && !raw_tok.empty()) {   // nothing found: the whole text
            const Range all{raw_cps[(size_t) raw_tok.front().first].b, raw_cps[(size_t) raw_tok.back().second - 1].e};
            std::fill(out.begin(), out.end(), all);
        }
        for (size_t w = 1; w < out.size(); ++w) {
            out[w].first = std::max(out[w].first, out[w - 1].first);
            out[w].second = std::max({out[w].second, out[w].first, out[w - 1].second});
        }
        return out;
    } catch (...) {   // the whole text
        const size_t b = raw.find_first_not_of(" \t\n\r"), e = raw.find_last_not_of(" \t\n\r");
        try {
            return std::vector<Range>(words.size(), b == std::string::npos ? Range{0, 0} : Range{b, e + 1});
        } catch (...) {
            return {};
        }
    }
}

}  // namespace neutts_source
