#include "ja_words.h"

#include "data_dir.h"

#include "mecab.h"
#include "njd.h"
#include "mecab2njd.h"
#include "njd_set_digit.h"
#include "njd_set_pronunciation.h"
#include "text2mecab.h"

#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>

#include <mutex>
#include <stdexcept>

namespace {

struct Dictionary {
    std::mutex mu;
    Mecab mecab{};
    NJD njd{};
    Dictionary() {
        Mecab_initialize(&mecab);
        NJD_initialize(&njd);
        const std::string dir = neutts_japanese_dir();
        if (!Mecab_load(&mecab, dir.c_str())) {
            Mecab_clear(&mecab);
            NJD_clear(&njd);
            throw std::runtime_error("can't load the dictionary in " + dir);
        }
    }
};

}  // namespace

JaWords ja_words(const std::string & text) {
    UErrorCode status = U_ZERO_ERROR;
    const icu::Normalizer2 * nfkc = icu::Normalizer2::getNFKCInstance(status);
    if (U_FAILURE(status)) throw std::runtime_error("no NFKC data");
    std::string in;
    nfkc->normalize(icu::UnicodeString::fromUTF8(text), status).toUTF8String(in);

    static Dictionary & d = *new Dictionary;
    std::lock_guard<std::mutex> lock(d.mu);
    std::vector<char> buf(in.size() * 3 + 1);
    text2mecab(buf.data(), in.c_str());
    Mecab_analysis(&d.mecab, buf.data());
    mecab2njd(&d.njd, Mecab_get_feature(&d.mecab), Mecab_get_size(&d.mecab));
    JaWords out;
    const auto str = [](const char * s) { return std::string(s ? s : ""); };
    for (NJDNode * n = d.njd.head; n; n = n->next) out.cut.push_back(str(NJDNode_get_string(n)));
    njd_set_pronunciation(&d.njd);
    njd_set_digit(&d.njd);
    bool any = false;
    for (NJDNode * n = d.njd.head; n; n = n->next) {
        // JaFrontend::Units' rules
        const bool said = NJDNode_get_mora_size(n) > 0;
        icu::UnicodeString seg = icu::UnicodeString::fromUTF8(str(said ? NJDNode_get_pron(n) : NJDNode_get_string(n))), kept;
        bool lost = false, marks = true;
        for (int32_t i = 0; i < seg.length(); i = seg.moveIndex32(i, 1)) {
            UChar32 c = seg.char32At(i);
            if (said && c == 0x2019) continue;
            if (said && c >= 0x30A1 && c <= 0x30F6) c -= 0x60;
            if (c == 0x30FB || c == 0x2605 || u_isUWhiteSpace(c)) continue;
            lost = lost || (u_hasBinaryProperty(c, UCHAR_IDEOGRAPHIC) && c != 0x3007) ||
                   (c >= 0x30A0 && c <= 0x30FF && c != 0x30FC) || c == 0x3005;
            marks = marks && u_charType(c) == U_MODIFIER_LETTER;
            kept.append(c);
        }
        JaWord w{str(NJDNode_get_string(n)), "", marks && any};
        if (!lost) kept.toUTF8String(w.reading);
        any = any || !w.reading.empty();
        out.read.push_back(std::move(w));
    }
    NJD_refresh(&d.njd);
    Mecab_refresh(&d.mecab);
    return out;
}
