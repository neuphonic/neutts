#include "normaliser/frontend/JaFrontend.h"

#include "frontend/py_unicode.h"

#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>

#include "mecab.h"
#include "njd.h"
#include "mecab2njd.h"
#include "njd_set_digit.h"
#include "njd_set_pronunciation.h"
#include "text2mecab.h"

namespace normaliser::frontend {

namespace {

struct NjdFeature {
  std::string string;
  std::string pron;
  int mora_size;
};

class OpenJTalkEngine {
 public:
  OpenJTalkEngine() {
    Mecab_initialize(&mecab_);
    NJD_initialize(&njd_);

    const std::string dir = NORMALISER_OPENJTALK_DICT_DIR;
    if (!Mecab_load(&mecab_, dir.c_str())) {
      Mecab_clear(&mecab_);
      NJD_clear(&njd_);
      throw std::runtime_error("JaFrontend: can't load the dictionary in " + dir);
    }
  }

  ~OpenJTalkEngine() {
    Mecab_clear(&mecab_);
    NJD_clear(&njd_);
  }

  OpenJTalkEngine(const OpenJTalkEngine&) = delete;
  OpenJTalkEngine& operator=(const OpenJTalkEngine&) = delete;

  std::vector<NjdFeature> RunFrontend(const std::string& text) {
    std::lock_guard<std::mutex> lock(mutex_);

    std::vector<char> buff(text.size() * 3 + 1);
    text2mecab(buff.data(), text.c_str());
    Mecab_analysis(&mecab_, buff.data());
    mecab2njd(&njd_, Mecab_get_feature(&mecab_), Mecab_get_size(&mecab_));
    njd_set_pronunciation(&njd_);
    njd_set_digit(&njd_);

    std::vector<NjdFeature> out;
    for (NJDNode* node = njd_.head; node != nullptr; node = node->next) {
      const char* s = NJDNode_get_string(node);
      const char* p = NJDNode_get_pron(node);
      out.push_back({s ? s : "", p ? p : "", NJDNode_get_mora_size(node)});
    }

    NJD_refresh(&njd_);
    Mecab_refresh(&mecab_);
    return out;
  }

 private:
  std::mutex mutex_;
  Mecab mecab_{};
  NJD njd_{};
};

OpenJTalkEngine& Engine() {
  static OpenJTalkEngine* engine = new OpenJTalkEngine();
  return *engine;
}

std::string Kata2Hira(const std::string& utf8) {
  icu::UnicodeString in = icu::UnicodeString::fromUTF8(utf8);
  icu::UnicodeString out;
  for (int32_t i = 0; i < in.length(); ++i) {
    UChar c = in[i];
    if (c >= 0x30A1 && c <= 0x30F6) {
      out.append(static_cast<UChar>(c - 0x60));
    } else {
      out.append(c);
    }
  }
  std::string result;
  out.toUTF8String(result);
  return result;
}

std::string StripDevoicedMarker(const std::string& s) {
  static constexpr char kMarker[] = "\xE2\x80\x99";
  std::string out = s;
  size_t pos = 0;
  while ((pos = out.find(kMarker, pos)) != std::string::npos) out.erase(pos, 3);
  return out;
}

std::string StripUnicodeWs(const std::string& s) {
  icu::UnicodeString us = icu::UnicodeString::fromUTF8(s);
  int32_t start = 0;
  int32_t end = us.length();
  while (start < end && py::IsSpace(us.char32At(start))) start = us.moveIndex32(start, 1);
  while (end > start) {
    int32_t prev = us.moveIndex32(end, -1);
    if (!py::IsSpace(us.char32At(prev))) break;
    end = prev;
  }
  std::string out;
  us.tempSubStringBetween(start, end).toUTF8String(out);
  return out;
}

}

std::string JaFrontend::operator()(const std::string& text) const {
  if (text.empty()) return "";
  std::vector<NjdFeature> features = Engine().RunFrontend(text);

  std::string out;
  for (const auto& word : features) {
    if (word.mora_size > 0) {
      out += Kata2Hira(StripDevoicedMarker(word.pron));
    } else {
      std::string surface = StripUnicodeWs(word.string);
      if (!surface.empty()) out += surface;
    }
  }
  return out;
}

std::vector<std::string> JaFrontend::Units(const std::string& text) const {
  std::vector<std::string> units;
  UErrorCode status = U_ZERO_ERROR;
  const icu::Normalizer2* nfkc = icu::Normalizer2::getNFKCInstance(status);
  if (U_FAILURE(status)) throw std::runtime_error("JaFrontend: no NFKC data");
  std::string in;
  nfkc->normalize(icu::UnicodeString::fromUTF8(text), status).toUTF8String(in);
  if (StripUnicodeWs(in).empty()) return units;

  for (const auto& word : Engine().RunFrontend(in)) {
    const icu::UnicodeString seg = icu::UnicodeString::fromUTF8(
        word.mora_size > 0 ? Kata2Hira(StripDevoicedMarker(word.pron)) : StripUnicodeWs(word.string));
    icu::UnicodeString kept;
    bool lost = false, marks = true;
    for (int32_t i = 0; i < seg.length(); i = seg.moveIndex32(i, 1)) {
      const UChar32 c = seg.char32At(i);
      if (c == 0x30FB || c == 0x2605) continue;
      lost |= (u_hasBinaryProperty(c, UCHAR_IDEOGRAPHIC) && c != 0x3007) || (c >= 0x30A0 && c <= 0x30FF && c != 0x30FC) ||
              c == 0x3005;
      marks &= u_charType(c) == U_MODIFIER_LETTER;
      kept.append(c);
    }
    if (kept.isEmpty() || lost) continue;
    std::string unit;
    kept.toUTF8String(unit);
    if (marks && !units.empty()) {
      units.back() += unit;
    } else {
      units.push_back(std::move(unit));
    }
  }
  return units;
}

}
