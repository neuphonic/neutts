#include "normaliser/korean/normalise.h"

#include <set>
#include <vector>

#include "normaliser/korean/resources/Abbreviations.h"
#include "normaliser/korean/resources/PyRegex.h"

namespace normaliser::korean {

namespace {

icu::UnicodeString Replace(icu::UnicodeString t, const icu::UnicodeString& from, const icu::UnicodeString& to) {
  t.findAndReplace(from, to);
  return t;
}

bool HasAsciiLetter(const icu::UnicodeString& s) {
  for (int32_t i = 0; i < s.length(); ++i) {
    UChar c = s[i];
    if ((c >= u'A' && c <= u'Z') || (c >= u'a' && c <= u'z')) return true;
  }
  return false;
}

}

KoreanNormaliser::KoreanNormaliser()
    : serial_number_re_(py::Compile(u"(우편번호|주민번호|주민등록번호)\\s+([0-9\\-]{4,14})\\b")),
      single_cap_re_(py::Compile(u"(?<![A-Za-z0-9°])[A-Z](?![A-Za-z0-9])")),
      dotted_acronym_re_(py::Compile(u"(?:[a-zA-Z]\\.){2,}")),
      hashtag_number_re_(py::Compile(u"#(\\d+)")),

      version_number_re_(py::Compile(u"\\b[vV](\\d+(?:[.,]\\d+)+)\\b")),
      roman_token_re_(py::Compile(u"(?<!\\w)([MDCLXVI]{2,})(?!\\w)")) {
  skip_nfkc_ = true;
  hashtag_prefix_ = u"번호";
  version_prefix_ = u"버전";
  version_separator_ = u" 점 ";
  fractions_ = {
      {u"1/2", u"이분의 일"}, {u"1/3", u"삼분의 일"}, {u"2/3", u"삼분의 이"},
      {u"1/4", u"사분의 일"}, {u"3/4", u"사분의 삼"}, {u"1/5", u"오분의 일"},
      {u"2/5", u"오분의 이"}, {u"1/8", u"팔분의 일"}, {u"3/8", u"팔분의 삼"},
  };

  auto utils = std::make_unique<KoreanUtils>();
  korean_utils_ = utils.get();
  utils_ = std::move(utils);

  abbreviations_ = &Abbreviations();
  shortenings_ = &Shortenings();

  for (auto& [k, v] : AcronymsDict(std::string(NORMALISER_RESOURCES_DIR) + "/base/acronyms.txt",
                                   std::string(NORMALISER_RESOURCES_DIR) + "/korean/acronyms.txt")) {
    if (!HasAsciiLetter(v)) acronyms_[k] = v;
  }
  acronym_no_period_pattern_ = u"(?:[A-Z]){2,}";

  FinalizeSetup();
}

icu::UnicodeString KoreanNormaliser::Speller(const icu::UnicodeString& input) const {

  icu::UnicodeString out;
  for (int32_t i = 0; i < input.length(); i = input.moveIndex32(i, 1)) {
    if (i > 0) out += u" ";
    out += LatinLetterName(input.char32At(i));
  }
  return out;
}

icu::UnicodeString KoreanNormaliser::SpellStandaloneCapitals(const icu::UnicodeString& text) const {

  std::vector<std::pair<int32_t, int32_t>> spans;
  {
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> m(dotted_acronym_re_.Pattern().matcher(text, status));
    while (m->find(status) && U_SUCCESS(status)) spans.emplace_back(m->start(status), m->end(status));
  }
  return single_cap_re_.ReplaceAllFn(text, [this, &spans](icu::RegexMatcher& m) {
    UErrorCode status = U_ZERO_ERROR;
    int32_t start = m.start(status);
    icu::UnicodeString g = py::Group(m, 0);
    for (const auto& [s, e] : spans)
      if (s <= start && start < e) return g;
    return Speller(g);
  });
}

icu::UnicodeString KoreanNormaliser::ExpandSerialContexts(const icu::UnicodeString& text) const {
  return serial_number_re_.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
    icu::UnicodeString label = py::Group(m, 1);
    icu::UnicodeString code = py::Group(m, 2);

    icu::UnicodeString digits;
    bool first = true;
    for (int32_t i = 0; i < code.length(); ++i) {
      UChar c = code[i];
      if (c < u'0' || c > u'9') continue;
      if (!first) digits += u" ";
      digits += SinoKorean(std::string(1, static_cast<char>(c)));
      first = false;
    }
    return label + u" " + digits;
  });
}

icu::UnicodeString KoreanNormaliser::ExpandHashtagNumbersPy(const icu::UnicodeString& text) const {

  return hashtag_number_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) {
    return hashtag_prefix_ + u" " + FromUtf8(utils_->ExpandNumber(ToUtf8(py::Group(m, 1))));
  });
}

icu::UnicodeString KoreanNormaliser::ExpandVersionNumbersPy(const icu::UnicodeString& text) const {

  return version_number_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) {
    icu::UnicodeString parts = py::Group(m, 1);
    icu::UnicodeString out = version_prefix_ + u" ";
    int32_t start = 0;
    for (int32_t i = 0; i <= parts.length(); ++i) {
      if (i == parts.length() || parts[i] == u'.' || parts[i] == u',') {
        if (start > 0) out += version_separator_;
        out += FromUtf8(utils_->ExpandNumber(ToUtf8(icu::UnicodeString(parts, start, i - start))));
        start = i + 1;
      }
    }
    return out;
  });
}

icu::UnicodeString KoreanNormaliser::ExpandRomanNumerals(const icu::UnicodeString& text) const {

  static const std::set<icu::UnicodeString> kDenylist = {
      u"CD", u"DVD", u"MIX", u"ML", u"MC", u"MD", u"DI", u"LI", u"DC",
      u"CIV", u"DID", u"DIM", u"MID", u"MIL", u"LID", u"CILL", u"MILL", u"DILL",
  };
  return roman_token_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) -> icu::UnicodeString {
    icu::UnicodeString tok = py::Group(m, 1);

    if (kDenylist.count(tok)) return tok;

    return FromUtf8(utils_->ConvertRomanToNumber(ToUtf8(tok)));
  });
}

icu::UnicodeString KoreanNormaliser::NormalizeNumbers(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = Replace(text_in, u"\n", u" ");

  static const IcuRegex gloss = py::Compile(u"(?<=[가-힣])\\s*\\(\\s*[A-Za-z][A-Za-z .'’\\-]*\\)");
  text = gloss.ReplaceAll(text, u"");
  text = ExpandHashtagNumbersPy(text);
  text = ExpandVersionNumbersPy(text);
  text = ExpandSerialContexts(text);
  text = ExpandFractions(text);
  text = FromUtf8(korean_utils_->RemoveCommas(ToUtf8(text)));
  text = FromUtf8(money_.ExpandCurrency(ToUtf8(text)));
  text = FromUtf8(date_.ExpandDate(ToUtf8(text)));
  text = FromUtf8(book_.ExpandBook(ToUtf8(text)));
  text = ExpandRomanNumerals(text);
  text = FromUtf8(telephone_.ExpandPhone(ToUtf8(text)));
  text = FromUtf8(time_.Normalise(ToUtf8(text)));
  text = FromUtf8(ranges_.ExpandRanges(ToUtf8(text)));
  text = FromUtf8(unit_.ExpandUnits(ToUtf8(text)));
  text = SpellStandaloneCapitals(text);
  text = FromUtf8(electronic_.ExpandUrl(ToUtf8(text)));
  text = FromUtf8(korean_utils_->ExpandDecimal(ToUtf8(text)));
  text = FromUtf8(korean_utils_->ExpandOrdinal(ToUtf8(text)));
  text = FromUtf8(korean_utils_->ExpandAlphaNumeric(ToUtf8(text)));
  text = FromUtf8(korean_utils_->ExpandCounters(ToUtf8(text)));
  text = FromUtf8(korean_utils_->ExpandNumber(ToUtf8(text)));
  return text;
}

icu::UnicodeString KoreanNormaliser::ExpandSymbols(const icu::UnicodeString& text_in) const {

  static const IcuRegex multiply = py::Compile(u"×");
  static const IcuRegex divide = py::Compile(u"÷");
  static const IcuRegex equals = py::Compile(u"\\s*=\\s*");
  static const IcuRegex lessThan = py::Compile(u"\\s*<\\s*");
  static const IcuRegex greaterThan = py::Compile(u"\\s*>\\s*");
  static const IcuRegex plusMinus = py::Compile(u"±\\s*");
  static const IcuRegex pi = py::Compile(u"\\bπ\\b");
  static const IcuRegex infinity = py::Compile(u"∞");
  static const IcuRegex copyright = py::Compile(u"©\\s*");
  static const IcuRegex trademark = py::Compile(u"™");
  static const IcuRegex registered = py::Compile(u"®");
  static const IcuRegex interpunct = py::Compile(u"\\s*[·・‧]\\s*");
  static const IcuRegex percentBeforeHangul = py::Compile(u"%(?=[가-힣])");
  static const IcuRegex multiSpace = py::Compile(u"  +");

  icu::UnicodeString text = text_in;
  text = multiply.ReplaceAll(text, u" 곱하기 ");
  text = divide.ReplaceAll(text, u" 나누기 ");
  text = equals.ReplaceAll(text, u" 은 ");
  text = lessThan.ReplaceAll(text, u" 보다 작다 ");
  text = greaterThan.ReplaceAll(text, u" 보다 크다 ");
  text = plusMinus.ReplaceAll(text, u"플러스 마이너스 ");
  text = pi.ReplaceAll(text, u"파이");
  text = infinity.ReplaceAll(text, u"무한대");
  text = copyright.ReplaceAll(text, u"저작권 ");
  text = trademark.ReplaceAll(text, u"상표");
  text = registered.ReplaceAll(text, u"등록상표");
  text = Replace(text, u"°", u" 도");

  text = interpunct.ReplaceAll(text, u", ");
  text = FromUtf8(korean_utils_->BracketsToComma(ToUtf8(text)));
  text = Replace(text, u"&", u" 앤드 ");
  text = Replace(text, u"+", u" 플러스 ");
  text = percentBeforeHangul.ReplaceAll(text, u" 퍼센트");
  text = Replace(text, u"%", u" 퍼센트 ");
  text = Replace(text, u";", u",");
  text = Replace(text, u":", u",");
  text = multiSpace.ReplaceAll(text, u" ");
  text = Replace(text, u"...", u", ");
  return text;
}

icu::UnicodeString KoreanNormaliser::RemoveSymbols(const icu::UnicodeString& text_in) const {
  static const IcuRegex disallowed = py::Compile(u"[^가-힣ᄀ-ᇿa-zA-Z0-9'\",.?!@\\s]+");
  static const IcuRegex dashes = py::Compile(u"[—–]");
  static const IcuRegex whitespace = py::Compile(u"\\s+");

  icu::UnicodeString text = TransliterateForeignAccents(text_in);

  text = disallowed.ReplaceAll(text, u" ");
  text = dashes.ReplaceAll(text, u"");
  text = whitespace.ReplaceAll(text, u" ");
  return text;
}

}
