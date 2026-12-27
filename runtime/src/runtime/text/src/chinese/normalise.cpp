#include "normaliser/chinese/normalise.h"

#include <unicode/normalizer2.h>
#include <unicode/uchar.h>

#include <unicode/uniset.h>

#include <stdexcept>
#include <vector>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/Symbols.h"

namespace normaliser::chinese {

namespace {

const std::map<UChar32, icu::UnicodeString>& LatinLetterNamesTable() {
  static const std::map<UChar32, icu::UnicodeString> m = {
      {u'A', u"诶"}, {u'B', u"比"}, {u'C', u"西"}, {u'D', u"迪"}, {u'E', u"伊"}, {u'F', u"艾弗"},
      {u'G', u"吉"}, {u'H', u"艾奇"}, {u'I', u"艾"}, {u'J', u"杰"}, {u'K', u"凯"}, {u'L', u"艾勒"},
      {u'M', u"艾姆"}, {u'N', u"恩"}, {u'O', u"欧"}, {u'P', u"皮"}, {u'Q', u"丘"}, {u'R', u"艾尔"},
      {u'S', u"艾斯"}, {u'T', u"提"}, {u'U', u"优"}, {u'V', u"维"}, {u'W', u"达不溜"},
      {u'X', u"艾克斯"}, {u'Y', u"歪"}, {u'Z', u"贼"},
  };
  return m;
}

void ReplaceLiteral(icu::UnicodeString& text, const icu::UnicodeString& from, const icu::UnicodeString& to) {
  text.findAndReplace(from, to);
}

}

ChineseNormaliser::ChineseNormaliser()
    : acronym_re_(py::CompileRegex(u"(?<![A-Za-z])[A-Z]+(?:/[A-Z]+)*(?![a-z])")),
      percent_re_(py::CompileRegex(u"([0-9]+(?:\\.[0-9]+)?)%")),
      fraction_re_(py::CompileRegex(u"(?<![0-9])([0-9]+)/([0-9]+)(?![0-9])")),
      temp_c_re_(py::CompileRegex(u"([0-9]+(?:\\.[0-9]+)?)\\s*°\\s*C\\b")),
      temp_f_re_(py::CompileRegex(u"([0-9]+(?:\\.[0-9]+)?)\\s*°\\s*F\\b")),
      serial_number_re_(py::CompileRegex(u"(邮编|邮政编码|身份证(?:号(?:码)?)?)\\s*([0-9]{5,18})")) {

  skip_nfkc_ = true;

  auto utils = std::make_unique<ChineseUtils>();
  chinese_utils_ = utils.get();
  utils_ = std::move(utils);

  FinalizeSetup();
}

const std::map<UChar32, icu::UnicodeString>& ChineseNormaliser::LatinLetterNames() {
  return LatinLetterNamesTable();
}

icu::UnicodeString ChineseNormaliser::Speller(const icu::UnicodeString& input) const {

  icu::UnicodeString out;
  for (int32_t i = 0; i < input.length();) {
    UChar32 c = input.char32At(i);
    i += U16_LENGTH(c);
    icu::UnicodeString upper = py::Upper(icu::UnicodeString(c));
    auto it = upper.length() == 1 ? LatinLetterNames().find(upper[0]) : LatinLetterNames().end();
    out += (it != LatinLetterNames().end()) ? it->second : icu::UnicodeString(c);
  }
  return out;
}

icu::UnicodeString ChineseNormaliser::ExpandAbbreviations(const icu::UnicodeString& text_in) const {

  icu::UnicodeString text = text_in;
  for (const auto& [re, replacement] : Abbreviations()) text = re.ReplaceAll(text, replacement);
  return text;
}

icu::UnicodeString ChineseNormaliser::ExpandAcronymMatch(icu::RegexMatcher& m) const {
  UErrorCode s0 = U_ZERO_ERROR;
  icu::UnicodeString run = m.group(s0);
  icu::UnicodeString letters;
  for (int32_t i = 0; i < run.length(); ++i) {
    if (run[i] != u'/') letters += run[i];
  }
  if (letters.length() < 2) return run;
  return Speller(letters);
}

icu::UnicodeString ChineseNormaliser::ExpandAcronyms(const icu::UnicodeString& text) const {
  return acronym_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandAcronymMatch(m); });
}

icu::UnicodeString ChineseNormaliser::ExpandHashtagNumbersCn(const icu::UnicodeString& text) const {

  return symbols::HashtagNumber().ReplaceAllFn(text, [](icu::RegexMatcher& m) {
    UErrorCode s1 = U_ZERO_ERROR;
    return icu::UnicodeString(u"第") + PyIntToChinese(m.group(1, s1));
  });
}

icu::UnicodeString ChineseNormaliser::ExpandVersionNumbersCn(const icu::UnicodeString& text) const {

  return symbols::VersionNumber().ReplaceAllFn(text, [](icu::RegexMatcher& m) {
    UErrorCode s1 = U_ZERO_ERROR;
    icu::UnicodeString s = m.group(1, s1);
    icu::UnicodeString out = u"版本";
    int32_t start = 0;
    for (int32_t i = 0; i <= s.length(); ++i) {
      if (i == s.length() || s[i] == u'.' || s[i] == u',') {
        if (start > 0) out += u"点";
        out += PyIntToChinese(icu::UnicodeString(s, start, i - start));
        start = i + 1;
      }
    }
    return out;
  });
}

icu::UnicodeString ChineseNormaliser::ExpandUnicodeFractionsCn(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  for (const auto& [ch, numDen] : symbols::UnicodeFractions()) {
    icu::UnicodeString chStr(ch);
    if (text.indexOf(chStr) < 0) continue;
    icu::UnicodeString repl =
        FromUtf8(IntToChinese(numDen.second)) + u"分之" + FromUtf8(IntToChinese(numDen.first));
    ReplaceLiteral(text, chStr, repl);
  }
  return text;
}

icu::UnicodeString ChineseNormaliser::ExpandPercentMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  std::string num = ToUtf8(m.group(1, s1));
  std::string numWords = chinese_utils_->ExpandDecimal(num);
  numWords = chinese_utils_->ExpandNumber(numWords);
  return icu::UnicodeString(u"百分之") + FromUtf8(numWords);
}

icu::UnicodeString ChineseNormaliser::ExpandFractionMatch(icu::RegexMatcher& m) const {

  UErrorCode s1 = U_ZERO_ERROR;
  icu::UnicodeString numerator = PyIntToChinese(m.group(1, s1));
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString denominator = PyIntToChinese(m.group(2, s2));
  return denominator + u"分之" + numerator;
}

icu::UnicodeString ChineseNormaliser::ExpandTempCMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  std::string num = ToUtf8(m.group(1, s1));
  std::string numWords = chinese_utils_->ExpandDecimal(num);
  numWords = chinese_utils_->ExpandNumber(numWords);
  return FromUtf8(numWords) + u"摄氏度";
}

icu::UnicodeString ChineseNormaliser::ExpandTempFMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  std::string num = ToUtf8(m.group(1, s1));
  std::string numWords = chinese_utils_->ExpandDecimal(num);
  numWords = chinese_utils_->ExpandNumber(numWords);
  return FromUtf8(numWords) + u"华氏度";
}

icu::UnicodeString ChineseNormaliser::ExpandSerialContextMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  icu::UnicodeString label = m.group(1, s1);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString code = m.group(2, s2);

  icu::UnicodeString out;
  for (int32_t i = 0; i < code.length(); ++i) {
    UChar c = code[i];
    if (c >= u'0' && c <= u'9') {
      if (!out.isEmpty()) out += u" ";
      out += FromUtf8(IntToChinese(c - u'0'));
    }
  }
  return label + u" " + out;
}

icu::UnicodeString ChineseNormaliser::ExpandSerialContexts(const icu::UnicodeString& text,
                                                             const IcuRegex& contextsRe) const {
  return contextsRe.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandSerialContextMatch(m); });
}

icu::UnicodeString ChineseNormaliser::NormalizeNumbers(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  ReplaceLiteral(text, u"\n", u" ");
  text = ExpandHashtagNumbersCn(text);
  text = ExpandVersionNumbersCn(text);
  text = ExpandUnicodeFractionsCn(text);
  text = FromUtf8(chinese_utils_->RemoveCommas(ToUtf8(text)));
  text = ExpandSerialContexts(text, serial_number_re_);
  text = FromUtf8(date_.ExpandDate(ToUtf8(text)));
  text = temp_c_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandTempCMatch(m); });
  text = temp_f_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandTempFMatch(m); });
  text = percent_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandPercentMatch(m); });
  text = fraction_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandFractionMatch(m); });
  text = FromUtf8(money_.ExpandCurrency(ToUtf8(text)));
  text = FromUtf8(book_.ExpandBook(ToUtf8(text)));
  text = FromUtf8(telephone_.ExpandPhone(ToUtf8(text)));
  text = FromUtf8(time_.Normalise(ToUtf8(text)));
  text = FromUtf8(ranges_.ExpandRanges(ToUtf8(text)));
  text = FromUtf8(unit_.ExpandUnits(ToUtf8(text)));
  text = FromUtf8(electronic_.ExpandUrl(ToUtf8(text)));
  text = FromUtf8(chinese_utils_->ExpandDecimal(ToUtf8(text)));

  text = FromUtf8(chinese_utils_->ExpandOrdinal(ToUtf8(text)));

  text = FromUtf8(chinese_utils_->ExpandAlphaNumeric(ToUtf8(text)));

  text = FromUtf8(date_.ExpandMonth(ToUtf8(text)));
  text = FromUtf8(chinese_utils_->ExpandNumber(ToUtf8(text)));
  return text;
}

icu::UnicodeString ChineseNormaliser::ExpandSymbols(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  text = symbols::Multiply().ReplaceAll(text, u"乘以");
  text = symbols::Divide().ReplaceAll(text, u"除以");
  text = symbols::LessThan().ReplaceAll(text, u"小于");
  text = symbols::GreaterThan().ReplaceAll(text, u"大于");
  text = symbols::PlusMinus().ReplaceAll(text, u"正负");
  text = symbols::Pi().ReplaceAll(text, u"圆周率");
  ReplaceLiteral(text, u"°", u"度");
  text = symbols::Infinity().ReplaceAll(text, u"无穷");
  text = symbols::Copyright().ReplaceAll(text, u"版权");
  text = symbols::Trademark().ReplaceAll(text, u"商标");
  text = symbols::Registered().ReplaceAll(text, u"注册商标");
  ReplaceLiteral(text, u"&", u"和");
  ReplaceLiteral(text, u"+", u"加");
  ReplaceLiteral(text, u"=", u"等于");
  ReplaceLiteral(text, u";", u",");
  ReplaceLiteral(text, u":", u",");

  static const IcuRegex interpunct = py::CompileRegex(u"[·・‧•]");
  text = interpunct.ReplaceAll(text, u",");

  static const IcuRegex ellipsis = py::CompileRegex(u"\\.{2,}");
  text = ellipsis.ReplaceAll(text, u",");
  static const IcuRegex commaRun = py::CompileRegex(u",(\\s*,)+");
  text = commaRun.ReplaceAll(text, u",");
  static const IcuRegex doubleSpace = py::CompileRegex(u" {2,}");
  text = doubleSpace.ReplaceAll(text, u" ");
  return text;
}

icu::UnicodeString ChineseNormaliser::RemoveSymbols(const icu::UnicodeString& text_in) const {

  static const IcuRegex disallowed = py::CompileRegex(
      u"[^一-鿿㐀-䶿"
      u"　-〿"
      u"a-zA-Z0-9\\s,.!?'\"-]");

  icu::UnicodeString folded;
  {
    UErrorCode st = U_ZERO_ERROR;
    const icu::Normalizer2* nfd = icu::Normalizer2::getNFDInstance(st);
    for (int32_t i = 0; i < text_in.length();) {
      const UChar32 c = text_in.char32At(i);
      i += U16_LENGTH(c);
      if (U_SUCCESS(st) && c >= 0xC0 && c <= 0x24F && u_isalpha(c)) {
        icu::UnicodeString d;
        UErrorCode s2 = U_ZERO_ERROR;
        nfd->normalize(icu::UnicodeString(c), d, s2);
        if (U_SUCCESS(s2) && d.length() > 0 && d.charAt(0) < 0x80) { folded += d.charAt(0); continue; }
      }
      folded.append(c);
    }
  }
  icu::UnicodeString text = disallowed.ReplaceAll(folded, u"");
  static const IcuRegex doubleSpace = py::CompileRegex(u" {2,}");
  text = doubleSpace.ReplaceAll(text, u" ");
  return py::Strip(text);
}

std::string ChineseNormaliser::operator()(const std::string& input) const {

  icu::UnicodeString text = FromUtf8(input);
  if (py::Strip(text).isEmpty()) return "";

  try {

    text = NormaliseQuotes(text);
    text = symbols::RepeatedPunct().ReplaceAll(text, u"$1");
    static const IcuRegex fullwidthExclaim = py::CompileRegex(u"！{2,}");
    text = fullwidthExclaim.ReplaceAll(text, u"！");
    static const IcuRegex fullwidthQuestion = py::CompileRegex(u"？{2,}");
    text = fullwidthQuestion.ReplaceAll(text, u"？");
    for (const auto& [ch, numDen] : symbols::UnicodeFractions()) {
      icu::UnicodeString repl = icu::UnicodeString() + std::to_string(numDen.first).c_str() + u"/" +
                                 std::to_string(numDen.second).c_str();
      ReplaceLiteral(text, icu::UnicodeString(ch), repl);
    }
    text = py::Nfkc(text);

    ReplaceLiteral(text, u"、", u",");
    ReplaceLiteral(text, u"。", u".");
    ReplaceLiteral(text, u"！", u"!");
    ReplaceLiteral(text, u"？", u"?");
    ReplaceLiteral(text, u"：", u":");
    ReplaceLiteral(text, u"；", u";");
    ReplaceLiteral(text, u"…", u".");

    text = NormalizeNumbers(text);
    text = ExpandAbbreviations(text);
    text = ExpandSymbols(text);

    text = FromUtf8(chinese_utils_->BracketsToComma(ToUtf8(text)));

    text = ExpandAcronyms(text);

    static const IcuRegex dashToPause = py::CompileRegex(u"\\s+-+\\s+|\\s*[—–‒―]\\s*");
    icu::UnicodeString pauseSp = pause_mark_ + u" ";
    text = dashToPause.ReplaceAllFn(text, [&pauseSp](icu::RegexMatcher&) { return pauseSp; });

    static const IcuRegex commaRun = py::CompileRegex(u",(\\s*,)+");
    text = commaRun.ReplaceAll(text, u",");

    static const IcuRegex slashBackslash = py::CompileRegex(u"[\\\\/]+");
    text = slashBackslash.ReplaceAll(text, u" ");
    text = RemoveSymbols(text);

    return ToUtf8(ApplySentenceFinal(text));
  } catch (const std::exception&) {
    return ToUtf8(text);
  }
}

}
