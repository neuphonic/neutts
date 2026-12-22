#include "normaliser/korean/resources/Utils.h"

#include <array>
#include <map>
#include <set>

#include "normaliser/korean/resources/PyRegex.h"

namespace normaliser::korean {

namespace {

const std::array<const char16_t*, 10> kDigits = {u"", u"일", u"이", u"삼", u"사",
                                                  u"오", u"육", u"칠", u"팔", u"구"};

icu::UnicodeString Group4(unsigned n) {
  icu::UnicodeString result;
  if (n >= 1000) {
    unsigned d = n / 1000;
    result += (d == 1 ? u"" : kDigits[d]);
    result += u"천";
    n %= 1000;
  }
  if (n >= 100) {
    unsigned d = n / 100;
    result += (d == 1 ? u"" : kDigits[d]);
    result += u"백";
    n %= 100;
  }
  if (n >= 10) {
    unsigned d = n / 10;
    result += (d == 1 ? u"" : kDigits[d]);
    result += u"십";
    n %= 10;
  }
  if (n > 0) result += kDigits[n];
  return result;
}

}

icu::UnicodeString SinoKorean(const std::string& canonical) {
  if (py::IsZero(canonical)) return u"영";

  std::string low = canonical.size() > 16 ? canonical.substr(canonical.size() - 16) : canonical;
  unsigned long long n = std::stoull(low);
  static const std::array<const char16_t*, 4> kSuffixes = {u"", u"만", u"억", u"조"};
  std::array<icu::UnicodeString, 4> texts;
  std::array<bool, 4> present{};
  for (size_t i = 0; i < 4; ++i) {
    unsigned rem = static_cast<unsigned>(n % 10000);
    if (rem) {
      texts[i] = Group4(rem);
      present[i] = true;
    }
    n /= 10000;
    if (n == 0) break;
  }
  icu::UnicodeString result;
  for (int i = 3; i >= 0; --i) {
    if (!present[static_cast<size_t>(i)]) continue;
    const icu::UnicodeString& text = texts[static_cast<size_t>(i)];
    if (i == 1 && text == icu::UnicodeString(u"일")) {
      result += u"만";
    } else {
      result += text;
      result += kSuffixes[static_cast<size_t>(i)];
    }
  }
  return result;
}

icu::UnicodeString SinoKoreanOf(const icu::UnicodeString& digits) {
  return SinoKorean(py::PyInt(digits));
}

icu::UnicodeString LatinLetterName(UChar32 c) {
  static const std::map<UChar32, icu::UnicodeString> kNames = {
      {u'A', u"에이"}, {u'B', u"비"},   {u'C', u"씨"},     {u'D', u"디"},   {u'E', u"이"},
      {u'F', u"에프"}, {u'G', u"지"},   {u'H', u"에이치"}, {u'I', u"아이"}, {u'J', u"제이"},
      {u'K', u"케이"}, {u'L', u"엘"},   {u'M', u"엠"},     {u'N', u"엔"},   {u'O', u"오"},
      {u'P', u"피"},   {u'Q', u"큐"},   {u'R', u"알"},     {u'S', u"에스"}, {u'T', u"티"},
      {u'U', u"유"},   {u'V', u"브이"}, {u'W', u"더블유"}, {u'X', u"엑스"}, {u'Y', u"와이"},
      {u'Z', u"지"},
  };

  UChar32 up = (c >= u'a' && c <= u'z') ? c - u'a' + u'A' : c;
  auto it = kNames.find(up);
  if (it != kNames.end()) return it->second;
  icu::UnicodeString s(c);
  s.toUpper();
  return s;
}

icu::UnicodeString NativeAttributive(long long n) {
  static const std::array<const char16_t*, 21> kNative = {
      u"",     u"한",     u"두",     u"세",     u"네",     u"다섯",   u"여섯",
      u"일곱", u"여덟",   u"아홉",   u"열",     u"열한",   u"열두",   u"열세",
      u"열네", u"열다섯", u"열여섯", u"열일곱", u"열여덟", u"열아홉", u"스무",
  };
  if (n < 1 || n > 20) return {};
  return kNative[static_cast<size_t>(n)];
}

KoreanUtils::KoreanUtils()
    : counter_re_(py::Compile(u"([0-9]+)(시간|마리|명|개|장|벌|잔|병|대|채|번|곳|권|살|세)")),
      brackets_re_(py::Compile(u" ?\\((.*?)\\)")),
      comma_comma_re_(py::Compile(u",\\s*,")) {}

std::string KoreanUtils::ConvertNumberToOrdinal(const std::string& number) const {
  return ToUtf8(SinoKoreanOf(FromUtf8(number)));
}

icu::UnicodeString KoreanUtils::ExpandDecimalPointMatch(icu::RegexMatcher& m) const {

  icu::UnicodeString whole = py::Group(m, 1);
  int32_t dot = whole.indexOf(u'.');
  icu::UnicodeString intPart = SinoKoreanOf(icu::UnicodeString(whole, 0, dot));
  icu::UnicodeString frac(whole, dot + 1);
  icu::UnicodeString decPart;
  for (int32_t i = 0; i < frac.length(); ++i) {
    int d = frac[i] - u'0';
    decPart += (d > 0) ? icu::UnicodeString(kDigits[static_cast<size_t>(d)]) : icu::UnicodeString(u"영");
  }
  return intPart + u"점" + decPart;
}

icu::UnicodeString KoreanUtils::ExpandNumberMatch(icu::RegexMatcher& m) const {
  return SinoKoreanOf(py::Group(m, 0));
}

icu::UnicodeString KoreanUtils::ExpandAlphaNumericMatch(icu::RegexMatcher& m) const {
  icu::UnicodeString g1 = py::Group(m, 1), g2 = py::Group(m, 2);
  auto spell = [](const icu::UnicodeString& letters) {
    icu::UnicodeString out;
    for (int32_t i = 0; i < letters.length(); i = letters.moveIndex32(i, 1)) {
      if (i > 0) out += u" ";
      out += LatinLetterName(letters.char32At(i));
    }
    return out;
  };

  if (g1[0] >= u'0' && g1[0] <= u'9') return SinoKoreanOf(g1) + u" " + spell(g2);
  return spell(g1) + u" " + SinoKoreanOf(g2);
}

std::string KoreanUtils::ExpandCounters(const std::string& text) const {
  static const std::set<icu::UnicodeString> kNativeCounters = {
      u"개", u"마리", u"잔", u"병", u"대", u"채", u"번", u"곳", u"권", u"살", u"명", u"벌", u"시간",
  };
  icu::UnicodeString t = counter_re_.ReplaceAllFn(FromUtf8(text), [](icu::RegexMatcher& m) {
    std::string n = py::PyInt(py::Group(m, 1));
    icu::UnicodeString counter = py::Group(m, 2);
    if (kNativeCounters.count(counter)) {
      icu::UnicodeString native = NativeAttributive(py::SmallValue(n));
      if (!native.isEmpty()) return native + u" " + counter;
    }
    return SinoKorean(n) + u" " + counter;
  });
  return ToUtf8(t);
}

std::string KoreanUtils::BracketsToComma(const std::string& text) const {
  icu::UnicodeString t = brackets_re_.ReplaceAllFn(FromUtf8(text), [](icu::RegexMatcher& m) {
    icu::UnicodeString inside = py::Strip(py::Group(m, 1));
    if (inside.isEmpty()) return icu::UnicodeString();
    return icu::UnicodeString(u", ") + inside + u",";
  });
  t = comma_comma_re_.ReplaceAll(t, u",");
  return ToUtf8(t);
}

}
