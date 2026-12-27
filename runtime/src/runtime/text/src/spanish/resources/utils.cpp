#include "normaliser/spanish/resources/Utils.h"

#include <functional>

#include <map>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/NumberWords.h"

namespace normaliser::spanish {

namespace {

std::string StripLeadingZeros(std::string_view digits) {
  size_t first = digits.find_first_not_of('0');
  return first == std::string_view::npos ? std::string("0") : std::string(digits.substr(first));
}

}

std::string SpanishCardinal(int64_t n) {
  if (n < 0) return "menos " + SpanishCardinal(-n);
  return number_words::SpanishCardinal(std::to_string(n));
}

std::string SpanishCardinalDigits(const std::string& digits) { return number_words::SpanishCardinal(digits); }

std::string SpanishNumberToWords(int64_t n) { return SpanishCardinal(n); }

std::string SpanishNumberToWordsDigits(const std::string& digits) {
  if (digits.size() <= 27) return SpanishCardinalDigits(digits);

  const std::string rest = StripLeadingZeros(std::string_view(digits).substr(digits.size() - 9));
  const std::string prefix = SpanishNumberToWordsDigits(digits.substr(0, digits.size() - 9)) + " mil millones";
  return rest == "0" ? prefix : prefix + " " + SpanishCardinalDigits(rest);
}

namespace {

const std::map<int64_t, std::string>& MascOrdinals() {
  static const std::map<int64_t, std::string> m = {
      {1, "primero"}, {2, "segundo"}, {3, "tercero"}, {4, "cuarto"},
      {5, "quinto"}, {6, "sexto"}, {7, "séptimo"}, {8, "octavo"},
      {9, "noveno"}, {10, "décimo"}, {11, "undécimo"}, {12, "duodécimo"},
      {20, "vigésimo"},
  };
  return m;
}
const std::map<int64_t, std::string>& FemOrdinals() {
  static const std::map<int64_t, std::string> m = {
      {1, "primera"}, {2, "segunda"}, {3, "tercera"}, {4, "cuarta"},
      {5, "quinta"}, {6, "sexta"}, {7, "séptima"}, {8, "octava"},
      {9, "novena"}, {10, "décima"}, {11, "undécima"}, {12, "duodécima"},
      {20, "vigésima"},
  };
  return m;
}

bool PyInt(const icu::UnicodeString& s, int64_t* small, std::string* big) {
  const int32_t len = s.length();
  if (len > 0 && len <= 18) {
    int64_t v = 0;
    int32_t i = 0;
    for (; i < len && s[i] >= u'0' && s[i] <= u'9'; ++i) v = v * 10 + (s[i] - u'0');
    if (i == len) {
      *small = v;
      return true;
    }
  }
  std::string digits = py::IntDigits(s);
  if (digits.size() <= 18) {
    *small = std::stoll(digits);
    return true;
  }
  *big = std::move(digits);
  return false;
}

std::string CardinalOf(const icu::UnicodeString& s) {
  int64_t n = 0;
  std::string big;
  return PyInt(s, &n, &big) ? SpanishCardinal(n) : SpanishCardinalDigits(big);
}

std::string NumberToWordsOf(const icu::UnicodeString& s) {
  int64_t n = 0;
  std::string big;
  return PyInt(s, &n, &big) ? SpanishNumberToWords(n) : SpanishNumberToWordsDigits(big);
}

std::string GenderedOrdinalOf(const icu::UnicodeString& s, const std::map<int64_t, std::string>& table) {
  int64_t n = 0;
  std::string big;
  if (!PyInt(s, &n, &big)) return SpanishCardinalDigits(big);
  auto it = table.find(n);
  return it != table.end() ? it->second : SpanishCardinal(n);
}

}

SpanishUtils::SpanishUtils()
    : spanish_decimal_re_(py::CompileRegex(u"([0-9]+),([0-9]+)")),
      masc_ordinal_re_(py::CompileRegex(u"([0-9]+)\\.?º")),
      fem_ordinal_re_(py::CompileRegex(u"([0-9]+)\\.?ª")),

      trailing_period_re_(py::CompileRegex(u"(?<![\\p{L}\\p{N}])([1-9][0-9]*)\\.$")),
      number_period_space_re_(py::CompileRegex(u"(?<![\\p{L}\\p{N}])([1-9][0-9]*)\\.(?=\\s)")) {

  comma_number_re_ = py::CompileRegex(u"(?<!\\d)([1-9][0-9]{0,2}(?:\\.[0-9]{3})+)(?!\\d)");
}

std::string SpanishUtils::ConvertNumberToOrdinal(const std::string& number) const {

  icu::UnicodeString u = FromUtf8(number);
  bool digitsOnly = !u.isEmpty();
  for (int32_t i = 0; digitsOnly && i < u.length(); ++i) digitsOnly = u[i] >= u'0' && u[i] <= u'9';
  if (digitsOnly) return NumberToWordsOf(u);
  return SpanishNumberToWords(std::stoll(number));
}

icu::UnicodeString SpanishUtils::ExpandMascOrdinalMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  return FromUtf8(GenderedOrdinalOf(m.group(1, status), MascOrdinals()));
}

icu::UnicodeString SpanishUtils::ExpandFemOrdinalMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  return FromUtf8(GenderedOrdinalOf(m.group(1, status), FemOrdinals()));
}

std::string FractionWords(const icu::UnicodeString& digits, const std::string& zero, const std::function<std::string(const icu::UnicodeString&)>& cardinal) {
  std::string out;
  int32_t i = 0;
  while (i < digits.length() && digits.charAt(i) == u'0') {
    out += (out.empty() ? "" : " ") + zero;
    ++i;
  }
  if (i < digits.length()) out += (out.empty() ? "" : " ") + cardinal(icu::UnicodeString(digits, i));
  return out;
}

icu::UnicodeString SpanishUtils::ExpandSpanishDecimalMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string intWords = CardinalOf(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string decWords = FractionWords(m.group(2, s2), "cero", [](const icu::UnicodeString& d) { return CardinalOf(d); });
  return FromUtf8(intWords + " coma " + decWords);
}

icu::UnicodeString SpanishUtils::ExpandDecimalPointMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(1, status);
  int32_t dot = whole.indexOf(u'.');
  std::string intWords = CardinalOf(icu::UnicodeString(whole, 0, dot));
  std::string decWords = FractionWords(icu::UnicodeString(whole, dot + 1), "cero", [](const icu::UnicodeString& d) { return CardinalOf(d); });
  return FromUtf8(intWords + " coma " + decWords);
}

icu::UnicodeString SpanishUtils::ExpandNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  return FromUtf8(CardinalOf(m.group(status)));
}

icu::UnicodeString SpanishUtils::ExpandOrdinalHandRolledMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  return FromUtf8(NumberToWordsOf(m.group(1, status)));
}

std::string SpanishUtils::RemoveCommas(const std::string& text) const {
  icu::UnicodeString t = JoinSpacedThousands(FromUtf8(text));
  t = comma_number_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString whole = m.group(status);
    icu::UnicodeString out;
    for (int32_t i = 0; i < whole.length(); ++i) {
      if (whole[i] != u'.') out.append(whole[i]);
    }
    return out;
  });
  return ToUtf8(t);
}

std::string SpanishUtils::ExpandDecimal(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = spanish_decimal_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandSpanishDecimalMatch(m); });
  t = decimal_number_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandDecimalPointMatch(m); });
  return ToUtf8(t);
}

std::string SpanishUtils::ExpandOrdinal(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = masc_ordinal_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandMascOrdinalMatch(m); });
  t = fem_ordinal_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandFemOrdinalMatch(m); });
  t = trailing_period_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) {
    return ExpandOrdinalHandRolledMatch(m) + icu::UnicodeString(u".");
  });
  t = number_period_space_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandOrdinalHandRolledMatch(m); });
  return ToUtf8(t);
}

}
