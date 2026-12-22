#include "normaliser/portuguese/resources/Utils.h"

#include <functional>

#include <array>
#include <map>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/NumberWords.h"

namespace normaliser::portuguese {

namespace {

std::string StripLeadingZeros(std::string_view digits) {
  size_t first = digits.find_first_not_of('0');
  return first == std::string_view::npos ? std::string("0") : std::string(digits.substr(first));
}

}

std::string PortugueseCardinal(int64_t n) {
  if (n < 0) return "menos " + PortugueseCardinal(-n);
  return number_words::PortugueseCardinal(std::to_string(n));
}

std::string PortugueseCardinalDigits(const std::string& digits) { return number_words::PortugueseCardinal(digits); }

std::string PortugueseOrdinal(int64_t n) {
  if (n < 0) throw std::invalid_argument("PortugueseOrdinal: negative value");
  return PortugueseOrdinalDigits(std::to_string(n));
}

std::string PortugueseOrdinalDigits(const std::string& digits) { return number_words::PortugueseOrdinal(digits); }

namespace {

const std::array<const char*, 10>& HrOnes() {
  static const std::array<const char*, 10> a = {
      "", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove"};
  return a;
}
const std::array<const char*, 10>& HrTeens() {
  static const std::array<const char*, 10> a = {
      "dez", "onze", "doze", "treze", "catorze", "quinze",
      "dezesseis", "dezessete", "dezoito", "dezenove"};
  return a;
}
const std::array<const char*, 10>& HrTens() {
  static const std::array<const char*, 10> a = {
      "", "", "vinte", "trinta", "quarenta", "cinquenta",
      "sessenta", "setenta", "oitenta", "noventa"};
  return a;
}
const std::array<const char*, 10>& HrHundreds() {
  static const std::array<const char*, 10> a = {
      "", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos",
      "seiscentos", "setecentos", "oitocentos", "novecentos"};
  return a;
}

bool JoinWithE(int64_t r) {
  int groups = 0;
  int64_t last = 0;
  for (int64_t v = r; v > 0; v /= 1000) {
    if (v % 1000) {
      ++groups;
      last = v % 1000;
    }
  }
  return groups == 1 && (last < 100 || last % 100 == 0);
}

}

std::string PortugueseNumberToWords(int64_t n) {
  if (n == 0) return "zero";
  if (n < 0) return "menos " + PortugueseNumberToWords(-n);

  if (n >= 1 && n <= 9) return HrOnes()[static_cast<size_t>(n)];
  if (n >= 10 && n <= 19) return HrTeens()[static_cast<size_t>(n - 10)];
  if (n >= 20 && n <= 99) {
    if (n % 10 == 0) return HrTens()[static_cast<size_t>(n / 10)];
    return std::string(HrTens()[static_cast<size_t>(n / 10)]) + " e " +
           HrOnes()[static_cast<size_t>(n % 10)];
  }
  if (n >= 100 && n <= 999) {
    if (n == 100) return "cem";
    int64_t h = n / 100, r = n % 100;
    if (r == 0) return HrHundreds()[static_cast<size_t>(h)];
    return std::string(HrHundreds()[static_cast<size_t>(h)]) + " e " + PortugueseNumberToWords(r);
  }
  if (n >= 1000 && n <= 999999) {
    int64_t t = n / 1000, r = n % 1000;
    std::string prefix = (t == 1) ? "mil" : (PortugueseNumberToWords(t) + " mil");
    if (r == 0) return prefix;
    return prefix + (JoinWithE(r) ? " e " : " ") + PortugueseNumberToWords(r);
  }
  if (n >= 1000000 && n <= 999999999) {
    int64_t m = n / 1000000, r = n % 1000000;
    std::string prefix = (m == 1) ? "um milhão" : (PortugueseNumberToWords(m) + " milhões");
    if (r == 0) return prefix;
    return prefix + (JoinWithE(r) ? " e " : " ") + PortugueseNumberToWords(r);
  }
  int64_t b = n / 1000000000, r = n % 1000000000;
  std::string prefix = (b == 1) ? "um bilhão" : (PortugueseNumberToWords(b) + " bilhões");
  if (r == 0) return prefix;
  return prefix + (JoinWithE(r) ? " e " : " ") + PortugueseNumberToWords(r);
}

std::string PortugueseNumberToWordsDigits(const std::string& digits) {
  if (digits.size() <= 18) return PortugueseNumberToWords(std::stoll(digits));

  const std::string b = digits.substr(0, digits.size() - 9);
  const std::string r = StripLeadingZeros(std::string_view(digits).substr(digits.size() - 9));
  std::string prefix = PortugueseNumberToWordsDigits(b) + " bilhões";
  if (r == "0") return prefix;
  return prefix + " e " + PortugueseNumberToWordsDigits(r);
}

PortugueseUtils::PortugueseUtils()
    : portuguese_decimal_re_(py::CompileRegex(u"([0-9]+),([0-9]+)")),
      masc_ordinal_re_(py::CompileRegex(u"([0-9]+)\\.?º")),
      fem_ordinal_re_(py::CompileRegex(u"([0-9]+)\\.?ª")) {

  comma_number_re_ = py::CompileRegex(u"(?<!\\d)([1-9][0-9]{0,2}(?:\\.[0-9]{3})+)(?!\\d)");
}

namespace {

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
  return PyInt(s, &n, &big) ? PortugueseCardinal(n) : PortugueseCardinalDigits(big);
}

std::string OrdinalOf(const icu::UnicodeString& s) {
  int64_t n = 0;
  std::string big;
  return PyInt(s, &n, &big) ? PortugueseOrdinal(n) : PortugueseOrdinalDigits(big);
}

std::string NumberToWordsOf(const icu::UnicodeString& s) {
  int64_t n = 0;
  std::string big;
  return PyInt(s, &n, &big) ? PortugueseNumberToWords(n) : PortugueseNumberToWordsDigits(big);
}

const std::map<int64_t, std::string>& MascOrdinals() {
  static const std::map<int64_t, std::string> m = {
      {1, "primeiro"}, {2, "segundo"}, {3, "terceiro"}, {4, "quarto"},
      {5, "quinto"}, {6, "sexto"}, {7, "sétimo"}, {8, "oitavo"},
      {9, "nono"}, {10, "décimo"},
  };
  return m;
}
const std::map<int64_t, std::string>& FemOrdinals() {
  static const std::map<int64_t, std::string> m = {
      {1, "primeira"}, {2, "segunda"}, {3, "terceira"}, {4, "quarta"},
      {5, "quinta"}, {6, "sexta"}, {7, "sétima"}, {8, "oitava"},
      {9, "nona"}, {10, "décima"},
  };
  return m;
}

std::string GenderedOrdinalOf(const icu::UnicodeString& s, const std::map<int64_t, std::string>& table) {
  int64_t n = 0;
  std::string big;
  if (!PyInt(s, &n, &big)) return PortugueseOrdinalDigits(big);
  auto it = table.find(n);
  return it != table.end() ? it->second : PortugueseOrdinal(n);
}

}

std::string PortugueseUtils::ConvertNumberToOrdinal(const std::string& number) const {

  icu::UnicodeString u = FromUtf8(number);
  bool digitsOnly = !u.isEmpty();
  for (int32_t i = 0; digitsOnly && i < u.length(); ++i) digitsOnly = u[i] >= u'0' && u[i] <= u'9';
  if (digitsOnly) return NumberToWordsOf(u);
  return PortugueseNumberToWords(std::stoll(number));
}

icu::UnicodeString PortugueseUtils::ExpandMascOrdinalMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  return FromUtf8(GenderedOrdinalOf(m.group(1, status), MascOrdinals()));
}

icu::UnicodeString PortugueseUtils::ExpandFemOrdinalMatch(icu::RegexMatcher& m) const {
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

icu::UnicodeString PortugueseUtils::ExpandPortugueseDecimalMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string intWords = CardinalOf(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string decWords = FractionWords(m.group(2, s2), "zero", [](const icu::UnicodeString& d) { return CardinalOf(d); });
  return FromUtf8(intWords + " vírgula " + decWords);
}

icu::UnicodeString PortugueseUtils::ExpandDecimalPointMatch(icu::RegexMatcher& m) const {

  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(1, status);
  int32_t dot = whole.indexOf(u'.');
  std::string intWords = CardinalOf(icu::UnicodeString(whole, 0, dot));
  std::string decWords = FractionWords(icu::UnicodeString(whole, dot + 1), "zero", [](const icu::UnicodeString& d) { return CardinalOf(d); });
  return FromUtf8(intWords + " vírgula " + decWords);
}

icu::UnicodeString PortugueseUtils::ExpandNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  return FromUtf8(NumberToWordsOf(m.group(status)));
}

icu::UnicodeString PortugueseUtils::ExpandComposedOrdinalMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  return FromUtf8(OrdinalOf(m.group(1, status)));
}

std::string PortugueseUtils::RemoveCommas(const std::string& text) const {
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

std::string PortugueseUtils::ExpandDecimal(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = portuguese_decimal_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandPortugueseDecimalMatch(m); });
  t = decimal_number_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandDecimalPointMatch(m); });
  return ToUtf8(t);
}

std::string PortugueseUtils::ExpandOrdinal(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = masc_ordinal_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandMascOrdinalMatch(m); });
  t = fem_ordinal_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandFemOrdinalMatch(m); });
  return ToUtf8(t);
}

}
