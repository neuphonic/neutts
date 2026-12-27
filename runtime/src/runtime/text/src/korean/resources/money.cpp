#include "normaliser/korean/resources/Money.h"

#include <vector>

#include "normaliser/korean/resources/PyRegex.h"
#include "normaliser/korean/resources/Utils.h"

namespace normaliser::korean {

namespace {

icu::UnicodeString DropCommas(const icu::UnicodeString& s) {
  icu::UnicodeString out;
  for (int32_t i = 0; i < s.length(); ++i)
    if (s[i] != u',') out += s[i];
  return out;
}

std::vector<icu::UnicodeString> SplitDots(const icu::UnicodeString& s) {
  std::vector<icu::UnicodeString> parts;
  int32_t start = 0;
  for (int32_t i = 0; i <= s.length(); ++i) {
    if (i == s.length() || s[i] == u'.') {
      parts.emplace_back(s, start, i - start);
      start = i + 1;
    }
  }
  return parts;
}

std::string IntOrZero(const icu::UnicodeString& p) { return p.isEmpty() ? "0" : py::PyInt(p); }

std::string SecondOrZero(const std::vector<icu::UnicodeString>& parts) {
  return (parts.size() > 1 && !parts[1].isEmpty()) ? py::PyInt(parts[1]) : "0";
}

icu::UnicodeString StripJoined(const icu::UnicodeString& s) { return py::Strip(s); }

}

KoreanMoney::KoreanMoney()

    : money_units_re_(py::Compile(u"([₩\\$€£])([0-9\\.\\,]*[0-9]+)[ ]*(mil|bil|k|m|b|만|억|조|K|M|B)\\.*")),
      won_re_(py::Compile(u"₩([0-9\\,]+)")),
      won_text_re_(py::Compile(u"([0-9][0-9\\,]*)원")),
      dollars_re_(py::Compile(u"\\$([0-9\\.\\,]*[0-9]+)")),
      euros_re_(py::Compile(u"€([0-9\\.\\,]*[0-9]+)")),
      pounds_re_(py::Compile(u"£([0-9\\.\\,]*[0-9]+)")),
      kroner_re_(py::Compile(u"([0-9\\.\\,]*[0-9]+)[ ]{0,1}kr[\\.]{0,1}")) {}

std::string KoreanMoney::ExpandCurrency(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  t = money_units_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    static const std::map<icu::UnicodeString, icu::UnicodeString> kUnits = {
        {u"k", u"천"}, {u"m", u"백만"}, {u"mil", u"백만"}, {u"bil", u"십억"}, {u"b", u"십억"},
        {u"만", u"만"}, {u"억", u"억"}, {u"조", u"조"}, {u"K", u"천"}, {u"M", u"백만"}, {u"B", u"십억"},
    };
    static const std::map<icu::UnicodeString, icu::UnicodeString> kSymbols = {
        {u"₩", u"원"}, {u"$", u"달러"}, {u"€", u"유로"}, {u"£", u"파운드"},
    };
    icu::UnicodeString symbol = py::Group(m, 1);
    icu::UnicodeString amount = DropCommas(py::Group(m, 2));
    const icu::UnicodeString& unitWord = kUnits.at(py::Group(m, 3));
    auto it = kSymbols.find(symbol);
    icu::UnicodeString currency = it != kSymbols.end() ? it->second : icu::UnicodeString();
    std::vector<icu::UnicodeString> parts = SplitDots(amount);
    std::string integer = py::PyInt(parts[0]);
    if (parts.size() > 1 && !parts[1].isEmpty()) {
      std::string dec = py::PyInt(parts[1]);
      return StripJoined(SinoKorean(integer) + u" 점 " + SinoKorean(dec) + u" " + unitWord + u" " + currency);
    }
    return StripJoined(SinoKorean(integer) + u" " + unitWord + u" " + currency);
  });

  t = won_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {

    return SinoKorean(py::PyInt(DropCommas(py::Group(m, 1)))) + u" 원";
  });

  t = won_text_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    return SinoKorean(py::PyInt(DropCommas(py::Group(m, 1)))) + u" 원";
  });

  t = dollars_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    std::vector<icu::UnicodeString> parts = SplitDots(DropCommas(py::Group(m, 1)));
    std::string dollars = IntOrZero(parts[0]);
    std::string cents = SecondOrZero(parts);
    bool d = !py::IsZero(dollars), c = !py::IsZero(cents);
    if (d && c) return SinoKorean(dollars) + u" 달러 " + SinoKorean(cents) + u" 센트";
    if (d) return SinoKorean(dollars) + u" 달러";
    if (c) return SinoKorean(cents) + u" 센트";
    return u"영 달러";
  });

  t = euros_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    std::vector<icu::UnicodeString> parts = SplitDots(DropCommas(py::Group(m, 1)));
    std::string euros = IntOrZero(parts[0]);
    std::string cents = SecondOrZero(parts);
    bool e = !py::IsZero(euros), c = !py::IsZero(cents);
    if (e && c) return SinoKorean(euros) + u" 유로 " + SinoKorean(cents) + u" 센트";

    if (e) return SinoKorean(euros) + u" 유로";
    return u"영 유로";
  });

  t = pounds_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    std::vector<icu::UnicodeString> parts = SplitDots(DropCommas(py::Group(m, 1)));
    std::string pounds = IntOrZero(parts[0]);
    std::string pence = SecondOrZero(parts);
    bool p = !py::IsZero(pounds), c = !py::IsZero(pence);
    if (p && c) return SinoKorean(pounds) + u" 파운드 " + SinoKorean(pence) + u" 펜스";
    if (p) return SinoKorean(pounds) + u" 파운드";
    if (c) return SinoKorean(pence) + u" 펜스";
    return u"영 파운드";
  });

  t = kroner_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    std::vector<icu::UnicodeString> parts = SplitDots(DropCommas(py::Group(m, 1)));
    std::string integer = IntOrZero(parts[0]);
    if (parts.size() > 1 && !parts[1].isEmpty()) {
      std::string dec = py::PyInt(parts[1]);
      return SinoKorean(integer) + u" 점 " + SinoKorean(dec) + u" 크로네";
    }
    return SinoKorean(integer) + u" 크로네";
  });

  return ToUtf8(t);
}

}
