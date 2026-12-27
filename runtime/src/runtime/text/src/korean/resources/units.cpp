#include "normaliser/korean/resources/Units.h"

#include <map>

#include "normaliser/korean/resources/PyRegex.h"

namespace normaliser::korean {

namespace {

const std::map<icu::UnicodeString, icu::UnicodeString>& UnitsDict() {
  static const std::map<icu::UnicodeString, icu::UnicodeString> m = {
      {u"kg", u"킬로그램"},     {u"g", u"그램"},           {u"mg", u"밀리그램"},   {u"t", u"톤"},
      {u"km", u"킬로미터"},     {u"m", u"미터"},           {u"cm", u"센티미터"},   {u"mm", u"밀리미터"},
      {u"L", u"리터"},          {u"mL", u"밀리리터"},      {u"l", u"리터"},        {u"ml", u"밀리리터"},
      {u"m3", u"세제곱미터"},   {u"m²", u"제곱미터"},      {u"m³", u"세제곱미터"}, {u"m2", u"제곱미터"},
      {u"km2", u"제곱킬로미터"}, {u"h", u"시간"},           {u"min", u"분"},        {u"s", u"초"},
      {u"sec", u"초"},          {u"km/h", u"킬로미터 퍼 시"}, {u"mph", u"마일 퍼 시"}, {u"W", u"와트"},
      {u"kW", u"킬로와트"},     {u"MW", u"메가와트"},      {u"V", u"볼트"},        {u"A", u"암페어"},
      {u"GB", u"기가바이트"},   {u"MB", u"메가바이트"},    {u"KB", u"킬로바이트"}, {u"TB", u"테라바이트"},
      {u"dB", u"데시벨"},       {u"°C", u"도 섭씨"},       {u"°F", u"도 화씨"},    {u"℃", u"도 섭씨"},
      {u"℉", u"도 화씨"},
  };
  return m;
}

}

KoreanUnits::KoreanUnits()

    : units_re_(py::Compile(
          u"([-]?[0-9]+(?:[.,][0-9]+)?)\\s*(km/h|km2|min|sec|mph|kg|mg|km|cm|mm|mL|ml|m3|m²|m³|m2|kW|MW|"
          u"GB|MB|KB|TB|dB|°C|°F|g|t|m|L|l|h|s|W|V|A|℃|℉)(?![a-zA-Z])")),
      celsius_re_(py::Compile(u"([-]?[0-9]+(?:[.,][0-9]+)?)\\s*°C")),
      fahrenheit_re_(py::Compile(u"([-]?[0-9]+(?:[.,][0-9]+)?)\\s*°F")) {}

icu::UnicodeString KoreanUnits::ExpandNumber(const icu::UnicodeString& number) const {

  return FromUtf8(utils_.ExpandNumber(utils_.ExpandDecimal(ToUtf8(number))));
}

std::string KoreanUnits::ExpandUnits(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = celsius_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) {
    return ExpandNumber(py::Group(m, 1)) + u" 도 섭씨";
  });
  t = fahrenheit_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) {
    return ExpandNumber(py::Group(m, 1)) + u" 도 화씨";
  });

  t = units_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) {
    return ExpandNumber(py::Group(m, 1)) + u" " + UnitsDict().at(py::Group(m, 2));
  });
  return ToUtf8(t);
}

}
