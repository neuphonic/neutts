#include "normaliser/portuguese/resources/Units.h"

#include <set>
#include <vector>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::portuguese {

namespace {

const icu::UnicodeString& UnitsAlternation() {
  static const icu::UnicodeString alt =
      u"km/h|km/s|km²|km2|lbs|mph|kWh|kHz|MHz|GHz|sec|min|"
      u"km|m²|m2|cm|mm|kg|mg|lb|oz|ml|mL|ha|ft|mi|kV|mV|kW|MW|Hz|KB|MB|GB|TB|ms|hr|°C|°F|dB|"
      u"m|g|t|l|L|V|W";
  return alt;
}

const icu::UnicodeString& AbbrevUnitsAlternation() {
  static const icu::UnicodeString alt =
      u"km/h|km/s|km²|km2|lbs|mph|kWh|kHz|sec|min|"
      u"km|m²|m2|cm|mm|kg|mg|lb|oz|ml|mL|ha|ft|mi|kV|mV|kW|ms|hr|°C|°F|dB|"
      u"m|g|t|l";
  return alt;
}

const std::set<std::string>& FracWords() {
  static const std::set<std::string> s = {
      "meio", "meia", "terço", "terços", "quarto", "quartos", "quinto",
      "quintos", "sexto", "sextos", "sétimo", "oitavo", "oitavos",
      "nono", "décimo", "décimos", "avos", "avo",
  };
  return s;
}

icu::UnicodeString LastTokenLower(const icu::UnicodeString& s) {
  int32_t end = s.length();
  while (end > 0 && py::IsReSpace(s.char32At(end - 1))) end = s.moveIndex32(end, -1);
  int32_t start = end;
  while (start > 0 && !py::IsReSpace(s.char32At(start - 1))) start = s.moveIndex32(start, -1);
  return py::Lower(icu::UnicodeString(s, start, end - start));
}

}

PortugueseUnits::PortugueseUnits()
    : units_re_(py::CompileRegex(icu::UnicodeString(u"([0-9\\.\\,]*[0-9]+)[ ]*(") + UnitsAlternation() +
                                 u")(\\b|\\.|,)")),
      frac_unit_re_(py::CompileRegex(
          icu::UnicodeString(
              u"([a-záàâãéèêíìîóòôõúùûç](?:[a-záàâãéèêíìîóòôõúùûç ]*[a-záàâãéèêíìîóòôõúùûç])?)\\s+(") +
          AbbrevUnitsAlternation() + u")(\\b|,|\\.)")) {
  units_dict_full_ = {

      {"km", {"quilômetros", "quilômetro"}},
      {"km²", {"quilômetros quadrados", "quilômetro quadrado"}},
      {"km2", {"quilômetros quadrados", "quilômetro quadrado"}},
      {"km/h", {"quilômetros por hora", "quilômetro por hora"}},
      {"km/s", {"quilômetros por segundo", "quilômetro por segundo"}},
      {"m", {"metros", "metro"}},
      {"m²", {"metros quadrados", "metro quadrado"}},
      {"m2", {"metros quadrados", "metro quadrado"}},
      {"cm", {"centímetros", "centímetro"}},
      {"mm", {"milímetros", "milímetro"}},

      {"kg", {"quilogramas", "quilograma"}},
      {"g", {"gramas", "grama"}},
      {"mg", {"miligramas", "miligrama"}},
      {"t", {"toneladas", "tonelada"}},
      {"lb", {"libras", "libra"}},
      {"lbs", {"libras", "libra"}},
      {"oz", {"onças", "onça"}},

      {"mph", {"milhas por hora", "milha por hora"}},

      {"ml", {"mililitros", "mililitro"}},
      {"mL", {"mililitros", "mililitro"}},
      {"l", {"litros", "litro"}},
      {"L", {"litros", "litro"}},

      {"ha", {"hectares", "hectare"}},

      {"ft", {"pés", "pé"}},
      {"mi", {"milhas", "milha"}},

      {"V", {"volts", "volt"}},
      {"kV", {"quilovolts", "quilovolt"}},
      {"mV", {"milivolts", "milivolt"}},
      {"W", {"watts", "watt"}},
      {"kW", {"quilowatts", "quilowatt"}},
      {"MW", {"megawatts", "megawatt"}},
      {"kWh", {"quilowatts-hora", "quilowatt-hora"}},

      {"Hz", {"hertz", "hertz"}},
      {"kHz", {"quilohertz", "quilohertz"}},
      {"MHz", {"megahertz", "megahertz"}},
      {"GHz", {"gigahertz", "gigahertz"}},

      {"KB", {"kilobytes", "kilobyte"}},
      {"MB", {"megabytes", "megabyte"}},
      {"GB", {"gigabytes", "gigabyte"}},
      {"TB", {"terabytes", "terabyte"}},

      {"ms", {"milissegundos", "milissegundo"}},
      {"sec", {"segundos", "segundo"}},
      {"min", {"minutos", "minuto"}},
      {"hr", {"horas", "hora"}},

      {"°C", {"graus", "grau"}},
      {"°F", {"graus Fahrenheit", "grau Fahrenheit"}},

      {"dB", {"decibéis", "decibel"}},
  };
}

icu::UnicodeString PortugueseUnits::ExpandUnitsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string numberStr = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string unit = ToUtf8(m.group(2, s2));

  const auto& [plural, singular] = units_dict_full_.at(unit);

  std::string number = utils_.ExpandDecimal(numberStr);
  number = utils_.ExpandNumber(number);

  if (py::Strip(FromUtf8(numberStr)) == icu::UnicodeString(u"1")) return FromUtf8("um " + singular);
  return FromUtf8(number + " " + plural);
}

icu::UnicodeString PortugueseUnits::ExpandFracUnitMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString preceding = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  std::string unit = ToUtf8(m.group(2, s2));
  UErrorCode s3 = U_ZERO_ERROR;
  icu::UnicodeString trailing = m.group(3, s3);

  auto it = units_dict_full_.find(unit);
  if (it == units_dict_full_.end()) {
    UErrorCode s0 = U_ZERO_ERROR;
    return m.group(s0);
  }

  icu::UnicodeString last = LastTokenLower(preceding);
  if (last.isEmpty() || FracWords().find(ToUtf8(last)) == FracWords().end()) {
    UErrorCode s0 = U_ZERO_ERROR;
    return m.group(s0);
  }

  const std::string& singular = it->second.second;
  return preceding + FromUtf8(" de " + singular) + trailing;
}

std::string PortugueseUnits::ExpandUnits(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = units_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandUnitsMatch(m); });
  t = frac_unit_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandFracUnitMatch(m); });
  return ToUtf8(t);
}

}
