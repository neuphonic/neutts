#include "normaliser/spanish/resources/Units.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::spanish {

namespace {

const icu::UnicodeString& UnitsAlternation() {
  static const icu::UnicodeString alt =
      u"km/h|km/s|km²|km2|km³|km3|lbs|mph|gal|kWh|kHz|MHz|GHz|sec|min|bar|"
      u"km|KM|m²|m2|m³|m3|cm|CM|mm|MM|kg|KG|mg|MG|lb|oz|kt|ml|mL|ha|ft|mi|yd|"
      u"kV|mV|mA|kW|KW|MW|Hz|KB|kb|MB|mb|GB|gb|TB|ms|hr|°C|°F|°K|dB|db|kJ|HP|"
      u"hp|m|M|g|G|t|l|L|V|v|A|W";
  return alt;
}
}

SpanishUnits::SpanishUnits()

    : units_re_(py::CompileRegex(icu::UnicodeString(u"([0-9\\.\\,]*[0-9]+)[ ]*(") + UnitsAlternation() +
                                 u")(\\b|\\.|,)")),
      fraction_unit_re_(py::CompileRegex(
          icu::UnicodeString(u"(medio|un cuarto|tres cuartos|un tercio|dos tercios|un quinto)[ ]*(") +
          UnitsAlternation() + u")(\\b|\\.|,)")) {
  units_dict_full_ = {

      {"km", {"kilómetros", "kilómetro"}}, {"KM", {"kilómetros", "kilómetro"}},
      {"km²", {"kilómetros cuadrados", "kilómetro cuadrado"}}, {"km2", {"kilómetros cuadrados", "kilómetro cuadrado"}},
      {"km³", {"kilómetros cúbicos", "kilómetro cúbico"}}, {"km3", {"kilómetros cúbicos", "kilómetro cúbico"}},
      {"km/h", {"kilómetros por hora", "kilómetro por hora"}}, {"km/s", {"kilómetros por segundo", "kilómetro por segundo"}},
      {"m", {"metros", "metro"}}, {"M", {"metros", "metro"}},
      {"m²", {"metros cuadrados", "metro cuadrado"}}, {"m2", {"metros cuadrados", "metro cuadrado"}},
      {"m³", {"metros cúbicos", "metro cúbico"}}, {"m3", {"metros cúbicos", "metro cúbico"}},
      {"cm", {"centímetros", "centímetro"}}, {"CM", {"centímetros", "centímetro"}},
      {"mm", {"milímetros", "milímetro"}}, {"MM", {"milímetros", "milímetro"}},

      {"kg", {"kilogramos", "kilogramo"}}, {"KG", {"kilogramos", "kilogramo"}},
      {"g", {"gramos", "gramo"}}, {"G", {"gramos", "gramo"}},
      {"mg", {"miligramos", "miligramo"}}, {"MG", {"miligramos", "miligramo"}},
      {"t", {"toneladas", "tonelada"}},
      {"lb", {"libras", "libra"}}, {"lbs", {"libras", "libra"}},
      {"oz", {"onzas", "onza"}},

      {"mph", {"millas por hora", "milla por hora"}}, {"kt", {"nudos", "nudo"}},

      {"ml", {"mililitros", "mililitro"}}, {"mL", {"mililitros", "mililitro"}},
      {"l", {"litros", "litro"}}, {"L", {"litros", "litro"}},
      {"gal", {"galones", "galón"}},

      {"ha", {"hectáreas", "hectárea"}},

      {"ft", {"pies", "pie"}}, {"mi", {"millas", "milla"}}, {"yd", {"yardas", "yarda"}},

      {"V", {"voltios", "voltio"}}, {"v", {"voltios", "voltio"}},
      {"kV", {"kilovoltios", "kilovoltio"}}, {"mV", {"milivoltios", "milivoltio"}},
      {"A", {"amperios", "amperio"}}, {"mA", {"miliamperios", "miliamperio"}},

      {"W", {"vatios", "vatio"}}, {"kW", {"kilovatios", "kilovatio"}}, {"KW", {"kilovatios", "kilovatio"}},
      {"MW", {"megavatios", "megavatio"}}, {"kWh", {"kilovatios hora", "kilovatio hora"}},

      {"Hz", {"hercios", "hercio"}}, {"kHz", {"kilohercios", "kilohercio"}},
      {"MHz", {"megahercios", "megahercio"}}, {"GHz", {"gigahercios", "gigahercio"}},

      {"KB", {"kilobytes", "kilobyte"}}, {"kb", {"kilobytes", "kilobyte"}},
      {"MB", {"megabytes", "megabyte"}}, {"mb", {"megabytes", "megabyte"}},
      {"GB", {"gigabytes", "gigabyte"}}, {"gb", {"gigabytes", "gigabyte"}},
      {"TB", {"terabytes", "terabyte"}},

      {"ms", {"milisegundos", "milisegundo"}}, {"sec", {"segundos", "segundo"}},
      {"min", {"minutos", "minuto"}}, {"hr", {"horas", "hora"}},

      {"°C", {"grados Celsius", "grado Celsius"}}, {"°F", {"grados Fahrenheit", "grado Fahrenheit"}},
      {"°K", {"kelvin", "kelvin"}},

      {"dB", {"decibelios", "decibelio"}}, {"db", {"decibelios", "decibelio"}},

      {"bar", {"bares", "bar"}}, {"kJ", {"kilojulios", "kilojulio"}},
      {"HP", {"caballos de vapor", "caballo de vapor"}}, {"hp", {"caballos de vapor", "caballo de vapor"}},
  };
}

icu::UnicodeString SpanishUnits::ExpandUnitsMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string numberStr = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string unit = ToUtf8(m.group(2, s2));

  const auto& [plural, singular] = units_dict_full_.at(unit);

  std::string number = utils_.ExpandDecimal(numberStr);
  number = utils_.ExpandNumber(number);

  if (py::Strip(FromUtf8(numberStr)) == icu::UnicodeString(u"1")) return FromUtf8("un " + singular);
  return FromUtf8(number + " " + plural);
}

icu::UnicodeString SpanishUnits::ExpandFractionUnitMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string fraction = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string unit = ToUtf8(m.group(2, s2));
  const auto& [plural, singular] = units_dict_full_.at(unit);
  (void)plural;

  std::string fractionLower = ToUtf8(py::Lower(FromUtf8(fraction)));
  if (fractionLower == "medio" || fractionLower == "media") {
    return FromUtf8(fraction + " " + singular);
  }
  return FromUtf8(fraction + " de " + singular);
}

std::string SpanishUnits::ExpandUnits(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = units_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandUnitsMatch(m); });
  t = fraction_unit_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandFractionUnitMatch(m); });
  return ToUtf8(t);
}

}
