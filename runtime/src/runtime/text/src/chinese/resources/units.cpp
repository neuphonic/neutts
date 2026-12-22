#include "normaliser/chinese/resources/Units.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::chinese {

namespace {

const icu::UnicodeString& UnitsAlternation() {
  static const icu::UnicodeString alt =
      u"km/h|km/s|kcal|km²|km2|km³|km3|lbs|mph|gal|kWh|GHz|MHz|kHz|sec|min|kPa|bar|cal|ppm|"
      u"km|KM|m²|m2|m³|m3|cm|CM|mm|kg|KG|mg|MG|lb|oz|kt|ml|mL|ha|ft|mi|yd|kV|mV|mA|kW|KW|MW|"
      u"Hz|TB|GB|MB|KB|kb|mb|gb|ms|hr|°C|°F|°K|dB|db|kJ|HP|hp|m|g|G|t|l|L|V|A|W";
  return alt;
}

}

ChineseUnits::ChineseUnits()
    : units_re_(py::CompileRegex(icu::UnicodeString(u"([0-9\\.\\,]*[0-9]+)[ ]*(") + UnitsAlternation() +
                                 icu::UnicodeString(u")(\\b|\\.|,|$)"))) {
  units_dict_full_ = {

      {"km", "千米"}, {"KM", "千米"}, {"km²", "平方千米"}, {"km2", "平方千米"},
      {"km³", "立方千米"}, {"km3", "立方千米"}, {"km/h", "千米每小时"}, {"km/s", "千米每秒"},
      {"m", "米"}, {"m²", "平方米"}, {"m2", "平方米"}, {"m³", "立方米"}, {"m3", "立方米"},
      {"cm", "厘米"}, {"CM", "厘米"}, {"mm", "毫米"},

      {"kg", "千克"}, {"KG", "千克"}, {"g", "克"}, {"G", "克"}, {"mg", "毫克"}, {"MG", "毫克"},
      {"t", "吨"}, {"lb", "磅"}, {"lbs", "磅"}, {"oz", "盎司"},

      {"mph", "英里每小时"}, {"kt", "节"},

      {"ml", "毫升"}, {"mL", "毫升"}, {"l", "升"}, {"L", "升"}, {"gal", "加仑"},

      {"ha", "公顷"},

      {"ft", "英尺"}, {"mi", "英里"}, {"yd", "码"},

      {"kV", "千伏"}, {"mV", "毫伏"}, {"V", "伏"}, {"mA", "毫安"}, {"A", "安培"},

      {"kWh", "千瓦时"}, {"kW", "千瓦"}, {"KW", "千瓦"}, {"MW", "兆瓦"}, {"W", "瓦"},

      {"GHz", "吉赫兹"}, {"MHz", "兆赫兹"}, {"kHz", "千赫兹"}, {"Hz", "赫兹"},

      {"TB", "太字节"}, {"GB", "吉字节"}, {"MB", "兆字节"}, {"KB", "千字节"},
      {"kb", "千字节"}, {"mb", "兆字节"}, {"gb", "吉字节"},

      {"ms", "毫秒"}, {"sec", "秒"}, {"min", "分钟"}, {"hr", "小时"},

      {"°C", "摄氏度"}, {"°F", "华氏度"}, {"°K", "开尔文"},

      {"dB", "分贝"}, {"db", "分贝"}, {"kPa", "千帕"}, {"bar", "巴"}, {"kcal", "千卡"},
      {"cal", "卡路里"}, {"kJ", "千焦"}, {"HP", "马力"}, {"hp", "马力"}, {"ppm", "百万分之"},
  };
}

icu::UnicodeString ChineseUnits::ExpandUnitsMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  std::string numberStr = ToUtf8(m.group(1, s1));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string unit = ToUtf8(m.group(2, s2));

  const std::string& unitWord = units_dict_full_.at(unit);
  std::string number = utils_.ExpandDecimal(numberStr);
  number = utils_.ExpandNumber(number);
  return FromUtf8(number + unitWord);
}

std::string ChineseUnits::ExpandUnits(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = units_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandUnitsMatch(m); });
  return ToUtf8(t);
}

}
