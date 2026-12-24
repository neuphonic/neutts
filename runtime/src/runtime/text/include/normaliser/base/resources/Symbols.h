#pragma once

#include <map>
#include <utility>

#include "normaliser/IcuRegex.h"
#include "normaliser/base/PyUnicode.h"

namespace normaliser::symbols {

inline const IcuRegex& RepeatedPunct() {
  static const IcuRegex re = py::CompileRegex(u"([!?])\\1+");
  return re;
}

inline const IcuRegex& HashtagNumber() {
  static const IcuRegex re = py::CompileRegex(u"#(\\d+)");
  return re;
}

inline const IcuRegex& VersionNumber() {
  static const IcuRegex re = py::CompileRegex(u"\\bv(\\d+(?:[.,]\\d+)+)\\b", py::kIgnoreCase);
  return re;
}

inline const IcuRegex& Multiply() { static const IcuRegex re = py::CompileRegex(u"×"); return re; }
inline const IcuRegex& Divide() { static const IcuRegex re = py::CompileRegex(u"÷"); return re; }
inline const IcuRegex& Equals() { static const IcuRegex re = py::CompileRegex(u"\\s*=\\s*"); return re; }
inline const IcuRegex& LessThan() { static const IcuRegex re = py::CompileRegex(u"\\s*<\\s*"); return re; }
inline const IcuRegex& GreaterThan() { static const IcuRegex re = py::CompileRegex(u"\\s*>\\s*"); return re; }
inline const IcuRegex& LessEqual() { static const IcuRegex re = py::CompileRegex(u"≤"); return re; }
inline const IcuRegex& GreaterEqual() { static const IcuRegex re = py::CompileRegex(u"≥"); return re; }

inline const IcuRegex& StrictMath() {
  static const IcuRegex re = py::CompileRegex(u"^(?=.*=\\s*\\d+$).*?(\\s*[\\+\\-\\/=\\^]\\s*)(?=\\d)");
  return re;
}
inline const IcuRegex& Math() { return StrictMath(); }

inline const IcuRegex& PlusMinus() { static const IcuRegex re = py::CompileRegex(u"±\\s*"); return re; }
inline const IcuRegex& Pi() { static const IcuRegex re = py::CompileRegex(u"\\bπ\\b"); return re; }
inline const IcuRegex& Infinity() { static const IcuRegex re = py::CompileRegex(u"∞"); return re; }
inline const IcuRegex& Copyright() { static const IcuRegex re = py::CompileRegex(u"©\\s*"); return re; }
inline const IcuRegex& Trademark() { static const IcuRegex re = py::CompileRegex(u"™"); return re; }
inline const IcuRegex& Registered() { static const IcuRegex re = py::CompileRegex(u"®"); return re; }

inline const IcuRegex& DegreeAlone() {
  static const IcuRegex re = py::CompileRegex(u"(\\d+(?:\\.\\d+)?)\\s*°(?![CcFf])");
  return re;
}

inline const IcuRegex& Fraction() { static const IcuRegex re = py::CompileRegex(u"\\b(\\d+)/(\\d+)\\b"); return re; }
inline const IcuRegex& MixedFraction() {
  static const IcuRegex re = py::CompileRegex(u"\\b(\\d+)\\s+(\\d+)/(\\d+)\\b");
  return re;
}

inline const std::map<char16_t, std::pair<int, int>>& UnicodeFractions() {
  static const std::map<char16_t, std::pair<int, int>> table = {
      {u'½', {1, 2}}, {u'⅓', {1, 3}}, {u'⅔', {2, 3}},
      {u'¼', {1, 4}}, {u'¾', {3, 4}}, {u'⅕', {1, 5}},
      {u'⅖', {2, 5}}, {u'⅗', {3, 5}}, {u'⅘', {4, 5}},
      {u'⅙', {1, 6}}, {u'⅚', {5, 6}}, {u'⅛', {1, 8}},
      {u'⅜', {3, 8}}, {u'⅝', {5, 8}}, {u'⅞', {7, 8}},
  };
  return table;
}

}
