#include "normaliser/chinese/resources/Abbreviations.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::chinese {

const AbbreviationList& Abbreviations() {
  static const AbbreviationList list = [] {
    AbbreviationList l;
    l.emplace_back(py::CompileRegex(u"\\bDr\\.", py::kIgnoreCase), u"博士");
    l.emplace_back(py::CompileRegex(u"\\bProf\\.", py::kIgnoreCase), u"教授");
    l.emplace_back(py::CompileRegex(u"\\betc\\.", py::kIgnoreCase), u"等等");
    l.emplace_back(py::CompileRegex(u"\\bvs\\.", py::kIgnoreCase), u"对");
    l.emplace_back(py::CompileRegex(u"\\bNo\\.", py::kIgnoreCase), u"第");
    l.emplace_back(py::CompileRegex(u"\\bpp\\.", py::kIgnoreCase), u"第");
    l.emplace_back(py::CompileRegex(u"\\bp\\.", py::kIgnoreCase), u"第");
    return l;
  }();
  return list;
}

}
