#include "normaliser/korean/resources/Abbreviations.h"

#include "normaliser/korean/resources/PyRegex.h"

namespace normaliser::korean {

const AbbreviationList& Abbreviations() {
  static const AbbreviationList list = [] {
    AbbreviationList l;
    l.emplace_back(py::Compile(u"\\bDr\\.\\s"), u"박사 ");
    l.emplace_back(py::Compile(u"\\bProf\\.\\s"), u"교수 ");
    l.emplace_back(py::Compile(u"\\bMr\\.\\s"), u"씨 ");
    l.emplace_back(py::Compile(u"\\bMrs\\.\\s"), u"씨 ");
    l.emplace_back(py::Compile(u"\\bMs\\.\\s"), u"씨 ");
    return l;
  }();
  return list;
}

const AbbreviationList& Shortenings() {
  static const AbbreviationList list = [] {
    AbbreviationList l;
    l.emplace_back(py::Compile(u"\\bvs\\.(?=\\s|$)"), u"대");
    l.emplace_back(py::Compile(u"\\betc\\.(?=\\s|$)"), u"등");
    return l;
  }();
  return list;
}

}
