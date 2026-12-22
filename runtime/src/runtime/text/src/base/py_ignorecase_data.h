#pragma once

#include <cstddef>
#include <cstdint>

#include "base/py_unicode_data.h"

namespace normaliser::py::data {

struct CodePointPair {
  uint32_t from;
  uint32_t to;
};

extern const CodePointPair kSreLower[];
extern const size_t kSreLowerSize;
extern const CodePointPair kSreUpper[];
extern const size_t kSreUpperSize;
extern const CodePointRange kSreCased[];
extern const size_t kSreCasedSize;
extern const CodePointPair kSreExtraCases[];
extern const size_t kSreExtraCasesSize;

}
