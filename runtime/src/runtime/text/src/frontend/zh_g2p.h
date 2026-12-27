#pragma once

#include <string>
#include <vector>

namespace normaliser::frontend::zh {

std::string DataPath();

void EnsureLoaded();

std::string G2p(const std::string& utf8);

std::vector<std::string> JiebaCut(const std::string& utf8);

std::vector<std::string> LazyPinyin(const std::string& utf8);

}
