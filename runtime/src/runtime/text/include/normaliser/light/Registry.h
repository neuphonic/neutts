#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "normaliser/base/Normaliser.h"

namespace normaliser::light {

std::unique_ptr<Normaliser> MakeNormaliser(std::string_view iso);

const std::vector<std::string>& Languages();

}
