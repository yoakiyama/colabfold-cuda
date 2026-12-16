// Boltz-2's prediction-method categories, matching boltz/data/const.py.
// An explicit method belongs to an INPUT, not to a process or a resident model.
#pragma once
#include <cctype>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lf {

inline int boltzMethodId(std::string method) {
  for (char& c : method) c = (char)std::tolower((unsigned char)c);
  static const std::vector<std::pair<std::string, int>> methods = {
    {"md", 0}, {"x-ray diffraction", 1}, {"electron microscopy", 2}, {"solution nmr", 3},
    {"solid-state nmr", 4}, {"neutron diffraction", 4}, {"electron crystallography", 4},
    {"fiber diffraction", 4}, {"powder diffraction", 4}, {"infrared spectroscopy", 4},
    {"fluorescence transfer", 4}, {"epr", 4}, {"theoretical model", 4}, {"solution scattering", 4},
    {"other", 4}, {"afdb", 5}, {"boltz-1", 6}, {"future1", 7}, {"future2", 8},
    {"future3", 9}, {"future4", 10}, {"future5", 11}
  };
  for (const auto& [name, id] : methods) if (method == name) return id;
  throw std::runtime_error("unknown Boltz-2 --method='" + method +
                           "' (use md, 'x-ray diffraction', 'electron microscopy', 'solution nmr', or another Boltz-2 method category)");
}

// canonicalFamily is familyFor(model).name. Absence stays absent, preserving the
// existing featuriser's bytes and the backend's X-ray default for older inputs.
inline std::optional<int> boltzMethodOption(const std::vector<std::string>& flags,
                                          const std::string& canonicalFamily) {
  std::optional<std::string> value;
  for (const auto& flag : flags) {
    if (flag == "--method") throw std::runtime_error("--method takes a value: --method=md");
    if (flag.compare(0, 9, "--method=") == 0 && !value) value = flag.substr(9);
  }
  if (!value) return std::nullopt;
  if (canonicalFamily != "boltz2") throw std::runtime_error("--method is supported only by Boltz-2, not " + canonicalFamily);
  return boltzMethodId(*value);
}

}  // namespace lf
