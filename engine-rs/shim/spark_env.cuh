#pragma once
#include <cstdlib>

// Read SPARK_<NAME> first, falling back to legacy GLM53_<NAME> for backward compatibility.
static inline const char* spark_env(const char* spark_key, const char* legacy_key) {
  if (const char* v = std::getenv(spark_key)) return v;
  return legacy_key ? std::getenv(legacy_key) : nullptr;
}
