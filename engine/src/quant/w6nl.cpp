// src/quant/w6nl.cpp - the w6nl format's non-inlined quant-layer entry points (the ladder storage and the
// activation quantizers live in w6nl.hpp; this TU is the Generic-contract registration's target).
#include "strata/quant/w6nl.hpp"

#include <vector>

namespace strata::quant {

void quantize_w6a_e4m3_ref(const float* x, void* y, int64_t n) { quantize_w6a_e4m3(x, y, n); }

void quantize_w6nl_act_ref(const float* x, void* y, int64_t n) {
    thread_local std::vector<float> tmp;
    tmp.assign(x, x + n);
    w6nl_fwht128(tmp.data(), n);
    quantize_w6a_e4m3(tmp.data(), y, n);
}

}  // namespace strata::quant
