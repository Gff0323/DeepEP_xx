// Exercise the real shared launch and scratch vector with CPU tensors.
#include <torch/types.h>

namespace deepep::megamoe {
struct StreamAllocations {
    void RecordIfForeign(const torch::Tensor&) const {}
};
void CheckTensor(const torch::Tensor& t, int64_t dims, const char* name)
{
    TORCH_CHECK(t.dim() == dims && t.is_contiguous(), name);
}
void CheckTensor(c10::Device device, const torch::Tensor& t, at::IntArrayRef shape, torch::ScalarType dtype,
                 const char* name)
{
    TORCH_CHECK(t.device() == device && t.sizes() == shape && t.scalar_type() == dtype && t.is_contiguous(), name);
}
}  // namespace deepep::megamoe

#include "shared_bf16.hpp"

int main()
{
    using deepep::megamoe::SharedBF16Launch;
    constexpr int64_t m = 65, h = 192, f = 64, padded = 128;
    const auto dy = torch::empty({m, h}, torch::kBFloat16);
    for (bool recompute : {false, true}) {
        const SharedBF16Launch absent({}, dy, 0, {}, true, recompute);
        TORCH_CHECK(absent.scratch.empty() && !absent.args.dxGate && !absent.args.dxUp);
        for (bool mx : {false, true}) {
            for (bool packed : {false, true}) {
                if (packed && recompute) continue;
                auto w1 = torch::empty({1, 2 * f, h}, dy.options());
                auto w2 = torch::empty({1, h, f}, dy.options());
                auto saved = packed ? torch::empty({2 * m * f + m * f / 16}, torch::kUInt8)
                                    : torch::empty({2, m, f}, dy.options());
                std::vector<torch::Tensor> tensors = {torch::empty_like(dy),
                                                      w1,
                                                      w2,
                                                      saved,
                                                      torch::empty_like(w1, torch::kFloat32),
                                                      torch::empty_like(w2, torch::kFloat32)};
                auto pair = [&](int64_t rows, int64_t cols) {
                    tensors.push_back(torch::empty({rows, cols}, torch::kFloat8_e4m3fn));
                    tensors.push_back(torch::empty({rows, cols / 32}, torch::kByte));
                };
                if (mx) {
                    if (recompute) {
                        pair(m, h);
                        pair(2 * f, h);
                    }
                    pair(m, h);
                    pair(2 * h, f);
                    pair(f, h);
                    pair(h, padded);
                    pair(h, padded);
                }
                const SharedBF16Launch call(tensors, dy, 0, {}, true, recompute, 32, true);
                TORCH_CHECK(call.args.dxGate && bool(call.args.dxUp) == !mx && call.args.dxGate != call.args.dxUp);
                int count = 0;
                for (const auto& t : call.scratch) {
                    if (t.sizes() == dy.sizes() && t.scalar_type() == dy.scalar_type()) {
                        const auto addr = reinterpret_cast<uint64_t>(t.data_ptr());
                        TORCH_CHECK(addr == call.args.dxGate || addr == call.args.dxUp);
                        ++count;
                    }
                }
                TORCH_CHECK(count == (mx ? 1 : 2));
            }
        }
    }
}
