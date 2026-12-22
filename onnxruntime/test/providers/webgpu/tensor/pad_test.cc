// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

#ifdef USE_WEBGPU
#include "core/session/onnxruntime_session_options_config_keys.h"
#endif

namespace onnxruntime {
namespace test {

#ifdef USE_WEBGPU
namespace {
SessionOptions WebGpuOnlySessionOptions() {
  SessionOptions options;
  ORT_THROW_IF_ERROR(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  return options;
}

template <typename T>
void RunPadOnWebGpu(int opset, const std::string& mode, const std::vector<int64_t>& shape,
                    const std::vector<T>& data, const std::vector<int64_t>& pads,
                    std::optional<T> constant_value, const std::vector<int64_t>& output_shape,
                    const std::vector<T>& expected, const std::vector<int64_t>& axes = {}) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (webgpu_ep == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  OpTester test("Pad", opset);
  test.AddAttribute("mode", mode);
  test.AddInput<T>("data", shape, data);
  test.AddInput<int64_t>("pads", {static_cast<int64_t>(pads.size())}, pads, true);
  if (constant_value.has_value()) {
    test.AddInput<T>("constant_value", {1}, {*constant_value}, true);
  }
  if (!axes.empty()) {
    test.AddInput<int64_t>("axes", {static_cast<int64_t>(axes.size())}, axes, true);
  }
  test.AddOutput<T>("output", output_shape, expected);
  test.Config(WebGpuOnlySessionOptions()).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}
}  // namespace
TEST(PadOpTest, Pad_Wrap_WebGpu_LowerPadExceedsInt32Fails) {
  if (DefaultWebGpuExecutionProvider().get() == nullptr) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }

  OpTester test("Pad", 19);
  test.AddAttribute("mode", "wrap");
  test.AddInput<float>("data", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
  test.AddInput<int64_t>("pads", {2}, {2147483648LL, -2147483647LL}, true);
  test.AddOutput<float>("output", {5}, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultWebGpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure,
           "WebGPU Pad only supports lower pads in the int32 range", {}, nullptr, &eps);
}

TEST(PadOpTest, Pad_Wrap_WebGpu_PadGreaterThanInputDimension) {
  if (DefaultWebGpuExecutionProvider().get() == nullptr) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }

  OpTester test("Pad", 19);
  test.AddAttribute("mode", "wrap");
  test.AddInput<float>("data", {3}, {1.0f, 2.0f, 3.0f});
  test.AddInput<int64_t>("pads", {2}, {5, 0}, true);
  test.AddOutput<float>("output", {8}, {2.0f, 3.0f, 1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f});

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultWebGpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
}

TEST(PadOpTest, Pad_float32_constant_opset13_webgpu) {
  RunPadOnWebGpu<float>(
      13, "constant", {2, 3},
      {1.0f, 2.0f, 3.0f,
       4.0f, 5.0f, 6.0f},
      {1, 1, 0, 1}, 9.5f, {3, 5},
      {9.5f, 9.5f, 9.5f, 9.5f, 9.5f,
       9.5f, 1.0f, 2.0f, 3.0f, 9.5f,
       9.5f, 4.0f, 5.0f, 6.0f, 9.5f});
}

TEST(PadOpTest, Pad_uint8_constant_webgpu) {
  RunPadOnWebGpu<uint8_t>(
      13, "constant", {2, 3},
      {0, 1, 127,
       128, 200, 255},
      {1, 2, 0, 1}, uint8_t{200}, {3, 6},
      {200, 200, 200, 200, 200, 200,
       200, 200, 0, 1, 127, 200,
       200, 200, 128, 200, 255, 200});
}

TEST(PadOpTest, Pad_int8_constant_webgpu) {
  RunPadOnWebGpu<int8_t>(
      13, "constant", {2, 3},
      {-128, -1, 0,
       1, 2, 127},
      {1, 2, 0, 1}, int8_t{-5}, {3, 6},
      {-5, -5, -5, -5, -5, -5,
       -5, -5, -128, -1, 0, -5,
       -5, -5, 1, 2, 127, -5});
}

TEST(PadOpTest, Pad_uint8_edge_webgpu) {
  RunPadOnWebGpu<uint8_t>(
      23, "edge", {2, 3},
      {0, 1, 127,
       128, 200, 255},
      {0, 1, 1, 0}, std::nullopt, {3, 4},
      {0, 0, 1, 127,
       128, 128, 200, 255,
       128, 128, 200, 255});
}

TEST(PadOpTest, Pad_int8_edge_webgpu) {
  RunPadOnWebGpu<int8_t>(
      23, "edge", {2, 3},
      {-128, -1, 0,
       1, 2, 127},
      {0, 1, 1, 0}, std::nullopt, {3, 4},
      {-128, -128, -1, 0,
       1, 1, 2, 127,
       1, 1, 2, 127});
}

TEST(PadOpTest, Pad_uint8_reflect_webgpu) {
  RunPadOnWebGpu<uint8_t>(
      23, "reflect", {2, 3},
      {0, 1, 127,
       128, 200, 255},
      {1, 1, 0, 1}, std::nullopt, {3, 5},
      {200, 128, 200, 255, 200,
       1, 0, 1, 127, 1,
       200, 128, 200, 255, 200});
}

TEST(PadOpTest, Pad_int8_reflect_webgpu) {
  RunPadOnWebGpu<int8_t>(
      23, "reflect", {2, 3},
      {-128, -1, 0,
       1, 2, 127},
      {1, 1, 0, 1}, std::nullopt, {3, 5},
      {2, 1, 2, 127, 2,
       -1, -128, -1, 0, -1,
       2, 1, 2, 127, 2});
}

TEST(PadOpTest, Pad_uint8_wrap_webgpu) {
  RunPadOnWebGpu<uint8_t>(
      23, "wrap", {2, 3},
      {0, 1, 127,
       128, 200, 255},
      {3, 2, 1, 0}, std::nullopt, {6, 5},
      {200, 255, 128, 200, 255,
       1, 127, 0, 1, 127,
       200, 255, 128, 200, 255,
       1, 127, 0, 1, 127,
       200, 255, 128, 200, 255,
       1, 127, 0, 1, 127});
}

TEST(PadOpTest, Pad_int8_wrap_webgpu) {
  RunPadOnWebGpu<int8_t>(
      23, "wrap", {2, 3},
      {-128, -1, 0,
       1, 2, 127},
      {3, 2, 1, 0}, std::nullopt, {6, 5},
      {2, 127, 1, 2, 127,
       -1, 0, -128, -1, 0,
       2, 127, 1, 2, 127,
       -1, 0, -128, -1, 0,
       2, 127, 1, 2, 127,
       -1, 0, -128, -1, 0});
}

TEST(PadOpTest, Pad_int8_constant_1d_webgpu) {
  RunPadOnWebGpu<int8_t>(
      13, "constant", {5},
      {-128, -1, 0, 1, 127},
      {1, 2}, int8_t{-7}, {8},
      {-7, -128, -1, 0, 1, 127, -7, -7});
}

TEST(PadOpTest, Pad_uint8_constant_opset24_webgpu) {
  RunPadOnWebGpu<uint8_t>(
      24, "constant", {2, 3},
      {0, 1, 127,
       128, 200, 255},
      {2, 0, 0, 1}, uint8_t{7}, {4, 4},
      {7, 7, 7, 7,
       7, 7, 7, 7,
       0, 1, 127, 7,
       128, 200, 255, 7});
}

TEST(PadOpTest, Pad_uint8_constant_opset25_webgpu) {
  RunPadOnWebGpu<uint8_t>(
      25, "constant", {2, 3},
      {0, 1, 127,
       128, 200, 255},
      {2, 0, 0, 1}, uint8_t{7}, {4, 4},
      {7, 7, 7, 7,
       7, 7, 7, 7,
       0, 1, 127, 7,
       128, 200, 255, 7});
}

TEST(PadOpTest, Pad_int8_edge_opset25_webgpu) {
  RunPadOnWebGpu<int8_t>(
      25, "edge", {2, 3},
      {-128, -1, 0,
       1, 2, 127},
      {2, 0, 0, 1}, std::nullopt, {4, 4},
      {-128, -1, 0, 0,
       -128, -1, 0, 0,
       -128, -1, 0, 0,
       1, 2, 127, 127});
}

TEST(PadOpTest, Pad_float32_constant_opset25_webgpu) {
  RunPadOnWebGpu<float>(
      25, "constant", {3},
      {1.0f, 2.0f, 3.0f},
      {2, 1}, 7.5f, {6},
      {7.5f, 7.5f, 1.0f, 2.0f, 3.0f, 7.5f});
}

TEST(PadOpTest, Pad_uint8_negative_pads_webgpu) {
  RunPadOnWebGpu<uint8_t>(
      13, "constant", {2, 3},
      {0, 1, 127,
       128, 200, 255},
      {-1, 0, 0, -1}, uint8_t{9}, {1, 2},
      {128, 200});
}

TEST(PadOpTest, Pad_int8_zero_dim_input_webgpu) {
  RunPadOnWebGpu<int8_t>(
      13, "constant", {0, 2},
      {}, {1, 1, 1, 1}, int8_t{-3}, {2, 4},
      {-3, -3, -3, -3,
       -3, -3, -3, -3});
}

TEST(PadOpTest, Pad_uint8_constant_default_zero_webgpu) {
  RunPadOnWebGpu<uint8_t>(
      13, "constant", {2},
      {1, 2}, {1, 1}, std::nullopt, {4},
      {0, 1, 2, 0});
}

TEST(PadOpTest, Pad_uint8_rank5_edge_webgpu) {
  RunPadOnWebGpu<uint8_t>(
      23, "edge", {1, 2, 1, 1, 2},
      {1, 2, 3, 4},
      {1, 0, 0, 0, 0, 0, 0, 0, 0, 1}, std::nullopt, {2, 2, 1, 1, 3},
      {1, 2, 2, 3, 4, 4,
       1, 2, 2, 3, 4, 4});
}

TEST(PadOpTest, Pad_uint8_constant_multigroup_webgpu) {
  constexpr int64_t in_rows = 17, in_cols = 31, out_rows = 19, out_cols = 34;
  std::vector<uint8_t> data(in_rows * in_cols);
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<uint8_t>(i % 256);
  }
  std::vector<uint8_t> expected(static_cast<size_t>(out_rows * out_cols), uint8_t{200});
  for (int64_t r = 0; r < in_rows; ++r) {
    for (int64_t c = 0; c < in_cols; ++c) {
      expected[static_cast<size_t>((r + 1) * out_cols + (c + 2))] = data[static_cast<size_t>(r * in_cols + c)];
    }
  }
  // 646 output bytes span multiple workgroups and end in a partial 2-byte packed word.
  RunPadOnWebGpu<uint8_t>(
      13, "constant", {in_rows, in_cols}, data, {1, 2, 1, 1}, uint8_t{200},
      {out_rows, out_cols}, expected);
}

TEST(PadOpTest, Pad_int8_constant_multigroup_webgpu) {
  constexpr int64_t in_rows = 17, in_cols = 31, out_rows = 19, out_cols = 34;
  std::vector<int8_t> data(in_rows * in_cols);
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<int8_t>(static_cast<int>(i % 256) - 128);
  }
  std::vector<int8_t> expected(static_cast<size_t>(out_rows * out_cols), int8_t{-5});
  for (int64_t r = 0; r < in_rows; ++r) {
    for (int64_t c = 0; c < in_cols; ++c) {
      expected[static_cast<size_t>((r + 1) * out_cols + (c + 2))] = data[static_cast<size_t>(r * in_cols + c)];
    }
  }
  RunPadOnWebGpu<int8_t>(
      13, "constant", {in_rows, in_cols}, data, {1, 2, 1, 1}, int8_t{-5},
      {out_rows, out_cols}, expected);
}

TEST(PadOpTest, Pad_uint8_axes_opset18_webgpu) {
  RunPadOnWebGpu<uint8_t>(
      18, "constant", {2, 3},
      {0, 1, 2,
       10, 20, 255},
      {1, 1}, uint8_t{7}, {2, 5},
      {7, 0, 1, 2, 7,
       7, 10, 20, 255, 7},
      {1});
}

TEST(PadOpTest, Pad_uint8_int8_opset_ranges_webgpu) {
  const std::vector<uint8_t> uint8_data{0, 1, 2, 10, 20, 255};
  const std::vector<int8_t> int8_data{-128, -1, 0, 1, 2, 127};
  for (int opset : {11, 12, 14, 16, 18, 19, 21, 23}) {
    SCOPED_TRACE(testing::Message() << "opset=" << opset << " dtype=uint8");
    RunPadOnWebGpu<uint8_t>(
        opset, "constant", {2, 3}, uint8_data, {0, 1, 0, 1}, uint8_t{7}, {2, 5},
        {7, 0, 1, 2, 7,
         7, 10, 20, 255, 7});
    SCOPED_TRACE(testing::Message() << "opset=" << opset << " dtype=int8");
    RunPadOnWebGpu<int8_t>(
        opset, "constant", {2, 3}, int8_data, {0, 1, 0, 1}, int8_t{-5}, {2, 5},
        {-5, -128, -1, 0, -5,
         -5, 1, 2, 127, -5});
  }
}
#endif

}  // namespace test
}  // namespace onnxruntime
