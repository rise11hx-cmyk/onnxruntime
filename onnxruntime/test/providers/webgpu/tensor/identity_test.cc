// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <functional>
#include <memory>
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
void RunIdentityOnWebGpu(int opset, const std::vector<int64_t>& shape, const std::vector<T>& data) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (webgpu_ep == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  OpTester test("Identity", opset);
  test.AddInput<T>("input", shape, data);
  test.AddOutput<T>("output", shape, data);
  test.Config(WebGpuOnlySessionOptions()).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

// DQ -> Q with a graph input and a graph output is replaced by an Identity node by
// QDQFinalCleanupTransformer. That transformer copies the Q node's EP (WebGPU) onto the new
// Identity node without checking whether the EP registers a kernel for the data type, so a
// uint8/int8 Identity kernel is required for the cleanup graph to load and run on WebGPU.
class QDQFinalCleanupTester final : public OpTester {
 public:
  explicit QDQFinalCleanupTester(int opset) : OpTester("DequantizeLinear", opset) {}

  void AddNodes(Graph& graph, std::vector<NodeArg*>& inputs, std::vector<NodeArg*>& outputs,
                std::vector<std::function<void(Node&)>>& add_attribute_funcs) override {
    ONNX_NAMESPACE::TypeProto float_type;
    float_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    auto& dq_output = graph.GetOrCreateNodeArg("dq_output", &float_type);
    auto& dq = graph.AddNode("dq_0", "DequantizeLinear", "", {inputs[0], inputs[1], inputs[2]}, {&dq_output});
    auto& q = graph.AddNode("q_0", "QuantizeLinear", "", {&dq_output, inputs[1], inputs[2]}, {outputs[0]});
    for (auto& add_attribute : add_attribute_funcs) {
      add_attribute(dq);
      add_attribute(q);
    }
  }
};

template <typename T>
void RunQDQFinalCleanupOnWebGpu(int opset, const std::vector<int64_t>& shape,
                                const std::vector<T>& data, float scale, T zero_point) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (webgpu_ep == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  QDQFinalCleanupTester test(opset);
  test.AddInput<T>("x", shape, data);
  test.AddInput<float>("scale", {}, {scale}, true);
  test.AddInput<T>("zero_point", {}, {zero_point}, true);
  test.AddOutput<T>("output", shape, data);
  test.Config(WebGpuOnlySessionOptions()).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

}  // namespace

TEST(IdentityOpTest, Identity_float32_webgpu) {
  const std::vector<int64_t> shape{2, 3};
  const std::vector<float> data{0.5f, -1.25f, 3.0f, 0.0f, 7.5f, -2.0f};
  for (int opset : {13, 25}) {
    SCOPED_TRACE(testing::Message() << "opset=" << opset);
    RunIdentityOnWebGpu<float>(opset, shape, data);
  }
}

TEST(IdentityOpTest, Identity_uint8_int8_webgpu) {
  const std::vector<int64_t> shape{2, 3};
  const std::vector<uint8_t> uint8_data{0, 1, 127, 128, 200, 255};
  const std::vector<int8_t> int8_data{-128, -1, 0, 1, 127, -5};

  // Opset 1 is rejected by the WebGPU EP layout transformer before kernel lookup; use opset 12
  // to cover the opset 1-12 registration range.
  for (int opset : {12, 13, 14, 16, 19, 21, 23, 24, 25}) {
    SCOPED_TRACE(testing::Message() << "opset=" << opset << " dtype=uint8");
    RunIdentityOnWebGpu<uint8_t>(opset, shape, uint8_data);
    SCOPED_TRACE(testing::Message() << "opset=" << opset << " dtype=int8");
    RunIdentityOnWebGpu<int8_t>(opset, shape, int8_data);
  }
}

TEST(IdentityOpTest, QDQFinalCleanup_identity_uint8_int8_webgpu) {
  const std::vector<int64_t> shape{2, 3};
  RunQDQFinalCleanupOnWebGpu<uint8_t>(13, shape, {0, 1, 127, 128, 200, 255}, 0.5f, 128);
  RunQDQFinalCleanupOnWebGpu<int8_t>(13, shape, {-128, -1, 0, 1, 127, -5}, 0.5f, 0);
}
#endif

}  // namespace test
}  // namespace onnxruntime
