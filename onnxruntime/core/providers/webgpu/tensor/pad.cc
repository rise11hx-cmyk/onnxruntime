// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <limits>
#include <string>
#include <vector>

#include "core/util/math.h"
#include "core/providers/webgpu/string_macros.h"
#include "core/providers/webgpu/tensor/pad.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"

namespace onnxruntime {
namespace webgpu {

Status PadProgram::GenerateShaderCode(ShaderHelper& shader) const {
  if (is_packed_byte_) {
    return GeneratePackedByteShaderCode(shader);
  }
  if (!dim_value_zero_) {
    shader.AddInput("data", ShaderUsage::UseUniform | ShaderUsage::UseShapeAndStride);
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseShapeAndStride | ShaderUsage::UseValueTypeAlias);

  return WGSL_TEMPLATE_APPLY(shader, "tensor/pad.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(dim_value_zero, dim_value_zero_),
                             WGSL_TEMPLATE_PARAMETER(is_float16, is_float16_),
                             WGSL_TEMPLATE_PARAMETER(pad_mode, mode_),
                             WGSL_TEMPLATE_VARIABLE(output, output));
}

Status PadProgram::GeneratePackedByteShaderCode(ShaderHelper& shader) const {
  const ShaderVariableHelper* data = nullptr;
  if (!dim_value_zero_) {
    data = &shader.AddInput("data", ShaderUsage::UseUniform);
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform);
  const auto& data_indices = shader.AddIndices("data_indices", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias);
  const auto& output_indices = shader.AddIndices("output_indices", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias);

  // uint8 and int8 are packed 4 bytes per u32 storage word. Both are handled as raw bytes:
  // unpack4xU8 zero-extends each lane and SetByOffset masks each lane back to its low byte, so
  // int8 two's-complement bit patterns survive a round trip through the packed word. The
  // accumulator must be an explicit vec4<u32> because output_value_t for Int8x4/Uint8x4 is the
  // packed u32 storage type, and SetByOffset expects one element per lane (not a pre-packed word).
  auto& body = shader.MainFunctionBody();
  body << shader.GuardAgainstOutOfBoundsWorkgroupSizes("(uniforms.output_size + 3u) / 4u") << "\n";
  body << "  let constant_byte = uniforms.constant_value & 0xFFu;\n";
  body << "  var value = vec4<u32>(0u);\n";

  for (int lane = 0; lane < 4; ++lane) {
    body << "  if (global_idx * 4u + " << lane << "u < uniforms.output_size) {\n";
    if (dim_value_zero_) {
      body << "    value[" << lane << "] = constant_byte;\n";
    } else if (rank_ == 0) {
      body << "    value[" << lane << "] = unpack4xU8(" << data->GetByOffset("0") << ")[0];\n";
    } else {
      body << "    let output_indices = "
           << output_indices.OffsetToIndices("global_idx * 4u + " + std::to_string(lane) + "u") << ";\n";
      body << "    var input_indices : data_indices_indices_t;\n";
      body << "    var use_pad_value = false;\n";
      body << "    var in_coord = i32(0);\n";
      body << "    for (var dim = 0; dim < " << rank_ << " && !use_pad_value; dim++) {\n";
      body << "      let output_index = i32(" << GetElementAt("output_indices", "dim", rank_) << ");\n";
      body << "      let lower_pad = " << GetElementAt("uniforms.lower_pads", "dim", rank_) << ";\n";
      body << "      let data_shape = i32(" << GetElementAt("uniforms.data_indices_shape", "dim", rank_) << ");\n";
      switch (mode_) {
        case Mode::Constant:
          body << "      if (output_index < lower_pad || output_index >= data_shape + lower_pad) {\n"
               << "        use_pad_value = true;\n"
               << "      } else {\n"
               << "        in_coord = output_index - lower_pad;\n"
               << "      }\n";
          break;
        case Mode::Edge:
          body << "      if (output_index < lower_pad) {\n"
               << "        in_coord = 0;\n"
               << "      } else if (output_index >= data_shape + lower_pad) {\n"
               << "        in_coord = data_shape - 1;\n"
               << "      } else {\n"
               << "        in_coord = output_index - lower_pad;\n"
               << "      }\n";
          break;
        case Mode::Reflect:
          body << "      if (output_index < lower_pad || output_index >= data_shape + lower_pad) {\n"
               << "        in_coord = output_index - lower_pad;\n"
               << "        if (in_coord < 0) {\n"
               << "          in_coord = -in_coord;\n"
               << "        }\n"
               << "        let _2n_1 = 2 * (data_shape - 1);\n"
               << "        in_coord = in_coord % _2n_1;\n"
               << "        if (in_coord >= data_shape) {\n"
               << "          in_coord = _2n_1 - in_coord;\n"
               << "        }\n"
               << "      } else {\n"
               << "        in_coord = output_index - lower_pad;\n"
               << "      }\n";
          break;
        case Mode::Wrap:
          body << "      if (output_index < lower_pad) {\n"
               << "        in_coord = data_shape + output_index - lower_pad;\n"
               << "      } else if (output_index >= data_shape + lower_pad) {\n"
               << "        in_coord = output_index - data_shape - lower_pad;\n"
               << "      } else {\n"
               << "        in_coord = output_index - lower_pad;\n"
               << "      }\n"
               << "      in_coord = ((in_coord % data_shape) + data_shape) % data_shape;\n";
          break;
      }
      body << "      " << data_indices.IndicesSet("input_indices", "dim", "u32(in_coord)") << "\n";
      body << "    }\n";
      body << "    if (use_pad_value) {\n"
           << "      value[" << lane << "] = constant_byte;\n"
           << "    } else {\n"
           << "      let input_offset = " << data_indices.IndicesToOffset("input_indices") << ";\n"
           << "      value[" << lane << "] = unpack4xU8(" << data->GetByOffset("input_offset / 4u")
           << ")[input_offset % 4u];\n"
           << "    }\n";
    }
    body << "  }\n";
  }
  body << "  " << output.SetByOffset("global_idx", "value") << "\n";
  return Status::OK();
}

Status Pad::ComputeInternal(ComputeContext& context) const {
  const Tensor* input_tensor = context.Input<Tensor>(0);
  auto const& input_shape = input_tensor->Shape();
  size_t dimension_count = input_shape.NumDimensions();

  const PadsVector* p_pads = &pads_;
  const PadsVector* p_slices = &slices_;

  PadsVector pads;
  PadsVector slices;
  // kOnnxDomain Pad opset >= 11 (Or) kMsDomain opset == 1
  if (is_dynamic_) {
    size_t data_rank = input_tensor->Shape().NumDimensions();

    const Tensor* pads_tensor = context.Input<Tensor>(1);
    auto pads_tensor_dims = pads_tensor->Shape().GetDims();
    ORT_ENFORCE(pads_tensor_dims.size() == 1 || (pads_tensor_dims.size() == 2 && pads_tensor_dims[0] == 1),
                "Pads tensor should be a 1D tensor of shape [2 * num_axes] "
                "or a 2D tensor of shape [1, 2 * num_axes]");

    const auto pads_data = pads_tensor->DataAsSpan<int64_t>();

    // Compute Pads by applying axes if specified otherwise copy the supplied pads.
    PadBase::ComputePadsImpl(context.KernelContext(), data_rank, pads_data, pads);

    // Separate out any negative pads into the slices array
    PadBase::SeparateNegativeToSlices(pads, slices);

    p_pads = &pads;
    p_slices = &slices;
  }

  auto output_dims(input_shape.AsShapeVector());
  ORT_ENFORCE(dimension_count * 2 == p_pads->size(), "'pads' attribute has wrong number of values");

  // Calculate output dimensions, and handle any negative padding
  std::vector<int32_t> lower_pads(dimension_count);
  for (size_t i = 0; i < dimension_count; i++) {
    int64_t lower_pad = (*p_pads)[i] + (*p_slices)[i];
    int64_t upper_pad = (*p_pads)[i + dimension_count] + (*p_slices)[i + dimension_count];
    ORT_RETURN_IF_NOT(lower_pad >= std::numeric_limits<int32_t>::min() &&
                          lower_pad <= std::numeric_limits<int32_t>::max(),
                      "WebGPU Pad only supports lower pads in the int32 range. Got ", lower_pad,
                      " for axis ", i);
    lower_pads[i] = static_cast<int32_t>(lower_pad);
    output_dims[i] += SafeInt<int64_t>(lower_pad) + upper_pad;
  }
  TensorShape output_shape(output_dims);

  // special case when there is a dim value of 0 in the shape. behavior depends on mode
  bool dim_value_zero = input_shape.Size() == 0;
  if (dim_value_zero) {
    ORT_RETURN_IF_ERROR(PadBase::HandleDimValueZero(mode_, input_shape, output_shape));
  }

  auto* output_tensor = context.Output(0, output_shape);
  uint32_t output_size = onnxruntime::narrow<uint32_t>(output_shape.Size());
  if (output_size == 0) {
    // Do not need to fill output, return
    return Status::OK();
  }

  // Read constant value and bitcast to uint32.
  uint32_t value_uint32 = 0;
  const auto data_type = input_tensor->GetElementType();
  bool is_float16 = data_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  const Tensor* value_tensor = context.Input<Tensor>(2);
  if (!is_dynamic_) {
    if (is_float16) {
      uint16_t value = math::floatToHalf(value_);
      std::memcpy(&value_uint32, &value, sizeof(value));
    } else {
      std::memcpy(&value_uint32, &value_, sizeof(value_uint32));
    }
  } else if (value_tensor) {
    ORT_ENFORCE(value_tensor->DataType() == input_tensor->DataType() && value_tensor->Shape().Size() == 1,
                "Value tensor should be a 1D tensor of size 1 with the same type as that of the input tensor");
    switch (data_type) {
      case ONNX_NAMESPACE::TensorProto_DataType_FLOAT16: {
        uint16_t value = value_tensor->Data<MLFloat16>()[0].val;
        std::memcpy(&value_uint32, &value, sizeof(value));
      } break;
      case ONNX_NAMESPACE::TensorProto_DataType_INT32:
      case ONNX_NAMESPACE::TensorProto_DataType_FLOAT:
      case ONNX_NAMESPACE::TensorProto_DataType_UINT32:
        std::memcpy(&value_uint32, value_tensor->DataRaw(), sizeof(value_uint32));
        break;
      case ONNX_NAMESPACE::TensorProto_DataType_UINT8:
      case ONNX_NAMESPACE::TensorProto_DataType_INT8: {
        uint8_t value = 0;
        std::memcpy(&value, value_tensor->DataRaw(), sizeof(value));
        value_uint32 = value;
      } break;
      default:
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Unsupported input type: ", static_cast<int>(data_type));
    }
  }

  const bool is_packed_byte = data_type == ONNX_NAMESPACE::TensorProto_DataType_UINT8 ||
                              data_type == ONNX_NAMESPACE::TensorProto_DataType_INT8;
  if (is_packed_byte) {
    const uint32_t packed_output_size = (output_size + 3u) / 4u;
    const int rank = static_cast<int>(output_shape.NumDimensions());
    PadProgram program{mode_, dim_value_zero, is_float16, true, rank};
    if (!dim_value_zero) {
      program.AddInput({input_tensor, ProgramTensorMetadataDependency::TypeAndRank, ProgramInput::Flatten, 4});
    }
    program.AddOutput({output_tensor, ProgramTensorMetadataDependency::TypeAndRank, ProgramOutput::Flatten, 4})
        .SetDispatchGroupSize((packed_output_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
        .CacheHint(std::to_string(static_cast<int>(mode_)), std::to_string(dim_value_zero),
                   std::to_string(static_cast<int>(data_type)), std::to_string(rank))
        .AddIndices(input_tensor->Shape())
        .AddIndices(output_shape)
        .AddUniformVariables({{gsl::span<const int32_t>(lower_pads.data(), lower_pads.size())}, {output_size}, {value_uint32}});
    return context.RunProgram(program);
  }

  PadProgram program{mode_, dim_value_zero, is_float16};
  if (!dim_value_zero) {
    program.AddInput({input_tensor, ProgramTensorMetadataDependency::Rank});
  }
  program.AddOutput({output_tensor, ProgramTensorMetadataDependency::TypeAndRank})
      .SetDispatchGroupSize((output_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
      .CacheHint(std::to_string(static_cast<int>(mode_)), dim_value_zero)
      .AddUniformVariables({{gsl::span<const int32_t>(lower_pads.data(), lower_pads.size())}, {output_size}, {value_uint32}});

  return context.RunProgram(program);
}

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    2, 10,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedNumberTypes()),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    11, 12,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .TypeConstraint("T", WebGpuSupportedNumberUint8Int8Types()),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    13, 17,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .TypeConstraint("T", WebGpuSupportedNumberUint8Int8Types()),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    18, 18,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", WebGpuSupportedNumberUint8Int8Types()),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    19, 20,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", WebGpuSupportedNumberUint8Int8Types()),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    21, 22,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", WebGpuSupportedNumberUint8Int8Types()),
    Pad);
ONNX_OPERATOR_KERNEL_EX(
    Pad,
    kOnnxDomain,
    23,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", WebGpuSupportedNumberUint8Int8Types()),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    24, 24,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", WebGpuSupportedNumberUint8Int8Types()),
    Pad);
ONNX_OPERATOR_KERNEL_EX(
    Pad,
    kOnnxDomain,
    25,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", WebGpuSupportedNumberUint8Int8Types()),
    Pad);

}  // namespace webgpu
}  // namespace onnxruntime
