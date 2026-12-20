/*
 * Copyright 2026 Ngo Quoc Dat
 * SPDX-License-Identifier: MIT
 */

#include "helpers.h"

class InlineAssembly : public spirv_test {};

TEST_F(InlineAssembly, TakesAFunctionCall)
{
   /*
    ; Extra arguments for spirv-as --target-env spv1.3

                  OpCapability Shader
                  OpMemoryModel Logical GLSL450
                  OpEntryPoint GLCompute %main "main"
                  OpExecutionMode %main LocalSize 1 1 1
          %void = OpTypeVoid
       %main_ty = OpTypeFunction %void
          %uint = OpTypeInt 32 0
       %copy_ty = OpTypeFunction %uint %uint
        %uint_1 = OpConstant %uint 1
          %main = OpFunction %void None %main_ty
         %entry = OpLabel
             %r = OpFunctionCall %uint %copy %uint_1
                  OpReturn
                  OpFunctionEnd
          %copy = OpFunction %uint None %copy_ty
             %x = OpFunctionParameter %uint
    %copy_entry = OpLabel
                  OpReturnValue %x
                  OpFunctionEnd
    */
   static const uint32_t words[] = {
      0x07230203, 0x00010300, 0x00070000, 0x0000000c, 0x00000000, 0x00020011,
      0x00000001, 0x0003000e, 0x00000000, 0x00000001, 0x0005000f, 0x00000005,
      0x00000001, 0x6e69616d, 0x00000000, 0x00060010, 0x00000001, 0x00000011,
      0x00000001, 0x00000001, 0x00000001, 0x00020013, 0x00000002, 0x00030021,
      0x00000003, 0x00000002, 0x00040015, 0x00000004, 0x00000020, 0x00000000,
      0x00040021, 0x00000005, 0x00000004, 0x00000004, 0x0004002b, 0x00000004,
      0x00000006, 0x00000001, 0x00050036, 0x00000002, 0x00000001, 0x00000000,
      0x00000003, 0x000200f8, 0x00000007, 0x00050039, 0x00000004, 0x00000008,
      0x00000009, 0x00000006, 0x000100fd, 0x00010038, 0x00050036, 0x00000004,
      0x00000009, 0x00000000, 0x00000005, 0x00030037, 0x00000004, 0x0000000a,
      0x000200f8, 0x0000000b, 0x000200fe, 0x0000000a, 0x00010038,
   };

   get_nir(sizeof(words) / sizeof(words[0]), words);
   ASSERT_TRUE(shader);
}

TEST_F(InlineAssembly, RefusesATarget)
{
   /*
    ; Extra arguments for spirv-as --target-env spv1.3

                  OpCapability Shader
                  OpCapability AsmINTEL
                  OpExtension "SPV_INTEL_inline_assembly"
                  OpMemoryModel Logical GLSL450
                  OpEntryPoint GLCompute %main "main"
                  OpExecutionMode %main LocalSize 1 1 1
          %void = OpTypeVoid
       %main_ty = OpTypeFunction %void
          %uint = OpTypeInt 32 0
       %copy_ty = OpTypeFunction %uint %uint
        %uint_1 = OpConstant %uint 1
        %target = OpAsmTargetINTEL "spirv64-unknown-unknown"
          %main = OpFunction %void None %main_ty
         %entry = OpLabel
                  OpReturn
                  OpFunctionEnd
    */
   static const uint32_t words[] = {
      0x07230203, 0x00010300, 0x00070000, 0x00000009, 0x00000000, 0x00020011,
      0x00000001, 0x00020011, 0x000015e6, 0x0008000a, 0x5f565053, 0x45544e49,
      0x6e695f4c, 0x656e696c, 0x7373615f, 0x6c626d65, 0x00000079, 0x0003000e,
      0x00000000, 0x00000001, 0x0005000f, 0x00000005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00060010, 0x00000001, 0x00000011, 0x00000001, 0x00000001,
      0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
      0x00040015, 0x00000004, 0x00000020, 0x00000000, 0x00040021, 0x00000005,
      0x00000004, 0x00000004, 0x0004002b, 0x00000004, 0x00000006, 0x00000001,
      0x000815e9, 0x00000007, 0x72697073, 0x2d343676, 0x6e6b6e75, 0x2d6e776f,
      0x6e6b6e75, 0x006e776f, 0x00050036, 0x00000002, 0x00000001, 0x00000000,
      0x00000003, 0x000200f8, 0x00000008, 0x000100fd, 0x00010038,
   };

   get_nir(sizeof(words) / sizeof(words[0]), words);
   EXPECT_FALSE(shader);
}

TEST_F(InlineAssembly, RefusesAssembly)
{
   /*
    ; Extra arguments for spirv-as --target-env spv1.3

                  OpCapability Shader
                  OpCapability AsmINTEL
                  OpExtension "SPV_INTEL_inline_assembly"
                  OpMemoryModel Logical GLSL450
                  OpEntryPoint GLCompute %main "main"
                  OpExecutionMode %main LocalSize 1 1 1
          %void = OpTypeVoid
       %main_ty = OpTypeFunction %void
          %uint = OpTypeInt 32 0
       %copy_ty = OpTypeFunction %uint %uint
        %uint_1 = OpConstant %uint 1
          %copy = OpAsmINTEL %uint %copy_ty %target "mov $0, $1" "=r,r"
          %main = OpFunction %void None %main_ty
         %entry = OpLabel
                  OpReturn
                  OpFunctionEnd
    */
   static const uint32_t words[] = {
      0x07230203, 0x00010300, 0x00070000, 0x0000000a, 0x00000000, 0x00020011,
      0x00000001, 0x00020011, 0x000015e6, 0x0008000a, 0x5f565053, 0x45544e49,
      0x6e695f4c, 0x656e696c, 0x7373615f, 0x6c626d65, 0x00000079, 0x0003000e,
      0x00000000, 0x00000001, 0x0005000f, 0x00000005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00060010, 0x00000001, 0x00000011, 0x00000001, 0x00000001,
      0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
      0x00040015, 0x00000004, 0x00000020, 0x00000000, 0x00040021, 0x00000005,
      0x00000004, 0x00000004, 0x0004002b, 0x00000004, 0x00000006, 0x00000001,
      0x000a15ea, 0x00000004, 0x00000007, 0x00000005, 0x00000008, 0x20766f6d,
      0x202c3024, 0x00003124, 0x722c723d, 0x00000000, 0x00050036, 0x00000002,
      0x00000001, 0x00000000, 0x00000003, 0x000200f8, 0x00000009, 0x000100fd,
      0x00010038,
   };

   get_nir(sizeof(words) / sizeof(words[0]), words);
   EXPECT_FALSE(shader);
}

TEST_F(InlineAssembly, RefusesACall)
{
   /*
    ; Extra arguments for spirv-as --target-env spv1.3

                  OpCapability Shader
                  OpCapability AsmINTEL
                  OpExtension "SPV_INTEL_inline_assembly"
                  OpMemoryModel Logical GLSL450
                  OpEntryPoint GLCompute %main "main"
                  OpExecutionMode %main LocalSize 1 1 1
          %void = OpTypeVoid
       %main_ty = OpTypeFunction %void
          %uint = OpTypeInt 32 0
       %copy_ty = OpTypeFunction %uint %uint
        %uint_1 = OpConstant %uint 1
          %main = OpFunction %void None %main_ty
         %entry = OpLabel
             %r = OpAsmCallINTEL %uint %copy %uint_1
                  OpReturn
                  OpFunctionEnd
          %copy = OpFunction %uint None %copy_ty
             %x = OpFunctionParameter %uint
    %copy_entry = OpLabel
                  OpReturnValue %x
                  OpFunctionEnd
    */
   static const uint32_t words[] = {
      0x07230203, 0x00010300, 0x00070000, 0x0000000c, 0x00000000, 0x00020011,
      0x00000001, 0x00020011, 0x000015e6, 0x0008000a, 0x5f565053, 0x45544e49,
      0x6e695f4c, 0x656e696c, 0x7373615f, 0x6c626d65, 0x00000079, 0x0003000e,
      0x00000000, 0x00000001, 0x0005000f, 0x00000005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00060010, 0x00000001, 0x00000011, 0x00000001, 0x00000001,
      0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
      0x00040015, 0x00000004, 0x00000020, 0x00000000, 0x00040021, 0x00000005,
      0x00000004, 0x00000004, 0x0004002b, 0x00000004, 0x00000006, 0x00000001,
      0x00050036, 0x00000002, 0x00000001, 0x00000000, 0x00000003, 0x000200f8,
      0x00000007, 0x000515eb, 0x00000004, 0x00000008, 0x00000009, 0x00000006,
      0x000100fd, 0x00010038, 0x00050036, 0x00000004, 0x00000009, 0x00000000,
      0x00000005, 0x00030037, 0x00000004, 0x0000000a, 0x000200f8, 0x0000000b,
      0x000200fe, 0x0000000a, 0x00010038,
   };

   get_nir(sizeof(words) / sizeof(words[0]), words);
   EXPECT_FALSE(shader);
}

TEST_F(InlineAssembly, TakesOpenCL)
{
   /*
    ; Extra arguments for spirv-as --target-env spv1.3

                  OpCapability Shader
                  OpCapability AsmINTEL
                  OpExtension "SPV_INTEL_inline_assembly"
                  OpMemoryModel Logical GLSL450
                  OpEntryPoint GLCompute %main "main"
                  OpExecutionMode %main LocalSize 1 1 1
          %void = OpTypeVoid
       %main_ty = OpTypeFunction %void
          %uint = OpTypeInt 32 0
       %copy_ty = OpTypeFunction %uint %uint
        %uint_1 = OpConstant %uint 1
        %target = OpAsmTargetINTEL "spirv64-unknown-unknown"
          %copy = OpAsmINTEL %uint %copy_ty %target "mov $0, $1" "=r,r"
          %main = OpFunction %void None %main_ty
         %entry = OpLabel
             %r = OpAsmCallINTEL %uint %copy %uint_1
                  OpReturn
                  OpFunctionEnd
    */
   static const uint32_t words[] = {
      0x07230203, 0x00010300, 0x00070000, 0x0000000b, 0x00000000, 0x00020011,
      0x00000001, 0x00020011, 0x000015e6, 0x0008000a, 0x5f565053, 0x45544e49,
      0x6e695f4c, 0x656e696c, 0x7373615f, 0x6c626d65, 0x00000079, 0x0003000e,
      0x00000000, 0x00000001, 0x0005000f, 0x00000005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00060010, 0x00000001, 0x00000011, 0x00000001, 0x00000001,
      0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
      0x00040015, 0x00000004, 0x00000020, 0x00000000, 0x00040021, 0x00000005,
      0x00000004, 0x00000004, 0x0004002b, 0x00000004, 0x00000006, 0x00000001,
      0x000815e9, 0x00000007, 0x72697073, 0x2d343676, 0x6e6b6e75, 0x2d6e776f,
      0x6e6b6e75, 0x006e776f, 0x000a15ea, 0x00000004, 0x00000008, 0x00000005,
      0x00000007, 0x20766f6d, 0x202c3024, 0x00003124, 0x722c723d, 0x00000000,
      0x00050036, 0x00000002, 0x00000001, 0x00000000, 0x00000003, 0x000200f8,
      0x00000009, 0x000515eb, 0x00000004, 0x0000000a, 0x00000008, 0x00000006,
      0x000100fd, 0x00010038,
   };

   spirv_options.environment = NIR_SPIRV_OPENCL;
   get_nir(sizeof(words) / sizeof(words[0]), words);
   ASSERT_TRUE(shader);
}
