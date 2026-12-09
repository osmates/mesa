/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_sampler.h"

#include "kk_descriptor_types.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "vk_format.h"
#include "vk_sampler.h"

#include "util/bitpack_helpers.h"
#include "util/format/format_utils.h"
#include "util/format_srgb.h"

static bool
uses_border(const VkSamplerCreateInfo *info)
{
   return info->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
          info->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
          info->addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
}

/* The border colours the shader applies. With custom border colours enabled,
 * that includes opaque black, to work around RGBA4 UNORM issues with it. This
 * only affects float opaque black, there are no pure integer RGBA4 formats to
 * worry about.
 *
 * A compare sampler only samples depth, which takes the border's red
 * component, so Metal's borders give its 0 and 1 exactly.
 */
static bool
is_border_color_emulated(const VkSamplerCreateInfo *info, VkClearColorValue bc)
{
   if (!uses_border(info))
      return false;

   switch (info->borderColor) {
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
      return !info->compareEnable;
   case VK_BORDER_COLOR_FLOAT_CUSTOM_EXT:
      return !info->compareEnable ||
             (bc.float32[0] != 0.0f && bc.float32[0] != 1.0f);
   case VK_BORDER_COLOR_INT_CUSTOM_EXT:
      return true;
   default:
      return false;
   }
}

/* Emulated borders sample with clamp-to-1 here and clamp-to-0 in the second
 * plane */
static enum mtl_sampler_border_color
hw_border_color(const VkSamplerCreateInfo *info, VkClearColorValue bc,
                bool emulated)
{
   if (!uses_border(info) || emulated)
      return MTL_SAMPLER_BORDER_COLOR_OPAQUE_WHITE;

   if (info->borderColor == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT)
      return bc.float32[0] == 0.0f ? MTL_SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK
                                   : MTL_SAMPLER_BORDER_COLOR_OPAQUE_WHITE;

   return vk_border_color_to_mtl_sampler_border_color(info->borderColor);
}

static VkSamplerReductionMode
get_reduction_mode(const VkSamplerCreateInfo *info)
{
   const VkSamplerReductionModeCreateInfo *reduction_info =
      vk_find_struct_const(info->pNext, SAMPLER_REDUCTION_MODE_CREATE_INFO);
   return reduction_info ? reduction_info->reductionMode
                         : VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
}

/* Metal honours reductionMode only from Apple10 and with linear min, mag and
 * mip filters, so the shader emulates it otherwise.
 */
static bool
is_reduction_native(const struct kk_physical_device *pdev,
                    const VkSamplerCreateInfo *info)
{
   return pdev->info.gpu_apple_family >= 10 &&
          info->magFilter == VK_FILTER_LINEAR &&
          info->minFilter == VK_FILTER_LINEAR &&
          info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR &&
          !info->unnormalizedCoordinates;
}

static struct mtl_sampler_packed
pack_sampler_info(const struct kk_physical_device *pdev,
                  const struct VkSamplerCreateInfo *sampler_info,
                  enum mtl_sampler_border_color border_color)
{
   /* Vulkan disallows unnormalized coordinates to sample 3D images in
    * VUID-vkCmdDraw-None-08609 but does not restrict the value for W in
    * VUID-VkSamplerCreateInfo-unnormalizedCoordinates-01075. We can get
    * anything in here and Metal will throw a validation error if the value is
    * not any of MTLSamplerAddressModeClampToEdge,
    * MTLSamplerAddressModeClampToZero or
    * MTLSamplerAddressModeClampToBorderColor. Force clamp to edge for those
    * cases. */
   VkSamplerAddressMode address_mode_w =
      sampler_info->unnormalizedCoordinates
         ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
         : sampler_info->addressModeW;
   enum mtl_compare_function compare =
      sampler_info->compareEnable
         ? vk_compare_op_to_mtl_compare_function(sampler_info->compareOp)
         : MTL_COMPARE_FUNCTION_ALWAYS;
   enum mtl_sampler_mip_filter mip_filter =
      sampler_info->unnormalizedCoordinates
         ? MTL_SAMPLER_MIP_FILTER_NOT_MIP_MAPPED
         : vk_sampler_mipmap_mode_to_mtl_sampler_mip_filter(
              sampler_info->mipmapMode);
   uint32_t max_anisotropy =
      sampler_info->anisotropyEnable
         ? util_next_power_of_two(MAX2(sampler_info->maxAnisotropy, 1))
         : 1u;
   float lod_bias =
      pdev->info.gpu_apple_family >= 10 ? sampler_info->mipLodBias : 0.0f;

   enum mtl_sampler_reduction_mode reduction_mode =
      is_reduction_native(pdev, sampler_info)
         ? vk_sampler_reduction_mode_to_mtl_sampler_reduction_mode(
              get_reduction_mode(sampler_info))
         : MTL_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;

   return (struct mtl_sampler_packed){
      .mode_u = vk_sampler_address_mode_to_mtl_sampler_address_mode(
         sampler_info->addressModeU),
      .mode_v = vk_sampler_address_mode_to_mtl_sampler_address_mode(
         sampler_info->addressModeV),
      .mode_w =
         vk_sampler_address_mode_to_mtl_sampler_address_mode(address_mode_w),
      .border_color = border_color,
      .min_filter =
         vk_filter_to_mtl_sampler_min_mag_filter(sampler_info->minFilter),
      .mag_filter =
         vk_filter_to_mtl_sampler_min_mag_filter(sampler_info->magFilter),
      .mip_filter = mip_filter,
      .reduction_mode = reduction_mode,
      .compare_func = compare,
      .lod_bias = lod_bias,
      .min_lod = sampler_info->minLod,
      .max_lod = sampler_info->maxLod,
      .max_anisotropy = max_anisotropy,
      .normalized_coordinates = !sampler_info->unnormalizedCoordinates,
   };
}

static mtl_sampler_descriptor *
create_sampler_descriptor(const struct kk_device *dev,
                          const struct mtl_sampler_packed *packed)
{
   const struct kk_physical_device *pdev = kk_device_physical(dev);

   mtl_sampler_descriptor *descriptor = mtl_new_sampler_descriptor();
   mtl_sampler_descriptor_set_normalized_coordinates(
      descriptor, packed->normalized_coordinates);
   mtl_sampler_descriptor_set_address_mode(descriptor, packed->mode_u,
                                           packed->mode_v, packed->mode_w);
   mtl_sampler_descriptor_set_border_color(descriptor, packed->border_color);
   mtl_sampler_descriptor_set_filters(descriptor, packed->min_filter,
                                      packed->mag_filter, packed->mip_filter);
   mtl_sampler_descriptor_set_lod_clamp(descriptor, packed->min_lod,
                                        packed->max_lod);
   mtl_sampler_descriptor_set_max_anisotropy(descriptor,
                                             packed->max_anisotropy);
   mtl_sampler_descriptor_set_compare_function(descriptor,
                                               packed->compare_func);

   if (pdev->info.gpu_apple_family >= 10)
      mtl_sampler_descriptor_set_lod_bias(descriptor, packed->lod_bias);

   if (pdev->info.gpu_apple_family >= 10)
      mtl_sampler_descriptor_set_reduction_mode(descriptor,
                                                packed->reduction_mode);

   return descriptor;
}

mtl_sampler *
kk_sampler_create(struct kk_device *dev,
                  const struct mtl_sampler_packed *packed)
{
   mtl_sampler_descriptor *desc = create_sampler_descriptor(dev, packed);
   mtl_sampler *sampler = mtl_new_sampler(dev->mtl_handle, desc);
   mtl_release(desc);
   return sampler;
}

/* The shader reads single texels at the texel centres of the filter footprint
 * through these, so Metal still applies the address modes and borders.
 */
static VkResult
add_reduction_samplers(struct kk_device *dev, struct kk_sampler *sampler,
                       const struct mtl_sampler_packed *base,
                       bool custom_border)
{
   struct mtl_sampler_packed nearest = *base;
   nearest.min_filter = MTL_SAMPLER_MIN_MAG_FILTER_NEAREST;
   nearest.mag_filter = MTL_SAMPLER_MIN_MAG_FILTER_NEAREST;
   if (nearest.mip_filter != MTL_SAMPLER_MIP_FILTER_NOT_MIP_MAPPED)
      nearest.mip_filter = MTL_SAMPLER_MIP_FILTER_NEAREST;
   nearest.reduction_mode = MTL_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
   nearest.lod_bias = 0.0f;
   nearest.min_lod = 0.0f;
   nearest.max_lod = VK_LOD_CLAMP_NONE;
   nearest.max_anisotropy = 1u;

   VkResult result =
      kk_sampler_heap_add(dev, nearest, &sampler->reduction_hw[0]);
   if (result != VK_SUCCESS || !custom_border)
      return result;

   nearest.border_color = MTL_SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK;
   return kk_sampler_heap_add(dev, nearest, &sampler->reduction_hw[1]);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateSampler(VkDevice device, const VkSamplerCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_physical_device *pdev = kk_device_physical(dev);
   VkResult result = VK_SUCCESS;
   struct kk_sampler *sampler;

   sampler =
      vk_sampler_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*sampler));
   if (!sampler)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* If there is a border colour component mapping, we need to swizzle with
    * it. Otherwise, we can assume there's nothing to do.
    */
   VkClearColorValue bc = sampler->vk.border_color_value;
   const VkSamplerBorderColorComponentMappingCreateInfoEXT *swiz_info =
      vk_find_struct_const(
         pCreateInfo->pNext,
         SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT);
   if (swiz_info) {
      const bool is_int = vk_border_color_is_int(pCreateInfo->borderColor);
      bc = vk_swizzle_color_value(bc, swiz_info->components, is_int);
   }

   bool custom_border = dev->vk.enabled_features.customBorderColors &&
                        is_border_color_emulated(pCreateInfo, bc);

   const struct mtl_sampler_packed base = pack_sampler_info(
      pdev, pCreateInfo, hw_border_color(pCreateInfo, bc, custom_border));
   struct mtl_sampler_packed packed = base;
   result = kk_sampler_heap_add(dev, packed, &sampler->planes[0].hw);
   if (result != VK_SUCCESS) {
      kk_DestroySampler(device, kk_sampler_to_handle(sampler), pAllocator);
      return result;
   }
   sampler->plane_count = 1;

   /* In order to support CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT, we
    * need multiple sampler planes: at minimum we will need one for luminance
    * (the default), and one for chroma.  Each sampler plane needs its own
    * sampler table entry.  However, sampler table entries are very rare on
    * NVIDIA; we only have 4096 entries for the whole VkDevice, and each plane
    * would burn one of those. So we make sure to allocate only the minimum
    * amount that we actually need (i.e., either 1 or 2), and then just copy
    * the last sampler plane out as far as we need to fill the number of image
    * planes.
    */

   if (sampler->vk.ycbcr_conversion) {
      assert(!uses_border(pCreateInfo) &&
             "consequence of VUID-VkSamplerCreateInfo-addressModeU-01646");

      const VkFilter chroma_filter =
         sampler->vk.ycbcr_conversion->state.chroma_filter;
      if (pCreateInfo->magFilter != chroma_filter ||
          pCreateInfo->minFilter != chroma_filter) {
         packed.min_filter = packed.mag_filter =
            vk_filter_to_mtl_sampler_min_mag_filter(chroma_filter);
         result = kk_sampler_heap_add(dev, packed, &sampler->planes[1].hw);
         if (result != VK_SUCCESS) {
            kk_DestroySampler(device, kk_sampler_to_handle(sampler),
                              pAllocator);
            return result;
         }
         sampler->plane_count = 2;
      }
   } else if (custom_border) {
      /* If the sampler uses custom border colours, we need both clamp-to-1
       * and clamp-to-0 variants. We treat these as planes.
       */
      packed.border_color = MTL_SAMPLER_BORDER_COLOR_TRANSPARENT_BLACK;
      result = kk_sampler_heap_add(dev, packed, &sampler->planes[1].hw);
      if (result != VK_SUCCESS) {
         kk_DestroySampler(device, kk_sampler_to_handle(sampler), pAllocator);
         return result;
      }

      sampler->plane_count = 2;

      /* We also need to record the border. A compare sampler only uses its
       * red component, the depth, and the shader compares it itself, so the
       * green one carries the compare op.
       */
      if (pCreateInfo->compareEnable)
         bc.uint32[1] = pCreateInfo->compareOp;

      sampler->custom_border = bc;
      sampler->has_border = true;
   }

   if (dev->vk.enabled_features.shaderResourceResidency &&
       !sampler->vk.ycbcr_conversion) {
      struct mtl_sampler_packed residency = base;
      residency.border_color = MTL_SAMPLER_BORDER_COLOR_OPAQUE_WHITE;
      residency.compare_func = MTL_COMPARE_FUNCTION_ALWAYS;
      residency.reduction_mode = MTL_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
      result = kk_sampler_heap_add(dev, residency, &sampler->residency_hw);
      if (result != VK_SUCCESS) {
         kk_DestroySampler(device, kk_sampler_to_handle(sampler), pAllocator);
         return result;
      }
   }

   VkSamplerReductionMode reduction_mode = get_reduction_mode(pCreateInfo);
   if (reduction_mode != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE &&
       !is_reduction_native(pdev, pCreateInfo)) {
      result = add_reduction_samplers(dev, sampler, &base, custom_border);
      if (result != VK_SUCCESS) {
         kk_DestroySampler(device, kk_sampler_to_handle(sampler), pAllocator);
         return result;
      }

      sampler->reduction = reduction_mode == VK_SAMPLER_REDUCTION_MODE_MIN
                              ? KK_REDUCTION_MODE_MIN
                              : KK_REDUCTION_MODE_MAX;
      if (pCreateInfo->magFilter == VK_FILTER_LINEAR)
         sampler->reduction |= KK_REDUCTION_MAG_LINEAR;
      if (pCreateInfo->minFilter == VK_FILTER_LINEAR)
         sampler->reduction |= KK_REDUCTION_MIN_LINEAR;
      if (pCreateInfo->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR &&
          !pCreateInfo->unnormalizedCoordinates)
         sampler->reduction |= KK_REDUCTION_MIP_LINEAR;
      if (pCreateInfo->unnormalizedCoordinates)
         sampler->reduction |= KK_REDUCTION_UNNORMALIZED;

      /* Below Apple10 the shader already adds the bias, see lod_bias_fp16 */
      sampler->reduction_lod_bias_fp16 =
         pdev->info.gpu_apple_family >= 10
            ? _mesa_float_to_half(pCreateInfo->mipLodBias)
            : 0;
   }

   /* LOD data passed in the descriptor set */
   sampler->lod_min_fp16 = _mesa_float_to_half(pCreateInfo->minLod);
   sampler->lod_max_fp16 = _mesa_float_to_half(pCreateInfo->maxLod);

   /* When LOD bias is natively supported, pass 0 for any pre-compiled shaders
    * that still lower it */
   sampler->lod_bias_fp16 = pdev->info.gpu_apple_family < 10
                               ? _mesa_float_to_half(pCreateInfo->mipLodBias)
                               : 0;

   *pSampler = kk_sampler_to_handle(sampler);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroySampler(VkDevice device, VkSampler _sampler,
                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_sampler, sampler, _sampler);

   if (!sampler)
      return;

   for (uint8_t plane = 0; plane < sampler->plane_count; plane++)
      kk_sampler_heap_remove(dev, sampler->planes[plane].hw);

   for (uint8_t i = 0; i < ARRAY_SIZE(sampler->reduction_hw); i++) {
      if (sampler->reduction_hw[i])
         kk_sampler_heap_remove(dev, sampler->reduction_hw[i]);
   }

   if (sampler->residency_hw)
      kk_sampler_heap_remove(dev, sampler->residency_hw);

   vk_sampler_destroy(&dev->vk, pAllocator, &sampler->vk);
}
