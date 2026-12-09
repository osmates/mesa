/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright 2023 Advanced Micro Devices, Inc.
 * Copyright 2018 Intel Corporation
 * Copyright 2026 LunarG, Inc.
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: MIT
 */
#include "kk_private.h"

#include "kk_shader.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"

#include "stdbool.h"

static nir_def *
query_custom_border(nir_builder *b, nir_tex_instr *tex)
{
   return nir_build_texture_query(b, tex, nir_texop_custom_border_color_agx, 4,
                                  tex->dest_type, false, false);
}

static nir_def *
has_custom_border(nir_builder *b, nir_tex_instr *tex)
{
   return nir_build_texture_query(b, tex, nir_texop_has_custom_border_color_agx,
                                  1, nir_type_bool1, false, false);
}

static nir_def *
replace_border(nir_builder *b, nir_tex_instr *tex, nir_tex_instr *tex_0,
               nir_def *clamp_to_0, nir_def *clamp_to_1)
{
   /* Grab the border colour */
   nir_def *border = query_custom_border(b, tex_0);

   if (tex->op == nir_texop_tg4) {
      border = nir_replicate(b, nir_channel(b, border, tex->component), 4);
   }

   /* Combine together with the border */
   if (nir_alu_type_get_base_type(tex->dest_type) == nir_type_float &&
       tex->op != nir_texop_tg4) {

      /* For floats, lerp together:
       *
       * For border texels:  (1 * border) + (0 * border      ) = border
       * For regular texels: (x * border) + (x * (1 - border)) = x.
       *
       * Linear filtering is linear (duh), so lerping is compatible.
       */
      b->shader->info.flrp_lowered = false;
      return nir_flrp(b, clamp_to_0, clamp_to_1, border);
   }

   /* For integers, just select componentwise since there is no linear
    * filtering. Gathers also use this path since they are unfiltered in
    * each component.
    */
   return nir_bcsel(b, nir_ieq(b, clamp_to_0, clamp_to_1), clamp_to_0, border);
}

/* VkCompareOp is a mask of less, equal and greater, of the reference against
 * the texel's depth
 */
static nir_def *
compare_depth(nir_builder *b, nir_def *op, nir_def *ref, nir_def *depth)
{
   nir_def *less = nir_iand(b, nir_flt(b, ref, depth), nir_test_mask(b, op, 1));
   nir_def *equal =
      nir_iand(b, nir_feq(b, ref, depth), nir_test_mask(b, op, 2));
   nir_def *greater =
      nir_iand(b, nir_flt(b, depth, ref), nir_test_mask(b, op, 4));
   return nir_ior(b, nir_ior(b, less, equal), greater);
}

/* Comparisons are not linear in the border, so the lerp cannot place it.
 * Clamp-to-1 and clamp-to-0 compare the border texels against depths 1 and 0.
 * Where both results agree, there is no border texel, or the border compares
 * that way too, as it does for every ordering comparison with depths and
 * references in [0, 1]. Otherwise the result with the border texels passing
 * is the larger one.
 */
static nir_def *
replace_compared_border(nir_builder *b, nir_tex_instr *tex,
                        nir_tex_instr *tex_0, nir_def *clamp_to_0,
                        nir_def *clamp_to_1)
{
   /* The depth, and the compare op where a colour has green, see
    * kk_CreateSampler */
   nir_def *border = nir_build_texture_query(
      b, tex_0, nir_texop_custom_border_color_agx, 4, nir_type_uint32, false,
      false);

   int ref_index = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   nir_def *ref = nir_f2fN(b, tex->src[ref_index].src.ssa, clamp_to_0->bit_size);
   nir_def *depth = nir_f2fN(b, nir_channel(b, border, 0), ref->bit_size);
   nir_def *passes =
      compare_depth(b, nir_channel(b, border, 1), ref, depth);
   nir_def *same = nir_feq(b, clamp_to_0, clamp_to_1);

   if (tex->op == nir_texop_tg4) {
      nir_def *border_result =
         nir_replicate(b, nir_b2fN(b, passes, clamp_to_0->bit_size), 4);
      return nir_bcsel(b, same, clamp_to_0, border_result);
   }

   nir_def *with_border =
      nir_bcsel(b, passes, nir_fmax(b, clamp_to_0, clamp_to_1),
                nir_fmin(b, clamp_to_0, clamp_to_1));
   return nir_bcsel(b, same, clamp_to_0, with_border);
}

static bool
lower(nir_builder *b, nir_tex_instr *tex, UNUSED void *_data)
{
   if (!nir_tex_instr_need_sampler(tex) || nir_tex_instr_is_query(tex))
      return false;

   /* Residency samplers have white borders */
   if (tex->backend_flags & KK_TEXTURE_FLAG_RESIDENCY)
      return false;

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *has_custom = has_custom_border(b, tex);

   nir_instr *orig = nir_instr_clone(b->shader, &tex->instr);
   nir_builder_instr_insert(b, orig);
   nir_def *clamp_to_1 = &nir_instr_as_tex(orig)->def;

   nir_push_if(b, has_custom);
   nir_def *replaced = NULL;
   {
      /* Sample again, this time with clamp-to-0 instead of clamp-to-1 */
      nir_instr *clone_instr = nir_instr_clone(b->shader, &tex->instr);
      nir_builder_instr_insert(b, clone_instr);

      nir_tex_instr *tex_0 = nir_instr_as_tex(clone_instr);
      nir_def *clamp_to_0 = &tex_0->def;

      tex_0->backend_flags |= KK_TEXTURE_FLAG_CLAMP_TO_0;

      replaced = tex->is_shadow ? replace_compared_border(
                                     b, tex, tex_0, clamp_to_0, clamp_to_1)
                                : replace_border(b, tex, tex_0, clamp_to_0,
                                                 clamp_to_1);
   }
   nir_pop_if(b, NULL);

   /* Put it together with a phi */
   nir_def *phi = nir_if_phi(b, replaced, clamp_to_1);
   nir_def_replace(&tex->def, phi);
   return true;
}

bool
kk_nir_lower_custom_border(nir_shader *nir)
{
   return nir_shader_tex_pass(nir, lower, nir_metadata_none, NULL);
}
