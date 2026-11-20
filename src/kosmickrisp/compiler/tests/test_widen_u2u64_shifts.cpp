/*
 * Copyright 2026 Sercan Firat, Nivogli
 * SPDX-License-Identifier: MIT
 */

#include "tests/nir_test.h"

extern "C" {
#include "msl_private.h"
}

#include <functional>
#include <vector>

typedef std::function<nir_def *(nir_builder *, nir_def *)> build_fn;
typedef std::function<uint32_t(uint32_t)> eval_fn;

/* Byte offset of the opaque zero in buffer 0 for the opaque-zero form. */
#define ZERO_OFFSET 52
#define WIDEN_FORM -1

class msl_widen_u2u64_shifts_test : public nir_test {
protected:
   msl_widen_u2u64_shifts_test() : nir_test("msl_widen_u2u64_shifts_test")
   {
   }

   unsigned count_alu(nir_op op)
   {
      unsigned n = 0;
      nir_foreach_function_impl(impl, b->shader)
         nir_foreach_block(block, impl)
            nir_foreach_instr(instr, block)
               n += instr->type == nir_instr_type_alu &&
                    nir_instr_as_alu(instr)->op == op;
      return n;
   }

   /* The opaque zero the pass loaded, or NULL. */
   nir_intrinsic_instr *find_zero()
   {
      nir_intrinsic_instr *zero = NULL;
      nir_foreach_function_impl(impl, b->shader)
         nir_foreach_block(block, impl)
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic ||
                   nir_instr_as_intrinsic(instr)->intrinsic !=
                      nir_intrinsic_load_global_constant)
                  continue;
               EXPECT_EQ(zero, nullptr) << "more than one opaque zero";
               zero = nir_instr_as_intrinsic(instr);
            }
      return zero;
   }

   nir_intrinsic_instr *store(nir_def *value)
   {
      return nir_store_global(b, value, nir_imm_int64(b, 0));
   }

   /* Builds u2u64(build(x)) for every x, runs the pass and constant folding,
    * and checks the result against the 32-bit result computed on the CPU.
    */
   void check_values(build_fn build, eval_fn eval, int32_t form)
   {
      static const uint32_t inputs[] = {
         0x00000000, 0x00000001, 0x0000ffff, 0x10000001,
         0x20000003, 0x7fffffff, 0x80000000, 0xe0000005,
         0xf0000fff, 0xffffffff, 0x12345678, 0xdeadbeef,
      };

      std::vector<nir_intrinsic_instr *> stores;
      for (uint32_t x : inputs)
         stores.push_back(store(nir_u2u64(b, build(b, nir_imm_int(b, x)))));

      ASSERT_TRUE(msl_nir_widen_u2u64_shifts(b->shader, form));
      nir_validate_shader(b->shader, "after msl_nir_widen_u2u64_shifts");
      if (form >= 0) {
         /* The zero is opaque by design; fold it here to check the values. */
         nir_intrinsic_instr *zero = find_zero();
         ASSERT_NE(zero, nullptr);
         EXPECT_EQ(nir_intrinsic_access(zero) & ACCESS_CAN_SPECULATE,
                   ACCESS_CAN_SPECULATE);
         b->cursor = nir_after_instr(&zero->instr);
         nir_def_replace(&zero->def, nir_imm_int(b, 0));
      }
      nir_opt_constant_folding(b->shader);

      for (unsigned i = 0; i < ARRAY_SIZE(inputs); i++) {
         nir_src *value = &stores[i]->src[0];
         ASSERT_TRUE(nir_src_is_const(*value));
         EXPECT_EQ(nir_src_as_uint(*value), (uint64_t)eval(inputs[i]))
            << "input 0x" << std::hex << inputs[i];
      }
   }

   void check_values(build_fn build, eval_fn eval)
   {
      check_values(build, eval, WIDEN_FORM);
      if (HasFatalFailure())
         return;
      /* Fresh shader for the opaque-zero form. */
      ralloc_free(b->shader);
      *b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                          "opaque_zero");
      check_values(build, eval, ZERO_OFFSET);
   }

   /* Checks that the pass rewrites u2u64(build(x)) for a non-constant x into
    * a 64-bit iand with 0xffffffff.
    */
   void check_rewritten(build_fn build)
   {
      nir_def *x = nir_load_local_invocation_index(b);
      nir_intrinsic_instr *st = store(nir_u2u64(b, build(b, x)));

      ASSERT_TRUE(msl_nir_widen_u2u64_shifts(b->shader, WIDEN_FORM));
      nir_validate_shader(b->shader, "after msl_nir_widen_u2u64_shifts");

      nir_scalar res = nir_get_scalar(st->src[0].ssa, 0);
      ASSERT_TRUE(nir_scalar_is_alu(res));
      EXPECT_EQ(nir_scalar_alu_op(res), nir_op_iand);
      EXPECT_EQ(res.def->bit_size, 64);
      nir_scalar mask = nir_scalar_chase_alu_src(res, 1);
      ASSERT_TRUE(nir_scalar_is_const(mask));
      EXPECT_EQ(nir_scalar_as_uint(mask), 0xffffffffull);
   }
};

TEST_F(msl_widen_u2u64_shifts_test, ishl)
{
   check_values([](nir_builder *b, nir_def *x) { return nir_ishl_imm(b, x, 4); },
                [](uint32_t x) { return x << 4; });
}

TEST_F(msl_widen_u2u64_shifts_test, ishl_count_wraps)
{
   /* A 32-bit shift only uses the low 5 bits of the count. */
   check_values([](nir_builder *b, nir_def *x) { return nir_ishl(b, x, nir_imm_int(b, 36)); },
                [](uint32_t x) { return x << 4; });
}

TEST_F(msl_widen_u2u64_shifts_test, imul_pow2)
{
   check_values([](nir_builder *b, nir_def *x) { return nir_imul(b, x, nir_imm_int(b, 16)); },
                [](uint32_t x) { return x * 16u; });
}

TEST_F(msl_widen_u2u64_shifts_test, imul_non_pow2)
{
   check_values([](nir_builder *b, nir_def *x) { return nir_imul(b, x, nir_imm_int(b, 48)); },
                [](uint32_t x) { return x * 48u; });
}

TEST_F(msl_widen_u2u64_shifts_test, iadd_of_ishl)
{
   check_values(
      [](nir_builder *b, nir_def *x) { return nir_iadd_imm(b, nir_ishl_imm(b, x, 6), 0xfffffff0); },
      [](uint32_t x) { return (x << 6) + 0xfffffff0u; });
}

TEST_F(msl_widen_u2u64_shifts_test, ior_of_ishl)
{
   check_values(
      [](nir_builder *b, nir_def *x) { return nir_ior(b, nir_ishl_imm(b, x, 28), x); },
      [](uint32_t x) { return (x << 28) | x; });
}

TEST_F(msl_widen_u2u64_shifts_test, deeper_than_limit)
{
   /* Six levels: the levels below the limit stay in 32 bits. */
   check_values(
      [](nir_builder *b, nir_def *x) {
         nir_def *v = x;
         for (unsigned i = 0; i < 6; i++)
            v = nir_iadd_imm(b, nir_ishl_imm(b, v, 3), i + 1);
         return v;
      },
      [](uint32_t x) {
         for (unsigned i = 0; i < 6; i++)
            x = (x << 3) + (i + 1);
         return x;
      });
}

TEST_F(msl_widen_u2u64_shifts_test, rewrites_ishl)
{
   check_rewritten([](nir_builder *b, nir_def *x) { return nir_ishl_imm(b, x, 4); });
}

TEST_F(msl_widen_u2u64_shifts_test, rewrites_iadd_of_ishl)
{
   check_rewritten(
      [](nir_builder *b, nir_def *x) { return nir_iadd(b, nir_ishl_imm(b, x, 2), x); });
}

TEST_F(msl_widen_u2u64_shifts_test, no_shift)
{
   nir_def *x = nir_load_local_invocation_index(b);
   store(nir_u2u64(b, nir_iadd(b, x, x)));
   store(nir_u2u64(b, nir_imul(b, x, x)));
   store(nir_u2u64(b, x));

   EXPECT_FALSE(msl_nir_widen_u2u64_shifts(b->shader, WIDEN_FORM));
   EXPECT_FALSE(msl_nir_widen_u2u64_shifts(b->shader, ZERO_OFFSET));
   EXPECT_EQ(find_zero(), nullptr);
}

TEST_F(msl_widen_u2u64_shifts_test, vector_not_handled)
{
   nir_def *x = nir_load_local_invocation_index(b);
   nir_def *v = nir_ishl_imm(b, nir_vec2(b, x, x), 4);
   nir_store_global(b, nir_u2u64(b, v), nir_imm_int64(b, 0));
   /* A scalar u2u64 of one channel of a vector shift. */
   store(nir_u2u64(b, nir_channel(b, v, 1)));
   nir_opt_copy_prop(b->shader);

   EXPECT_FALSE(msl_nir_widen_u2u64_shifts(b->shader, WIDEN_FORM));
   EXPECT_FALSE(msl_nir_widen_u2u64_shifts(b->shader, ZERO_OFFSET));
}

/* Struct fields x + 4, x + 12 and a bounds check x + 7 share one base x:
 * one opaque zero, one ixor on x, and every user of x reads the ixor.
 */
TEST_F(msl_widen_u2u64_shifts_test, opaque_zero_shared_base)
{
   nir_def *i = nir_load_local_invocation_index(b);
   nir_def *x = nir_imul_imm(b, i, 68);
   nir_def *f0 = nir_iadd_imm(b, x, 4);
   nir_def *f1 = nir_iadd_imm(b, nir_iadd_imm(b, x, 8), 4);
   nir_def *chk = nir_ult(b, nir_iadd_imm(b, x, 7), i);
   store(nir_u2u64(b, f0));
   store(nir_u2u64(b, f1));
   store(nir_u2u64(b, x));
   store(nir_b2i64(b, chk));

   ASSERT_TRUE(msl_nir_widen_u2u64_shifts(b->shader, ZERO_OFFSET));
   nir_validate_shader(b->shader, "after msl_nir_widen_u2u64_shifts");

   nir_intrinsic_instr *zero = find_zero();
   ASSERT_NE(zero, nullptr);
   EXPECT_EQ(zero->def.bit_size, 32);
   nir_scalar addr = nir_scalar_chase_alu_src(
      nir_get_scalar(zero->src[0].ssa, 0), 1);
   ASSERT_TRUE(nir_scalar_is_const(addr));
   EXPECT_EQ(nir_scalar_as_uint(addr), ZERO_OFFSET);

   EXPECT_EQ(count_alu(nir_op_ixor), 1);
   EXPECT_EQ(count_alu(nir_op_iand), 0);
   /* x's only remaining user is the ixor. */
   EXPECT_TRUE(list_is_singular(&x->uses));
   nir_foreach_use(use, x) {
      nir_instr *u = nir_src_use_instr(use);
      ASSERT_EQ(u->type, nir_instr_type_alu);
      EXPECT_EQ(nir_instr_as_alu(u)->op, nir_op_ixor);
   }
   /* The constant offsets stay outside the ixor. */
   EXPECT_EQ(nir_scalar_alu_op(nir_scalar_chase_alu_src(
                nir_get_scalar(f0, 0), 0)),
             nir_op_ixor);
}

/* y = x + v (runtime v) is a base of its own: x ^ z feeds y, and y ^ z feeds
 * the address. Collecting first gives the same result for either site order.
 */
TEST_F(msl_widen_u2u64_shifts_test, opaque_zero_nested_bases)
{
   nir_def *i = nir_load_local_invocation_index(b);
   nir_def *v = nir_load_subgroup_invocation(b);
   nir_def *x = nir_ishl_imm(b, i, 4);
   nir_def *y = nir_iadd(b, x, v);
   store(nir_u2u64(b, nir_iadd_imm(b, y, 8)));
   store(nir_u2u64(b, nir_iadd_imm(b, x, 4)));

   ASSERT_TRUE(msl_nir_widen_u2u64_shifts(b->shader, ZERO_OFFSET));
   nir_validate_shader(b->shader, "after msl_nir_widen_u2u64_shifts");

   EXPECT_EQ(count_alu(nir_op_ixor), 2);
   nir_scalar y0 = nir_scalar_chase_alu_src(nir_get_scalar(y, 0), 0);
   ASSERT_TRUE(nir_scalar_is_alu(y0));
   EXPECT_EQ(nir_scalar_alu_op(y0), nir_op_ixor);
   EXPECT_TRUE(list_is_singular(&y->uses));
}

/* ior is not peeled: (x ^ z) | c would lose x's known-zero low bits. */
TEST_F(msl_widen_u2u64_shifts_test, opaque_zero_ior_not_peeled)
{
   nir_def *i = nir_load_local_invocation_index(b);
   nir_def *o = nir_ior_imm(b, nir_ishl_imm(b, i, 4), 8);
   nir_intrinsic_instr *st = store(nir_u2u64(b, o));

   ASSERT_TRUE(msl_nir_widen_u2u64_shifts(b->shader, ZERO_OFFSET));
   nir_validate_shader(b->shader, "after msl_nir_widen_u2u64_shifts");

   EXPECT_EQ(count_alu(nir_op_ixor), 1);
   nir_scalar u = nir_get_scalar(st->src[0].ssa, 0);
   ASSERT_EQ(nir_scalar_alu_op(u), nir_op_u2u64);
   EXPECT_EQ(nir_scalar_alu_op(nir_scalar_chase_alu_src(u, 0)), nir_op_ixor);
}

/* A base used in two blocks: the ixor dominates both. */
TEST_F(msl_widen_u2u64_shifts_test, opaque_zero_across_blocks)
{
   nir_def *i = nir_load_local_invocation_index(b);
   nir_def *x = nir_ishl_imm(b, i, 4);
   nir_push_if(b, nir_ieq_imm(b, i, 3));
   store(nir_u2u64(b, nir_iadd_imm(b, x, 4)));
   nir_push_else(b, NULL);
   store(nir_u2u64(b, nir_iadd_imm(b, x, 12)));
   nir_pop_if(b, NULL);

   ASSERT_TRUE(msl_nir_widen_u2u64_shifts(b->shader, ZERO_OFFSET));
   nir_validate_shader(b->shader, "after msl_nir_widen_u2u64_shifts");
   EXPECT_EQ(count_alu(nir_op_ixor), 1);
}
