// Host-side pieces of the OpenCL backend that do not need a device.
#include <gtest/gtest.h>

#include <numeric>

#include "gpu/gpu_model.h"
#include "gpu/json.h"

using lle::json::parse;

TEST(Json, ParsesManifestShapes) {
  auto v = parse(R"({"version": 1, "fused": true, "kernels": [{"name": "attention",
                     "global": [[896, 0, 1, 1]], "local": [64], "args": [["q", "buf"], ["pos0", "int"]]}],
                     "note": "a \"quoted\" \\ string", "x": null, "neg": -2.5e-3})");
  EXPECT_EQ(v["version"].as_int(), 1);
  EXPECT_TRUE(v["fused"].b);
  const auto& k = v["kernels"][0];
  EXPECT_EQ(k["name"].str, "attention");
  EXPECT_EQ(k["global"][0][0].as_int(), 896);
  EXPECT_EQ(k["args"][1][1].str, "int");
  EXPECT_EQ(v["note"].str, "a \"quoted\" \\ string");
  EXPECT_DOUBLE_EQ(v["neg"].num, -2.5e-3);
  EXPECT_FALSE(v.has("missing"));
}

TEST(Json, RejectsBrokenInput) {
  EXPECT_THROW(parse("{\"a\": 1"), std::runtime_error);
  EXPECT_THROW(parse("[1, 2] x"), std::runtime_error);
  EXPECT_THROW(parse("{\"a\": 1}")["b"], std::runtime_error);
}

TEST(Repack, RowMajorIsACopy) {
  std::vector<int8_t> q(32 * 128);
  std::iota(q.begin(), q.end(), 0);
  std::vector<float> s(32 * 2, 0.5f);
  std::vector<int8_t> qo;
  std::vector<float> so;
  lle::repack_q8(q.data(), s.data(), 32, 128, "q8_rowmajor", qo, so);
  EXPECT_EQ(qo, q);
  EXPECT_EQ(so, s);
}

TEST(Repack, Tiled16MatchesLayout) {
  const int rows = 32, cols = 128, ng = cols / 64;
  std::vector<int8_t> q(rows * cols);
  std::vector<float> s(rows * ng);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) q[r * cols + c] = static_cast<int8_t>((r * 7 + c) % 251 - 125);
  for (int i = 0; i < rows * ng; ++i) s[i] = static_cast<float>(i);
  std::vector<int8_t> qo;
  std::vector<float> so;
  lle::repack_q8(q.data(), s.data(), rows, cols, "q8_tiled16", qo, so);
  // Same formula as the WQ / WS macros in kgen/codegen.py.
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c)
      ASSERT_EQ(qo[(r >> 4) * 16 * cols + ((c >> 4) << 8) + ((r & 15) << 4) + (c & 15)], q[r * cols + c]);
    for (int g = 0; g < ng; ++g) ASSERT_EQ(so[(r >> 4) * 16 * ng + g * 16 + (r & 15)], s[r * ng + g]);
  }
  // 16 rows' copies of chunk k sit in one contiguous 256-byte block
  for (int rr = 0; rr < 16; ++rr) EXPECT_EQ(qo[256 + rr * 16], q[rr * cols + 16]);
}

TEST(Repack, UnknownLayoutThrows) {
  std::vector<int8_t> q(16 * 64), qo;
  std::vector<float> s(16), so;
  EXPECT_THROW(lle::repack_q8(q.data(), s.data(), 16, 64, "q4", qo, so), std::runtime_error);
}
