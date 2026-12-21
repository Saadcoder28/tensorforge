#include "tensorforge/safetensors.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

namespace tensorforge {
namespace {

class SafetensorsTest : public testing::Test {
 protected:
  // CTest runs each test in its own process, at the same time as others.
  SafetensorsTest()
      : path_(std::filesystem::path(testing::TempDir()) /
              (std::string("tensorforge_") +
               testing::UnitTest::GetInstance()->current_test_info()->name() + ".safetensors")) {}
  ~SafetensorsTest() override { std::filesystem::remove(path_); }

  void write(const std::string& header, const std::string& data) {
    write_raw(header.size(), header + data);
  }
  void write_raw(std::uint64_t header_size, const std::string& rest) {
    std::ofstream stream(path_, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
    stream << rest;
  }

  std::filesystem::path path_;
};

TEST_F(SafetensorsTest, LoadsEveryFloatType) {
  const float f32 = 1.5f;
  std::string data(8, '\0');
  std::memcpy(data.data(), &f32, 4);
  data.replace(4, 2, std::string("\x00\xC0", 2));  // BF16 -2
  data.replace(6, 2, std::string("\x00\x3C", 2));  // F16 1
  write(R"({"__metadata__":{"format":"pt"},)"
        R"("a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
        R"("b":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]},)"
        R"("c":{"dtype":"F16","shape":[1,1],"data_offsets":[6,8]},)"
        R"("d":{"dtype":"I64","shape":[0],"data_offsets":[8,8]}})",
        data);
  const SafetensorsFile file(path_);
  EXPECT_EQ(file.entries().size(), 3u);
  EXPECT_EQ(file.load_f32("a").host<float>()[0], 1.5f);
  EXPECT_EQ(file.load_f32("b").host<float>()[0], -2.0f);
  EXPECT_EQ(file.load_f32("c").host<float>()[0], 1.0f);
  EXPECT_EQ(file.load_f32("c").shape(), (Shape{1, 1}));
  EXPECT_THROW(file.load_f32("missing"), Error);
}

TEST_F(SafetensorsTest, RejectsCorruptFiles) {
  EXPECT_THROW(SafetensorsFile("/nonexistent/file"), Error);
  write_raw(1000, "{}");
  EXPECT_THROW(SafetensorsFile{path_}, Error);
  write_raw(~std::uint64_t{0}, "{}");
  EXPECT_THROW(SafetensorsFile{path_}, Error);
  const std::string data(8, '\0');
  for (const char* entry : {R"("shape":[2],"data_offsets":[4,12])",  // past the end
                            R"("shape":[2],"data_offsets":[8,0])",   // reversed
                            R"("shape":[3],"data_offsets":[0,8])",   // wrong size
                            R"("shape":[-2],"data_offsets":[0,8])",  // negative
                            R"("shape":[2],"data_offsets":[0])"}) {
    write(std::string(R"({"a":{"dtype":"F32",)") + entry + "}}", data);
    EXPECT_THROW(SafetensorsFile{path_}, Error) << entry;
  }
}

TEST(FloatConversionTest, HandlesHalfPrecisionEdgeCases) {
  EXPECT_EQ(half_to_float(0x0001), std::ldexp(1.0f, -24));  // Smallest subnormal
  EXPECT_EQ(half_to_float(0x03FF), 1023 * std::ldexp(1.0f, -24));
  EXPECT_EQ(half_to_float(0x0400), std::ldexp(1.0f, -14));  // Smallest normal
  EXPECT_EQ(half_to_float(0x7BFF), 65504.0f);
  EXPECT_EQ(half_to_float(0xFC00), -INFINITY);
  EXPECT_TRUE(std::isnan(half_to_float(0x7E00)));
  EXPECT_TRUE(std::signbit(half_to_float(0x8000)));
  EXPECT_EQ(bfloat_to_float(0x3F80), 1.0f);
}

}  // namespace
}  // namespace tensorforge
