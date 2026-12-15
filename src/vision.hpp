#pragma once

#include "vk.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace eng {

// Qwen4 / Qwen3-VL F16 Vision Transformer + 2x2 spatial merger on Vulkan.
// Loads a standalone mmproj-F16.gguf / mmproj-BF16.gguf projector checkpoint and
// produces [nVisTokens, outHidden] FP32 embeddings in the text model's hidden space.
class VisionModel {
public:
  // elastic: the weights stay in host memory and are in VRAM only between place() (or
  // place_own()) and unplace(), the engine lending the memory while pictures are encoded.
  VisionModel(vk::Gpu &gpu, const std::filesystem::path &mmprojPath,
              const std::filesystem::path &spvDir, bool verbose = false, bool elastic = false);
  ~VisionModel();

  VisionModel(const VisionModel &) = delete;
  VisionModel &operator=(const VisionModel &) = delete;

  uint32_t patch_size() const { return patchSize_; }
  uint32_t spatial_merge() const { return spatialMerge_; }
  uint32_t out_hidden() const { return outHidden_; }
  const float *image_mean() const { return mean_; }
  const float *image_std() const { return std_; }

  // Elastic: a span of VRAM the engine lends (offset and size within a buffer).
  struct Span {
    vk::Buffer buf;
    uint64_t off = 0, size = 0;
  };
  bool elastic() const { return elastic_; }
  bool placed() const { return placed_; }
  uint64_t weight_bytes() const { return homeBytes_; }
  uint64_t scratch_bytes(uint32_t nPatches) const;
  uint32_t patches_for(uint32_t width, uint32_t height) const { return (width / patchSize_) * (height / patchSize_); }
  // The weights (copied from host memory) and the scratch for up to maxPatches patches into
  // the spans, largest first; false, and nothing changed, if they do not fit.
  bool place(const std::vector<Span> &spans, uint32_t maxPatches);
  // The same into buffers of its own (VRAM when free, else host memory).
  void place_own(uint32_t maxPatches);
  void unplace();

  // Encode an RGB image (uint8 [H, W, 3], row-major) into projected embeddings
  // outEmbeddings [(H / (patch*merge)) * (W / (patch*merge)), outHidden].
  // W and H must be positive multiples of patchSize_ * spatialMerge_ (32).
  void encode_rgb_u8(const uint8_t *rgb, uint32_t width, uint32_t height,
                     std::vector<float> &outEmbeddings);

  // Compute reference-compatible 3D MRoPE coordinates (t, y, x) for an image token
  // grid (nx = width / 32, ny = height / 32) starting at basePos.
  static void fill_mrope_coords(uint32_t basePos, uint32_t nx, uint32_t ny,
                                std::vector<uint32_t> &outTHW);

private:
  struct Weight {
    uint64_t addr = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
  };

  void load_mmproj(const std::filesystem::path &path);
  void ensure_scratch(uint32_t nPatches);
  // The scratch regions for nPatches patches (at least 64), in order: name and bytes.
  std::vector<std::pair<std::string, uint64_t>> scratch_layout(uint32_t nPatches) const;

  vk::Gpu &gpu_;
  bool verbose_ = false;

  uint32_t layers_ = 27;
  uint32_t hidden_ = 1152;
  uint32_t heads_ = 16;
  uint32_t headDim_ = 72;
  uint32_t ff_ = 4304;
  uint32_t ffPad_ = 4320;
  uint32_t patchSize_ = 16;
  uint32_t spatialMerge_ = 2;
  uint32_t outHidden_ = 2048;
  uint32_t posGridSide_ = 48;
  float eps_ = 1e-6f;
  float ropeTheta_ = 10000.0f;
  float mean_[3] = {0.5f, 0.5f, 0.5f};
  float std_[3] = {0.5f, 0.5f, 0.5f};

  std::vector<float> posEmbCpu_; // [posGridSide_^2, hidden_] FP32

  vk::Buffer arena_;
  std::map<std::string, Weight> w_;

  vk::Buffer scratch_;
  uint32_t scratchPatches_ = 0;
  struct Slot {
    vk::Buffer buf;
    uint64_t off = 0;
  };
  std::map<std::string, Slot> sPlace_; // each scratch region's buffer and offset

  // Elastic: each weight's place in the host copy, and what place_own() allocated.
  struct Home {
    uint64_t off = 0, bytes = 0;
  };
  bool elastic_ = false, placed_ = false, ownPlaced_ = false;
  std::map<std::string, Home> home_;
  vk::Buffer homeBuf_;
  uint64_t homeBytes_ = 0;
  vk::Buffer ownW_, ownS_;

  std::map<std::string, vk::Pipeline> pipe_;
};

} // namespace eng
