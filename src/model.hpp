// Qwen3.6-35B-A3B decode on Vulkan from a Shifter SQ4 checkpoint.
#pragma once

#include "cpu_experts.hpp"
#include "checkpoint.hpp"
#include "dspark.hpp"
#include "ple.hpp"
#include "vision.hpp"
#ifdef WITH_HSA
#include "hsa_rt.hpp"
#endif
#include "vk.hpp"

#include <cstdlib>
#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace eng {

struct Options {
  uint32_t capacity = 204800; // KV positions (200K sparse paged by default)
  bool verbose = false;
  bool timing = false; // per-stage GPU timestamps
  bool trace = false;  // keep the residual after every layer (last_trace)
  bool a4 = false;     // prefill SHI4 projections with A4 activations (3-product profile)
  bool a4hsa = false;  // ... on native INT4 WMMA through HSA (experimental, see README)
  std::filesystem::path hipDir; // a4.hsaco, gemm.hsaco (default: spv/../hip)
  uint32_t chunk = 4096; // prefill tokens per batch
  bool chunkSet = false; // --chunk given (else a discrete GPU gets 2048: see qwen4.cpp)
  uint32_t layersPerSubmit = 2; // prefill layers per GPU submission
  bool mtp = false;             // load MTP/DSpark weights and maintain draft KV cache
  uint32_t specK = 0;           // speculative draft tokens per step (0 = off; >0 enables mtp)
  uint32_t mtpVocab = 32768;    // MTP draft shortlist size (0 = full vocab)
  bool mtpVocabSet = false;
  std::filesystem::path draft;  // optional DSpark draft GGUF for Inkling-2-Mini
  std::filesystem::path engram; // optional PLE engram GGUF for Qwen4-35B-A3B
  std::filesystem::path mmproj; // optional vision mmproj GGUF for Qwen4-35B-A3B
  // Routed-expert use counts ("layer expert count" lines): on a discrete GPU
  // the most used experts go to VRAM, the rest to host memory.
  std::filesystem::path expertProfile;
};

struct ImageSpan {
  uint32_t tokenOffset = 0; // start offset in prefill token ids
  uint32_t nx = 0, ny = 0;  // merged visual grid dimensions
  std::vector<float> emb;   // [nx * ny * hidden] FP32 from VisionModel
};

class Model {
public:
  Model(const std::filesystem::path &gguf, const std::filesystem::path &spvDir, Options o);
  ~Model();

  const sq::Config &config() const { return ck_.config(); }
  const sq::Checkpoint &checkpoint() const { return ck_; }
  uint32_t position() const { return pos_; }
  uint32_t capacity() const { return opt_.capacity; }
  // keepKv: the position and state start over, the KV cache stays as it is (no zeroing,
  // no giving pages back), so a conversation set aside past the new one's reach survives.
  void reset(bool keepKv = false);
  // Prefix reuse: save / restore the recurrent state and position (and the
  // logits of the last step) in a GPU-side slot. When saveKv is true, also
  // saves kv_[0..pos) so the snapshot survives unrelated resets/overwrites.
  void snapshot(uint32_t slot, bool saveKv = false, uint32_t kvFrom = 0, uint32_t kvTo = UINT32_MAX,
                bool saveState = true);
  bool save_snapshot(uint32_t slot, const std::filesystem::path &path);
  bool load_snapshot(uint32_t slot, const std::filesystem::path &path);
  void free_snapshot(uint32_t slot);
  uint64_t gpu_allocated() const { return gpu_.allocated(); }
  const vk::Info &gpu_info() const { return gpu_.info(); }
  void prefill(const std::vector<uint32_t> &ids);
  void prefill_multimodal(const std::vector<uint32_t> &ids, const std::vector<ImageSpan> &images);
  VisionModel *vision() { return vision_.get(); }
  bool vision_enabled() const { return vision_ != nullptr; }
  // Pictures with an elastic encoder (ENGINE_VISION_ELASTIC): vision_begin lends it VRAM for
  // pictures of up to maxPatches patches, vision_end takes the VRAM back. In between, only
  // the encoder may run. No-ops for an encoder kept in VRAM.
  void vision_begin(uint32_t maxPatches);
  void vision_end();
  using ProgressFn = std::function<void(uint32_t doneTokens, uint32_t totalTokens)>;
  void set_progress_cb(ProgressFn cb) { progressCb_ = std::move(cb); }
  // Prefill `ids`, returning log p(targets[i] | ids[0..i]) for every position.
  std::vector<float> prefill_logprobs(const std::vector<uint32_t> &ids,
                                      const std::vector<uint32_t> &targets);
  bool restore(uint32_t slot);
  const std::vector<float> &current_logits() const { return lastLogits_; }
  bool mtp_enabled() const { return mtpEnabled_; }
  bool dspark_enabled() const { return dspark_ != nullptr; }
  uint32_t spec_k() const { return mtpEnabled_ ? opt_.specK : 0u; }
  const std::vector<uint32_t> &mtp_shortlist() const {
    return dspark_ ? dspark_->shortlist() : mtpVocabIds_;
  }
  std::vector<uint32_t> dspark_draft_block(uint32_t anchorTok, uint32_t K,
                                           std::vector<std::vector<float>> *outLogits = nullptr,
                                           bool adaptive = true);
  // Run one MTP draft step at MTP position `mtpPos` given `token` and hidden
  // state (either `useChainHidden == false` -> main model's last hidden state,
  // or `true` -> previous MTP step's output hidden state). Writes draft logits
  // (full vocab if `!useShortlist`, or `mtpShortlist_` entries) and updates
  // `mtp_chain_h` with the post-final_norm hidden state for chaining.
  std::vector<float> mtp_draft(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                               bool useShortlist);
  uint32_t mtp_draft_greedy(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                            bool useShortlist, float *peakOut = nullptr);
  // Small-batch speculative verification (2 <= tokens.size() <= MaxVerify):
  // snapshots GDN state, runs all tokens in one GPU submission, returns all T
  // full-vocab logit vectors without advancing pos_. Follow with verify_commit.
  static constexpr uint32_t MaxVerify = 8;
  // Most tokens a verify step takes (draft depth + 1). Qwen4 has pipelines for
  // up to MaxVerify; ENGINE_MAX_VERIFY sets it. --spec-k is capped at one less.
  uint32_t max_verify() const {
    static const uint32_t env = [] {
      const char *e = std::getenv("ENGINE_MAX_VERIFY");
      return (e && e[0]) ? std::min(MaxVerify, std::max(2u, uint32_t(std::atoi(e)))) : 5u;
    }();
    return isInkling_ ? 8u : (isQwen4_ ? env : 5u);
  }
  bool is_inkling() const { return isInkling_; }
  bool is_qwen4() const { return isQwen4_; }
  void verify_forward(const std::vector<uint32_t> &tokens,
                      std::vector<std::vector<float>> &outLogits);
  // Commit the first `keep` tokens (1 <= keep <= tokens.size()) from the last
  // verify_forward: rolls back GDN state if keep < tokens.size(), refreshes
  // MTP KV for accepted tokens, updates mtp_last_h, advances pos_ += keep.
  void verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                     const std::vector<float> &finalLogits, bool mtpHasFirst = true);
  // Debug: run one layer at position() on residual x (state as it stands).
  std::vector<float> layer_once(uint32_t layer, const std::vector<float> &x,
                                std::vector<uint32_t> *experts = nullptr);
  // Debug: one projection (A8 quant + GEMV) of weight `name`, expert slice
  // `expert` (its input-scale segment), on an FP32 input.
  std::vector<float> probe(const std::string &name, uint32_t expert, const std::vector<float> &input);
  // Feed one token at position(); returns the logits (vocab floats). With
  // stopAfter >= 0, returns the residual stream after that layer instead
  // (debug), and the position still advances.
  std::vector<float> step(uint32_t token, int stopAfter = -1);
  // GPU time of the last step in ms, by stage, when Options::timing is set.
  std::map<std::string, double> last_timing() const { return timing_; }
  std::map<std::string, double> dspark_timing() const;
  const std::vector<float> &last_trace() const { return trace_; }

private:
  struct Seg;
  uint64_t addr(const std::string &tensor);
  void upload_weights();
  void mtp_draft_forward(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                         bool useShortlist, bool gpuArgmax);
  void record_layer(uint32_t layer, bool normDone = false, uint64_t nextNormW = 0);
  void record_linear(const std::string &weight, uint64_t in, uint64_t out, uint32_t slotBase);
  void record_linear_quant(const sq::Weight &w, uint64_t in, uint32_t slotBase, bool swiglu = false);
  void record_linear_gemv(const sq::Weight &w, uint64_t out, uint32_t slotBase);
  void record_quant(uint64_t x, uint64_t signs, uint64_t scaleIn, uint64_t sel, uint32_t K,
                    uint32_t xStride, uint32_t rowBase, uint32_t slot, uint32_t count,
                    uint64_t scaleMap = 0, bool swiglu = false);
  std::vector<uint32_t> expert_scale_rows(const sq::Weight &w) const;
  uint64_t scale_map(const sq::Weight &w);
  void record_norm(uint64_t x, const std::string &param, uint64_t y, uint32_t n, uint32_t rows,
                   bool offset, uint64_t gate = 0);
  void stamp(const char *what);
  void record_head();
  void record_mtp_kv_single(uint64_t embAddr, uint64_t hidAddr, uint32_t mtpPos);
  void record_mtp_kv_batch(uint64_t embAddr, uint64_t hidAddr, uint32_t Tn, uint32_t mtpPos0);
  void embed_token(uint32_t token, float *dst) const;
  uint32_t kv_slice_count() const;
  // The KV cache is one buffer (kv_) or, where one would pass the device's
  // buffer size limit, one sparse buffer a layer (kvLayer_).
  uint32_t kv_part_count() const { return kvLayer_.empty() ? 1u : uint32_t(kvLayer_.size()); }
  const vk::Buffer &kv_part(uint32_t p) const { return kvLayer_.empty() ? kv_ : kvLayer_[p]; }
  vk::Buffer &kv_part(uint32_t p) { return kvLayer_.empty() ? kv_ : kvLayer_[p]; }
  uint32_t kv_part_slices() const { return kv_slice_count() / kv_part_count(); }
  bool kv_sparse() const { return kv_part(0).sparse; }
  uint64_t kv_layer_addr(uint32_t layer, uint64_t layerBytes) const {
    return kvLayer_.empty() ? kv_.address + uint64_t(layer) * layerBytes : kvLayer_[layer].address;
  }
  void ensure_kv(uint32_t needPositions);
  void collect_timing();
  // ---- A4 prefill on native INT4 WMMA (HSA), see prefill.cpp
  void init_a4();
  uint8_t *hsa(const std::string &tensor);   // HSA address of a resident tensor
  uint8_t *bh(const char *region);           // HSA address of a prefill scratch region
  void a4_flush();                           // finish recorded Vulkan work, then HSA may run
  void a4_resume();                          // start recording Vulkan work again
  void a4_linear(const std::string &weight, const char *in, uint32_t tokens, const char *y,
                 uint32_t ldy, uint32_t split = 0, const char *y2 = nullptr, uint32_t ldy2 = 0);
  void a4_experts(const sq::Weight &w, const char *in, uint32_t inStride, bool gather,
                  uint32_t tokens, const char *y);
  double hipSeconds(const char *stage, double s);
  void vk_a4_linear(const std::string &weight, const char *in, uint32_t tokens, const char *y, uint32_t ldy,
                    uint32_t split, const char *y2, uint32_t ldy2);
  void vk_a4_experts(const sq::Weight &w, const char *in, uint32_t inStride, bool gather, uint32_t tokens,
                     const char *y);
  void prep_qs_vk();
 public:
  // Debug: A4 projection (Vulkan path) of a dense SHI4 weight on Tn input rows.
  std::vector<float> probe_a4(const std::string &name, const std::vector<float> &x, uint32_t tokens);
 private:
  void alloc_batch();
  void batch_layer(uint32_t layer, uint32_t tokens, uint32_t pos0);
  uint32_t fa_splits(uint32_t tokens, uint32_t pos0, uint32_t &kbPer) const;
  void batch_proj(const std::string &weight, const char *in, uint32_t tokens, const char *y,
                  uint32_t ldy, uint32_t split = 0, const char *y2 = nullptr, uint32_t ldy2 = 0,
                  bool inFp16 = false, bool outFp16 = false);
  void batch_linear(const std::string &weight, uint64_t in, uint32_t tokens, uint64_t y,
                    uint32_t ldy, uint32_t split = 0, uint64_t y2 = 0, uint32_t ldy2 = 0,
                    bool inFp16 = false, bool outFp16 = false);
  void verify_linear(const std::string &weight, uint64_t in, uint32_t tokens, uint64_t y,
                     uint32_t ldy, uint32_t split = 0, uint64_t y2 = 0, uint32_t ldy2 = 0,
                     bool swiglu = false, uint32_t xStride = 0);
  void verify_layer(uint32_t layer, uint32_t tokens, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx);
  void inkling_init(const std::filesystem::path &spv);
  void inkling_upload_weights();
  void inkling_alloc_batch();
  void inkling_layer(uint32_t slot, uint32_t phys, uint32_t T, uint32_t pos0, uint64_t xAddr,
                     std::vector<uint64_t> &blocks, uint64_t msgAddr, bool batchMode,
                     bool verifyMode = false, uint64_t specRingBase = 0, uint64_t specRingStride = 0);
  void inkling_head(uint64_t xAddr, const std::vector<uint64_t> &blocks, uint64_t outLogits,
                    const vk::Buffer *tapBuf = nullptr, uint64_t tap48Off = 0);
  void inkling_head_batch(uint32_t T, uint64_t xAddr, const std::vector<uint64_t> &blocks,
                          uint64_t outLogits, uint64_t tap48Addr);
  void inkling_verify_forward(const std::vector<uint32_t> &tokens,
                              std::vector<std::vector<float>> &outLogits);
  void inkling_verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                             const std::vector<float> &finalLogits);
  std::vector<float> inkling_step(uint32_t token, int stopAfter);
  void inkling_prefill(const std::vector<uint32_t> &ids);
  void inkling_dense_proj(const std::string &weight, uint64_t in, uint32_t T, uint64_t y,
                          bool useGemm, uint32_t K, uint32_t N, bool f32W, bool inFp16 = false);
  void inkling_quant_linear(const std::string &weight, uint64_t in, uint32_t T, uint64_t y,
                            bool batchMode);
  // ---- Qwen4-35B-A3B (HC + GDN-sigmoid + QSA + PLE + MTP), see qwen4.cpp
  void qwen4_init(const std::filesystem::path &spv);
  void qwen4_upload_weights();
  void qwen4_alloc_batch();
  void qwen4_reset(bool keepKv = false);
  void qwen4_ensure_qsa(uint32_t needPositions);
  void qwen4_gdn_rec(const void *recSPush); // a RecSPush (qwen4.cpp)
  void qwen4_hc_mix(const std::string &prefix, bool hasInject, uint64_t xn, uint32_t T,
                    uint64_t curOut, uint64_t injOut, bool batchMode, bool verifyMode,
                    bool a8Ready = true, bool outFp16 = false);
  void qwen4_linear(const std::string &weight, uint64_t in, uint32_t T, uint64_t y,
                    uint32_t ldy, uint32_t split, uint64_t y2, uint32_t ldy2,
                    bool batchMode, bool verifyMode, bool inFp16 = false, bool outFp16 = false,
                    bool swiglu = false, uint32_t xStride = 0);
  void qwen4_record_qsa_layer(const std::string &p, uint32_t attnIdx, uint64_t cur, uint32_t T,
                              uint32_t pos0, uint64_t outAddr, bool batchMode, bool verifyMode,
                              bool outFp16, bool inFp16 = false);
  void qwen4_layer_decode(uint32_t i, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx,
                          bool normDone, uint64_t nextNormW);
  void qwen4_layer_batch(uint32_t i, uint32_t Tn, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx,
                         bool normDone, uint64_t nextNormW);
  void qwen4_layer_verify(uint32_t i, uint32_t Tn, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx,
                          bool normDone, uint64_t nextNormW);
  void qwen4_head(uint64_t xnAddr, uint32_t T, uint64_t outLogits, bool batchMode, bool verifyMode,
                  bool a8Ready = true);
  void qwen4_mtp_kv(uint64_t embAddr, uint64_t hidAddr, uint32_t T, uint32_t mtpPos0,
                    bool batchMode, bool verifyMode);
  void qwen4_mtp_draft_forward(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                               bool useShortlist, bool gpuArgmax);
  std::vector<float> qwen4_step(uint32_t token, int stopAfter);
  void qwen4_prefill(const std::vector<uint32_t> &ids, const std::vector<ImageSpan> *images = nullptr);
  void qwen4_prefill_layer_major(const std::vector<uint32_t> &ids, uint32_t c0, uint32_t n);
  // Stage a layer's host-memory experts: copies and staged table rows, into
  // expertStage_ on the compute queue or, beside it, into `into` on the copy queue.
  // At most `units` of them, the most used first; the rest are read where they are.
  void qwen4_stage_copies(uint32_t layer, const vk::Buffer &into, bool beside, uint32_t units = ~0u);
  void qwen4_stage_rows(uint32_t layer);
  void qwen4_unstage_layer(uint32_t layer);
  void qwen4_verify_forward(const std::vector<uint32_t> &tokens,
                            std::vector<std::vector<float>> &outLogits);
  void qwen4_verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                           const std::vector<float> &finalLogits, bool mtpHasFirst);
  void U32Set(uint32_t expert);
  const vk::Pipeline &sq_pipe(const sq::Weight &w);
  const vk::Pipeline &quant_pipe(uint32_t K, bool swiglu = false, bool inFp16 = false);
  void record_expert_gemv(const sq::Weight &w, uint64_t a8, uint64_t out, uint32_t outStride,
                          uint32_t E);

  sq::Checkpoint ck_;
  std::filesystem::path modelPath_;
  Options opt_;
  vk::Gpu gpu_;
  std::map<std::string, vk::Pipeline> pipe_;
  struct Placed {
    uint32_t arena;
    uint64_t off, size;
  };
  std::map<std::string, Placed> weights_; // tensor -> arena placement
  std::vector<vk::Buffer> arenas_;
  // Discrete-GPU expert placement (EXL3): each routed expert's trellis lives
  // in VRAM or in host memory on its own and is reached through a table of
  // addresses, one row per (tensor, expert). See qwen4_place_experts().
  bool qsaExactPrefill_ = false; // per-token sparse attention in prefill (see qwen4_init)
  uint32_t gdnSplit_ = 1;        // workgroups a head in gdn_rec_s_pf (JSPLIT)
  bool gdnTorder_ = false;       // the delta-net state in thread order (TORDER); disk snapshots off
  uint32_t hcRowLane_ = 0;       // bit T: the HC up-projection for T tokens takes a row a lane (H / 16 groups)
  bool expertTable_ = false;
  vk::Buffer expertTbl_;
  vk::Buffer expertColSum_;            // VRAM: int16 column sums of every expert (exl3_colsum.comp)
  int32_t expertSumCentre_ = 0;        // what was taken off them to fit
  uint64_t qwen4_col_sum(const sq::Weight &w) const;
  vk::Buffer dense6Tmp_;               // VRAM: one 6-bit matrix as INT8, for the reading step
  uint64_t dense6_unpack(const sq::Weight &w);
  void qwen4_make_col_sums(uint32_t nLayers);
  std::map<std::string, uint32_t> expertTblRow_; // trellis tensor -> first table row
  std::vector<vk::Buffer> expertVram_, expertHost_;
  std::vector<uint64_t> expertTblHost_; // the table's values
  uint32_t expertsDemoted_ = 0;
  // Where each (layer, expert) unit lives, and how much it is used. The cache
  // follows the conversation: a unit read from host memory that is used more
  // than the least used unit in VRAM trades places with it between steps.
  // ENGINE_CPU_EXPERTS=threads: the CPU makes the integer sums of experts that
  // are in host memory, for verify steps (cpu_experts.hpp).
  std::unique_ptr<cpux::Pool> cpuPool_;
  vk::Buffer cpuBox_;                  // host, cached: flag, header, activation codes, sums
  std::vector<VkEvent> cpuEvents_;     // two a layer
  uint32_t cpuSeq_ = 0;                // number of the round's first request
  uint32_t cpuMaxExperts_ = 0, cpuMaxRows_ = 0;
  // A throttled CPU (a hot laptop: the CPU then runs at a third of its clock while the
  // card works) makes the card wait for its experts. Below 1/1.8 of its best speed the
  // experts a layer it takes are chosen by measured round time; otherwise the set number.
  struct CpuAdapt {
    bool on = false, trig = false;
    uint32_t max = 0, cur = 0, probe = 0, n = 0, phase = 0, hold = 0, fails = 0;
    int dir = -1;
    double tA = 0, tB = 0, best = 1e30, ratio = 1;
    double t[16] = {};
    uint32_t lastPos = 0;
  } cpuAdapt_;
  void qwen4_cpu_adapt(double verifySec);

public:
  // Settings that may change between rounds (ENGINE_ALT in main.cpp measures them alternately).
  void set_cpu_max_experts(uint32_t n) { if (cpuPool_) { cpuMaxExperts_ = n; cpuAdapt_.on = false; } }
  uint32_t cpu_max_experts() const { return cpuMaxExperts_; }
  void force_spin(int v) { gpu_.force_spin(v); }

private:
  bool cpuCheck_ = false;
  uint64_t cpuCheckedValues_ = 0, cpuWrongValues_ = 0;
  void qwen4_cpu_setup();
  void qwen4_cpu_arm();
  void qwen4_cpu_stop();
  bool expertHostCached_ = false;      // host arenas in cached memory: the CPU reads them too
  struct ExpertUnit {
    bool vram = false;
    uint32_t arena = 0;      // index into expertVram_ or expertHost_
    uint64_t off[3] = {};    // gate, up, down inside that arena
    uint32_t bytes[3] = {};
    int32_t guest = -1;      // slot in expertGuest_ holding a VRAM copy of a host unit, or -1
  };
  // Guests: VRAM that only a layer-major prefill uses (its store and the expert
  // stage) holds copies of host-memory units the rest of the time. Giving a
  // slot up costs nothing (the unit never left host memory); filling one is a
  // single copy across the bus.
  struct GuestSlot {
    vk::Buffer buf;
    uint64_t off = 0;
    int32_t unit = -1;
    bool live = false;      // the unit's table rows point here
    bool inBatch = false;   // in the tail of a prefill scratch region (else: prefill store or stage)
    uint32_t row0 = 0;      // inBatch: the first token row of the region the slot overlaps
    int32_t arena = -1;     // index into guestArena_: VRAM that nothing else wants at the moment
    bool dead = false;      // its memory is gone; the entry waits to be reused
  };
  // VRAM follows the context: when the KV cache needs room it takes, in order,
  // the guest arenas (no copy), the experts' own arenas (copied to host
  // memory), then the prefill store and stage and half the scratch at a time
  // (qwen4_shrink_prefill). A reset of a long context frees the KV again,
  // restores the prefill buffers and grows guest arenas into what is left.
  std::vector<vk::Buffer> guestArena_;
  uint64_t expertUnitMax_ = 0, vramReserve_ = 0;
  uint32_t chunkWanted_ = 0, slotsWanted_ = 0;
  void qwen4_guest_slots_add(const vk::Buffer &b, uint64_t from, uint64_t to, bool inBatch,
                             uint64_t regionOff, uint64_t rowBytes, int32_t arena);
  size_t qwen4_guests_drop(bool store, bool batch, int32_t arena, const vk::Buffer *only = nullptr);
  bool qwen4_guest_arena_free_one();
  void qwen4_guest_arenas_grow();
  bool qwen4_shrink_prefill(uint64_t need);
  void qwen4_restore_prefill();
  bool qwen4_alloc_prefill_store(uint32_t slots);
  void qwen4_prefill_slot_geometry();
  void qwen4_alloc_kv();
  void qwen4_trim_kv();
  std::vector<GuestSlot> expertGuest_;
  struct BatchLend { uint64_t off, bytes, rowBytes; uint32_t firstRow; };
  std::vector<BatchLend> batchLend_; // scratch regions indexed by token row, whose tails can hold guests
  // later: on the copy queue, the most used first, a batch at a time beside the
  // first rounds of the answer (qwen4_guests_fill_step), not before it.
  void qwen4_guests_fill(bool later = false);
  void qwen4_guests_fill_step(size_t units); // publish the batch that is done, send the next
  void qwen4_guests_fill_end();              // publish what is in flight, forget the rest
  std::vector<uint32_t> draftWanted_; // draft-head units the round's drafts read from host memory
  std::vector<uint32_t> fillQueue_, fillNow_; // guest slots: waiting (last = most used), in flight
  // storeToo: the prefill store and stage are about to be used; batchRows: so
  // are the first batchRows token rows of every scratch region.
  void qwen4_guests_evict(bool storeToo, uint32_t batchRows, uint64_t storeBytes = ~0ull, uint64_t stageBytes = ~0ull);
  void qwen4_guests_check(const char *when);
  bool expert_served(const ExpertUnit &eu) const {
    return eu.vram || (eu.guest >= 0 && expertGuest_[size_t(eu.guest)].live);
  }
  std::vector<ExpertUnit> expertUnit_; // [layer * experts + expert]; the MTP block is layer `layers`
  std::vector<double> expertHeat_;     // decayed use count per unit
  double expertHeatInc_ = 1.0;
  vk::Buffer expertLog_;               // host: 256 words a layer, the router's picks of the last step
  std::vector<uint8_t> expertLogKind_; // per layer: 0 nothing, 1 picks, 2 counts per expert
  std::vector<uint32_t> expertLogN_;
  vk::Buffer expertSwapTmp_;           // VRAM, one unit
  vk::Buffer expertTblStage_;          // host copy of the table, source of row updates
  // Layer-major prefill (discrete GPUs): a layer runs over several chunks before
  // the next layer, with its host-memory experts copied to VRAM once for all of them.
  vk::Buffer expertStage_;             // VRAM: one layer's experts
  vk::Buffer expertStageB_;            // the same again, filled by the copy queue while a layer runs from the other
  vk::Buffer expertStageTbl_;          // host: staged rows, then the true rows, of the whole table
  vk::Buffer prefillStore_;            // VRAM: per chunk, the regions that live from layer to layer
  vk::Buffer prefillPleHost_;          // host: n-gram rows of all the chunks
  uint32_t prefillSlots_ = 0;
  uint64_t expertStageBytes_ = 0;
  std::vector<uint8_t> stagedMark_; // units the last short pass copied ahead (ENGINE_BUS_LOG)
  uint64_t prefillSlotBytes_ = 0;
  uint64_t prefillSlotOff_[6] = {};    // res, xn, recd, hc_inj, ple_emb, mtp_emb
  uint64_t expertSwaps_ = 0, expertHits_ = 0, expertMisses_ = 0, expertTicks_ = 0;
  // Inside a recording, after the router's top-k (or grouping) of `layer`:
  // keep its picks (n expert ids) or its per-expert counts for the cache.
  void qwen4_log_experts(uint32_t layer, const vk::Buffer &src, uint64_t off, uint32_t n, bool counts);
  // Outside a recording: account the logged picks and swap units if it pays.
  // beside: run the swaps on the copy queue while the commit and the drafts run
  // (main layers only; the draft head's experts are left alone).
  // countOnly: take the picks into the heat, move nothing.
  void qwen4_expert_cache_tick(bool beside = false, bool countOnly = false);
  struct DmaHold { // for submissions that touch no main-layer expert
    vk::Gpu &g;
    explicit DmaHold(vk::Gpu &gpu) : g(gpu) { g.dma_hold(true); }
    ~DmaHold() { g.dma_hold(false); }
  };
  void qwen4_place_experts();
  // Moves the least used VRAM expert arena to host memory (the KV cache grew
  // and needs the VRAM). False when no expert is left in VRAM.
  bool qwen4_demote_experts();
  // Stride to pass to the EXL3 expert kernels (the table marker when placed per expert).
  uint32_t expert_stride(uint64_t bytes) const { return expertTable_ ? 0xFFFFFFFFu : uint32_t(bytes); }
  std::vector<const sq::Weight *> shi4Weights_; // A4: weights with qs planes
#ifdef WITH_HSA
  std::unique_ptr<hrt::Runtime> hsa_;
  std::vector<uint8_t *> arenaHsa_;
  uint8_t *batchHsa_ = nullptr;
  std::map<std::string, void *> scaleMapHsa_;
#endif
  std::map<std::string, vk::Buffer> scaleMaps_; // expert -> input-scale row
  std::set<std::string> unitInScale_;           // weights verified to have unit inputScale & unrotated
  vk::Buffer scratch_, state_, kv_, io_, batch_;
  std::vector<vk::Buffer> kvLayer_;
  vk::Buffer mtpShortlist_, mtpHeadCore_, mtpHeadScale_, mtpArgmaxBuf_;
  vk::Buffer specState_, specGdnQkv_, specGdnAb_, specHiddens_, specTaps_;
  uint32_t lastVerifyT_ = 0;
  std::vector<uint32_t> mtpVocabIds_;
  std::unique_ptr<DsparkEngine> dspark_;
  std::unique_ptr<ple::EngramTable> pleTable_;
  std::unique_ptr<VisionModel> vision_;
  bool visionOwn_ = false; // vision_begin fell back to buffers of the encoder's own
  bool isInkling_ = false;
  bool isQwen4_ = false;
  uint32_t inkSlots_ = 0;
  uint32_t qsaLayers_ = 0;
  uint64_t pleRingOff_ = 0;
  int32_t pleTokenRing_[2] = {-1, -1};
  int32_t mtpPleRing_[2] = {-1, -1};
  vk::Buffer qsaRawK_, qsaPooledK_, specPleNorm_, ropePosBuf_;
  bool mropeActive_ = false;
  int32_t ropeDelta_ = 0;
  std::vector<std::array<uint32_t, 4>> ropeCoords_;
  uint32_t qsaCommitted_ = 0;
  uint32_t kvElemBytes_ = 512;
  // ENGINE_KV8=1 (Qwen4): the attention cache in 8 bits, a float scale a row in kvScale_ (kv8.glsl)
  bool kv8_ = false;
  // ENGINE_KV4V=1 (with KV8): the values in 4 bits, both KV heads' in one slice (kv8.glsl KVV4),
  // so a layer has kvHeads + kvHeads / 2 slices; their scales 16 bytes a (head, position).
  bool kv4v_ = false;
  vk::Buffer kvScale_;
  uint32_t kv_v_slices() const { return kv4v_ ? ck_.config().kvHeads / 2 : ck_.config().kvHeads; }
  uint64_t kv_layer_bytes() const {
    return uint64_t(ck_.config().kvHeads + kv_v_slices()) * opt_.capacity * kvElemBytes_;
  }
  // The scale array's rows in order: where each starts (for `capacity` positions) and its bytes a position.
  struct KvScaleRow { uint64_t off; uint32_t bpp; };
  std::vector<KvScaleRow> kv_scale_rows() const;
  uint64_t kv_scale_addr(uint32_t layer, bool v) const;
  bool mtpEnabled_ = false;
  uint32_t mtpKvLayer_ = 0;
  uint32_t gdnLayers_ = 0;
  uint32_t kvCommitted_ = 0;
  std::map<std::string, uint64_t> boff_; // prefill scratch regions
  uint64_t ioLogitsOff_ = 0, ioEmbedOff_ = 0;
  std::map<std::string, uint64_t> off_; // scratch regions (byte offsets)
  uint32_t pos_ = 0;
  std::vector<std::string> stamps_;
  std::map<std::string, double> timing_;
  std::vector<float> trace_;
  bool batchTraced_ = false;
 public:
  // After a prefill with Options::trace: the last token's residual after every layer.
  std::vector<float> batch_trace() {
    const auto &c = ck_.config();
    std::vector<float> t;
    if (!batchTraced_) return t;
    const uint64_t traceOff = ioLogitsOff_ + uint64_t(mtpEnabled_ ? MaxVerify : 1u) * c.vocab * 4;
    t.resize(uint64_t(c.layers) * c.hidden);
    std::memcpy(t.data(), static_cast<const char *>(io_.map) + traceOff, t.size() * 4);
    return t;
  }
 private:
  std::vector<float> lastLogits_;
  void emit_prefill_progress(uint32_t chunkStart, uint32_t chunkLen, uint32_t total,
                             uint32_t stepDone, uint32_t stepTotal) const {
    if (!progressCb_ || !total || !stepTotal) return;
    uint32_t done = chunkStart + uint32_t((uint64_t(chunkLen) * stepDone) / stepTotal);
    progressCb_(std::min(done, total), total);
  }
  const std::vector<uint32_t> *lpTargets_ = nullptr;
  std::vector<float> lpOut_;
  ProgressFn progressCb_;
  struct Snapshot {
    vk::Buffer state;
    vk::Buffer kv;
    std::vector<vk::Buffer> kvMore; // the rest of the KV when it does not fit one buffer (snap_kv_*)
    vk::Buffer dsparkKv;
    vk::Buffer qsaRawK;
    vk::Buffer qsaPooledK;
    vk::Buffer kvScale;   // the 8-bit cache's scales of [kvLo, kvHi)
    uint32_t pos = 0;
    uint32_t kvLo = 0, kvHi = 0;     // the positions whose KV it holds (all of [0, pos) by default)
    uint32_t poolLo = 0, poolHi = 0; // the pooled-key rows it holds
    bool hasKv = false;
    bool hasState = true;  // false: the KV of a range only (restore leaves the position alone)
    int32_t pleTokenRing[2] = {-1, -1};
    bool mropeActive = false;
    int32_t ropeDelta = 0;
    std::vector<std::array<uint32_t, 4>> ropeCoords;
    std::vector<float> logits;
    std::vector<float> lastHidden;
    bool valid = false;
  };
  // Snapshot KV storage: the slices in order, snap_kv_per() of them a buffer.
  uint32_t snap_kv_per(uint32_t nSlices, uint64_t sliceBytes) const;
  void snap_kv_reserve(Snapshot &sn, uint32_t nSlices, uint64_t sliceBytes);
  static const vk::Buffer &snap_kv_buf(const Snapshot &sn, uint32_t i) { return i == 0 ? sn.kv : sn.kvMore[i - 1]; }
  uint32_t snap_layout() const;                // disk snapshots: the kSnap* layout bits
  uint64_t snap_scale_bytes(uint32_t pos) const; // disk snapshots: the 8-bit cache's scales of [0, pos)
  std::vector<Snapshot> snapshots_;
 public:
  std::vector<float> lastMixer_; // layer_once: attention/GDN output
 private:
  // Embedding stays on the host: one INT8 row per token.
  const uint8_t *embed_ = nullptr;
  std::vector<float> embedScaleOut_, embedScaleIn_;
};

} // namespace eng
