// Qwen4-35B-A3B (Hyper-Connections + GDN sigmoid + QSA Lightning Indexer +
// SSD-backed PLE n-gram embeddings + built-in QSA/HC MTP) on Vulkan.
#include "model.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <thread>
#include <vector>

namespace eng {

namespace {

// Push-constant blocks mirroring shaders (scalar layout).
struct QuantPush { uint64_t x, signs, scaleIn, sel, scaleMap, tok, out; uint32_t K, xStride, rowBase, rowStride, outStride; float beta, lb; };
struct GemvI8Push { uint64_t w, a8, scaleOut, out, sel; uint32_t K, rows, a8Stride, outStride; };
struct GemvI8BPush { uint64_t w, a8, scaleOut, out; uint32_t K, rows, a8Stride, outStride; };
struct GemvSqPush { uint64_t w, a8, scaleOut, out, sel; uint32_t K, rowsPerExpert, a8Stride, outStride; };
struct GemvSqBPush { uint64_t w, a8, scaleOut, out, actExp, cntBuf, offBuf; uint32_t K, rowsPerExpert, a8Stride, outStride, T; };
struct GemvShi4Push { uint64_t w, corr, a8, scaleOut, out, sel; uint32_t K, rowsPerExpert, a8Stride, outStride; };
struct GemvShi4BPush { uint64_t w, corr, a8, scaleOut, out, actExp, cntBuf, offBuf; uint32_t K, rowsPerExpert, a8Stride, outStride, T; };
struct Exl3QuantPush { uint64_t x, suh, sel, tok, out; uint32_t K, xStride, outStride, pad; };
struct Exl3QuantGuPush { uint64_t x, suh_g, suh_u, sel, pos_or_tok, out_g, out_u; uint32_t K, E, xStride, outStride; };
struct Exl3GemvPush { uint64_t trellis, a_rec, svh, out, sel; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
struct Exl3MoePush { uint64_t trellis, a_rec, svh, out, actExp, cntBuf, offBuf, colSum; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; int32_t sumCentre; };
struct Exl3ColSumPush { uint64_t trellis, colSum; uint32_t K, N, expertStrideBytes, pad_; };
struct Exl3GemvBPush { uint64_t trellis, a_rec, svh, out, actExp, cntBuf, offBuf; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff, T; };
struct Exl3GemmPush { uint64_t trellis, a_rec, svh, y, cnt, off, tiles; uint32_t K, N, expertStrideBytes, aStrideB, yStride, yColOff; };
struct Bf16Push { uint64_t w, x, y; uint32_t K, rows; };
struct Bf16BatchedPush { uint64_t w, x, y, yBias; uint32_t K, wStride, xStride, rows, yStride; };
struct Bf16BPush { uint64_t w, x, y; uint32_t K, rows, T; };
struct ConvPush { uint64_t x, w, ring, y; uint32_t C, qkHeads, dk; float eps; };
struct ConvBPush { uint64_t x, w, ring, y, ringOut; uint32_t C, qkHeads, dk, T, xStride; float eps; };
struct RecPush { uint64_t qkv, ab, alog, dtb, state, out, normW, gate; uint32_t qkHeads, vHeads; float eps; };
struct RecBPush { uint64_t qkv, ab, alog, dtb, state, out, normW, gate; uint32_t qkHeads, vHeads, T, C; float eps; };
struct RecSPush { uint64_t qkv, ab, alog, dtb, stateIn, stateOut, out, normW, gate; uint32_t qkHeads, vHeads, T, C, gateStride; float eps; };
struct GdnNormPush { uint64_t out, normW, gate; uint32_t vHeads, gateStride; float eps; };
struct PrepPush { uint64_t x, qnorm, knorm, q, kcache, vcache, qh; uint32_t nh, nkv, pos0, capacity, rot, xStride; float eps, theta; uint64_t ropePosBuf = 0; int32_t ropeOffset = 0; uint32_t ropeBufBase = 0; uint64_t kscale = 0, vscale = 0; };
struct AttnPush { uint64_t q, kcache, vcache, part; uint32_t nh, nkv, n, capacity, chunks; uint64_t kscale = 0, vscale = 0; };
struct MergePush { uint64_t part, gate, out; uint32_t chunks, n0, gateStride, nh, chunkSize; };
struct FaPush { uint64_t qh, kcache, vcache, gate, out; uint32_t nh, nkv, pos0, capacity, T, gateStride; uint64_t part = 0; uint32_t kbPer = 0, pad = 0; uint64_t kscale = 0, vscale = 0; };
struct FaMergePush { uint64_t part, gate, out; uint32_t splits, T, nh, gateStride; };
struct TopkPush { uint64_t logits, sel, wts; uint32_t E, K; };
struct H512Push { uint64_t x, signs, y; uint32_t K; };
struct QuantMoePush { uint64_t x, signs, scaleIn, sel, scaleMap, pos, out_; uint32_t K, E, outStride; };
struct GroupPush { uint64_t sel, cnt, off, tok, exp, pos, ind, tiles; uint32_t T, K, E, gxGu, gxDn, tm; };
struct GroupSPush { GroupPush g; uint64_t small, sind; };
// cpuBox_: the request's number, its header, the codes and the sums of each stage
constexpr uint64_t CpuZeroOff = 1024, CpuBadOff = 2048, CpuHeaderOff = 4096, CpuCodesGuOff = 8192,
                   CpuCodesDnOff = CpuCodesGuOff + uint64_t(cpux::MaxRows) * 4096, CpuSumsGuOff = CpuCodesDnOff + uint64_t(cpux::MaxRows) * 512,
                   CpuSumsDnOff = CpuSumsGuOff + uint64_t(cpux::MaxRows) * 16384, CpuBoxBytes = CpuSumsDnOff + uint64_t(cpux::MaxRows) * 32768;
struct GroupCpuPush { uint64_t sel, cnt, off, tok, exp, pos, actExp, ind, tbl, header, rowList; uint32_t T, K, gxGu, gxDn, maxExp, maxRows; };
struct CpuPostPush { uint64_t recA, recB, dst, rowList; uint32_t K, stride; };
struct CpuFlagPush { uint64_t flag; uint32_t seq, pad_; };
struct CpuFinPush { uint64_t sums, a_rec, svh, out, rowList; uint32_t N, rowWords, phaseWords, aStrideB, outStride, outColOff; };
struct CpuCmpPush { uint64_t a, b, rowList, count; uint32_t N, pad_; };
struct GroupSmallPfPush { uint64_t sel, cnt, off, tok, exp, pos, actExp, ind, tbl; uint32_t T, K, E, gxGu, gxDn, split; };
struct GroupSmallPush { uint64_t sel, cnt, off, tok, exp, pos, actExp, ind; uint32_t T, K, E, gxGu, gxDn; };
struct GemmPush { uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles; uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0; };
struct LogprobPush { uint64_t logits, out; uint32_t n, target, slot; };
struct MtpArgmaxP1Push { uint64_t logits, wgVal, wgSum, wgIdx; uint32_t N, stride; };
struct MtpArgmaxP2Push { uint64_t wgVal, wgSum, wgIdx, outPair; uint32_t numWg; };

// Qwen4-specific push structs
struct HcReplicatePush { uint64_t src, dst; uint32_t H, pad_; };
struct HcNormPush { uint64_t x, w, y, a8Out; uint32_t H, hc, a8Stride; float eps; };
struct HcSiluPush { uint64_t in, lo, inject; uint32_t lr, hc, inStride; };
struct HcSiluQuantPush { uint64_t in, inject, a8Out; uint32_t T, hc, inStride, a8Stride; };
struct HcInjectPush { uint64_t w, a8, scaleOut, out; uint32_t K, T, a8Stride; float invHc; };
struct HcUpMixGemmPush { uint64_t w, a8, scaleOut, wu, xn, out; uint32_t H, T; };
struct HcUpMixDecPush { uint64_t w, a8, scaleOut, xn, out; uint32_t H, pad_; };
struct HcMixPush { uint64_t xn, gate, out; uint32_t H, hc; };
struct HcCombinePush {
  uint64_t res, yd, ys, wts, pos, inject, nextNormW, nextXn, a8Out;
  uint32_t H, K, a8Stride;
  float eps;
  uint64_t nextInjW = 0, nextInjScale = 0, nextInjOut = 0;
};
struct PleGatePush { uint64_t key, res, val, normK, normQ, normC, gated, normOut; uint32_t H, hc; float eps; };
struct PleConvPush { uint64_t norm, gated, res, w, ring, ringOut; uint32_t C, T; };
struct Q4MtpPrepPush { uint64_t emb, hid, enorm, hnorm, out; uint32_t H, hc; float eps; };
struct QsaPrepPush { uint64_t qk, qNorm, iqr, rawK; uint32_t pos0, rot, qkStride; float eps, theta; uint64_t ropePosBuf = 0; int32_t ropeOffset = 0; uint32_t ropeBufBase = 0; };
struct QsaPoolPush { uint64_t rawK, kNorm, pooledK; uint32_t firstPool, rot; float eps, theta; uint64_t ropePosBuf = 0; int32_t ropeOffset = 0; uint32_t ropeBufBase = 0; };
struct QsaScorePush { uint64_t iqr, pooledK, scores; uint32_t pos0, scoreStride; };
struct QsaScoreTilePush { uint64_t iqr, pooledK, scores; uint32_t pos0, scoreStride, tokens, pools; };
struct QsaScoreWmmaPush { uint64_t iqr, pooledK, scores; uint32_t pos0, scoreStride, bt, maxRealPools; };
struct QsaTopkPush { uint64_t scores, selPools; uint32_t pos0, scoreStride, topK; };
struct QsaUnionPush { uint64_t selPools, unionBuf, unionCnt; uint32_t pos0, bt, topK, maxUnion; };
struct QsaFaPush { uint64_t qh, kcache, vcache, unionBuf, unionCnt, gate, out; uint32_t nh, nkv, pos0, capacity, bt, gateStride, maxUnion; };
struct QsaAttnBPush { uint64_t q, kcache, vcache, unionBuf, unionCnt, part; uint32_t nh, nkv, pos0, capacity, chunks, pad_; };
struct QsaMergePush { uint64_t part, gate, out, unionCnt; uint32_t chunks, gateStride, nh, pad_; };
struct QsaAttnPush { uint64_t q, kcache, vcache, selPools, partOrOut, gate; uint32_t nh, nkv, pos0, capacity, chunks, topK, gateStride;  uint64_t kscale = 0, vscale = 0; };

constexpr uint32_t Rec256 = 768;  // 512 header + 256 codes (compact HC low-rank A8)
constexpr uint32_t Rec4k = 4608;
constexpr uint32_t Rec8k = 8704; // 512 header + 8192 codes
constexpr uint32_t Exl3Rec2k = 2304;  // 16 header + 2048 codes (half of Rec4k: fits gate+up in rece!)
constexpr uint32_t Exl3Rec512 = 768;  // 16 header + 512 codes (compact prefill SwiGLU down record)
constexpr uint32_t A8Slots = 18;      // holds 2*E + 1 slots (gate + up + shared_gate)
static inline uint64_t pad64(uint64_t b) { return (b + 63) & ~uint64_t(63); }
constexpr uint32_t AttnChunk = 128;
constexpr uint32_t AttnGroup = 32; // tokens per batched split-K attention dispatch (prefill)
constexpr uint32_t QsaBatch = 128; // baseline score buffer capacity at max context
constexpr uint32_t QsaMaxBatch = 512; // dynamic prefill sub-batch cap (up to 32 x 16-tok tiles)
constexpr uint32_t QsaMaxUnion = 8192; // worst-case 16 * 512 union pools per 16-tok tile
constexpr uint32_t QsaTopPools = 512;
constexpr uint32_t QsaDenseLimit = 2051; // 512 * 4 + 3
constexpr uint64_t WuBytes = 12288ull * 2048;

std::string T4(uint32_t i) { return "text.layers." + std::to_string(i) + "."; }

bool exl3_moe_res() {
  static const bool v = []() {
    const char *e = std::getenv("EXL3_MOE_RES");
    return e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y');
  }();
  return v;
}

std::filesystem::path find_engram_file(const std::filesystem::path &modelPath) {
  std::vector<std::filesystem::path> dirs;
  if (std::filesystem::is_directory(modelPath)) {
    dirs.push_back(modelPath);
    dirs.push_back(modelPath.parent_path() / "qwen4");
  }
  dirs.push_back(modelPath.parent_path());
  static const char *cands[] = {
      "Qwen4-35B-A3B-engram-Q8_0.gguf_file",
      "Qwen4-35B-A3B-engram-Q5_1.gguf_file",
      "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
      "Qwen4-35B-A3B-engram-BF16.gguf_file",
      "engram-Q8_0.gguf_file",
      "engram-Q5_1.gguf_file",
      "engram-IQ4_NL.gguf_file",
  };
  for (const auto &dir : dirs) {
    for (const char *c : cands) {
      auto p = dir / c;
      if (std::filesystem::exists(p)) return p;
    }
  }
  return {};
}

} // namespace

void Model::qwen4_init(const std::filesystem::path &spv) {
  if (std::getenv("ENGINE_TIMING")) // --timing where there is no command line for it (server mode)
    opt_.timing = true;
  if (opt_.specK > max_verify() - 1u)
    std::fprintf(stderr, "qwen4: --spec-k %u runs at depth %u (ENGINE_MAX_VERIFY=%u allows it)\n", opt_.specK,
                 max_verify() - 1u, std::min(MaxVerify, opt_.specK + 1u));
  const auto &c = ck_.config();
  if (c.hidden != 2048 || c.hcCount != 4 || c.hcLowrank != 256 || c.headDim != 256 ||
      c.linKeyDim != 128 || c.linValueDim != 128 || c.experts != 256 || c.topK + 1 > A8Slots)
    throw sq::Error("Qwen4 model geometry differs from kernels' assumptions");

  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };

  // Pipelines built from cooperative-matrix/WMMA shaders (RDNA3 only).
  const bool hasCoop = gpu_.info().cooperativeMatrix;
  // ENGINE_KV8=1: the attention cache in 8 bits (kv8.glsl), with the kernels this card runs
  // (the pipelined sparse attention, the exact per-token prefill); before any pipeline is made.
  {
    bool pf = gpu_.info().amdProprietary;
    if (const char *e = std::getenv("ENGINE_QSA_ATTN_PF"); e && e[0]) pf = e[0] != '0';
    const char *e = std::getenv("ENGINE_KV8");
    kv8_ = e && e[0] == '1' && !hasCoop && pf;
    if (e && e[0] == '1' && !kv8_)
      std::fprintf(stderr, "qwen4: ENGINE_KV8 needs the pipelined sparse attention and no cooperative matrices; off\n");
    gpu_.set_kv8(kv8_);
    if (kv8_) kvElemBytes_ = 256;
    // ENGINE_KV4V=1: the values in 4 bits (kv8.glsl KVV4), with KV8 only. Opt-in while measured.
    const char *v4e = std::getenv("ENGINE_KV4V");
    kv4v_ = kv8_ && v4e && v4e[0] == '1' && c.kvHeads % 2 == 0;
    if (v4e && v4e[0] == '1' && !kv4v_)
      std::fprintf(stderr, "qwen4: ENGINE_KV4V needs ENGINE_KV8=1 and an even number of KV heads; off\n");
    gpu_.set_v4(kv4v_);
  }
  // Discrete GPU: the prefill scratch scales with the chunk (2.5 GiB at 4,096
  // tokens, past the 2 GiB a buffer may have on AMD's Windows driver), and
  // VRAM it takes is VRAM the routed experts do not get.
  if (!hasCoop && gpu_.info().discrete && !opt_.chunkSet)
    opt_.chunk = std::min<uint32_t>(opt_.chunk, 2048u);

  // Quantization pipelines: K = 256 (H128 C=2), 512, 2048, 4096, 8192
  pipe_["quant_256"] = mk("quant", sizeof(QuantPush), {32u, 0u, 0u, 128u, 2u});
  pipe_["quant_h_256"] = mk("quant", sizeof(QuantPush), {32u, 0u, 1u, 128u, 2u});
  for (uint32_t k : {512u, 2048u, 4096u, 8192u}) {
    pipe_["quant_" + std::to_string(k)] = mk("quant", sizeof(QuantPush), {k / 16, 0u, 0u, 512u, 4u});
    pipe_["quant_h_" + std::to_string(k)] = mk("quant", sizeof(QuantPush), {k / 16, 0u, 1u, 512u, 4u});
  }
  pipe_["quant_swiglu_512"] = mk("quant", sizeof(QuantPush), {512u / 16, 1u, 0u, 512u, 4u});
  pipe_["quant_swiglu_h_512"] = mk("quant", sizeof(QuantPush), {512u / 16, 1u, 1u, 512u, 4u});
  pipe_["h512_rot"] = mk("h512_rot", sizeof(H512Push), {c.hidden / 16, 0u});
  pipe_["h512_rot_h"] = mk("h512_rot", sizeof(H512Push), {c.hidden / 16, 1u});
  pipe_["h512_rot_hh"] = mk("h512_rot", sizeof(H512Push), {c.hidden / 16, 1u, 512u, 1u});
  pipe_["quant_moe_h_2048"] = mk("quant_moe_h512", sizeof(QuantMoePush), {c.hidden / 16, 1u, 512u});

  // The small-batch kernels with their independent loads issued first (same
  // bits): on for AMD's own driver. ENGINE_SMALL_PF: 0 off, 1 the mat-vec only,
  // 2 the up-mix only, 3 both.
  uint32_t smallPf = gpu_.info().amdProprietary ? 3u : 0u;
  if (const char *e = std::getenv("ENGINE_SMALL_PF"); e && e[0]) smallPf = uint32_t(std::atoi(e));
  // Two passes' weights in flight in the 8- and 6-bit projections, batched and
  // single-token (ENGINE_GEMV_AHEAD=0: one).
  const char *ga = std::getenv("ENGINE_GEMV_AHEAD");
  const uint32_t gemvAhead = ((smallPf & 1u) && !(ga && ga[0] == '0')) ? 1u : 0u;
  // Decode & verify linear/MoE GEMVs
  pipe_["gemv_i8"] = mk("gemv_i8", sizeof(GemvI8Push), {32u, gemvAhead});
  pipe_["gemv_i8_16"] = mk("gemv_i8", sizeof(GemvI8Push), {16u, gemvAhead});
  const char *g2 = std::getenv("ENGINE_GEMV_2ROW"); // ENGINE_GEMV_2ROW=0: one row a subgroup and no LDS codes, always
  const bool gemv2Row = (smallPf & 1u) && !(g2 && g2[0] == '0');
  for (uint32_t bt = 2; bt <= std::max(5u, max_verify()); ++bt) {
    // _pf: two passes' weights in flight (AHEAD); the plain loop (_wide) for
    // 8-bit projections of more than 4,096 rows, where it is faster.
    pipe_["gemv_i8_b" + std::to_string(bt)] = mk((smallPf & 1u) ? "gemv_i8_b_pf" : "gemv_i8_b", sizeof(GemvI8BPush), {bt, gemvAhead});
    pipe_["gemv_i8_b" + std::to_string(bt) + "_wide"] = mk((smallPf & 1u) ? "gemv_i8_b_pf" : "gemv_i8_b", sizeof(GemvI8BPush), {bt, 0u});
    if (gemv2Row) // codes in LDS, 8 rows a group: 8-bit, > 4,096 rows, K = 2,048 (gemv_i8_b_lds.comp)
      pipe_["gemv_i8_b" + std::to_string(bt) + "_lds"] = mk("gemv_i8_b_lds", sizeof(GemvI8BPush), {bt, gemvAhead, 128u});
    pipe_["gemv_i8_bt" + std::to_string(bt)] = mk("gemv_i8_b_tile", sizeof(GemvI8BPush), {bt});
    pipe_["gemv_i6_b" + std::to_string(bt)] = mk("gemv_i6_b_pf", sizeof(GemvI8BPush), {bt, gemvAhead});
    if (gemv2Row && bt >= 3u) // two rows a subgroup: 6-bit, > 4,096 rows, 3+ tokens (gemv_i6_b2.comp)
      pipe_["gemv_i6_b" + std::to_string(bt) + "_2r"] = mk("gemv_i6_b2", sizeof(GemvI8BPush), {bt});
    if (bt == 2) {
      pipe_["gemv_i6"] = mk("gemv_i6", sizeof(GemvI8Push), {32u, gemvAhead});
      pipe_["i6_unpack"] = mk("i6_unpack", 24);
    }
    pipe_["gemv_bf16_b" + std::to_string(bt)] = mk("gemv_bf16_b", sizeof(Bf16BatchedPush), {bt, 0u});
    if (hasCoop) {
      pipe_["attn_dec_b" + std::to_string(bt)] = mk("attn_dec_b", sizeof(AttnPush), {bt});
      pipe_["q4_qsa_attn_b" + std::to_string(bt)] = mk("qwen4_qsa_attn_b", sizeof(QsaAttnBPush), {bt});
    }
  }
  for (uint32_t bt = 1; bt <= std::max(5u, max_verify()); ++bt) {
    // 2-5 tokens on AMD's own driver: one weight row a lane (qwen4_hc_up_mix_dec_r,
    // same bits; 5 tokens 34.0 -> 23.8 us with 3 outliers a token, bench_hc).
    // ENGINE_HC_ROWLANE=0 keeps 16 lanes a row.
    const char *hr = std::getenv("ENGINE_HC_ROWLANE");
    const bool rowLane = gpu_.info().amdProprietary && bt >= 2u && !(hr && hr[0] == '0');
    if (rowLane) hcRowLane_ |= 1u << bt;
    pipe_["q4_hc_up_mix_dec" + std::to_string(bt)] = mk(rowLane ? "qwen4_hc_up_mix_dec_r" : (smallPf & 2u) ? "qwen4_hc_up_mix_dec_pf" : "qwen4_hc_up_mix_dec", sizeof(HcUpMixDecPush), {bt, 1u, Rec256});
  }
  pipe_["gemv_bf16"] = mk("gemv_bf16", sizeof(Bf16Push));
  if (hasCoop) {
    pipe_["gemm_bf16"] = mk("gemm_bf16", sizeof(Bf16BPush));
    pipe_["gemm_bf16_h"] = mk("gemm_bf16", sizeof(Bf16BPush), {0u, 1u});
  } else {
    // RDNA2: Wave32 FP32-FMA 64x64 tile, same push constants and grid.
    pipe_["gemm_bf16"] = mk("gemm_bf16_rdna2", sizeof(Bf16BPush), {0u, 0u});
    pipe_["gemm_bf16_h"] = mk("gemm_bf16_rdna2", sizeof(Bf16BPush), {0u, 1u});
  }
  for (uint32_t lanes : {16u, 32u})
    pipe_["shi4_" + std::to_string(lanes)] = mk("gemv_shi4", sizeof(GemvShi4Push), {lanes});
  pipe_["shi4b_32"] = mk("gemv_shi4_b", sizeof(GemvShi4BPush), {32u, 5u, 0u});
  pipe_["shi4b_16"] = mk("gemv_shi4_b", sizeof(GemvShi4BPush), {16u, 5u, 0u});
  pipe_["sq4_32"] = mk("gemv_sq", sizeof(GemvSqPush), {4u, 32u, 0u});
  pipe_["sq6_32"] = mk("gemv_sq", sizeof(GemvSqPush), {6u, 32u, 0u});
  pipe_["sqb6_32"] = mk("gemv_sq_b", sizeof(GemvSqBPush), {6u, 32u, 5u});

  if (ck_.is_exl3()) {
    // EXL3 quantizers (K=2048 -> 16 waves = 512 threads; K=512 -> 4 waves = 128 threads)
    pipe_["exl3_q2048_r0"] = mk("exl3_quant", sizeof(Exl3QuantPush), {512u, 0u, 0u, 0u});
    pipe_["exl3_q2048_r1"] = mk("exl3_quant", sizeof(Exl3QuantPush), {512u, 0u, 0u, 1u});
    pipe_["exl3_q2048_h_r0"] = mk("exl3_quant", sizeof(Exl3QuantPush), {512u, 0u, 1u, 0u});
    pipe_["exl3_q512_sw_r0"] = mk("exl3_quant", sizeof(Exl3QuantPush), {128u, 1u, 0u, 0u});
    pipe_["exl3_q512_sw_r1"] = mk("exl3_quant", sizeof(Exl3QuantPush), {128u, 1u, 0u, 1u});
    pipe_["exl3_q512_sw_h_r0"] = mk("exl3_quant", sizeof(Exl3QuantPush), {128u, 1u, 1u, 0u});
    pipe_["exl3_qgu_s_r0"] = mk("exl3_quant_gu", sizeof(Exl3QuantGuPush), {0u, 0u, 0u});
    pipe_["exl3_qgu_s_r1"] = mk("exl3_quant_gu", sizeof(Exl3QuantGuPush), {0u, 0u, 1u});
    pipe_["exl3_qgu_t_h_r0"] = mk("exl3_quant_gu", sizeof(Exl3QuantGuPush), {1u, 1u, 0u});
    // ENGINE_DIRECT3 bits: 1 the experts of a verify step, 2 the output head, 4 the
    // single-token kernel. A lane loads both words its codes span, no shuffles.
    const char *d3 = std::getenv("ENGINE_DIRECT3");
    const uint32_t direct = (d3 && d3[0]) ? uint32_t(std::atoi(d3)) : gpu_.info().amdProprietary ? 3u : 0u;
    // The head's step counter made wave-uniform (UNI_KT; same bits; 5 tokens 4.00 -> 3.63 ms
    // in bench_head). ENGINE_HEAD_UNI=0 off.
    const char *hu = std::getenv("ENGINE_HEAD_UNI");
    const uint32_t headUni = (gpu_.info().amdProprietary && !(hu && hu[0] == '0')) ? 1u : 0u;
    for (uint32_t b : {3u, 4u, 5u}) {
      std::string sb = std::to_string(b);
      pipe_["exl3_gemv_" + sb + "_r0"] = mk("exl3_gemv", sizeof(Exl3GemvPush), {b, 0u, 0u, 1u, (direct >> 2) & 1u});
      pipe_["exl3_gemv_" + sb + "_r1"] = mk("exl3_gemv", sizeof(Exl3GemvPush), {b, 1u, 0u, 1u, (direct >> 2) & 1u});
      for (uint32_t ft = 2; ft <= std::max(5u, max_verify()); ++ft) {
        std::string sft = std::to_string(ft);
        // N_WAVES 2 for T = 2..4; at T = 5, 4 capped the registers on other cards, but on
        // AMD's own driver 2 is faster (the head for 5 tokens 4.34 -> 3.95 ms, bench_head;
        // the K split differs, so the logits round differently). ENGINE_HEAD_WAVES5=2/4.
        static const char *hw5 = std::getenv("ENGINE_HEAD_WAVES5");
        const uint32_t nw5 = (hw5 && hw5[0]) ? uint32_t(std::atoi(hw5)) : gpu_.info().amdProprietary ? 2u : 4u;
        uint32_t nwB = (ft >= 5u) ? nw5 : 2u;
        pipe_["exl3_gemv_bt" + sft + "_" + sb + "_r1"] =
            mk("exl3_gemv_b", sizeof(Exl3GemvBPush), {b, ft, 1u, 1u, nwB, (direct >> 1) & 1u, headUni});
      }
    }
    for (uint32_t b : {3u, 4u}) {
      std::string sb = std::to_string(b);
      // AMD's own driver: an expert is decoded once for up to ENGINE_MOE_PASS
      // tokens (2..5; 0 for the portable kernel, once for every two).
      const char *mp = std::getenv("ENGINE_MOE_PASS");
      const uint32_t moePass = (mp && mp[0]) ? uint32_t(std::atoi(mp)) : gpu_.info().amdProprietary ? 5u : 0u;
      pipe_["exl3_gemv_b2_" + sb + "_r0"] =
          mk("exl3_gemv_b", sizeof(Exl3GemvBPush), {b, 2u, 0u, 0u, 1u, direct & 1u});
      if (moePass >= 2u) {
        for (uint32_t u = 0; u < 2; ++u) // 1: with the experts' column sums
          pipe_["exl3_moe_" + sb + (u ? "_u" : "_s")] = mk("exl3_gemv_moe_pf", sizeof(Exl3MoePush), {b, std::min(moePass, 5u), u});
        pipe_["exl3_colsum_" + sb] = mk("exl3_colsum", sizeof(Exl3ColSumPush), {b});
        // Prefill's experts of 1-5 tokens through this kernel (half outputs) instead of
        // 64-token GEMM tiles, which cost a whole decode however few tokens they hold
        // (group_s lists them): reading +0.7% at 6K, +1.2% at 27K, same texts, the 65K text's
        // perplexity unchanged. ENGINE_MOE_SMALL=0 off.
        const char *ms = std::getenv("ENGINE_MOE_SMALL");
        if (gpu_.info().amdProprietary && !hasCoop && !(ms && ms[0] == '0')) {
          pipe_["exl3_moe_" + sb + "_sh"] = mk("exl3_gemv_moe_pf", sizeof(Exl3MoePush), {b, 5u, 0u, 1u});
          pipe_["group_s"] = mk("group_s", sizeof(GroupSPush), {5u});
        }
      }
      pipe_["exl3_gemv_b2_" + sb + "_r1"] = mk("exl3_gemv_b", sizeof(Exl3GemvBPush), {b, 2u, 1u, 0u, 2u});
      if (hasCoop) {
        pipe_["exl3_gemm_" + sb + "_64_h"] = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, 64u, 1u});
        pipe_["exl3_gemm_" + sb + "_128_h"] = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, 128u, 1u});
      } else {
        pipe_["exl3_gemm_" + sb + "_64_h"] = mk("exl3_gemm_rdna2", sizeof(Exl3GemmPush), {b, 64u, 1u});
      }
    }
  }

  // Prefill GEMMs (4K stride and 8K stride for HC down_inject)
  pipe_["outlier_union_256"] = mk("outlier_union", 24, {Rec256});
  pipe_["outlier_union"] = mk("outlier_union", 24, {Rec4k});
  pipe_["outlier_union_8k"] = mk("outlier_union", 24, {Rec8k});
  pipe_["outlier_gather"] = mk("outlier_gather", 40);
  if (hasCoop) {
    pipe_["gemm_i8_128"] = mk("gemm_i8", sizeof(GemmPush), {2u, 0u, Rec4k});
    pipe_["gemm_i8_128_h"] = mk("gemm_i8", sizeof(GemmPush), {2u, 1u, Rec4k});
    pipe_["gemm_i8_128_8k"] = mk("gemm_i8", sizeof(GemmPush), {2u, 0u, Rec8k});
    pipe_["gemm8_32"] = mk("gemm", sizeof(GemmPush), {8u, 32u, 0u, Rec4k});
    pipe_["gemm8_32_h"] = mk("gemm", sizeof(GemmPush), {8u, 32u, 1u, Rec4k});
    pipe_["gemm8_32_8k"] = mk("gemm", sizeof(GemmPush), {8u, 32u, 0u, Rec8k});
    pipe_["gemm14_16"] = mk("gemm", sizeof(GemmPush), {14u, 16u, 0u, Rec4k});
    pipe_["gemm14_32"] = mk("gemm", sizeof(GemmPush), {14u, 32u, 0u, Rec4k});
    pipe_["gemm14_32_h"] = mk("gemm", sizeof(GemmPush), {14u, 32u, 1u, Rec4k});
    pipe_["gemm128_14"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 0u});
    pipe_["gemm128_h_14"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 1u});
  } else {
    // RDNA2: one Wave32 dp4a kernel (TN = 128, TM = 64) serves both the 128-wide
    // and the 32-row-format call sites; SW only affects L2 tile locality.
    // Tile order: groups of 2 columns of workgroups on AMD's own driver (the
    // 2,048-row shapes run 10% faster than with 4, the larger ones the same).
    const uint32_t sw = gpu_.info().amdProprietary ? 2u : 4u;
    pipe_["gemm_i8_128"] = mk("gemm_i8_rdna2", sizeof(GemmPush), {sw, 0u, Rec4k});
    pipe_["gemm_i8_128_h"] = mk("gemm_i8_rdna2", sizeof(GemmPush), {sw, 1u, Rec4k});
    pipe_["gemm_i8_128_8k"] = mk("gemm_i8_rdna2", sizeof(GemmPush), {sw, 0u, Rec8k});
    pipe_["gemm8_32"] = mk("gemm_i8_rdna2", sizeof(GemmPush), {sw, 0u, Rec4k});
    pipe_["gemm8_32_h"] = mk("gemm_i8_rdna2", sizeof(GemmPush), {sw, 1u, Rec4k});
    pipe_["gemm8_32_8k"] = mk("gemm_i8_rdna2", sizeof(GemmPush), {sw, 0u, Rec8k});
  }

  // GDN (Qwen4: tiled kh = h % 16, sigmoid gate)
  pipe_["gdn_conv"] = mk("gdn_conv", sizeof(ConvPush));
  pipe_["gdn_conv_b"] = mk("gdn_conv_b", sizeof(ConvBPush), {0u, 0u});
  pipe_["gdn_conv_b_h"] = mk("gdn_conv_b", sizeof(ConvBPush), {1u, 1u});
  { // the pipelined recurrence (same sums): on for AMD's own driver, ENGINE_GDN_REC_PF=0/1
    bool recPf = gpu_.info().amdProprietary;
    if (const char *e = std::getenv("ENGINE_GDN_REC_PF"); e && e[0]) recPf = e[0] != '0';
    // The delta-net state in thread order (TORDER in gdn_rec and gdn_rec_s_pf, which then
    // are its only readers and writers here): coalesced loads; same values. A writing
    // round's recurrence 2.24 -> 1.93 ms at 27K. ENGINE_GDN_TORDER=0: row-major.
    const char *gto = std::getenv("ENGINE_GDN_TORDER");
    gdnTorder_ = recPf && !hasCoop && gpu_.info().amdProprietary && !(gto && gto[0] == '0');
    pipe_["gdn_rec_q4"] = mk("gdn_rec", sizeof(RecPush), {1u, gdnTorder_ ? 1u : 0u});
    // The pipelined kernel with a head's columns over gdnSplit_ workgroups (same bits;
    // 5 tokens 70.4 -> 58.9 us, 64 tokens 340 -> 281 in bench_gdn), the norm then in
    // gdn_norm_gate. ENGINE_GDN_SPLIT=1: one workgroup a head.
    const char *gsp = std::getenv("ENGINE_GDN_SPLIT");
    gdnSplit_ = (recPf && gpu_.info().amdProprietary) ? 2u : 1u;
    if (recPf && gsp && gsp[0]) gdnSplit_ = std::max(1u, std::min(4u, uint32_t(std::atoi(gsp))));
    pipe_["gdn_rec_s_q4"] = mk(recPf ? "gdn_rec_s_pf" : "gdn_rec_s", sizeof(RecSPush), {1u, gdnSplit_, 512u / gdnSplit_, gdnTorder_ ? 1u : 0u});
    if (gdnSplit_ > 1u) pipe_["gdn_norm_gate"] = mk("gdn_norm_gate", sizeof(GdnNormPush), {1u});
  }
  if (hasCoop)
    pipe_["gdn_rec_b_q4"] = mk("gdn_rec_b", sizeof(RecBPush), {1u, 1u, 1u, 1u});

  // Dense Attention + QSA Lightning Indexer
  pipe_["attn_prep"] = mk("attn_prep", sizeof(PrepPush));
  pipe_["attn_dec"] = mk("attn_dec", sizeof(AttnPush));
  pipe_["attn_merge"] = mk("attn_merge", sizeof(MergePush));
  if (hasCoop) {
    pipe_["attn_fa"] = mk("attn_fa", sizeof(FaPush), {0u, 0u});
    pipe_["attn_fa_h"] = mk("attn_fa", sizeof(FaPush), {1u, 0u});
    pipe_["attn_fa_s"] = mk("attn_fa", sizeof(FaPush), {1u, 1u});
  } else {
    // RDNA2 dense prefill attention: Wave32 FP32-FMA FlashAttention (no WMMA).
    pipe_["attn_fa_h"] = mk("attn_fa_rdna2", sizeof(FaPush), {1u, 0u});
    pipe_["attn_fa_s"] = mk("attn_fa_rdna2", sizeof(FaPush), {1u, 1u});
  }
  pipe_["attn_fa_merge_h"] = mk("attn_fa_merge", 40, {1u});
  pipe_["q4_qsa_prep"] = mk("qwen4_qsa_prep", sizeof(QsaPrepPush));
  pipe_["q4_qsa_pool"] = mk("qwen4_qsa_pool", sizeof(QsaPoolPush));
  pipe_["q4_qsa_score"] = mk("qwen4_qsa_score", sizeof(QsaScorePush));
  // The tiled prefill scorer's products as v_dot2_f32_f16 (DOT2): on for AMD's driver,
  // ENGINE_QSA_TILE_DOT2=0 off.
  const char *td2 = std::getenv("ENGINE_QSA_TILE_DOT2");
  pipe_["q4_qsa_score_tile"] = mk("qwen4_qsa_score_tile", sizeof(QsaScoreTilePush),
                                  {(gpu_.info().amdProprietary && !(td2 && td2[0] == '0')) ? 1u : 0u});
  // Decode and verify (up to 5 tokens): a pool's key once for all tokens, 8 pools a
  // wave (same scores to the bit). ENGINE_QSA_SCORE_DEC=0: a pool a workgroup and token.
  if (const char *e = std::getenv("ENGINE_QSA_SCORE_DEC"); !(e && e[0] == '0') && max_verify() <= 5u)
    pipe_["q4_qsa_score_dec"] = mk("qwen4_qsa_score_dec", sizeof(QsaScoreTilePush), {5u, 8u});
  if (max_verify() <= 5u) // a pool a lane (other rounding; on for AMD's driver, see the dispatch)
    pipe_["q4_qsa_score_lane"] = mk("qwen4_qsa_score_lane", sizeof(QsaScoreTilePush), {5u});
  if (hasCoop)
    pipe_["q4_qsa_score_wmma"] = mk("qwen4_qsa_score_wmma", sizeof(QsaScoreWmmaPush));
  pipe_["q4_qsa_topk"] = mk("qwen4_qsa_topk", sizeof(QsaTopkPush));
  pipe_["q4_qsa_union"] = mk("qwen4_qsa_union", sizeof(QsaUnionPush));
  if (hasCoop)
    pipe_["q4_qsa_fa_h"] = mk("qwen4_qsa_fa", sizeof(QsaFaPush), {1u});
  else
    pipe_["q4_qsa_fa_h"] = mk("qwen4_qsa_fa_rdna2", sizeof(QsaFaPush), {1u});
  pipe_["q4_qsa_merge"] = mk("qwen4_qsa_merge", sizeof(QsaMergePush));
  // The pipelined sparse-attention kernel (same sums, next pool prefetched): on
  // for AMD's own driver, ENGINE_QSA_ATTN_PF=0/1 overrides.
  bool qsaPf = gpu_.info().amdProprietary;
  if (const char *e = std::getenv("ENGINE_QSA_ATTN_PF"); e && e[0]) qsaPf = e[0] != '0';
  const char *qsaAttnSpv = qsaPf ? "qwen4_qsa_attn_pf" : "qwen4_qsa_attn";
  const char *qb = std::getenv("ENGINE_QSA_BATCH_SOFTMAX");
  // 1: one softmax rescale a pool; 2: that, with a pool's four scores summed over
  // 8 lanes each (qwen4_qsa_attn_pf.comp). Only the pipelined kernel has them.
  const uint32_t qsaBatch = (qsaPf && qb && (qb[0] == '1' || qb[0] == '2')) ? uint32_t(qb[0] - '0') : 0u;
  // With mode 2: two pools a barrier (PAIR, same bits; 8-bit cache 17.2 -> 16.3 ms in
  // bench_qsa). ENGINE_QSA_PAIR=0 keeps one.
  const char *qpr = std::getenv("ENGINE_QSA_PAIR");
  const uint32_t qsaPair = (qsaBatch == 2u && gpu_.info().amdProprietary && !(qpr && qpr[0] == '0')) ? 1u : 0u;
  // With mode 2: the queries as halves and the key products by v_dot2_f32_f16 (DOT2Q;
  // 8-bit cache 16.5 -> 15.6 ms in bench_qsa). ENGINE_QSA_DOT2Q=0 off.
  const char *qd2 = std::getenv("ENGINE_QSA_DOT2Q");
  const uint32_t qsaDot2q = (qsaBatch == 2u && gpu_.info().amdProprietary && !(qd2 && qd2[0] == '0')) ? 1u : 0u;
  // With mode 2 and the 8-bit cache, while reading: keys kept in 8 bits and queries rounded
  // to 8, the key products by v_dot4 (INT8Q): attention of a 27K read 8.04 -> 7.83 s (683/689
  // -> 693 tok/s), the 65K text 1.3995 against 1.4002 (-0.0003 +/- 0.0005 nats a token).
  // ENGINE_QSA_INT8Q=0 off.
  const char *qi8 = std::getenv("ENGINE_QSA_INT8Q");
  const uint32_t qsaInt8q = (qsaBatch == 2u && gpu_.info().amdProprietary && !(qi8 && qi8[0] == '0')) ? 1u : 0u;
  // (reading only: in the writing step's split kernel it was slower, 2.72 -> 2.78 ms a round at 27K)
  pipe_["q4_qsa_attn_dec"] = mk(qsaAttnSpv, sizeof(QsaAttnPush), {1u, 0u, qsaBatch, qsaPair, qsaDot2q, 0u});
  // One workgroup per (KV head, token): the exact sparse attention the decode
  // path uses, for prefill batches. See qsaExactPrefill_.
  pipe_["q4_qsa_attn_pre_h"] = mk(qsaAttnSpv, sizeof(QsaAttnPush), {0u, 1u, qsaBatch, qsaPair, qsaDot2q, qsaInt8q});
  {
    // The grouped sparse prefill (qwen4_qsa_union + qwen4_qsa_fa_rdna2) gives
    // wrong and run-to-run different results on the Radeon Pro 5500M with AMD's
    // Windows driver: against token-by-token prefill, KL 1.3 at 2,300 tokens.
    // The per-token kernel is exact there; it is the default on Windows
    // (ENGINE_QSA_PREFILL=grouped or =exact overrides).
#ifdef _WIN32
    qsaExactPrefill_ = !hasCoop;
#endif
    if (const char *qp = std::getenv("ENGINE_QSA_PREFILL"); qp && qp[0])
      qsaExactPrefill_ = std::strcmp(qp, "exact") == 0;
    if (kv8_) qsaExactPrefill_ = true; // the grouped kernels read the FP16 cache
  }
  pipe_["q4_qsa_attn_pf"] = mk(qsaAttnSpv, sizeof(QsaAttnPush), {0u, 0u, qsaBatch, qsaPair, qsaDot2q, qsaInt8q});
  pipe_["q4_qsa_attn_pf_h"] = mk(qsaAttnSpv, sizeof(QsaAttnPush), {0u, 1u, qsaBatch, qsaPair, qsaDot2q, qsaInt8q});

  // HC + PLE + MTP + MoE routing
  pipe_["q4_hc_replicate"] = mk("qwen4_hc_replicate", sizeof(HcReplicatePush));
  pipe_["q4_hc_norm"] = mk("qwen4_hc_norm", sizeof(HcNormPush), {0u});
  pipe_["q4_hc_norm_x16"] = mk("qwen4_hc_norm", sizeof(HcNormPush), {1u});
  pipe_["q4_hc_silu"] = mk("qwen4_hc_silu", sizeof(HcSiluPush));
  pipe_["q4_hc_silu_quant"] = mk("qwen4_hc_silu_quant", sizeof(HcSiluQuantPush));
  pipe_["q4_hc_inject"] = mk("qwen4_hc_inject", sizeof(HcInjectPush));
  if (hasCoop) {
    pipe_["q4_hc_up_mix_gemm"] = mk("qwen4_hc_up_mix_gemm", sizeof(HcUpMixGemmPush), {1u, Rec256, 16u, 0u});
    pipe_["q4_hc_up_mix_gemm_h"] = mk("qwen4_hc_up_mix_gemm", sizeof(HcUpMixGemmPush), {1u, Rec256, 16u, 1u});
  } else {
    // The outliers staged in LDS (SPARSE_LDS; same bits; 2 outliers a token 2.03 -> 1.84 ms a
    // 2,048-token chunk in bench_hcgemm). AMD's driver; ENGINE_HC_SPARSE_LDS=0 off.
    const char *hsl = std::getenv("ENGINE_HC_SPARSE_LDS");
    const uint32_t hcSl = (gpu_.info().amdProprietary && !(hsl && hsl[0] == '0')) ? 1u : 0u;
    pipe_["q4_hc_up_mix_gemm"] = mk("qwen4_hc_up_mix_gemm_rdna2", sizeof(HcUpMixGemmPush), {1u, Rec256, 16u, 0u, hcSl});
    pipe_["q4_hc_up_mix_gemm_h"] = mk("qwen4_hc_up_mix_gemm_rdna2", sizeof(HcUpMixGemmPush), {1u, Rec256, 16u, 1u, hcSl});
  }
  pipe_["q4_hc_mix"] = mk("qwen4_hc_mix", sizeof(HcMixPush), {0u, 0u});
  pipe_["q4_hc_mix_h"] = mk("qwen4_hc_mix", sizeof(HcMixPush), {1u, 0u});
  pipe_["q4_hc_combine"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {0u, 0u, 0u});
  pipe_["q4_hc_combine_x16"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {0u, 0u, 1u});
  pipe_["q4_hc_combine_h"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {0u, 1u, 0u});
  pipe_["q4_hc_combine_h_x16"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {0u, 1u, 1u});
  pipe_["q4_hc_combine_moe"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {1u, 0u, 0u});
  pipe_["q4_hc_combine_moe_x16"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {1u, 0u, 1u});
  pipe_["q4_hc_combine_moe_h"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {1u, 1u, 0u});
  pipe_["q4_hc_combine_moe_h_x16"] = mk("qwen4_hc_combine", sizeof(HcCombinePush), {1u, 1u, 1u});
  pipe_["q4_ple_gate"] = mk("qwen4_ple_gate", sizeof(PleGatePush));
  pipe_["q4_ple_conv_add"] = mk("qwen4_ple_conv_add", sizeof(PleConvPush));
  pipe_["q4_mtp_prep"] = mk("qwen4_mtp_prep", sizeof(Q4MtpPrepPush));
  pipe_["topk"] = mk("topk", sizeof(TopkPush));
  pipe_["group"] = mk("group", sizeof(GroupPush));
  pipe_["group_small"] = mk("group_small", sizeof(GroupSmallPush));
  pipe_["group_small_pf"] = mk("group_small_pf", sizeof(GroupSmallPfPush));
  if (const char *ce = std::getenv("ENGINE_CPU_EXPERTS"); ce && std::atoi(ce) > 0) {
    pipe_["group_cpu"] = mk("group_cpu", sizeof(GroupCpuPush));
    pipe_["cpu_post"] = mk("cpu_post", sizeof(CpuPostPush));
    pipe_["cpu_flag"] = mk("cpu_flag", sizeof(CpuFlagPush));
    pipe_["cpu_fin"] = mk("cpu_fin", sizeof(CpuFinPush));
    pipe_["cpu_cmp"] = mk("cpu_cmp", sizeof(CpuCmpPush));
  }
  pipe_["logprob"] = mk("logprob", sizeof(LogprobPush));
  pipe_["mtp_argmax_p1"] = mk("mtp_argmax_p1", sizeof(MtpArgmaxP1Push));
  pipe_["mtp_argmax_p2"] = mk("mtp_argmax_p2", sizeof(MtpArgmaxP2Push));

  mtpEnabled_ = (opt_.mtp || opt_.specK > 0) && ck_.has_mtp();

  // Open optional SSD-backed PLE engram table
  if (!c.pleLayers.empty()) {
    std::filesystem::path ep = opt_.engram.empty() ? find_engram_file(modelPath_) : opt_.engram;
    if (!ep.empty() && std::filesystem::exists(ep)) {
      ple::Params pp;
      pp.ngramSize = int32_t(c.pleNgramSize);
      pp.headsPerNgram = int32_t(c.pleHeadsPerNgram);
      pp.multipliers = c.pleMultipliers;
      pp.headVocabSizes = c.pleHeadVocabSizes;
      pp.headOffsets = c.pleHeadOffsets;
      pp.eosToken = c.pleEosTokenId;
      pp.headDim = c.pleHeadDim;
      pleTable_ = std::make_unique<ple::EngramTable>(ep, pp);
      if (opt_.verbose)
        std::fprintf(stderr, "ple: loaded SSD engram %s (type=%u, rows=%llu, %zu B/row)\n",
                     ep.filename().c_str(), pleTable_->ggml_type(),
                     (unsigned long long)pleTable_->rows(), pleTable_->row_bytes());
    } else if (opt_.verbose) {
      std::fprintf(stderr, "ple: warning: no engram file found; PLE injection disabled\n");
    }
  }

  if (hasCoop && !opt_.mmproj.empty())
    vision_ = std::make_unique<VisionModel>(gpu_, opt_.mmproj, spv, opt_.verbose);

  // RDNA2: defer the weight upload until after the working set (scratch, state,
  // pre-committed KV/QSA slabs, spec buffers, batch) has claimed VRAM. Otherwise
  // the 13-14 GiB of weight arenas fill the carve first and everything else is
  // evicted into GTT (verified 3.48x attn.core slowdown + 2 s ring timeouts).
  if (hasCoop)
    qwen4_upload_weights();

  // Decode scratch buffer
  uint64_t at = 0;
  auto region = [&](const char *name, uint64_t bytes) {
    off_[name] = at;
    at += (bytes + 255) & ~uint64_t(255);
  };
  const uint32_t H = c.hidden, F = c.expertFf, HC = c.hcCount, HCD = HC * H;
  const uint32_t maxChunks = (opt_.capacity + AttnChunk - 1) / AttnChunk;
  const uint32_t maxPools = (opt_.capacity + 3u) / 4u;
  region("res", HCD * 4);
  region("xn", HCD * 4);
  region("cur", H * 4);
  region("hc_di", (c.hcLowrank + HC) * 4);
  region("hc_lo", c.hcLowrank * 4);
  region("hc_inj", HC * 4);
  region("hc_gate", HCD * 4);
  region("ple_emb", H * 4);
  region("ple_key", HCD * 4);
  region("ple_val", H * 4);
  region("ple_gated", HCD * 4);
  region("ple_norm", HCD * 4);
  region("a8", std::max<uint64_t>(uint64_t(A8Slots) * Rec4k, uint64_t(4) * Rec8k));
  region("big", 12288 * 4);
  region("conv", 8192 * 4);
  region("ab", 64 * 4);
  region("gated", 4096 * 4);
  region("q", c.heads * 256 * 4);
  region("iqk", 640 * 4);
  region("iqr", 4 * 128 * 2);
  region("qsa_scores", uint64_t(maxPools) * 4);
  region("qsa_sel", uint64_t(QsaTopPools) * 4);
  // Decode only (verify and batches use their own): dense attention up to 2,051
  // positions is 17 chunks of 128, sparse 16 chunks of 32 pools, whatever the
  // capacity. Sized by capacity it was 17 MiB of VRAM at 131,072 positions.
  region("part", uint64_t(c.heads) * std::min<uint32_t>(maxChunks, 32u) * 258 * 4);
  region("attn_o", c.heads * 256 * 4);
  region("tmp", H * 4);
  region("rlog", (c.experts + 1) * 4);
  region("sel", 16 * 4);
  region("wts", 16 * 4);
  region("gu", (c.topK + 1) * 2 * F * 4);
  region("yd", (c.topK + 1) * H * 4);
  region("lp", 32 * 4);
  region("mtp_last_h", HCD * 4);
  region("mtp_chain_h", HCD * 4);
  region("mtp_emb", H * 4);
  region("mtp_cat", uint64_t(HC) * 2 * H * 4);
  scratch_ = gpu_.alloc(at, "qwen4 scratch");

  // Recurrent state (30 GDN layers + 1 PLE 9-token conv ring)
  uint32_t gdnLayers = 0, attnLayers = 0;
  for (bool full : c.fullAttention) (full ? attnLayers : gdnLayers)++;
  gdnLayers_ = gdnLayers;
  mtpKvLayer_ = attnLayers;
  qsaLayers_ = attnLayers + (mtpEnabled_ ? 1u : 0u);
  uint64_t gdnBytes = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
  pleRingOff_ = uint64_t(gdnLayers) * gdnBytes;
  uint64_t pleRingBytes = 9ull * HCD * 4;
  state_ = gpu_.alloc(pleRingOff_ + pleRingBytes, "qwen4 state");

  qwen4_alloc_kv();

  if (mtpEnabled_) {
    uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
    specState_ = gpu_.alloc(state_.size, "spec state backup");
    specGdnQkv_ = gpu_.alloc(uint64_t(gdnLayers) * MaxVerify * C * 4, "spec gdn qkv");
    specGdnAb_ = gpu_.alloc(uint64_t(gdnLayers) * MaxVerify * 2 * c.linValueHeads * 4, "spec gdn ab");
    specHiddens_ = gpu_.alloc(uint64_t(MaxVerify) * HCD * 4, "spec hiddens");
    specPleNorm_ = gpu_.alloc(uint64_t(MaxVerify) * HCD * 4, "spec ple norm");
  }

  uint64_t logitsRegion = uint64_t(mtpEnabled_ ? MaxVerify : 1u) * c.vocab * 4;
  ioLogitsOff_ = uint64_t(HCD) * 4 + 256;
  ioEmbedOff_ = (ioLogitsOff_ + logitsRegion + uint64_t(c.layers) * H * 4 + 4095) & ~uint64_t(4095);
  // Reserve 3 * chunk * H * 4 at ioEmbedOff_: [0..chunk) = token embeddings,
  // [chunk..3*chunk) = double-buffered async PLE staging slots.
  io_ = gpu_.alloc_host(ioEmbedOff_ + 3ull * opt_.chunk * H * 4, "qwen4 io");
  qwen4_alloc_batch();

  if (!hasCoop) {
    // Pre-commit the initial sparse KV/QSA slabs while VRAM is still free, then
    // upload weights (hot tensors first) so batch_/kv_/state_ stay resident.
    ensure_kv(std::min<uint32_t>(opt_.capacity, 4096u));
    qwen4_upload_weights();
    if (!opt_.mmproj.empty()) {
      // The picture encoder's weights in host memory, in VRAM only while pictures are
      // encoded (vision_begin: in the layer-major prefill's buffers, which the read after
      // the pictures empties anyway). ENGINE_VISION_ELASTIC=0: in VRAM from the start.
      const char *ve = std::getenv("ENGINE_VISION_ELASTIC");
      vision_ = std::make_unique<VisionModel>(gpu_, opt_.mmproj, spv, opt_.verbose, !(ve && ve[0] == '0'));
    }
  }

  if (!ck_.is_exl3()) {
    auto emb = ck_.weight("text.token_embedding");
    embed_ = ck_.tensor(emb.core).data;
    embedScaleOut_ = ck_.bf16_vector(emb.outputScale);
    embedScaleIn_ = ck_.bf16_vector(emb.inputScale);
  }
  qwen4_reset();

  if (gpu_.verified_uploads())
    std::fprintf(stderr, "uploads: %llu read back, %llu lost\n", (unsigned long long)gpu_.verified_uploads(),
                 (unsigned long long)gpu_.lost_uploads());
  qwen4_cpu_setup();
  cpux::leaving::install();
  if (opt_.verbose)
    std::fprintf(stderr,
                 "qwen4: %u layers (%u GDN + %u QSA%s), resident %.2f GiB, state %.1f MiB, kv %.1f MiB (%u pos%s)\n",
                 c.layers, gdnLayers, attnLayers, mtpEnabled_ ? " + MTP" : "",
                 gpu_.allocated() / 1073741824.0, state_.size / 1048576.0,
                 (uint64_t(qsaLayers_) * kv_layer_bytes() + kvScale_.size + qsaRawK_.size + qsaPooledK_.size) / 1048576.0, opt_.capacity,
                 kv_sparse() ? (kvLayer_.empty() ? ", sparse paged" : ", sparse paged, one buffer a layer") : "");
}

// The attention KV cache and the indexer's key buffers (sparse where supported).
void Model::qwen4_alloc_kv() {
  const auto &c = ck_.config();
  // Attention KV cache (sparse virtual paged when supported)
  uint64_t kvBytes = kv_layer_bytes();
  uint64_t kvTotalBytes = uint64_t(qsaLayers_) * kvBytes;
  uint64_t sliceStride = uint64_t(opt_.capacity) * kvElemBytes_;
  if (kv8_ && !kvScale_.buffer) { // kept across qwen4_trim_kv; VRAM, before the experts take it
    const uint64_t sb = uint64_t(qsaLayers_) * c.kvHeads * opt_.capacity * (kv4v_ ? 20u : 8u);
    kvScale_ = gpu_.alloc_local(sb, "kv cache scales", 0);
    if (!kvScale_.buffer) kvScale_ = gpu_.alloc(sb, "kv cache scales");
  }
  // One sparse buffer a layer where one for all layers would pass the
  // device's buffer size limit (2 GiB on AMD's Windows driver: 81,920
  // positions); ENGINE_KV_SPLIT=1 forces it, =0 keeps the single buffer.
  bool kvSplit = gpu_.info().sparseBuffer && kvTotalBytes > gpu_.info().maxBufferBytes;
  if (const char *e = std::getenv("ENGINE_KV_SPLIT"); e && e[0])
    kvSplit = gpu_.info().sparseBuffer && e[0] != '0';
  if (kvSplit && !std::getenv("ENGINE_EAGER_KV")) {
    for (uint32_t l = 0; l < qsaLayers_; ++l) {
      vk::Buffer sp = gpu_.alloc_sparse(kvBytes, "kv cache (one layer)");
      if (!(sp.sparseAlign > 0 && (sliceStride % sp.sparseAlign) == 0 && (uint64_t(1024) * kvElemBytes_ % sp.sparseAlign) == 0))
        throw sq::Error("the KV cache cannot be split a layer at this capacity (sparse page alignment)");
      kvLayer_.push_back(std::move(sp));
    }
    kvCommitted_ = 0;
  } else if (gpu_.info().sparseBuffer && !std::getenv("ENGINE_EAGER_KV")) {
    vk::Buffer sp = gpu_.alloc_sparse(kvTotalBytes, "kv cache");
    if (sp.sparseAlign > 0 && (sliceStride % sp.sparseAlign) == 0 &&
        (uint64_t(1024) * kvElemBytes_ % sp.sparseAlign) == 0) {
      kv_ = std::move(sp);
      kvCommitted_ = 0;
    } else {
      gpu_.free(sp);
      kv_ = gpu_.alloc(kvTotalBytes, "kv cache");
      kvCommitted_ = opt_.capacity;
    }
  } else {
    kv_ = gpu_.alloc(kvTotalBytes, "kv cache");
    kvCommitted_ = opt_.capacity;
  }

  // QSA Indexer rawK ([qsaLayers, capacity, 128] FP16) & pooledK ([qsaLayers, capacity/4, 128] FP16)
  uint64_t rawSliceStride = uint64_t(opt_.capacity) * 256u;
  uint64_t poolSliceStride = uint64_t(opt_.capacity / 4u) * 256u;
  uint64_t rawTotal = uint64_t(qsaLayers_) * rawSliceStride;
  uint64_t poolTotal = uint64_t(qsaLayers_) * poolSliceStride;
  if (gpu_.info().sparseBuffer && !std::getenv("ENGINE_EAGER_KV")) {
    vk::Buffer spR = gpu_.alloc_sparse(rawTotal, "qsa rawK");
    vk::Buffer spP = gpu_.alloc_sparse(poolTotal, "qsa pooledK");
    if (spR.sparseAlign > 0 && spP.sparseAlign > 0 &&
        (rawSliceStride % spR.sparseAlign) == 0 && (uint64_t(1024) * 256u % spR.sparseAlign) == 0 &&
        (poolSliceStride % spP.sparseAlign) == 0 && (uint64_t(256) * 256u % spP.sparseAlign) == 0) {
      qsaRawK_ = std::move(spR);
      qsaPooledK_ = std::move(spP);
      qsaCommitted_ = 0;
    } else {
      gpu_.free(spR);
      gpu_.free(spP);
      qsaRawK_ = gpu_.alloc(rawTotal, "qsa rawK");
      qsaPooledK_ = gpu_.alloc(poolTotal, "qsa pooledK");
      qsaCommitted_ = opt_.capacity;
    }
  } else {
    qsaRawK_ = gpu_.alloc(rawTotal, "qsa rawK");
    qsaPooledK_ = gpu_.alloc(poolTotal, "qsa pooledK");
    qsaCommitted_ = opt_.capacity;
  }
}

uint64_t Model::kv_scale_addr(uint32_t layer, bool v) const {
  if (!kv8_) return 0;
  const auto &c = ck_.config();
  if (kv4v_) // a layer: the K scales (4 bytes a head and position), then the V ones (16)
    return kvScale_.address + uint64_t(layer) * c.kvHeads * opt_.capacity * 20 + (v ? uint64_t(c.kvHeads) * opt_.capacity * 4 : 0);
  return kvScale_.address + (uint64_t(layer) * 2 + (v ? 1 : 0)) * c.kvHeads * opt_.capacity * 4;
}

std::vector<Model::KvScaleRow> Model::kv_scale_rows() const {
  std::vector<KvScaleRow> rows;
  if (!kv8_) return rows;
  const auto &c = ck_.config();
  const uint64_t cap = opt_.capacity;
  for (uint32_t l = 0; l < qsaLayers_; ++l) {
    const uint64_t k0 = kv_scale_addr(l, false) - kvScale_.address, v0 = kv_scale_addr(l, true) - kvScale_.address;
    for (uint32_t h = 0; h < c.kvHeads; ++h) rows.push_back({k0 + h * cap * 4, 4u});
    for (uint32_t h = 0; h < c.kvHeads; ++h) rows.push_back({v0 + h * cap * (kv4v_ ? 16u : 4u), kv4v_ ? 16u : 4u});
  }
  return rows;
}

// After a long context: give the KV cache's pages back (a reset zero-filled
// and kept them, so one long conversation held its VRAM until the engine was
// restarted). The buffers are made again and start at 4,096 positions.
void Model::qwen4_trim_kv() {
  if (!kv_sparse() || !qsaRawK_.sparse || kvCommitted_ <= 16384u)
    return;
  gpu_.free(kv_);
  for (auto &b : kvLayer_) gpu_.free(b);
  kvLayer_.clear();
  gpu_.free(qsaRawK_);
  gpu_.free(qsaPooledK_);
  qwen4_alloc_kv();
  ensure_kv(std::min<uint32_t>(opt_.capacity, 4096u));
}

void Model::qwen4_upload_weights() {
  std::vector<std::string> names;
  std::map<std::string, uint64_t> sizes;
  const auto &m = ck_;
  // Discrete GPU, no cooperative matrix (RDNA1/RDNA2 cards): place the routed
  // experts one by one (ENGINE_EXPERT_TABLE=0/1 overrides the default).
  expertTable_ = m.is_exl3() && !gpu_.info().cooperativeMatrix && gpu_.info().discrete;
  if (const char *et = std::getenv("ENGINE_EXPERT_TABLE"); et && et[0])
    expertTable_ = m.is_exl3() && !gpu_.info().cooperativeMatrix && et[0] != '0';
  auto routed_trellis = [](const std::string &t) {
    return t.find("moe.experts.") != std::string::npos && t.size() > 8 &&
           t.compare(t.size() - 8, 8, ".trellis") == 0;
  };
  auto add = [&](const std::string &t) {
    if (expertTable_ && routed_trellis(t))
      return; // placed by qwen4_place_experts()
    if (!t.empty() && !sizes.count(t))
      names.push_back(t), sizes[t] = m.tensor_size(t);
  };

  std::vector<const sq::Weight *> all;
  for (const char *top : {"text.output_head", "text.hc_head.norm", "text.hc_head.down", "text.hc_head.up"})
    all.push_back(&m.weight(top));

  for (uint32_t i = 0; i < m.config().layers; ++i) {
    std::string p = T4(i);
    std::vector<std::string> ws = {
        p + "hc_attn.norm", p + "hc_attn.down_inject", p + "hc_attn.up",
        p + "hc_ffn.norm",  p + "hc_ffn.down_inject",  p + "hc_ffn.up",
        p + "moe.router",   p + "moe.experts.0.gate",  p + "moe.experts.0.down",
        p + "moe.shared.gate", p + "moe.shared.down",
    };
    if (m.is_exl3()) ws.push_back(p + "moe.experts.0.up");
    if (m.config().fullAttention[i]) {
      for (auto s : {"attention.query", "attention.output", "attention.query_norm",
                     "attention.key_norm", "indexer.qk_proj", "indexer.q_norm", "indexer.k_norm"})
        ws.push_back(p + s);
    } else {
      for (auto s : {"gdn.query", "gdn.output", "gdn.a_projection", "gdn.a_log",
                     "gdn.dt_bias", "gdn.convolution", "gdn.norm"})
        ws.push_back(p + s);
    }
    if (std::find(m.config().pleLayers.begin(), m.config().pleLayers.end(), i) != m.config().pleLayers.end()) {
      for (auto s : {"ple.key", "ple.value", "ple.norm_key", "ple.norm_query", "ple.norm_conv", "ple.conv1d"})
        ws.push_back(p + s);
    }
    for (auto &n : ws) all.push_back(&m.weight(n));
  }

  if (mtpEnabled_) {
    std::vector<const char *> mw = {
        "mtp.input_projection", "mtp.embedding_norm", "mtp.hidden_norm",
        "mtp.hc_head.norm", "mtp.hc_head.down", "mtp.hc_head.up",
        "mtp.layers.0.hc_attn.norm", "mtp.layers.0.hc_attn.down_inject", "mtp.layers.0.hc_attn.up",
        "mtp.layers.0.hc_ffn.norm", "mtp.layers.0.hc_ffn.down_inject", "mtp.layers.0.hc_ffn.up",
        "mtp.layers.0.attention.query", "mtp.layers.0.attention.output",
        "mtp.layers.0.attention.query_norm", "mtp.layers.0.attention.key_norm",
        "mtp.layers.0.indexer.qk_proj", "mtp.layers.0.indexer.q_norm", "mtp.layers.0.indexer.k_norm",
        "mtp.layers.0.moe.router", "mtp.layers.0.moe.experts.0.gate",
        "mtp.layers.0.moe.experts.0.down", "mtp.layers.0.moe.shared.gate",
        "mtp.layers.0.moe.shared.down"};
    if (m.is_exl3()) mw.push_back("mtp.layers.0.moe.experts.0.up");
    for (const char *wname : mw)
      all.push_back(&m.weight(wname));
  }

  for (auto *w : all) {
    add(w->core), add(w->inputScale), add(w->outputScale), add(w->signs), add(w->corrections);
    add(w->suh), add(w->svh);
    // Check if INT8 / SQ6 has all-1.0 (or absent) inputScale so quant can skip reading scaleIn
    if (w->codec == sq::Codec::I8 || w->codec == sq::Codec::SQ6) {
      if (w->inputScale.empty()) {
        unitInScale_.insert(w->name);
      } else {
        auto si = m.bf16_vector(w->inputScale);
        bool allOne = true;
        for (float v : si) if (v != 1.0f) { allOne = false; break; }
        if (allOne) unitInScale_.insert(w->name);
      }
    }
  }

  if (!m.is_exl3()) {
    for (uint32_t i = 0; i < m.config().layers; ++i)
      for (auto s : {"moe.experts.0.gate", "moe.experts.0.down"}) {
        auto &w = m.weight(T4(i) + s);
        auto map = expert_scale_rows(w);
        vk::Buffer b = gpu_.alloc(map.size() * 4, "scale map");
        gpu_.upload(b, 0, map.data(), map.size() * 4);
        scaleMaps_[w.name] = b;
      }
  }

  if (mtpEnabled_) {
    if (!m.is_exl3()) {
      for (auto s : {"mtp.layers.0.moe.experts.0.gate", "mtp.layers.0.moe.experts.0.down"}) {
        auto &w = m.weight(s);
        auto map = expert_scale_rows(w);
        vk::Buffer b = gpu_.alloc(map.size() * 4, "scale map");
        gpu_.upload(b, 0, map.data(), map.size() * 4);
        scaleMaps_[w.name] = b;
      }
    }
    // Build packed INT8 MTP shortlist head if mtp_proposal is available
    const auto &prop = m.mtp_proposal();
    if (opt_.mtpVocab > 0 && opt_.mtpVocab < m.config().vocab && !prop.empty()) {
      uint32_t target = std::min<uint32_t>(opt_.mtpVocab, uint32_t(prop.size()));
      target = (target / 4u) * 4u;
      std::vector<uint8_t> seen(m.config().vocab, 0);
      mtpVocabIds_.clear();
      mtpVocabIds_.reserve(target);
      // Always include Qwen4 special tokens [248044..248100)
      for (uint32_t id = 248044u; id < 248100u && id < m.config().vocab; ++id) {
        seen[id] = 1;
        mtpVocabIds_.push_back(id);
      }
      for (uint32_t id : prop) {
        if (mtpVocabIds_.size() >= target) break;
        if (id < m.config().vocab && !seen[id]) {
          seen[id] = 1;
          mtpVocabIds_.push_back(id);
        }
      }
      mtpShortlist_ = gpu_.alloc(mtpVocabIds_.size() * 4, "mtp shortlist");
      gpu_.upload(mtpShortlist_, 0, mtpVocabIds_.data(), mtpVocabIds_.size() * 4);
      const auto &hw = m.weight("text.output_head");
      if (hw.codec == sq::Codec::I8 || hw.codec == sq::Codec::SQ6) {
        sq::Bytes hwCore = m.tensor(hw.core);
        sq::Bytes hwScale = m.tensor(hw.outputScale);
        uint64_t rowBytes = hwCore.size / m.config().vocab;
        std::vector<uint8_t> packedCore(mtpVocabIds_.size() * rowBytes);
        std::vector<uint16_t> packedScale(mtpVocabIds_.size());
        const uint16_t *srcScale = reinterpret_cast<const uint16_t *>(hwScale.data);
        for (size_t r = 0; r < mtpVocabIds_.size(); ++r) {
          uint32_t id = mtpVocabIds_[r];
          std::memcpy(packedCore.data() + r * rowBytes, hwCore.data + uint64_t(id) * rowBytes, rowBytes);
          packedScale[r] = srcScale[id];
        }
        mtpHeadCore_ = gpu_.alloc(packedCore.size(), "mtp head core");
        mtpHeadScale_ = gpu_.alloc(packedScale.size() * 2, "mtp head scale");
        gpu_.upload(mtpHeadCore_, 0, packedCore.data(), packedCore.size());
        gpu_.upload(mtpHeadScale_, 0, packedScale.data(), packedScale.size() * 2);
      } else if (hw.codec == sq::Codec::EXL3) {
        std::vector<uint8_t> packedCore;
        std::vector<uint16_t> packedScale;
        m.decode_exl3_head_shortlist(mtpVocabIds_, packedCore, packedScale);
        mtpHeadCore_ = gpu_.alloc(packedCore.size(), "mtp head core");
        mtpHeadScale_ = gpu_.alloc(packedScale.size() * 2, "mtp head scale");
        gpu_.upload(mtpHeadCore_, 0, packedCore.data(), packedCore.size());
        gpu_.upload(mtpHeadScale_, 0, packedScale.data(), packedScale.size() * 2);
      }
    }
    mtpArgmaxBuf_ = gpu_.alloc(4096, "mtp argmax");
  }

  // First-fit decreasing arena placement (up to 1 GiB per arena)
  const uint64_t cap = 1ull << 30;
  std::vector<std::string> order = names;
  std::stable_sort(order.begin(), order.end(),
                   [&](const std::string &a, const std::string &b) { return sizes[a] > sizes[b]; });
  if (!gpu_.info().cooperativeMatrix) {
    // RDNA2: Tier 1 = hot always-read tensors (dense/HC/GDN/QSA/shared/head),
    // Tier 2 = cold routed 256-expert cores. Both stay largest-first inside
    // their tier, so Tier 1 claims the first arenas (VRAM) and only cold
    // routed experts spill into GTT.
    std::stable_partition(order.begin(), order.end(), [](const std::string &n) {
      return n.find("moe.experts.") == std::string::npos;
    });
  }
  std::vector<uint64_t> used, capOf;
  for (auto &n : order) {
    uint64_t sz = (sizes[n] + 64 + 255) & ~uint64_t(255);
    uint32_t a = 0;
    while (a < used.size() && used[a] + sz > capOf[a]) ++a;
    if (a == used.size()) {
      used.push_back(0);
      capOf.push_back(std::max(cap, sz));
    }
    weights_[n] = {a, used[a], sizes[n]};
    used[a] += sz;
  }
  for (std::size_t a = 0; a < used.size(); ++a)
    arenas_.push_back(gpu_.alloc(used[a], "weight arena"));
  if (opt_.verbose && std::getenv("ENGINE_PLACEMENT_LOG")) {
    uint64_t hotBytes = 0, coldBytes = 0;
    for (auto &n : names)
      (n.find("moe.experts.") == std::string::npos ? hotBytes : coldBytes) += sizes[n];
    std::fprintf(stderr, "placement: dense %.2f GiB, routed experts %.2f GiB, %zu arenas:",
                 hotBytes / 1073741824.0, coldBytes / 1073741824.0, arenas_.size());
    for (auto &a : arenas_)
      std::fprintf(stderr, " %s%.0fM", a.deviceLocal ? "V" : "s", a.size / 1048576.0);
    std::fprintf(stderr, "\n");
    for (auto &n : order)
      if (n.find("layers.0.") != std::string::npos || n.find("layers.39.") != std::string::npos)
        std::fprintf(stderr, "  %-44s %8.2f MiB arena %u\n", n.c_str(), sizes[n] / 1048576.0, weights_[n].arena);
  }
  if (std::getenv("ENGINE_STOP_BEFORE_UPLOAD"))
    throw sq::Error("stopping before the weight upload (ENGINE_STOP_BEFORE_UPLOAD)");
  for (auto &n : names) {
    const Placed &pl = weights_[n];
    if (std::getenv("ENGINE_UPLOAD_LOG"))
      std::fprintf(stderr, "upload %s arena %u off %llu size %llu\n", n.c_str(), pl.arena,
                   (unsigned long long)pl.off, (unsigned long long)pl.size);
    if (const auto *sc = m.scatter(n)) {
      if (pl.size <= (32ull << 20)) {
        // Small per-expert pieces (the scale vectors: 256 of 1-4 KiB a tensor):
        // gather them and upload once. One GPU submit a piece made the load
        // take minutes on Windows.
        std::vector<uint8_t> whole(pl.size);
        uint64_t cur = 0;
        for (const auto &chunk : *sc) {
          std::memcpy(whole.data() + cur, chunk.data, chunk.size);
          cur += chunk.size;
        }
        gpu_.upload(arenas_[pl.arena], pl.off, whole.data(), whole.size());
        continue;
      }
      uint64_t cur = pl.off;
      for (const auto &chunk : *sc) {
        gpu_.upload(arenas_[pl.arena], cur, chunk.data, chunk.size);
        cur += chunk.size;
      }
    } else {
      auto b = m.tensor(n);
      gpu_.upload(arenas_[pl.arena], pl.off, b.data, b.size);
    }
  }
  // The 6-bit weights' unpacking buffer (dense6_unpack) in VRAM before the experts take it:
  // allocated on first use it landed in host memory, and a reading step's GEMM read it over
  // the bus (27K tokens: 46 -> 53 s).
  {
    const auto &c = ck_.config();
    uint64_t most = 0;
    for (uint32_t i = 0; i < c.layers; ++i)
      for (const char *t : {"query", "output"}) {
        const sq::Weight &w = ck_.weight(T4(i) + (c.fullAttention[i] ? "attention." : "gdn.") + t);
        if (w.packed6) most = std::max<uint64_t>(most, w.n * w.k);
      }
    if (most) {
      dense6Tmp_ = gpu_.alloc_local(most, "6-bit weights unpacked", 0);
      if (!dense6Tmp_.buffer)
        std::fprintf(stderr, "dense6: no VRAM for the unpacking buffer; reading steps will be slow\n");
    }
  }
  if (expertTable_)
    qwen4_place_experts();
  ck_.release_exl3_page_cache();
}

// Discrete GPU: system RAM is across the bus (a Radeon Pro 5500M reads it at
// about 7 GB/s against 160 GB/s for VRAM), and the routed experts (11 GiB at
// 3 bpw) do not fit in VRAM beside the dense weights and the working set. So
// the experts are placed one (layer, expert) unit at a time: the most used
// units, by --expert-profile, fill what VRAM is left, the rest goes to host
// memory, and the kernels find each expert through a table of addresses.
// The layer-major prefill's VRAM: the per-chunk store and the expert stage.
// A store slot's layout for the current chunk size.
void Model::qwen4_prefill_slot_geometry() {
  const auto &c = ck_.config();
  const uint64_t B = opt_.chunk, Hd = c.hidden, HCD = uint64_t(c.hcCount) * Hd;
  const uint64_t sizes[6] = {B * HCD * 4, B * HCD * 2, std::max<uint64_t>(4 * B * Rec4k, B * Rec8k),
                             B * c.hcCount * 4, B * Hd * 4, B * Hd * 4};
  uint64_t at = 0;
  for (int k = 0; k < 6; ++k) {
    prefillSlotOff_[k] = at;
    at += (sizes[k] + 255) & ~uint64_t(255);
  }
  prefillSlotBytes_ = at;
  if (prefillStore_.buffer) { // the store stays; a smaller chunk gets more slots out of it
    prefillSlots_ = uint32_t(prefillStore_.size / prefillSlotBytes_);
    if (prefillSlots_ < 2) prefillSlots_ = 0;
    if (pleTable_ && prefillSlots_ && prefillPleHost_.size < uint64_t(prefillSlots_) * B * Hd * 4) {
      gpu_.free(prefillPleHost_);
      prefillPleHost_ = gpu_.alloc_host(uint64_t(prefillSlots_) * B * Hd * 4, "prefill n-gram rows");
    }
  }
}

bool Model::qwen4_alloc_prefill_store(uint32_t slots) {
  const auto &c = ck_.config();
  const uint64_t B = opt_.chunk, Hd = c.hidden, X = c.experts;
  qwen4_prefill_slot_geometry();
  while (slots >= 2 && uint64_t(slots) * prefillSlotBytes_ > gpu_.info().maxBufferBytes)
    --slots;
  prefillSlots_ = 0;
  expertStage_ = gpu_.alloc_local(expertStageBytes_, "expert stage (VRAM)", vramReserve_);
  if (expertStage_.buffer)
    prefillStore_ = gpu_.alloc_local(uint64_t(slots) * prefillSlotBytes_, "prefill store (VRAM)", vramReserve_);
  if (!(expertStage_.buffer && prefillStore_.buffer)) {
    if (expertStage_.buffer) gpu_.free(expertStage_);
    expertStage_ = {};
    prefillStore_ = {};
    return false;
  }
  prefillSlots_ = slots;
  if (gpu_.has_dma() && !expertStageB_.buffer &&
      !(std::getenv("ENGINE_STAGE_BESIDE") && std::getenv("ENGINE_STAGE_BESIDE")[0] == '0'))
    expertStageB_ = gpu_.alloc_local(expertStageBytes_, "expert stage B (VRAM)", vramReserve_); // may fail: one stage then
  const uint64_t tblBytes = uint64_t(expertUnit_.size() ? expertUnit_.size() : size_t(X)) * 3 * 8 * 2;
  if (!expertStageTbl_.buffer && !expertUnit_.empty())
    expertStageTbl_ = gpu_.alloc_host(tblBytes, "expert table (staged rows)");
  if (pleTable_ && prefillPleHost_.size < uint64_t(slots) * B * Hd * 4) {
    gpu_.free(prefillPleHost_);
    prefillPleHost_ = gpu_.alloc_host(uint64_t(slots) * B * Hd * 4, "prefill n-gram rows");
  }
  if (std::getenv("ENGINE_PLACEMENT_LOG"))
    std::fprintf(stderr, "  layer-major prefill: %u chunks a pass, store %.0f MiB, expert stage %.0f MiB\n",
                 slots, double(slots) * prefillSlotBytes_ / 1048576.0, expertStageBytes_ / 1048576.0);
  return true;
}

// Address of an expert tensor's column sums (0 without the table).
uint64_t Model::qwen4_col_sum(const sq::Weight &w) const {
  if (!expertColSum_.buffer)
    return 0;
  const auto &c = ck_.config();
  const uint32_t ti = expertTblRow_.at(w.core) / c.experts; // three a layer: gate, up, down
  const uint64_t cols = uint64_t(ti / 3) * (2 * c.expertFf + c.hidden) + uint64_t(ti % 3) * c.expertFf;
  return expertColSum_.address + cols * c.experts * 2;
}

// Fills expertColSum_: the card adds up every expert's columns (the ones in host
// memory cross the bus once for it, about a second in all), the sums are centred
// and packed into 16 bits here. Frees the table if they span more than that.
void Model::qwen4_make_col_sums(uint32_t nLayers) {
  const auto &c = ck_.config();
  const size_t perLayer = size_t(c.experts) * (2 * c.expertFf + c.hidden);
  std::vector<int32_t> sums(perLayer * nLayers);
  vk::Buffer host = gpu_.alloc_host(perLayer * 4, "column sums (a layer)");
  for (uint32_t l = 0; l < nLayers; ++l) {
    const std::string lp = l < c.layers ? T4(l) : std::string("mtp.layers.0.");
    uint64_t at = host.address;
    gpu_.begin();
    for (const char *t : {"moe.experts.0.gate", "moe.experts.0.up", "moe.experts.0.down"}) {
      const sq::Weight &w = ck_.weight(lp + t);
      const bool down = std::strstr(t, "down") != nullptr;
      Exl3ColSumPush cs{expertTbl_.address + uint64_t(expertTblRow_.at(w.core)) * 8, at,
                        down ? c.expertFf : c.hidden, down ? c.hidden : c.expertFf, 0xFFFFFFFFu, 0};
      gpu_.dispatch(pipe_.at("exl3_colsum_" + std::to_string(w.exl3Bits)), cs, cs.N / 128u, c.experts);
      at += uint64_t(c.experts) * cs.N * 4;
    }
    gpu_.submit_wait();
    std::memcpy(sums.data() + perLayer * l, host.map, perLayer * 4);
  }
  gpu_.free(host);
  const auto [lo, hi] = std::minmax_element(sums.begin(), sums.end());
  const int32_t smallest = *lo, largest = *hi;
  if (int64_t(largest) - smallest > 65535) {
    std::fprintf(stderr, "exl3: the experts' column sums span %d..%d, more than 16 bits; going without them\n", smallest, largest);
    gpu_.free(expertColSum_);
    expertColSum_ = {};
    return;
  }
  expertSumCentre_ = smallest + 32768;
  std::vector<int16_t> packed(sums.size());
  for (size_t i = 0; i < sums.size(); ++i)
    packed[i] = int16_t(sums[i] - expertSumCentre_);
  const size_t step = size_t(16) << 20, bytes = packed.size() * 2;
  for (size_t o = 0; o < bytes; o += step)
    gpu_.upload(expertColSum_, o, reinterpret_cast<const uint8_t *>(packed.data()) + o, std::min(step, bytes - o));
  if (opt_.verbose)
    std::fprintf(stderr, "exl3: column sums of %zu expert columns, %d..%d\n", packed.size(), smallest, largest);
}

void Model::qwen4_place_experts() {
  const auto &m = ck_;
  const auto &c = m.config();
  const uint32_t X = c.experts;
  struct Tensor {
    std::string core;
    const std::vector<sq::Bytes> *chunks;
  };
  std::vector<Tensor> tensors; // three a layer: gate, up, down
  if (std::getenv("ENGINE_PLACEMENT_LOG"))
    std::fprintf(stderr, "  dense weights uploaded; placing experts\n");
  auto add_layer = [&](const std::string &p) {
    for (const char *s : {"moe.experts.0.gate", "moe.experts.0.up", "moe.experts.0.down"}) {
      const sq::Weight &w = m.weight(p + s);
      const auto *sc = m.scatter(w.core);
      if (!sc || sc->size() != X)
        throw sq::Error("expert table needs one EXL3 tensor per expert: " + w.core);
      expertTblRow_[w.core] = uint32_t(tensors.size()) * X;
      tensors.push_back({w.core, sc});
    }
  };
  for (uint32_t i = 0; i < c.layers; ++i)
    add_layer(T4(i));
  if (mtpEnabled_)
    add_layer("mtp.layers.0.");
  const uint32_t nLayers = uint32_t(tensors.size() / 3);

  // Use counts: "layer expert count" lines (the MTP block is layer `layers`).
  std::vector<uint64_t> uses(size_t(nLayers) * X, 0);
  uint64_t usesTotal = 0;
  std::filesystem::path prof = opt_.expertProfile;
  if (prof.empty())
    if (const char *e = std::getenv("ENGINE_EXPERT_PROFILE"); e && e[0])
      prof = e;
  if (!prof.empty()) {
    std::ifstream in(prof);
    if (!in)
      throw sq::Error("cannot open expert profile " + prof.string());
    uint64_t l, e, n;
    while (in >> l >> e >> n)
      if (l < nLayers && e < X)
        uses[l * X + e] += n, usesTotal += n;
  }
  struct Unit {
    uint32_t layer, expert;
    uint64_t bytes, uses;
  };
  std::vector<Unit> units;
  units.reserve(uses.size());
  auto padded = [](uint64_t b) { return (b + 63) & ~uint64_t(63); };
  uint64_t allBytes = 0;
  for (uint32_t l = 0; l < nLayers; ++l)
    for (uint32_t e = 0; e < X; ++e) {
      uint64_t b = 0;
      for (uint32_t t = 0; t < 3; ++t)
        b += padded((*tensors[l * 3 + t].chunks)[e].size);
      units.push_back({l, e, b, uses[size_t(l) * X + e]});
      allBytes += b;
    }
  // Most used first; without a profile, experts in turn so every layer gets a share.
  std::stable_sort(units.begin(), units.end(), [](const Unit &a, const Unit &b) {
    if (a.uses != b.uses) return a.uses > b.uses;
    if (a.expert != b.expert) return a.expert < b.expert;
    return a.layer < b.layer;
  });

  // VRAM left free for whatever else needs it. 128 MiB: one more expert arena
  // than with 256 (the KV cache makes its own room now), +2% writing on the
  // fixed prompts; 64 places the same arenas as 128.
  uint64_t reserve = 128ull << 20;
  if (const char *r = std::getenv("ENGINE_VRAM_RESERVE_MIB"); r && r[0])
    reserve = uint64_t(std::strtoull(r, nullptr, 10)) << 20;

  // Layer-major prefill: ENGINE_PREFILL_SLOTS chunks a pass (0 turns it off).
  // Host-memory experts cross the bus once per pass instead of once per chunk.
  {
    // By default a pass is 8,192 tokens: 4 chunks of 2,048 or 8 of 1,024.
    uint32_t slots = gpu_.info().discrete ? std::max(2u, 8192u / std::max(1u, opt_.chunk)) : 0u;
    if (const char *e = std::getenv("ENGINE_PREFILL_SLOTS"); e && e[0])
      slots = uint32_t(std::strtoul(e, nullptr, 10));
    std::vector<uint64_t> layerBytes(nLayers, 0);
    for (const Unit &u : units) {
      layerBytes[u.layer] += u.bytes;
      expertUnitMax_ = std::max(expertUnitMax_, u.bytes);
    }
    expertStageBytes_ = *std::max_element(layerBytes.begin(), layerBytes.end());
    vramReserve_ = reserve;
    chunkWanted_ = opt_.chunk;
    slotsWanted_ = (slots >= 2 && c.pleLayers.size() <= 1) ? slots : 0u;
    if (slotsWanted_)
      qwen4_alloc_prefill_store(slotsWanted_);
  }
  // ENGINE_COLSUM=1: column sums of every expert for exl3_gemv_moe_pf, which
  // then spends an instruction less on every weight (-10% on experts in VRAM).
  // Off by default: the 63 MiB push out 55 experts, whose bus reads cost as much.
  const uint32_t sumCols = 2 * c.expertFf + c.hidden;
  const char *cse = std::getenv("ENGINE_COLSUM");
  if (pipe_.count("exl3_colsum_3") && cse && cse[0] == '1')
    expertColSum_ = gpu_.alloc_local(uint64_t(nLayers) * X * sumCols * 2, "expert column sums", reserve);
  uint64_t budget = gpu_.device_local_free();
  budget = budget > reserve ? budget - reserve : 0;
  if (const char *r = std::getenv("ENGINE_EXPERT_VRAM_MIB"); r && r[0])
    budget = std::min<uint64_t>(budget, uint64_t(std::strtoull(r, nullptr, 10)) << 20);

  // Pack units into arenas: the hot ones into small VRAM arenas, in order,
  // until the budget is spent or an allocation fails (small, so that the least
  // used can be given back one at a time when the KV cache grows); the rest
  // into host arenas of up to 1 GiB.
  // Memory the CPU can read at speed (18.7 GB/s a thread against 0.4): the card
  // reads it 4-5% slower, so only for the CPU's sake.
  expertHostCached_ = pipe_.count("group_cpu") || (std::getenv("ENGINE_HOST_CACHED") && std::getenv("ENGINE_HOST_CACHED")[0] == '1');
  const uint64_t cap = 1ull << 30;
  uint64_t vramCap = 128ull << 20;
  if (const char *r = std::getenv("ENGINE_EXPERT_ARENA_MIB"); r && r[0])
    vramCap = std::min<uint64_t>(cap, std::max<uint64_t>(8, std::strtoull(r, nullptr, 10)) << 20);
  std::vector<uint64_t> &tbl = expertTblHost_;
  tbl.assign(tensors.size() * X, 0);
  size_t next = 0;
  uint64_t vramBytes = 0, vramUses = 0;
  expertUnit_.assign(size_t(nLayers) * X, ExpertUnit{});
  auto fill = [&](size_t first, size_t last, const vk::Buffer &dst, uint8_t *map, bool vram, uint32_t arena) {
    uint64_t at = 0;
    for (size_t u = first; u < last; ++u) {
      ExpertUnit &eu = expertUnit_[size_t(units[u].layer) * X + units[u].expert];
      eu.vram = vram;
      eu.arena = arena;
      for (uint32_t t = 0; t < 3; ++t) {
        const size_t ti = size_t(units[u].layer) * 3 + t;
        const sq::Bytes &b = (*tensors[ti].chunks)[units[u].expert];
        std::memcpy(map + at, b.data, b.size);
        tbl[ti * X + units[u].expert] = (dst.address + at) | (vram ? 0u : 1u); // bit 0: host memory
        eu.off[t] = at;
        eu.bytes[t] = uint32_t(b.size);
        at += padded(b.size);
      }
    }
  };
  auto take = [&](uint64_t limit) { // units [next, end) that fit in `limit` bytes
    uint64_t bytes = 0;
    size_t end = next;
    while (end < units.size() && bytes + units[end].bytes <= limit)
      bytes += units[end++].bytes;
    return std::pair<size_t, uint64_t>(end, bytes);
  };
  while (next < units.size() && vramBytes < budget) {
    auto [end, bytes] = take(std::min(vramCap, budget - vramBytes));
    if (end == next)
      break;
    vk::Buffer v = gpu_.alloc_local(bytes, "expert arena (VRAM)", reserve);
    if (!v.buffer)
      break;
    vk::Buffer stage = gpu_.alloc_shared(bytes, "expert staging");
    if (std::getenv("ENGINE_PLACEMENT_LOG"))
      std::fprintf(stderr, "  vram expert arena %zu: %.0f MiB, units %zu..%zu, VRAM free %.0f MiB\n",
                   expertVram_.size(), bytes / 1048576.0, next, end, gpu_.device_local_free() / 1048576.0);
    fill(next, end, v, static_cast<uint8_t *>(stage.map), true, uint32_t(expertVram_.size()));
    gpu_.begin();
    gpu_.copy(stage, 0, v, 0, bytes);
    gpu_.submit_wait();
    gpu_.free(stage);
    for (size_t u = next; u < end; ++u)
      vramUses += units[u].uses;
    expertVram_.push_back(v);
    vramBytes += bytes;
    next = end;
  }
  const size_t inVram = next;
  while (next < units.size()) {
    auto [end, bytes] = take(cap);
    vk::Buffer h = gpu_.alloc_shared(bytes, "expert arena (host)", expertHostCached_);
    fill(next, end, h, static_cast<uint8_t *>(h.map), false, uint32_t(expertHost_.size()));
    // The model file's pages that were just copied leave the working set now, not
    // at the end: with every host arena in cached memory (the CPU's experts) the
    // two together left 2.6 GB of RAM free during a load.
    ck_.release_exl3_page_cache();
    expertHost_.push_back(h);
    next = end;
  }
  if (prefillStore_.buffer && !expertStageTbl_.buffer)
    expertStageTbl_ = gpu_.alloc_host(tbl.size() * 8 * 2, "expert table (staged rows)");
  expertTbl_ = gpu_.alloc(tbl.size() * 8, "expert table");
  gpu_.upload(expertTbl_, 0, tbl.data(), tbl.size() * 8);
  if (expertColSum_.buffer)
    qwen4_make_col_sums(nLayers);
  // The run-time cache (ENGINE_EXPERT_CACHE=0 keeps the placement fixed).
  // Starting heat: what a unit used at the profile's rate would have settled at.
  // ENGINE_EXPERT_PRIOR: how many tokens of use the profile counts for (default 300).
  double priorTokens = 300.0;
  if (const char *pt = std::getenv("ENGINE_EXPERT_PRIOR"); pt && pt[0])
    priorTokens = std::atof(pt);
  expertHeat_.assign(expertUnit_.size(), 0.0);
  if (usesTotal)
    for (const Unit &u : units)
      expertHeat_[size_t(u.layer) * X + u.expert] =
          priorTokens * double(u.uses) * double(nLayers) * double(c.topK) / double(usesTotal);
  const char *ec = std::getenv("ENGINE_EXPERT_CACHE");
  if (inVram > 0 && inVram < units.size() && !(ec && ec[0] == '0')) {
    uint64_t unitMax = 0;
    for (const Unit &u : units)
      unitMax = std::max(unitMax, u.bytes);
    expertSwapTmp_ = gpu_.alloc_local(unitMax, "expert swap", 0);
    if (expertSwapTmp_.buffer) {
      expertLog_ = gpu_.alloc_host(uint64_t(nLayers) * 1024u, "expert picks");
      expertLogKind_.assign(nLayers, 0);
      expertLogN_.assign(nLayers, 0);
      expertTblStage_ = gpu_.alloc_host(tbl.size() * 8, "expert table (host)");
      std::memcpy(expertTblStage_.map, tbl.data(), tbl.size() * 8);
    }
  }
  if (expertTblStage_.buffer && prefillStore_.buffer && !(std::getenv("ENGINE_EXPERT_GUESTS") &&
                                                           std::getenv("ENGINE_EXPERT_GUESTS")[0] == '0')) {
    for (const vk::Buffer *b : {&expertStage_, &expertStageB_, &prefillStore_})
      if (b->buffer) qwen4_guest_slots_add(*b, 0, b->size, false, 0, 0, -1);
    const size_t nStore = expertGuest_.size();
    // The scratch tails: from 64 token rows in (verify uses MaxVerify = 8).
    if (!(std::getenv("ENGINE_EXPERT_GUESTS") && std::getenv("ENGINE_EXPERT_GUESTS")[0] == '1'))
      for (const BatchLend &r : batchLend_)
        qwen4_guest_slots_add(batch_, r.off + uint64_t(r.firstRow) * r.rowBytes, r.off + r.bytes, true, r.off, r.rowBytes, -1);
    const uint64_t unitMax = expertUnitMax_;
    qwen4_guests_fill();
    if (std::getenv("ENGINE_PLACEMENT_LOG"))
      std::fprintf(stderr, "  expert guests: %zu in the prefill store and stage, %zu in the scratch tails (%.0f MiB)\n",
                   nStore, expertGuest_.size() - nStore, double(expertGuest_.size()) * unitMax / 1048576.0);
  }
  // From here on VRAM keeps `reserve` free: other buffers go to host memory,
  // and a KV commit that needs VRAM takes it back from the least used experts.
  gpu_.set_local_reserve(reserve, [this](uint64_t need) {
    return qwen4_guest_arena_free_one() || qwen4_demote_experts() || qwen4_shrink_prefill(need);
  });
  if (opt_.verbose) {
    std::fprintf(stderr, "experts: %zu of %zu in VRAM (%.2f of %.2f GiB), the rest in host memory",
                 inVram, units.size(), vramBytes / 1073741824.0, allBytes / 1073741824.0);
    if (usesTotal)
      std::fprintf(stderr, "; the profile puts %.1f%% of expert reads in VRAM",
                   100.0 * double(vramUses) / double(usesTotal));
    std::fprintf(stderr, "\n");
  }
}

bool Model::qwen4_demote_experts() {
  if (expertVram_.empty())
    return false;
  const uint32_t last = uint32_t(expertVram_.size() - 1);
  vk::Buffer v = expertVram_.back();
  vk::Buffer h = gpu_.alloc_shared(v.size, "expert arena (host)", expertHostCached_);
  gpu_.begin();
  gpu_.copy(v, 0, h, 0, v.size);
  gpu_.submit_wait();
  const uint32_t X = ck_.config().experts;
  uint32_t moved = 0;
  for (size_t u = 0; u < expertUnit_.size(); ++u) {
    ExpertUnit &eu = expertUnit_[u];
    if (!eu.vram || eu.arena != last)
      continue;
    eu.vram = false;
    eu.arena = uint32_t(expertHost_.size());
    for (uint32_t t = 0; t < 3; ++t)
      expertTblHost_[(u / X * 3 + t) * X + u % X] = (h.address + eu.off[t]) | 1u;
    ++moved;
  }
  gpu_.upload(expertTbl_, 0, expertTblHost_.data(), expertTblHost_.size() * 8);
  if (expertTblStage_.map)
    std::memcpy(expertTblStage_.map, expertTblHost_.data(), expertTblHost_.size() * 8);
  expertsDemoted_ += moved;
  expertHost_.push_back(h);
  expertVram_.pop_back();
  gpu_.free(v);
  if (opt_.verbose)
    std::fprintf(stderr, "experts: moved %u to host memory to make room in VRAM (%zu arenas left)\n",
                 expertsDemoted_, expertVram_.size());
  return true;
}

// Copy a unit from its host arena into a guest slot (recorded) and return the slot's addresses.

// Guest slots of expertUnitMax_ bytes in [from, to) of a VRAM buffer. Entries
// whose memory went away are reused.
void Model::qwen4_guest_slots_add(const vk::Buffer &b, uint64_t from, uint64_t to, bool inBatch,
                                  uint64_t regionOff, uint64_t rowBytes, int32_t arena) {
  if (!expertUnitMax_)
    return;
  size_t reuse = 0;
  for (uint64_t at = (from + 63) & ~uint64_t(63); at + expertUnitMax_ <= to; at += expertUnitMax_) {
    GuestSlot g{b, at, -1, false, inBatch, rowBytes ? uint32_t((at - regionOff) / rowBytes) : 0u, arena, false};
    while (reuse < expertGuest_.size() && !expertGuest_[reuse].dead) ++reuse;
    if (reuse < expertGuest_.size()) expertGuest_[reuse] = g;
    else expertGuest_.push_back(g);
  }
}

// The memory under these slots is going away: rows back to host memory, units released.
size_t Model::qwen4_guests_drop(bool store, bool batch, int32_t arena, const vk::Buffer *only) {
  qwen4_guests_fill_end();
  const uint32_t X = ck_.config().experts;
  uint64_t *tbl = expertGuest_.empty() ? nullptr : static_cast<uint64_t *>(expertTblStage_.map);
  size_t n = 0, rows = 0;
  for (GuestSlot &g : expertGuest_) {
    if (g.dead)
      continue;
    const bool hit = only ? g.buf.buffer == only->buffer
                          : g.arena >= 0 ? (g.arena == arena) : (g.inBatch ? batch : store);
    if (!hit)
      continue;
    if (g.unit >= 0) {
      const size_t u = size_t(g.unit);
      ExpertUnit &eu = expertUnit_[u];
      if (g.live)
        for (uint32_t t = 0; t < 3; ++t) {
          const size_t row = (u / X * 3 + t) * X + u % X;
          tbl[row] = expertTblHost_[row] = (expertHost_[eu.arena].address + eu.off[t]) | 1u;
          ++rows;
        }
      eu.guest = -1;
    }
    g.unit = -1;
    g.live = false;
    g.dead = true;
    ++n;
  }
  if (rows)
    gpu_.upload(expertTbl_, 0, expertTblHost_.data(), expertTblHost_.size() * 8);
  return n;
}

bool Model::qwen4_guest_arena_free_one() {
  if (guestArena_.empty())
    return false;
  const int32_t idx = int32_t(guestArena_.size() - 1);
  qwen4_guests_drop(false, false, idx);
  gpu_.free(guestArena_.back());
  guestArena_.pop_back();
  return true;
}

// Guest arenas of 128 MiB into whatever VRAM is free beyond the reserve.
void Model::qwen4_guest_arenas_grow() {
  if (!expertUnitMax_ || !expertTblStage_.buffer || expertHost_.empty())
    return;
  const uint64_t arenaBytes = 128ull << 20;
  size_t added = 0;
  while (guestArena_.size() < 64 && gpu_.device_local_free() >= vramReserve_ + arenaBytes + (64ull << 20)) {
    vk::Buffer b = gpu_.alloc_local(arenaBytes, "expert guests (VRAM)", vramReserve_);
    if (!b.buffer)
      break;
    guestArena_.push_back(b);
    qwen4_guest_slots_add(b, 0, b.size, false, 0, 0, int32_t(guestArena_.size() - 1));
    ++added;
  }
  if (added && opt_.verbose)
    std::fprintf(stderr, "experts: %zu guest arenas in free VRAM (%zu in all)\n", added, guestArena_.size());
}

// The KV cache needs VRAM and no expert arena is left to give: first the
// layer-major store and stage go (prefill falls back to chunk by chunk), then
// the scratch is made again for half the chunk, down to 512 tokens.
bool Model::qwen4_shrink_prefill(uint64_t need) {
  if (!expertTblStage_.buffer)
    return false;
  auto halve = [&]() {
    qwen4_guests_drop(false, true, -2);
    gpu_.free(batch_);
    opt_.chunk = std::max(512u, opt_.chunk / 2u);
    qwen4_alloc_batch();
    qwen4_prefill_slot_geometry();
    for (const BatchLend &r : batchLend_)
      qwen4_guest_slots_add(batch_, r.off + uint64_t(r.firstRow) * r.rowBytes, r.off + r.bytes, true, r.off, r.rowBytes, -1);
    if (opt_.verbose)
      std::fprintf(stderr, "prefill: chunk down to %u tokens to make room for the KV cache\n", opt_.chunk);
  };
  if (opt_.chunk > 1024u && batch_.buffer) { // first the scratch down to 1,024 tokens a chunk
    halve();
    return true;
  }
  // From here on only if the request does not fit even with the reserve: a
  // 126K prompt reads at 400 tok/s layer by layer and 310 without.
  if (need <= vramReserve_)
    return false;
  if (expertStageB_.buffer) { // then the second stage (staging waits its turn again)
    qwen4_guests_drop(false, false, -2, &expertStageB_);
    gpu_.free(expertStageB_);
    if (opt_.verbose)
      std::fprintf(stderr, "prefill: gave the second expert stage to the KV cache\n");
    return true;
  }
  if (prefillStore_.buffer || expertStage_.buffer) { // then the layer-major store and stage
    qwen4_guests_drop(true, false, -2);
    gpu_.free(prefillStore_);
    gpu_.free(expertStage_);
    prefillSlots_ = 0;
    if (opt_.verbose)
      std::fprintf(stderr, "prefill: gave the layer-major store and stage to the KV cache\n");
    return true;
  }
  if (opt_.chunk > 512u && batch_.buffer) {
    halve();
    return true;
  }
  return false;
}

// After the KV cache gave VRAM back: the chunk and the layer-major buffers as configured.
void Model::qwen4_restore_prefill() {
  if (!expertTblStage_.buffer || !chunkWanted_)
    return;
  if (opt_.chunk < chunkWanted_) {
    const uint64_t perToken = batch_.size / std::max<uint32_t>(1u, opt_.chunk);
    const uint64_t extra = perToken * (chunkWanted_ - opt_.chunk);
    if (gpu_.device_local_free() >= vramReserve_ + extra + (64ull << 20)) {
      qwen4_guests_drop(false, true, -2);
      gpu_.free(batch_);
      opt_.chunk = chunkWanted_;
      qwen4_alloc_batch();
      qwen4_prefill_slot_geometry();
      for (const BatchLend &r : batchLend_)
        qwen4_guest_slots_add(batch_, r.off + uint64_t(r.firstRow) * r.rowBytes, r.off + r.bytes, true, r.off, r.rowBytes, -1);
      if (opt_.verbose)
        std::fprintf(stderr, "prefill: chunk back to %u tokens\n", opt_.chunk);
    }
  }
  if (slotsWanted_ && !prefillStore_.buffer && opt_.chunk == chunkWanted_ && qwen4_alloc_prefill_store(slotsWanted_)) {
    for (const vk::Buffer *b : {&expertStage_, &expertStageB_, &prefillStore_})
      if (b->buffer) qwen4_guest_slots_add(*b, 0, b->size, false, 0, 0, -1);
    if (opt_.verbose)
      std::fprintf(stderr, "prefill: layer-major store and stage are back\n");
  }
  if (gpu_.has_dma() && prefillStore_.buffer && !expertStageB_.buffer &&
      !(std::getenv("ENGINE_STAGE_BESIDE") && std::getenv("ENGINE_STAGE_BESIDE")[0] == '0')) {
    expertStageB_ = gpu_.alloc_local(expertStageBytes_, "expert stage B (VRAM)", vramReserve_);
    if (expertStageB_.buffer) qwen4_guest_slots_add(expertStageB_, 0, expertStageB_.size, false, 0, 0, -1);
  }
}

// Fill the guest slots: slots that keep a unit get it copied back, empty ones
// take the most used units that are not in VRAM. Then the table points there.
void Model::qwen4_guests_fill_step(size_t units) {
  const uint32_t X = ck_.config().experts;
  uint64_t *tbl = static_cast<uint64_t *>(expertTblStage_.map);
  if (!fillNow_.empty()) {
    gpu_.dma_wait();
    for (uint32_t s : fillNow_) {
      GuestSlot &g = expertGuest_[s];
      if (g.unit < 0 || g.dead)
        continue;
      g.live = true;
      const size_t u = size_t(g.unit);
      uint64_t at = g.off;
      for (uint32_t t = 0; t < 3; ++t) {
        const size_t row = (u / X * 3 + t) * X + u % X;
        tbl[row] = expertTblHost_[row] = g.buf.address + at;
        at += pad64(expertUnit_[u].bytes[t]);
      }
    }
    fillNow_.clear();
    gpu_.dma_publish();
    gpu_.begin();
    gpu_.copy(expertTblStage_, 0, expertTbl_, 0, expertTblHost_.size() * 8);
    gpu_.barrier();
    gpu_.submit_wait();
    if (fillQueue_.empty())
      qwen4_guests_check("fill");
  }
  if (fillQueue_.empty() || !units)
    return;
  gpu_.dma_begin();
  while (units && !fillQueue_.empty()) {
    const uint32_t s = fillQueue_.back();
    fillQueue_.pop_back();
    const GuestSlot &g = expertGuest_[s];
    if (g.unit < 0 || g.dead || g.live)
      continue;
    const ExpertUnit &eu = expertUnit_[size_t(g.unit)];
    uint64_t at = g.off;
    for (uint32_t t = 0; t < 3; ++t) {
      gpu_.dma_copy(expertHost_[eu.arena], eu.off[t], g.buf, at, pad64(eu.bytes[t]));
      at += pad64(eu.bytes[t]);
    }
    fillNow_.push_back(s);
    --units;
  }
  gpu_.dma_submit(true);
}

void Model::qwen4_guests_fill_end() {
  fillQueue_.clear();
  if (!fillNow_.empty())
    qwen4_guests_fill_step(0);
}

void Model::qwen4_guests_fill(bool later) {
  static const bool laterOk = !(std::getenv("ENGINE_FILL_LATER") && std::getenv("ENGINE_FILL_LATER")[0] == '0');
  qwen4_guests_fill_end();
  if (later && laterOk && gpu_.has_dma()) // slots not in use: the units they kept are not owed anything
    for (GuestSlot &g : expertGuest_)
      if (!g.live && !g.dead && g.unit >= 0) {
        expertUnit_[size_t(g.unit)].guest = -1;
        g.unit = -1;
      }
  size_t idle = 0, empty = 0;
  for (const GuestSlot &g : expertGuest_) {
    if (g.dead) continue;
    idle += !g.live;
    empty += g.unit < 0;
  }
  if (!idle)
    return;
  const uint32_t X = ck_.config().experts;
  std::vector<uint32_t> cand;
  if (empty) {
    for (size_t u = 0; u < expertUnit_.size(); ++u)
      if (!expertUnit_[u].vram && expertUnit_[u].guest < 0)
        cand.push_back(uint32_t(u));
    const size_t n = std::min(empty, cand.size());
    std::partial_sort(cand.begin(), cand.begin() + long(n), cand.end(),
                      [&](uint32_t a, uint32_t b) { return expertHeat_[a] > expertHeat_[b]; });
    cand.resize(n);
  }
  size_t next = 0;
  if (later && laterOk && gpu_.has_dma()) {
    for (size_t s = 0; s < expertGuest_.size(); ++s) {
      GuestSlot &g = expertGuest_[s];
      if (g.live || g.dead)
        continue;
      if (g.unit < 0) {
        if (next >= cand.size())
          continue;
        g.unit = int32_t(cand[next++]);
        expertUnit_[size_t(g.unit)].guest = int32_t(s);
      }
      fillQueue_.push_back(uint32_t(s));
    }
    std::sort(fillQueue_.begin(), fillQueue_.end(), [&](uint32_t a, uint32_t b) {
      return expertHeat_[size_t(expertGuest_[a].unit)] < expertHeat_[size_t(expertGuest_[b].unit)];
    });
    qwen4_guests_fill_step(192);
    return;
  }
  uint64_t *tbl = static_cast<uint64_t *>(expertTblStage_.map);
  gpu_.begin();
  for (size_t s = 0; s < expertGuest_.size(); ++s) {
    GuestSlot &g = expertGuest_[s];
    if (g.live || g.dead)
      continue;
    if (g.unit < 0) {
      if (next >= cand.size())
        continue;
      g.unit = int32_t(cand[next++]);
      expertUnit_[size_t(g.unit)].guest = int32_t(s);
    }
    g.live = true;
    const size_t u = size_t(g.unit);
    const ExpertUnit &eu = expertUnit_[u];
    uint64_t at = g.off;
    for (uint32_t t = 0; t < 3; ++t) {
      gpu_.copy(expertHost_[eu.arena], eu.off[t], g.buf, at, pad64(eu.bytes[t]));
      const size_t row = (u / X * 3 + t) * X + u % X;
      tbl[row] = expertTblHost_[row] = g.buf.address + at;
      at += pad64(eu.bytes[t]);
    }
  }
  gpu_.barrier();
  gpu_.copy(expertTblStage_, 0, expertTbl_, 0, expertTblHost_.size() * 8);
  gpu_.barrier();
  gpu_.submit_wait();
  qwen4_guests_check("fill");
}

// ENGINE_GUEST_CHECK=1: read every live guest back and compare it with the
// unit in host memory (something wrote into lent memory if they differ).
void Model::qwen4_guests_check(const char *when) {
  static const bool on = std::getenv("ENGINE_GUEST_CHECK") != nullptr;
  if (!on)
    return;
  std::vector<uint8_t> tmp;
  size_t live = 0, bad = 0;
  for (const GuestSlot &g : expertGuest_) {
    if (!g.live || g.unit < 0)
      continue;
    ++live;
    const ExpertUnit &eu = expertUnit_[size_t(g.unit)];
    uint64_t at = g.off;
    bool same = true;
    for (uint32_t t = 0; t < 3; ++t) {
      tmp.resize(eu.bytes[t]);
      gpu_.download(g.buf, at, tmp.data(), eu.bytes[t]);
      same = same && std::memcmp(tmp.data(), static_cast<const uint8_t *>(expertHost_[eu.arena].map) + eu.off[t],
                                 eu.bytes[t]) == 0;
      at += pad64(eu.bytes[t]);
    }
    if (!same) {
      ++bad;
      if (bad <= 4)
        std::fprintf(stderr, "guest check (%s): slot at %s+%llu (row %u) differs from unit %d\n", when,
                     g.inBatch ? "scratch" : "store", (unsigned long long)g.off, g.row0, g.unit);
    }
  }
  std::fprintf(stderr, "guest check (%s): %zu live, %zu differ\n", when, live, bad);
}

// Point the guests' table rows back at host memory: their slots are about to be used.
void Model::qwen4_guests_evict(bool storeToo, uint32_t batchRows, uint64_t storeBytes, uint64_t stageBytes) {
  qwen4_guests_fill_end(); // a prefill starts: slots still waiting stay empty until the next fill
  const uint32_t X = ck_.config().experts;
  uint64_t *tbl = expertGuest_.empty() ? nullptr : static_cast<uint64_t *>(expertTblStage_.map);
  size_t n = 0;
  for (GuestSlot &g : expertGuest_) {
    if (!g.live || !(g.inBatch ? g.row0 < batchRows
                               : storeToo && g.off < (g.buf.buffer == prefillStore_.buffer ? storeBytes
                                                      : g.arena < 0                        ? stageBytes
                                                                                           : 0ull)))
      continue;
    g.live = false;
    ++n;
    if (g.unit < 0)
      continue;
    const size_t u = size_t(g.unit);
    const ExpertUnit &eu = expertUnit_[u];
    for (uint32_t t = 0; t < 3; ++t) {
      const size_t row = (u / X * 3 + t) * X + u % X;
      tbl[row] = expertTblHost_[row] = (expertHost_[eu.arena].address + eu.off[t]) | 1u;
    }
  }
  if (n)
    gpu_.upload(expertTbl_, 0, expertTblHost_.data(), expertTblHost_.size() * 8);
}

void Model::qwen4_log_experts(uint32_t layer, const vk::Buffer &src, uint64_t off, uint32_t n, bool counts) {
  if (!expertLog_.buffer || layer >= expertLogKind_.size() || n == 0 || n > 256u)
    return;
  gpu_.copy(src, off, expertLog_, uint64_t(layer) * 1024u, uint64_t(n) * 4u);
  expertLogKind_[layer] = counts ? 2 : 1;
  expertLogN_[layer] = n;
}

void Model::qwen4_expert_cache_tick(bool beside, bool countOnly) {
  if (!expertLog_.buffer)
    return;
  const auto &c = ck_.config();
  const uint32_t X = c.experts, E = c.topK;
  const uint32_t *log = static_cast<const uint32_t *>(expertLog_.map);
  std::vector<uint32_t> wanted; // units picked while in host memory
  uint32_t tokens = 0;
  bool bulk = false, mainLayers = false;
  const bool filling = !fillQueue_.empty() || !fillNow_.empty();
  for (uint32_t l = 0; l < expertLogKind_.size(); ++l) {
    const uint8_t kind = expertLogKind_[l];
    if (!kind || (beside && l >= c.layers))
      continue;
    mainLayers |= l < c.layers;
    expertLogKind_[l] = 0;
    const uint32_t *row = log + size_t(l) * 256u;
    uint64_t picks = 0;
    auto use = [&](uint32_t e, uint32_t times) {
      const size_t u = size_t(l) * X + e;
      expertHeat_[u] += expertHeatInc_ * times;
      const bool served = expert_served(expertUnit_[u]);
      (served ? expertHits_ : expertMisses_) += times;
      if (!served && !(filling && expertUnit_[u].guest >= 0)) // (else: on its way in)
        (l >= c.layers ? draftWanted_ : wanted).push_back(uint32_t(u));
      picks += times;
    };
    if (kind == 1) {
      for (uint32_t j = 0; j < expertLogN_[l]; ++j)
        if (row[j] < X)
          use(row[j], 1);
    } else {
      bulk = true;
      for (uint32_t e = 0; e < X && e < expertLogN_[l]; ++e)
        if (row[e])
          use(e, row[e]);
      // ENGINE_MOE_HIST=1: how a reading step's tokens spread over the experts (every
      // 40 layer-steps): experts by tokens, and 64-token GEMM tiles by how full they are.
      static const bool moeHist = std::getenv("ENGINE_MOE_HIST") != nullptr;
      if (moeHist) {
        static uint64_t eb[7] = {}, tiles = 0, tileTok = 0, tilesLow = 0, steps = 0;
        static const uint32_t edge[6] = {1, 5, 17, 65, 129, 257};
        for (uint32_t e = 0; e < X && e < expertLogN_[l]; ++e) {
          const uint32_t n = row[e];
          uint32_t b = 0;
          while (b < 6 && n >= edge[b]) ++b;
          ++eb[b];
          for (uint32_t t0 = 0; t0 < n; t0 += 64) {
            const uint32_t m = std::min(64u, n - t0);
            ++tiles, tileTok += m, tilesLow += m <= 16;
          }
        }
        if (++steps % 40 == 0) {
          const double all = double(eb[0] + eb[1] + eb[2] + eb[3] + eb[4] + eb[5] + eb[6]);
          std::fprintf(stderr, "moe hist (%llu layer-steps): experts with 0 tokens %.1f%%, 1-4 %.1f%%, 5-16 %.1f%%, 17-64 %.1f%%, 65-128 %.1f%%, "
                               "129-256 %.1f%%, 257+ %.1f%% | 64-token tiles %.1f tokens full on average, %.1f%% hold 16 or fewer\n",
                       (unsigned long long)steps, 100 * eb[0] / all, 100 * eb[1] / all, 100 * eb[2] / all, 100 * eb[3] / all, 100 * eb[4] / all,
                       100 * eb[5] / all, 100 * eb[6] / all, double(tileTok) / double(tiles), 100.0 * tilesLow / double(tiles));
        }
      }
    }
    tokens = std::max<uint32_t>(tokens, uint32_t(picks / std::max(1u, E)));
  }
  // Drafts are counted one by one (each overwrites the picks of the one before);
  // what they missed is swapped in by the next tick that moves anything.
  if (!beside && !countOnly && !draftWanted_.empty()) {
    for (uint32_t u : draftWanted_)
      if (!expert_served(expertUnit_[u])) wanted.push_back(u);
    draftWanted_.clear();
    tokens = std::max(tokens, 1u);
  }
  if (!tokens)
    return;
  if (mainLayers) // (the draft head's picks alone are part of a round already counted)
    ++expertTicks_;
  if (mainLayers && (expertTicks_ & 15u) == 0)
    qwen4_guests_check("tick");
  // Older uses fade: half as heavy after ENGINE_EXPERT_HALFLIFE tokens. 300 by
  // default: on the same six prompts through the server, 1,000 wrote 30.4 and
  // 29.8 tok/s (1K and 6K medians), 300 wrote 33.2 and 31.0, 3,000 28.9 and 27.8.
  static const double halfLife = [] {
    const char *hl = std::getenv("ENGINE_EXPERT_HALFLIFE");
    return (hl && hl[0]) ? std::max(1.0, std::atof(hl)) : 300.0;
  }();
  if (mainLayers)
    expertHeatInc_ *= std::pow(2.0, double(tokens) / halfLife);
  if (expertHeatInc_ > 1e9) {
    for (double &h : expertHeat_)
      h /= expertHeatInc_;
    expertHeatInc_ = 1.0;
  }
  if (mainLayers && std::getenv("ENGINE_PLACEMENT_LOG") && (expertTicks_ & 63u) == 0) {
    static uint64_t h0 = 0, m0 = 0;
    std::fprintf(stderr, "experts: %.1f%% of reads from VRAM in the last 64 steps (%.1f%% overall), %llu swaps\n",
                 100.0 * double(expertHits_ - h0) / double(std::max<uint64_t>(1, expertHits_ - h0 + expertMisses_ - m0)),
                 100.0 * double(expertHits_) / double(std::max<uint64_t>(1, expertHits_ + expertMisses_)),
                 (unsigned long long)expertSwaps_);
    h0 = expertHits_;
    m0 = expertMisses_;
  }
  if (wanted.empty() || countOnly || (beside && filling)) // the copy queue is busy with what is used most
    return;
  std::sort(wanted.begin(), wanted.end());
  wanted.erase(std::unique(wanted.begin(), wanted.end()), wanted.end());
  std::sort(wanted.begin(), wanted.end(), [&](uint32_t a, uint32_t b) { return expertHeat_[a] > expertHeat_[b]; });
  // A swap is one or two 1.15 MiB copies over the bus (0.17 ms into a guest
  // slot, 0.35 ms into an arena): up to 48 a step, and more after a prefill
  // chunk, which shows what the prompt uses.
  size_t maxSwaps = 48;
  if (const char *ms = std::getenv("ENGINE_EXPERT_SWAPS"); ms && ms[0])
    maxSwaps = size_t(std::strtoull(ms, nullptr, 10));
  if (bulk) {
    maxSwaps = maxSwaps ? 256 : 0;
    if (const char *ms = std::getenv("ENGINE_EXPERT_BULK_SWAPS"); ms && ms[0])
      maxSwaps = size_t(std::strtoull(ms, nullptr, 10));
  }
  maxSwaps = std::min(maxSwaps, wanted.size());
  if (!maxSwaps)
    return;
  std::vector<uint32_t> victims;
  victims.reserve(expertUnit_.size() / 3);
  for (size_t u = 0; u < expertUnit_.size(); ++u)
    if (expert_served(expertUnit_[u]) && !(beside && u / X >= c.layers))
      victims.push_back(uint32_t(u));
  maxSwaps = std::min(maxSwaps, victims.size());
  if (!maxSwaps)
    return;
  std::partial_sort(victims.begin(), victims.begin() + long(maxSwaps), victims.end(),
                    [&](uint32_t a, uint32_t b) { return expertHeat_[a] < expertHeat_[b]; });
  uint64_t *tbl = static_cast<uint64_t *>(expertTblStage_.map);
  bool recording = false;
  auto start = [&] { beside ? gpu_.dma_begin() : gpu_.begin(); };
  auto copy = [&](const vk::Buffer &src, uint64_t so, const vk::Buffer &dst, uint64_t dof, uint64_t n) {
    beside ? gpu_.dma_copy(src, so, dst, dof, n) : gpu_.copy(src, so, dst, dof, n);
  };
  auto fence = [&] { beside ? gpu_.dma_barrier() : gpu_.barrier(); };
  for (size_t i = 0; i < maxSwaps; ++i) {
    const uint32_t hu = wanted[i], vu = victims[i];
    // Worth the two copies only when clearly more used than what it evicts.
    static const double margin = [] {
      const char *mg = std::getenv("ENGINE_EXPERT_MARGIN");
      return (mg && mg[0]) ? std::atof(mg) : 1.0;
    }();
    if (expertHeat_[hu] < expertHeat_[vu] * margin + expertHeatInc_)
      break;
    ExpertUnit &h = expertUnit_[hu], &v = expertUnit_[vu];
    if (v.guest >= 0) { // a guest gives its slot up for nothing: one copy in, no copy out
      if (!recording) {
        start();
        recording = true;
      }
      GuestSlot &g = expertGuest_[size_t(v.guest)];
      if (h.guest >= 0) // (kept a slot through a prefill, not live) cannot happen while guests are live
        expertGuest_[size_t(h.guest)].unit = -1;
      uint64_t at = g.off;
      for (uint32_t t = 0; t < 3; ++t) {
        copy(expertHost_[h.arena], h.off[t], g.buf, at, pad64(h.bytes[t]));
        const size_t rh = (size_t(hu) / X * 3 + t) * X + hu % X, rv = (size_t(vu) / X * 3 + t) * X + vu % X;
        tbl[rh] = expertTblHost_[rh] = g.buf.address + at;
        tbl[rv] = expertTblHost_[rv] = (expertHost_[v.arena].address + v.off[t]) | 1u;
        copy(expertTblStage_, rh * 8, expertTbl_, rh * 8, 8);
        copy(expertTblStage_, rv * 8, expertTbl_, rv * 8, 8);
        at += pad64(h.bytes[t]);
      }
      fence();
      g.unit = int32_t(hu);
      h.guest = v.guest;
      v.guest = -1;
      ++expertSwaps_;
      continue;
    }
    if (h.bytes[0] != v.bytes[0] || h.bytes[1] != v.bytes[1] || h.bytes[2] != v.bytes[2])
      continue;
    if (!recording) {
      start();
      recording = true;
    }
    if (h.guest >= 0) { // moving into VRAM for good: its guest slot is free again
      expertGuest_[size_t(h.guest)].unit = -1;
      h.guest = -1;
    }
    const vk::Buffer &vb = expertVram_[v.arena], &hb = expertHost_[h.arena];
    uint64_t tmpAt = 0;
    for (uint32_t t = 0; t < 3; ++t) { // the VRAM unit steps aside
      copy(vb, v.off[t], expertSwapTmp_, tmpAt, v.bytes[t]);
      tmpAt += (uint64_t(v.bytes[t]) + 63) & ~uint64_t(63);
    }
    fence();
    for (uint32_t t = 0; t < 3; ++t)
      copy(hb, h.off[t], vb, v.off[t], h.bytes[t]);
    fence();
    tmpAt = 0;
    for (uint32_t t = 0; t < 3; ++t) {
      copy(expertSwapTmp_, tmpAt, hb, h.off[t], v.bytes[t]);
      tmpAt += (uint64_t(v.bytes[t]) + 63) & ~uint64_t(63);
    }
    fence();
    std::swap(h.vram, v.vram);
    std::swap(h.arena, v.arena);
    for (uint32_t t = 0; t < 3; ++t) {
      std::swap(h.off[t], v.off[t]);
      const size_t rh = (size_t(hu) / X * 3 + t) * X + hu % X, rv = (size_t(vu) / X * 3 + t) * X + vu % X;
      tbl[rh] = expertTblHost_[rh] = expertVram_[h.arena].address + h.off[t];
      tbl[rv] = expertTblHost_[rv] = (expertHost_[v.arena].address + v.off[t]) | 1u;
      copy(expertTblStage_, rh * 8, expertTbl_, rh * 8, 8);
      copy(expertTblStage_, rv * 8, expertTbl_, rv * 8, 8);
    }
    ++expertSwaps_;
  }
  if (recording) {
    if (beside) {
      gpu_.dma_submit();
    } else {
      gpu_.barrier();
      gpu_.submit_wait();
    }
  }
}

void Model::qwen4_alloc_batch() {
  const auto &c = ck_.config();
  const uint64_t B = opt_.chunk, H = c.hidden, HC = c.hcCount, HCD = HC * H;
  const uint64_t E = c.topK, F = c.expertFf;
  const uint32_t maxChunks = (opt_.capacity + AttnChunk - 1) / AttnChunk;
  const uint32_t maxPools = (opt_.capacity + 3u) / 4u;
  uint64_t at = 0;
  auto region = [&](const char *name, uint64_t bytes) {
    boff_[name] = at;
    at += (bytes + 255) & ~uint64_t(255);
  };
  region("res", B * HCD * 4);
  region("xn", B * HCD * 4);
  region("cur", B * H * 4);
  region("xrot", B * H * 4);
  region("hc_di", B * (c.hcLowrank + HC) * 4);
  region("hc_lo", B * c.hcLowrank * 4);
  region("hc_inj", B * HC * 4);
  region("hc_inj2", B * HC * 4);
  region("hc_gate", B * HCD * 4);
  region("ple_emb", B * H * 4);
  region("ple_key", B * HCD * 4);
  region("ple_val", B * H * 4);
  region("ple_gated", B * HCD * 4);
  region("ple_norm", B * HCD * 4);
  region("recd", std::max<uint64_t>(4 * B * Rec4k, B * Rec8k));
  region("ucols", 2 * 4 * (8192 + 1));
  region("wu", WuBytes);
  region("rece", E * B * Rec4k);
  region("big", B * 12288 * 4);
  region("z", B * 4096 * 4);
  region("conv", B * 8192 * 4);
  region("ab", B * 64 * 4);
  region("gated", B * 4096 * 4);
  region("q", B * c.heads * 256 * 4);
  region("qh", B * c.heads * 256 * 2);
  region("iqk", B * 640 * 4);
  region("iqr", B * 4 * 128 * 2);
  region("qsa_scores", uint64_t(QsaBatch) * maxPools * 4);
  region("qsa_sel", uint64_t(QsaMaxBatch) * QsaTopPools * 4);
  region("qsa_union", uint64_t(QsaMaxBatch / 16u) * QsaMaxUnion * 8);
  region("qsa_union_cnt", uint64_t(QsaMaxBatch / 16u) * 4);
  // Dense attention only covers the first 2,051 positions here (sparse after),
  // so neither use grows with the capacity: verify has at most 17 chunks of
  // 128 keys, and fa_splits() never asks for more than the 32,768-position
  // size (it splits chunks under 384 tokens, 6 ways at most). Sized by
  // capacity this region was 270 MiB of VRAM at 131,072 positions.
  const uint64_t partVerify = uint64_t(MaxVerify) * c.heads * std::min<uint32_t>(maxChunks, 32u) * 258 * 4;
  const uint64_t partFa = uint64_t(32u) * c.heads * std::min<uint32_t>((opt_.capacity + 255u) / 256u, 128u) * 258 * 4;
  region("part", std::max(partVerify, partFa));
  region("attn_o", B * c.heads * 256 * 4);
  region("tmp", B * H * 4);
  region("rlog", B * (c.experts + 1) * 4);
  region("sel", B * E * 4);
  region("wts", B * (E + 1) * 4);
  region("cnt", c.experts * 4);
  region("off", c.experts * 4);
  region("actExp", c.experts * 4);
  region("tiles", (c.experts + (B * E) / 64 + 64) * 4);
  region("ind", 24 * 4);
  region("smallExp", uint64_t(c.experts) * 4);
  region("sind", 8 * 4);
  region("cpuRows", cpux::MaxRows * 4);
  region("cpuBad", 8);
  region("cpuChk", std::getenv("ENGINE_CPU_CHECK") ? uint64_t(MaxVerify) * c.topK * std::max(2 * c.expertFf, c.hidden) * 4 : 4);
  region("rtok", B * E * 4);
  region("rexp", B * E * 4);
  region("pos", B * E * 4);
  region("gu", B * E * 2 * F * 4);
  region("yd", B * E * H * 4);
  region("gus", B * 2 * F * 4);
  region("ys", B * H * 4);
  region("mtp_emb", B * H * 4);
  region("mtp_cat", B * HC * 2 * H * 4);
  batch_ = gpu_.alloc(at, "qwen4 prefill scratch");
  // Regions a kernel indexes by token row: outside a prefill only the first
  // MaxVerify rows are used, so the rest can hold guest copies of experts
  // (qwen4_guests_*). ENGINE_GUEST_CHECK=1 reads the guests back every 16
  // steps and reports any that something wrote over.
  batchLend_.clear();
  if (batch_.deviceLocal)
    // "conv" is lent from row 256 only: qwen4_verify_commit replays the GDN
    // layers into its first 30 * MaxVerify rows (the others from row 64).
    for (const char *nm : {"res", "xn", "hc_gate", "ple_key", "ple_gated", "ple_norm", "big", "gu", "yd",
                           "mtp_cat", "q", "attn_o", "z", "gated", "qh", "rece", "conv",
                           "cur", "xrot", "tmp", "gus", "ys", "ple_val"}) {
      auto it = boff_.find(nm);
      auto nx = std::next(it);
      uint64_t end = at;
      for (const auto &kv : boff_) // the region ends where the next one by offset starts
        if (kv.second > it->second && kv.second < end) end = kv.second;
      (void)nx;
      const uint64_t bytes = end - it->second;
      batchLend_.push_back({it->second, bytes, bytes / B, std::strcmp(nm, "conv") == 0 ? 256u : 64u});
      if (std::getenv("ENGINE_PLACEMENT_LOG"))
        std::fprintf(stderr, "  scratch region %-10s at %llu, %llu bytes a row\n", nm,
                     (unsigned long long)it->second, (unsigned long long)(bytes / B));
    }
}

void Model::qwen4_ensure_qsa(uint32_t needPositions) {
  if (!qsaRawK_.sparse || needPositions <= qsaCommitted_)
    return;
  constexpr uint32_t SlabTokens = 1024;
  uint32_t target = ((needPositions + SlabTokens - 1) / SlabTokens) * SlabTokens;
  if (target > opt_.capacity) target = opt_.capacity;
  if (target <= qsaCommitted_) return;
  gpu_.bind_sparse_slices(qsaRawK_, qsaLayers_, uint64_t(opt_.capacity) * 256u,
                          uint64_t(qsaCommitted_) * 256u, uint64_t(target) * 256u, "qsa rawK slab");
  gpu_.bind_sparse_slices(qsaPooledK_, qsaLayers_, uint64_t(opt_.capacity / 4u) * 256u,
                          uint64_t(qsaCommitted_ / 4u) * 256u, uint64_t(target / 4u) * 256u, "qsa pool slab");
  qsaCommitted_ = target;
}

void Model::qwen4_reset(bool keepKv) {
  pos_ = 0;
  if (!keepKv && kvCommitted_ > 16384u && expertTblStage_.buffer) { // a long context ends: its VRAM goes back to the experts
    qwen4_trim_kv();
    qwen4_restore_prefill();
    qwen4_guest_arenas_grow();
    // (filled at the end of the prefill that follows; doing it here cost 0.5 s
    // for guests the prefill evicts again)
  }
  mropeActive_ = false;
  ropeDelta_ = 0;
  ropeCoords_.clear();
  pleTokenRing_[0] = ple::missing_token;
  pleTokenRing_[1] = ple::missing_token;
  lastLogits_.clear();
  gpu_.fill_zero(state_);
  if (keepKv) // positions past the new pos_ are never read (see restore)
    return;
  if (kv_sparse()) {
    if (kvCommitted_ > 0)
      for (uint32_t p = 0; p < kv_part_count(); ++p)
        gpu_.fill_zero_slices(kv_part(p), kv_part_slices(), uint64_t(opt_.capacity) * kvElemBytes_,
                              uint64_t(kvCommitted_) * kvElemBytes_);
  } else {
    gpu_.fill_zero(kv_);
  }
  if (qsaRawK_.sparse) {
    if (qsaCommitted_ > 0) {
      gpu_.fill_zero_slices(qsaRawK_, qsaLayers_, uint64_t(opt_.capacity) * 256u,
                            uint64_t(qsaCommitted_) * 256u);
      gpu_.fill_zero_slices(qsaPooledK_, qsaLayers_, uint64_t(opt_.capacity / 4u) * 256u,
                            uint64_t(qsaCommitted_ / 4u) * 256u);
    }
  } else {
    gpu_.fill_zero(qsaRawK_);
    gpu_.fill_zero(qsaPooledK_);
  }
}

// A 6-bit weight's INT8 rows, for the GEMM of a reading step: unpacked into
// dense6Tmp_, which holds one matrix (the delta net's input, 24 MiB). Other
// weights: their own address.
uint64_t Model::dense6_unpack(const sq::Weight &w) {
  if (!w.packed6)
    return addr(w.core);
  const uint64_t bytes = w.n * w.k;
  if (dense6Tmp_.size < bytes) {
    if (dense6Tmp_.buffer)
      throw sq::Error("dense6: the unpacking buffer is smaller than " + w.name);
    dense6Tmp_ = gpu_.alloc(bytes, "6-bit weights unpacked"); // normally done before the experts are placed
  }
  gpu_.barrier(); // the last user of the buffer is done
  struct { uint64_t src, dst; uint32_t groups, pad; } u{addr(w.core), dense6Tmp_.address, uint32_t(bytes / 16), 0};
  gpu_.dispatch(pipe_.at("i6_unpack"), u, (u.groups + 255) / 256); // at most 6,144 workgroups
  gpu_.barrier();
  return dense6Tmp_.address;
}

void Model::qwen4_linear(const std::string &name, uint64_t in, uint32_t T, uint64_t y,
                         uint32_t ldy, uint32_t split, uint64_t y2, uint32_t ldy2,
                         bool batchMode, bool verifyMode, bool inFp16, bool outFp16,
                         bool swiglu, uint32_t xStride) {
  const sq::Weight &w = ck_.weight(name);
  if (w.codec != sq::Codec::I8)
    throw sq::Error("qwen4_linear: expected I8 on " + name);
  const uint32_t K = uint32_t(w.k), N = uint32_t(w.n);
  const uint64_t rowBytes = w.packed6 ? uint64_t(K) / 4 * 3 : K; // 6-bit rows: i6.glsl
  const uint32_t recStride = (K > 4096u) ? Rec8k : Rec4k;
  const uint64_t siAddr = unitInScale_.count(w.name) ? 0ull : addr(w.inputScale);
  const uint64_t signs = w.rotated ? addr(w.signs) : 0ull;
  const uint32_t xs = xStride ? xStride : K;
  const std::string qKey = std::string(swiglu ? "quant_swiglu" : "quant") +
                           (inFp16 ? "_h_" : "_") + std::to_string(K);

  if (!batchMode && !verifyMode) {
    // T == 1 decode (or T == 4 for MTP eh_proj when T > 1 uses verify path)
    const uint64_t recs = scratch_.address + off_["a8"];
    QuantPush q{in, signs, siAddr, 0, 0, 0, recs, K, xs, 0, 0, recStride};
    gpu_.dispatch(pipe_.at(qKey), q, T);
    gpu_.barrier();
    const bool use16 = (K <= 512u) && !w.packed6;
    const auto &gp = pipe_.at(w.packed6 ? "gemv_i6" : use16 ? "gemv_i8_16" : "gemv_i8");
    const uint32_t rowsPerWg = use16 ? 8u : 4u;
    auto run = [&](uint64_t a, uint64_t b, uint64_t dst, uint32_t ld, uint64_t origin) {
      if (a >= b) return;
      GemvI8Push g{addr(w.core) + a * rowBytes, recs, addr(w.outputScale) + a * 2,
                   dst + (a - origin) * 4, 0, K, uint32_t(b - a), recStride, ld};
      gpu_.dispatch(gp, g, uint32_t((b - a + rowsPerWg - 1) / rowsPerWg), T);
    };
    if (split == 0) run(0, N, y, ldy, 0);
    else { run(0, split, y, ldy, 0); run(split, N, y2, ldy2, split); }
    return;
  }

  if (verifyMode) {
    const uint64_t recs = batch_.address + boff_["recd"];
    QuantPush q{in, signs, siAddr, 0, 0, 0, recs, K, xs, 0, 0, recStride};
    gpu_.dispatch(pipe_.at(qKey), q, T);
    gpu_.barrier();
    auto run = [&](uint64_t a, uint64_t b, uint64_t dst, uint32_t ld, uint64_t origin) {
      if (a >= b) return;
      const std::string key = (w.packed6 ? "gemv_i6_b" : "gemv_i8_b") + std::to_string(T);
      const bool wide = b - a > 4096u;
      const bool twoRows = w.packed6 && b - a >= 4096u && pipe_.count(key + "_2r"); // 4,096 rows: 3-6% too
      const bool ldsCodes = !w.packed6 && wide && K == 2048u && pipe_.count(key + "_lds");
      const auto &gp = pipe_.at(twoRows ? key + "_2r" : ldsCodes ? key + "_lds" : key + (!w.packed6 && wide ? "_wide" : ""));
      GemvI8BPush g{addr(w.core) + a * rowBytes, recs, addr(w.outputScale) + a * 2,
                    dst + (a - origin) * 4, K, uint32_t(b - a), recStride, ld};
      gpu_.dispatch(gp, g, uint32_t((b - a + (twoRows || ldsCodes ? 7 : 3)) / (twoRows || ldsCodes ? 8 : 4)));
    };
    if (split == 0) run(0, N, y, ldy, 0);
    else { run(0, split, y, ldy, 0); run(split, N, y2, ldy2, split); }
    return;
  }

  // Prefill GEMM path (batchMode == true)
  const uint64_t BA = batch_.address;
  const uint64_t recs = BA + boff_["recd"];
  const uint64_t ucols = BA + boff_["ucols"];
  const uint64_t wu = BA + boff_["wu"];
  QuantPush q{in, signs, siAddr, 0, 0, 0, recs, K, xs, 0, 0, recStride};
  gpu_.dispatch(pipe_.at(qKey), q, T);
  gpu_.barrier();

  const uint64_t core = dense6_unpack(w);
  struct { uint64_t a8, ucols; uint32_t T, K; } un{recs, ucols, T, K};
  gpu_.dispatch(pipe_.at(K > 4096u ? "outlier_union_8k" : "outlier_union"), un, 1);
  gpu_.barrier();
  struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } ga{core, ucols, wu, K, 0, N};
  gpu_.dispatch(pipe_["outlier_gather"], ga, (N + 31u) / 32u, K / 32u);
  gpu_.barrier();

  const bool use128 = gpu_.info().cooperativeMatrix && (T >= 128u);
  const std::string gp = use128
      ? (K > 4096u ? "gemm_i8_128_8k" : (outFp16 ? "gemm_i8_128_h" : "gemm_i8_128"))
      : (K > 4096u ? "gemm8_32_8k" : (outFp16 ? "gemm8_32_h" : "gemm8_32"));
  const uint32_t tm = use128 ? 128u : 64u;
  auto run = [&](uint64_t a, uint64_t b, uint64_t dst, uint32_t ld, uint64_t origin) {
    if (a >= b) return;
    GemmPush g{core, recs, addr(w.outputScale), dst, 0, 0, wu, 0,
               K, uint32_t(b - a), 0, uint32_t(a), T, ld, uint32_t(a - origin), N, 0};
    gpu_.dispatch(pipe_.at(gp), g, uint32_t((b - a + 127) / 128), (T + tm - 1) / tm, 1);
  };
  if (split == 0) run(0, N, y, ldy, 0);
  else { run(0, split, y, ldy, 0); run(split, N, y2, ldy2, split); }
}

// The small-batch recurrence: one workgroup a head, or gdnSplit_ a head and then the
// output norm and gate apart (gdn_norm_gate) when there is an output.
void Model::qwen4_gdn_rec(const void *push) {
  const RecSPush &rc = *static_cast<const RecSPush *>(push);
  gpu_.dispatch(pipe_["gdn_rec_s_q4"], rc, rc.vHeads * gdnSplit_);
  if (gdnSplit_ > 1u && rc.out != 0ull) {
    gpu_.barrier();
    GdnNormPush np{rc.out, rc.normW, rc.gate, rc.vHeads, rc.gateStride, rc.eps};
    gpu_.dispatch(pipe_["gdn_norm_gate"], np, rc.vHeads, rc.T);
  }
}

void Model::qwen4_hc_mix(const std::string &prefix, bool hasInject, uint64_t xn, uint32_t T,
                         uint64_t curOut, uint64_t injOut, bool batchMode, bool verifyMode,
                         bool a8Ready, bool outFp16) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, HC = c.hcCount, LR = c.hcLowrank, HCD = HC * H;
  const uint64_t base = (batchMode || verifyMode) ? batch_.address : scratch_.address;
  const auto &om = (batchMode || verifyMode) ? boff_ : off_;
  uint64_t di = base + om.at("hc_di");
  const uint32_t diRows = hasInject ? (LR + HC) : LR;
  const std::string downName = prefix + (hasInject ? ".down_inject" : ".down");
  const sq::Weight &wd = ck_.weight(downName);
  const sq::Weight &wuW = ck_.weight(prefix + ".up");
  const uint64_t recs = base + om.at((batchMode || verifyMode) ? "recd" : "a8");

  if (!a8Ready || wd.rotated || !unitInScale_.count(wd.name)) {
    const uint64_t siAddr = unitInScale_.count(wd.name) ? 0ull : addr(wd.inputScale);
    const uint64_t signs = wd.rotated ? addr(wd.signs) : 0ull;
    QuantPush q{xn, signs, siAddr, 0, 0, 0, recs, HCD, HCD, 0, 0, Rec8k};
    gpu_.dispatch(pipe_["quant_h_8192"], q, T);
    gpu_.barrier();
  }

  if (batchMode) {
    const uint64_t ucols = base + om.at("ucols");
    const uint64_t wu = base + om.at("wu");
    // ENGINE_HC_STAMPS=1 (with --timing): the batch path's steps timed apart
    static const bool hcStamps = std::getenv("ENGINE_HC_STAMPS") != nullptr;
    auto hs = [&](const char *n) { if (hcStamps && opt_.timing) stamp(n); };
    hs("hc.before");

    hs("hc.b.quant");
    struct { uint64_t a8, ucols; uint32_t T, K; } un{recs, ucols, T, HCD};
    gpu_.dispatch(pipe_["outlier_union_8k"], un, 1);
    gpu_.barrier();
    hs("hc.b.union8k");
    struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } ga{addr(wd.core), ucols, wu, HCD, 0, LR};
    gpu_.dispatch(pipe_["outlier_gather"], ga, (LR + 31u) / 32u, HCD / 32u);
    gpu_.barrier();
    hs("hc.b.gather8k");

    const bool use128 = gpu_.info().cooperativeMatrix && (T >= 128u);
    const uint32_t tm = use128 ? 128u : 64u;
    GemmPush g{addr(wd.core), recs, addr(wd.outputScale), di, 0, 0, wu, 0,
               HCD, LR, 0, 0, T, LR, 0, LR, 0};
    gpu_.dispatch(pipe_.at(use128 ? "gemm_i8_128_8k" : "gemm8_32_8k"), g, (LR + 127u) / 128u, (T + tm - 1u) / tm, 1);
    if (hasInject && injOut != 0ull) {
      HcInjectPush gi{addr(wd.core) + uint64_t(LR) * HCD, recs, addr(wd.outputScale) + uint64_t(LR) * 2u,
                      injOut, HCD, T, Rec8k, 1.0f / float(HC)};
      gpu_.dispatch(pipe_["q4_hc_inject"], gi, (T + 15u) / 16u);
    }
    gpu_.barrier();
    hs("hc.b.gemm_down");

    HcSiluQuantPush sqp{di, 0ull, recs, T, HC, LR, Rec256};
    gpu_.dispatch(pipe_["q4_hc_silu_quant"], sqp, (T + 3u) / 4u);
    gpu_.barrier();
    hs("hc.b.silu");

    struct { uint64_t a8, ucols; uint32_t T, K; } unUp{recs, ucols, T, LR};
    gpu_.dispatch(pipe_["outlier_union_256"], unUp, 1);
    gpu_.barrier();
    hs("hc.b.union256");
    struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } gaUp{addr(wuW.core), ucols, wu, LR, 0, HCD};
    gpu_.dispatch(pipe_["outlier_gather"], gaUp, (HCD + 31u) / 32u, LR / 32u);
    gpu_.barrier();
    hs("hc.b.gather256");

    const uint32_t upTm = gpu_.info().cooperativeMatrix ? 128u : 64u;
    HcUpMixGemmPush um{addr(wuW.core), recs, addr(wuW.outputScale), wu, xn, curOut, H, T};
    gpu_.dispatch(pipe_[outFp16 ? "q4_hc_up_mix_gemm_h" : "q4_hc_up_mix_gemm"], um, H / 32u, (T + upTm - 1u) / upTm);
    gpu_.barrier();
    hs("hc.b.up_mix");
    return;
  }

  // Fast fused decode (T=1) & verify (T=2..5) HC path:
  //   down_inject (gemv_i8 / gemv_i8_bt) -> q4_hc_silu_quant -> q4_hc_up_mix_dec (3 dispatches, 3 barriers!)
  if (!verifyMode) {
    GemvI8Push g{addr(wd.core), recs, addr(wd.outputScale), di, 0, HCD, diRows, Rec8k, diRows};
    gpu_.dispatch(pipe_["gemv_i8"], g, (diRows + 3u) / 4u, T);
  } else {
    GemvI8BPush g{addr(wd.core), recs, addr(wd.outputScale), di, HCD, diRows, Rec8k, diRows};
    gpu_.dispatch(pipe_.at("gemv_i8_b" + std::to_string(T)), g, (diRows + 3u) / 4u);
  }
  gpu_.barrier();

  HcSiluQuantPush sqp{di, hasInject ? injOut : 0ull, recs, T, HC, diRows, Rec256};
  gpu_.dispatch(pipe_["q4_hc_silu_quant"], sqp, (T + 3u) / 4u);
  gpu_.barrier();

  HcUpMixDecPush um{addr(wuW.core), recs, addr(wuW.outputScale), xn, curOut, H, 0u};
  gpu_.dispatch(pipe_.at("q4_hc_up_mix_dec" + std::to_string(T)), um, (hcRowLane_ >> T & 1u) ? H / 16u : H / 8u);
  gpu_.barrier();
}

void Model::qwen4_record_qsa_layer(const std::string &p, uint32_t attnIdx, uint64_t cur, uint32_t T,
                                   uint32_t pos0, uint64_t outAddr, bool batchMode, bool verifyMode,
                                   bool outFp16, bool inFp16) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint64_t base = (batchMode || verifyMode) ? batch_.address : scratch_.address;
  const auto &om = (batchMode || verifyMode) ? boff_ : off_;
  auto R = [&](const char *n) { return base + om.at(n); };

  const uint32_t QW = (2 * c.heads + 2 * c.kvHeads) * 256;
  const uint64_t kvBytes = uint64_t(c.kvHeads) * opt_.capacity * kvElemBytes_;
  const uint64_t kc = kv_layer_addr(attnIdx, kv_layer_bytes()), vc = kc + kvBytes;
  const uint64_t ks = kv_scale_addr(attnIdx, false), vs = kv_scale_addr(attnIdx, true);
  const uint64_t rawK = qsaRawK_.address + uint64_t(attnIdx) * uint64_t(opt_.capacity) * 256u;
  const uint64_t pooledK = qsaPooledK_.address + uint64_t(attnIdx) * uint64_t(opt_.capacity / 4u) * 256u;

  // 1. QKV+gate projection & indexer QK projection in parallel
  // For decode/verify, launch indexer.qk_proj BEFORE qwen4_linear's quant barrier to fill idle CUs!
  if (!batchMode) {
    if (verifyMode) {
      Bf16BatchedPush iq{addr(p + "indexer.qk_proj"), cur, R("iqk"), 0ull, H, H, H, 640u, 640u};
      gpu_.dispatch(pipe_.at("gemv_bf16_b" + std::to_string(T)), iq, (640u + 3u) / 4u);
    } else {
      Bf16Push iq{addr(p + "indexer.qk_proj"), cur, R("iqk"), H, 640u};
      gpu_.dispatch(pipe_["gemv_bf16"], iq, (640u + 3u) / 4u);
    }
    qwen4_linear(p + "attention.query", cur, T, R("big"), QW, 0, 0, 0, false, verifyMode, false, false);
  } else {
    qwen4_linear(p + "attention.query", cur, T, R("big"), QW, 0, 0, 0, true, false, inFp16, false);
    Bf16BPush iq{addr(p + "indexer.qk_proj"), cur, R("iqk"), H, 640u, T};
    gpu_.dispatch(pipe_[inFp16 ? "gemm_bf16_h" : "gemm_bf16"], iq, (640u + 63u) / 64u, (T + 63u) / 64u);
  }
  gpu_.barrier();
  stamp("attn.in");

  // 2. Attention prep (Q/K norm + RoPE + KV write) & Indexer prep (Q norm+RoPE + rawK write)
  const uint64_t rpBuf = mropeActive_ ? ropePosBuf_.address : 0ull;
  PrepPush pp{R("big"), addr(p + "attention.query_norm"), addr(p + "attention.key_norm"),
              R("q"), kc, vc, batchMode ? R("qh") : 0ull,
              c.heads, c.kvHeads, pos0, opt_.capacity, c.rotaryDim, QW, c.eps, c.ropeTheta, rpBuf, 0, 0u};
  pp.kscale = ks;
  pp.vscale = vs;
  gpu_.dispatch(pipe_["attn_prep"], pp, c.heads + 2 * c.kvHeads, T);
  QsaPrepPush qp{R("iqk"), addr(p + "indexer.q_norm"), R("iqr"), rawK,
                 pos0, c.rotaryDim, 640u, c.eps, c.ropeTheta, rpBuf, 0, 0u};
  gpu_.dispatch(pipe_["q4_qsa_prep"], qp, 5u, T);
  gpu_.barrier();

  // 3. Build any newly completed 4-token indexer pools
  const uint32_t prevPools = pos0 >> 2;
  const uint32_t newPools = (pos0 + T) >> 2;
  if (newPools > prevPools) {
    QsaPoolPush pl{rawK, addr(p + "indexer.k_norm"), pooledK, prevPools, c.rotaryDim, c.eps, c.ropeTheta,
                   rpBuf, 0, 0u};
    gpu_.dispatch(pipe_["q4_qsa_pool"], pl, newPools - prevPools);
    gpu_.barrier();
  }

  // 4. Attention core: exact dense path when pos + 1 <= 2051, exact QSA top-512 sparse path beyond!
  const uint64_t gateBase = R("big") + uint64_t(c.heads * 256 + c.kvHeads * 256) * 4;
  if (!batchMode) {
    const uint32_t maxPos = pos0 + T;
    if (maxPos <= QsaDenseLimit) {
      if (!verifyMode) {
        uint32_t chunks = (maxPos + AttnChunk - 1) / AttnChunk;
        AttnPush at{R("q"), kc, vc, R("part"), c.heads, c.kvHeads, maxPos, opt_.capacity, chunks};
        at.kscale = ks;
        at.vscale = vs;
        gpu_.dispatch(pipe_["attn_dec"], at, c.kvHeads, chunks);
        gpu_.barrier();
        MergePush mg{R("part"), gateBase, R("attn_o"), chunks, maxPos, 0, c.heads, AttnChunk};
        gpu_.dispatch(pipe_["attn_merge"], mg, c.heads);
      } else {
        const uint32_t chunks = (maxPos + AttnChunk - 1) / AttnChunk;
        if (gpu_.info().cooperativeMatrix) {
          AttnPush at{R("q"), kc, vc, R("part"), c.heads, c.kvHeads, pos0, opt_.capacity, chunks};
          at.kscale = ks;
          at.vscale = vs;
          gpu_.dispatch(pipe_.at("attn_dec_b" + std::to_string(T)), at, c.kvHeads, chunks);
        } else {
          // RDNA2: one attn_dec dispatch per verify token. chunksT <= chunks so
          // attn_dec.comp:108 (p.n - chunk*CHUNK) never underflows.
          for (uint32_t t = 0; t < T; ++t) {
            const uint32_t nt = pos0 + t + 1;
            const uint32_t chunksT = (nt + AttnChunk - 1) / AttnChunk;
            AttnPush at{R("q") + uint64_t(t) * c.heads * 256u * 4u, kc, vc,
                        R("part") + uint64_t(t) * c.heads * chunks * 258u * 4u,
                        c.heads, c.kvHeads, nt, opt_.capacity, chunks};
            at.kscale = ks;
            at.vscale = vs;
            gpu_.dispatch(pipe_["attn_dec"], at, c.kvHeads, chunksT);
          }
        }
        gpu_.barrier();
        MergePush mg{R("part"), gateBase, R("attn_o"), chunks, pos0 + 1, QW, c.heads, AttnChunk};
        gpu_.dispatch(pipe_["attn_merge"], mg, c.heads, T);
      }
    } else {
      // Long context (pos + 1 > 2051): QSA score -> radix top-512 -> O(1) sparse attention!
      const uint32_t maxRealPools = (pos0 + T) >> 2;
      const uint32_t scoreStride = (opt_.capacity + 3u) / 4u;
      // ENGINE_ATTN_STAMPS=1: decode/verify scores and top-k timed apart too
      static const bool attnStampsDec = std::getenv("ENGINE_ATTN_STAMPS") != nullptr;
      if (attnStampsDec && opt_.timing) stamp("attn.pre");
      // ENGINE_QSA_TILE_DEC=1: the tiled scorer of prefill for these few tokens too
      static const bool tileDec = [] { const char *e = std::getenv("ENGINE_QSA_TILE_DEC"); return e && e[0] == '1'; }();
      // A pool a lane (qwen4_qsa_score_lane), on for AMD's own driver: over the 65K text
      // through the writing path 1.3998 against 1.4005 (-0.0005 +/- 0.0006 nats a token).
      // ENGINE_QSA_SCORE_LANE=0: the exact scorer (qwen4_qsa_score_dec).
      static const bool laneDec = [this] { const char *e = std::getenv("ENGINE_QSA_SCORE_LANE");
                                           return e && e[0] ? e[0] == '1' : gpu_.info().amdProprietary; }();
      if (tileDec && pipe_.count("q4_qsa_score_tile")) {
        QsaScoreTilePush sc{R("iqr"), pooledK, R("qsa_scores"), pos0, scoreStride, T, maxRealPools};
        gpu_.dispatch(pipe_["q4_qsa_score_tile"], sc, (maxRealPools + 63u) / 64u, (T + 31u) / 32u);
      } else if (T <= 5u && laneDec && pipe_.count("q4_qsa_score_lane")) {
        QsaScoreTilePush sc{R("iqr"), pooledK, R("qsa_scores"), pos0, scoreStride, T, maxRealPools};
        gpu_.dispatch(pipe_["q4_qsa_score_lane"], sc, (maxRealPools + 127u) / 128u);
      } else if (T <= 5u && pipe_.count("q4_qsa_score_dec")) {
        QsaScoreTilePush sc{R("iqr"), pooledK, R("qsa_scores"), pos0, scoreStride, T, maxRealPools};
        gpu_.dispatch(pipe_["q4_qsa_score_dec"], sc, (maxRealPools + 31u) / 32u);
      } else {
        QsaScorePush sc{R("iqr"), pooledK, R("qsa_scores"), pos0, scoreStride};
        gpu_.dispatch(pipe_["q4_qsa_score"], sc, (maxRealPools + 3u) / 4u, T);
      }
      gpu_.barrier();
      if (attnStampsDec && opt_.timing) stamp("attn.dscore");
      QsaTopkPush tk{R("qsa_scores"), R("qsa_sel"), pos0, scoreStride, QsaTopPools};
      gpu_.dispatch(pipe_["q4_qsa_topk"], tk, T);
      gpu_.barrier();
      if (attnStampsDec && opt_.timing) stamp("attn.dtopk");
      if (!verifyMode || !gpu_.info().cooperativeMatrix) {
        const uint32_t chunks = QsaTopPools / 32u; // 16 chunks of 32 pools (128 cells each)
        QsaAttnPush sa{R("q"), kc, vc, R("qsa_sel"), R("part"), gateBase,
                       c.heads, c.kvHeads, pos0, opt_.capacity, chunks, QsaTopPools, QW};
        sa.kscale = ks;
        sa.vscale = vs;
        gpu_.dispatch(pipe_["q4_qsa_attn_dec"], sa, c.kvHeads, chunks, T);
        gpu_.barrier();
        // Verify tokens are gated per row, so gateStride must be QW (not 0).
        MergePush mg{R("part"), gateBase, R("attn_o"), chunks, (chunks - 1u) * 128u + 1u,
                     verifyMode ? QW : 0u, c.heads, 128u};
        gpu_.dispatch(pipe_["attn_merge"], mg, c.heads, T);
      } else {
        // Grouped WMMA QSA attention across all T verify tokens (loads shared KV union ONCE!)
        QsaUnionPush un{R("qsa_sel"), R("qsa_union"), R("qsa_union_cnt"), pos0, T, QsaTopPools, QsaMaxUnion};
        gpu_.dispatch(pipe_["q4_qsa_union"], un, 1u);
        gpu_.barrier();
        const uint32_t chunks = T * (QsaTopPools / 32u) + 1u;
        QsaAttnBPush sab{R("q"), kc, vc, R("qsa_union"), R("qsa_union_cnt"), R("part"),
                         c.heads, c.kvHeads, pos0, opt_.capacity, chunks, 0u};
        gpu_.dispatch(pipe_.at("q4_qsa_attn_b" + std::to_string(T)), sab, c.kvHeads, chunks);
        gpu_.barrier();
        QsaMergePush mg{R("part"), gateBase, R("attn_o"), R("qsa_union_cnt"), chunks, QW, c.heads, 0u};
        gpu_.dispatch(pipe_["q4_qsa_merge"], mg, c.heads, T);
      }
    }
    gpu_.barrier();
    stamp("attn.core");
    qwen4_linear(p + "attention.output", R("attn_o"), T, outAddr, H, 0, 0, 0, false, verifyMode, false, false);
    gpu_.barrier();
    stamp("attn.out");
    return;
  }

  // Prefill attention core (batchMode == true):
  // - Dense WMMA FlashAttention for prefix tokens with pos < 2051
  // - QSA block-sparse attention in sub-batches of QsaBatch for tokens with pos >= 2051
  const uint32_t denseT = (pos0 < QsaDenseLimit) ? std::min(T, QsaDenseLimit - pos0) : 0u;
  if (denseT > 0) {
    if (!gpu_.info().cooperativeMatrix) {
      // RDNA2: Wave32 FP32-FMA FlashAttention (attn_fa_rdna2, BM=16, BN=64).
      // fa_splits splits short chunks over 64-key blocks; full denseT=2051 runs
      // in ~30-40 ms/layer (well below amdgpu's 2,000 ms compute ring timeout).
      uint32_t kbPer = 0;
      uint32_t splits = fa_splits(denseT, pos0, kbPer);
      if (splits > 1) {
        FaPush fa{R("qh"), kc, vc, gateBase, R("attn_o"),
                  c.heads, c.kvHeads, pos0, opt_.capacity, denseT, QW, R("part"), kbPer, 0};
        fa.kscale = ks;
        fa.vscale = vs;
        gpu_.dispatch(pipe_["attn_fa_s"], fa, (denseT + 15u) / 16u, c.kvHeads, splits);
        gpu_.barrier();
        FaMergePush mg{R("part"), gateBase, R("attn_o"), splits, denseT, c.heads, QW};
        gpu_.dispatch(pipe_["attn_fa_merge_h"], mg, denseT, c.heads);
      } else {
        FaPush fa{R("qh"), kc, vc, gateBase, R("attn_o"),
                  c.heads, c.kvHeads, pos0, opt_.capacity, denseT, QW};
        fa.kscale = ks;
        fa.vscale = vs;
        gpu_.dispatch(pipe_["attn_fa_h"], fa, (denseT + 15u) / 16u, c.kvHeads);
      }
      gpu_.barrier();
    } else {
      uint32_t kbPer = 0;
      uint32_t splits = fa_splits(denseT, pos0, kbPer);
      if (splits > 1) {
        FaPush fa{R("qh"), kc, vc, gateBase, R("attn_o"),
                  c.heads, c.kvHeads, pos0, opt_.capacity, denseT, QW, R("part"), kbPer, 0};
        fa.kscale = ks;
        fa.vscale = vs;
        gpu_.dispatch(pipe_["attn_fa_s"], fa, (denseT + 15u) / 16u, c.kvHeads, splits);
        gpu_.barrier();
        FaMergePush mg{R("part"), gateBase, R("attn_o"), splits, denseT, c.heads, QW};
        gpu_.dispatch(pipe_["attn_fa_merge_h"], mg, denseT, c.heads);
      } else {
        FaPush fa{R("qh"), kc, vc, gateBase, R("attn_o"),
                  c.heads, c.kvHeads, pos0, opt_.capacity, denseT, QW};
        fa.kscale = ks;
        fa.vscale = vs;
        gpu_.dispatch(pipe_["attn_fa_h"], fa, (denseT + 15u) / 16u, c.kvHeads);
      }
      gpu_.barrier();
    }
  }
  if (denseT < T) {
    const uint64_t qsaScoresBytes = uint64_t(QsaBatch) * ((opt_.capacity + 3u) / 4u) * 4u;
    const uint32_t totalMaxPools = (pos0 + T) >> 2;
    const uint32_t scoreStride = std::max<uint32_t>(16u, (totalMaxPools + 3u) & ~3u);
    uint32_t maxBt = uint32_t(std::min<uint64_t>(QsaMaxBatch, qsaScoresBytes / (uint64_t(scoreStride) * 4u)));
    maxBt = std::max<uint32_t>(16u, maxBt & ~15u);
    for (uint32_t t0 = denseT; t0 < T; t0 += maxBt) {
      const uint32_t bt = std::min(maxBt, T - t0);
      const uint32_t bPos0 = pos0 + t0;
      const uint32_t maxRealPools = (bPos0 + bt) >> 2;
      if (gpu_.info().cooperativeMatrix) {
        if (bt >= 16u) {
          QsaScoreWmmaPush sc{R("iqr") + uint64_t(t0) * 4u * 256u, pooledK, R("qsa_scores"),
                              bPos0, scoreStride, bt, maxRealPools};
          gpu_.dispatch(pipe_["q4_qsa_score_wmma"], sc, (maxRealPools + 63u) / 64u, (bt + 15u) / 16u);
        } else {
          QsaScorePush sc{R("iqr") + uint64_t(t0) * 4u * 256u, pooledK, R("qsa_scores"), bPos0, scoreStride};
          gpu_.dispatch(pipe_["q4_qsa_score"], sc, (maxRealPools + 3u) / 4u, bt);
        }
      } else {
        // Without cooperative matrices: the tiled scorer (ENGINE_QSA_TILE=0: a pool a wave)
        static const bool tile = [] { const char *e = std::getenv("ENGINE_QSA_TILE"); return !(e && e[0] == '0'); }();
        if (tile) {
          QsaScoreTilePush sc{R("iqr") + uint64_t(t0) * 4u * 256u, pooledK, R("qsa_scores"), bPos0, scoreStride, bt, maxRealPools};
          gpu_.dispatch(pipe_["q4_qsa_score_tile"], sc, (maxRealPools + 63u) / 64u, (bt + 31u) / 32u);
        } else {
          QsaScorePush sc{R("iqr") + uint64_t(t0) * 4u * 256u, pooledK, R("qsa_scores"), bPos0, scoreStride};
          gpu_.dispatch(pipe_["q4_qsa_score"], sc, (maxRealPools + 3u) / 4u, bt);
        }
      }
      gpu_.barrier();
      // ENGINE_ATTN_STAMPS=1 (with --timing): the sparse prefill's scores, top-k and
      // attention timed apart (98K tokens: top-k 2.1 s, scores about 7 s of 156)
      static const bool attnStamps = std::getenv("ENGINE_ATTN_STAMPS") != nullptr;
      if (attnStamps && opt_.timing) stamp("attn.score");
      QsaTopkPush tk{R("qsa_scores"), R("qsa_sel"), bPos0, scoreStride, QsaTopPools};
      gpu_.dispatch(pipe_["q4_qsa_topk"], tk, bt);
      gpu_.barrier();
      if (attnStamps && opt_.timing) stamp("attn.topk");
      if (qsaExactPrefill_) {
        QsaAttnPush sa{R("q") + uint64_t(t0) * c.heads * 256u * 4u, kc, vc, R("qsa_sel"),
                       R("attn_o") + uint64_t(t0) * c.heads * 256u * 2u, gateBase + uint64_t(t0) * QW * 4u,
                       c.heads, c.kvHeads, bPos0, opt_.capacity, 0u, QsaTopPools, QW};
        sa.kscale = ks;
        sa.vscale = vs;
        gpu_.dispatch(pipe_["q4_qsa_attn_pre_h"], sa, c.kvHeads, bt);
        gpu_.barrier();
        if (attnStamps && opt_.timing) stamp("attn.sparse");
        continue;
      }
      const uint32_t numTiles = (bt + 15u) / 16u;
      QsaUnionPush un{R("qsa_sel"), R("qsa_union"), R("qsa_union_cnt"), bPos0, bt, QsaTopPools, QsaMaxUnion};
      gpu_.dispatch(pipe_["q4_qsa_union"], un, numTiles);
      gpu_.barrier();
      QsaFaPush qf{R("qh") + uint64_t(t0) * c.heads * 256u * 2u, kc, vc,
                   R("qsa_union"), R("qsa_union_cnt"),
                   gateBase + uint64_t(t0) * QW * 4u,
                   R("attn_o") + uint64_t(t0) * c.heads * 256u * 2u,
                   c.heads, c.kvHeads, bPos0, opt_.capacity, bt, QW, QsaMaxUnion};
      gpu_.dispatch(pipe_["q4_qsa_fa_h"], qf, numTiles, c.kvHeads);
      gpu_.barrier();
    }
  }
  stamp("attn.core");

  qwen4_linear(p + "attention.output", R("attn_o"), T, outAddr, H, 0, 0, 0, true, false, true, outFp16);
  gpu_.barrier();
  stamp("attn.out");
}

void Model::qwen4_layer_decode(uint32_t i, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx,
                               bool normDone, uint64_t nextNormW) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK, HC = c.hcCount, HCD = HC * H;
  const uint64_t S = scratch_.address;
  auto R = [&](const char *n) { return S + off_[n]; };
  const std::string p = T4(i);

  // Optional PLE injection at layer 1 (before hc_attn)
  const bool isPle = pleTable_ && std::find(c.pleLayers.begin(), c.pleLayers.end(), i) != c.pleLayers.end();
  if (isPle) {
    qwen4_linear(p + "ple.key", R("ple_emb"), 1, R("ple_key"), HCD, 0, 0, 0, false, false);
    gpu_.barrier();
    qwen4_linear(p + "ple.value", R("ple_emb"), 1, R("ple_val"), H, 0, 0, 0, false, false);
    gpu_.barrier();
    PleGatePush pg{R("ple_key"), R("res"), R("ple_val"),
                   addr(p + "ple.norm_key"), addr(p + "ple.norm_query"), addr(p + "ple.norm_conv"),
                   R("ple_gated"), R("ple_norm"), H, HC, c.eps};
    gpu_.dispatch(pipe_["q4_ple_gate"], pg, HC, 1);
    gpu_.barrier();
    PleConvPush pc{R("ple_norm"), R("ple_gated"), R("res"), addr(p + "ple.conv1d"),
                   state_.address + pleRingOff_, 0ull, HCD, 1};
    gpu_.dispatch(pipe_["q4_ple_conv_add"], pc, HCD / 128u);
    gpu_.barrier();
    stamp("ple");
    normDone = false;
  }

  if (!normDone) {
    HcNormPush nm{R("res"), addr(p + "hc_attn.norm"), R("xn"), R("a8"), H, HC, Rec8k, c.eps};
    gpu_.dispatch(pipe_["q4_hc_norm_x16"], nm, 1);
    gpu_.barrier();
  }
  qwen4_hc_mix(p + "hc_attn", true, R("xn"), 1, R("cur"), R("hc_inj"), false, false, true);
  stamp("hc.attn");

  if (!c.fullAttention[i]) {
    const uint64_t gdnBytes = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
    const uint64_t st = state_.address + uint64_t(gdnIdx) * gdnBytes;
    const uint64_t ring = st + uint64_t(c.linValueHeads) * 128 * 128 * 4;
    const uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
    // Launch gdn.a_projection BEFORE gdn.query's quant barrier to overlap with 1-WG quant!
    Bf16Push ab{addr(p + "gdn.a_projection"), R("cur"), R("ab"), H, 2 * c.linValueHeads};
    gpu_.dispatch(pipe_["gemv_bf16"], ab, (2 * c.linValueHeads + 3) / 4);
    qwen4_linear(p + "gdn.query", R("cur"), 1, R("big"), 12288, 0, 0, 0, false, false);
    gpu_.barrier();
    stamp("gdn.in");
    ConvPush cv{R("big"), addr(p + "gdn.convolution"), ring, R("conv"), C, c.linKeyHeads, 128, c.eps};
    gpu_.dispatch(pipe_["gdn_conv"], cv, C / 128);
    gpu_.barrier();
    RecPush rc{R("conv"), R("ab"), addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"),
               st, R("gated"), addr(p + "gdn.norm"), R("big") + uint64_t(C) * 4,
               c.linKeyHeads, c.linValueHeads, c.eps};
    gpu_.dispatch(pipe_["gdn_rec_q4"], rc, c.linValueHeads);
    gpu_.barrier();
    stamp("gdn.core");
    qwen4_linear(p + "gdn.output", R("gated"), 1, R("tmp"), H, 0, 0, 0, false, false);
    gpu_.barrier();
    stamp("gdn.out");
  } else {
    qwen4_record_qsa_layer(p, attnIdx, R("cur"), 1, pos0, R("tmp"), false, false, false);
  }

  HcCombinePush hc1{R("res"), R("tmp"), 0, 0, 0, R("hc_inj"), addr(p + "hc_ffn.norm"), R("xn"), R("a8"), H, 0, Rec8k, c.eps};
  gpu_.dispatch(pipe_["q4_hc_combine_x16"], hc1, 1);
  gpu_.barrier();
  qwen4_hc_mix(p + "hc_ffn", true, R("xn"), 1, R("cur"), R("hc_inj"), false, false, true);
  stamp("hc.ffn");

  // MoE + shared expert (overlap 1-WG shared-gate quant with router!)
  const sq::Weight &gw = ck_.weight(p + "moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight(p + "moe.experts.0.down");
  const sq::Weight &sg = ck_.weight(p + "moe.shared.gate");
  const sq::Weight &sd = ck_.weight(p + "moe.shared.down");
  const uint64_t sgA8 = R("a8") + uint64_t(gw.codec == sq::Codec::EXL3 ? 2u * E : E) * Rec4k;
  Bf16Push rt{addr(p + "moe.router"), R("cur"), R("rlog"), H, c.experts + 1};
  gpu_.dispatch(pipe_["gemv_bf16"], rt, (c.experts + 1 + 3) / 4);
  QuantPush q1s{R("cur"), 0, unitInScale_.count(sg.name) ? 0ull : addr(sg.inputScale), 0, 0, 0,
                sgA8, H, 0, 0, 0, Rec4k};
  gpu_.dispatch(pipe_["quant_2048"], q1s, 1);
  gpu_.barrier();
  TopkPush tk{R("rlog"), R("sel"), R("wts"), c.experts, E};
  gpu_.dispatch(pipe_["topk"], tk, 1);
  gpu_.barrier();
  qwen4_log_experts(i, scratch_, off_["sel"], E, false);
  stamp("router");

  if (gw.codec == sq::Codec::EXL3) {
    const sq::Weight &uw = ck_.weight(p + "moe.experts.0.up");
    const bool mr = exl3_moe_res();
    const std::string qgu = mr ? "exl3_qgu_s_r1" : "exl3_qgu_s_r0";
    const std::string q512 = mr ? "exl3_q512_sw_r1" : "exl3_q512_sw_r0";
    const std::string gPipe = "exl3_gemv_" + std::to_string(gw.exl3Bits) + (mr ? "_r1" : "_r0");
    const std::string dPipe = "exl3_gemv_" + std::to_string(dw.exl3Bits) + (mr ? "_r1" : "_r0");
    const uint32_t gStrideB = expert_stride(uint64_t(H) * F * gw.exl3Bits / 8u);
    const uint32_t dStrideB = expert_stride(uint64_t(F) * H * dw.exl3Bits / 8u);
    const uint64_t a8G = R("a8");
    const uint64_t a8U = R("a8") + uint64_t(E) * Rec4k;

    Exl3QuantGuPush qg{R("cur"), addr(gw.suh), addr(uw.suh), R("sel"), 0, a8G, a8U, H, E, 0u, Rec4k};
    gpu_.dispatch(pipe_.at(qgu), qg, E);
    gpu_.barrier();
    stamp("moe.quant1");

    Exl3GemvPush gu{addr(gw.core), a8G, addr(gw.svh), R("gu"), R("sel"), H, F, gStrideB, Rec4k, 2 * F, 0u};
    gpu_.dispatch(pipe_.at(gPipe), gu, F / 128u, E);
    Exl3GemvPush uu{addr(uw.core), a8U, addr(uw.svh), R("gu"), R("sel"), H, F, gStrideB, Rec4k, 2 * F, F};
    gpu_.dispatch(pipe_.at(gPipe), uu, F / 128u, E);
    GemvI8Push gus{addr(sg.core), sgA8, addr(sg.outputScale),
                   R("gu") + uint64_t(E) * 2 * F * 4, 0, H, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8"], gus, (2 * F + 3) / 4);
    gpu_.barrier();
    stamp("moe.gateup");

    Exl3QuantPush qd{R("gu"), addr(dw.suh), R("sel"), 0, R("a8"), F, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_.at(q512), qd, E);
    QuantPush q2s{R("gu") + uint64_t(E) * 2 * F * 4, 0, unitInScale_.count(sd.name) ? 0ull : addr(sd.inputScale),
                  0, 0, 0, R("a8") + uint64_t(E) * Rec4k, F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2s, 1);
    gpu_.barrier();
    stamp("moe.quant2");

    Exl3GemvPush dn{addr(dw.core), R("a8"), addr(dw.svh), R("yd"), R("sel"),
                    F, H, dStrideB, Rec4k, H, 0u};
    gpu_.dispatch(pipe_.at(dPipe), dn, H / 128u, E);
    GemvI8Push dns{addr(sd.core), R("a8") + uint64_t(E) * Rec4k, addr(sd.outputScale),
                   R("yd") + uint64_t(E) * H * 4, 0, F, H, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8_16"], dns, (H + 7) / 8);
    gpu_.barrier();
    stamp("moe.down");
  } else {
    QuantPush q1{R("cur"), addr(gw.signs), addr(gw.inputScale), R("sel"), scale_map(gw), 0,
                 R("a8"), H, 0, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_2048"], q1, E);
    gpu_.barrier();
    stamp("moe.quant1");

    GemvShi4Push gu{addr(gw.core), addr(gw.corrections), R("a8"), addr(gw.outputScale), R("gu"),
                    R("sel"), H, 2 * F, Rec4k, 2 * F};
    gpu_.dispatch(pipe_["shi4_32"], gu, (2 * F) / 4, E);
    GemvI8Push gus{addr(sg.core), R("a8") + uint64_t(E) * Rec4k, addr(sg.outputScale),
                   R("gu") + uint64_t(E) * 2 * F * 4, 0, H, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8"], gus, (2 * F + 3) / 4);
    gpu_.barrier();
    stamp("moe.gateup");

    QuantPush q2{R("gu"), addr(dw.signs), addr(dw.inputScale), R("sel"), scale_map(dw), 0,
                 R("a8"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2, E);
    QuantPush q2s{R("gu") + uint64_t(E) * 2 * F * 4, 0, unitInScale_.count(sd.name) ? 0ull : addr(sd.inputScale),
                  0, 0, 0, R("a8") + uint64_t(E) * Rec4k, F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2s, 1);
    gpu_.barrier();
    stamp("moe.quant2");

    GemvShi4Push dn{addr(dw.core), addr(dw.corrections), R("a8"), addr(dw.outputScale), R("yd"),
                    R("sel"), F, H, Rec4k, H};
    gpu_.dispatch(pipe_["shi4_16"], dn, H / 8, E);
    GemvI8Push dns{addr(sd.core), R("a8") + uint64_t(E) * Rec4k, addr(sd.outputScale),
                   R("yd") + uint64_t(E) * H * 4, 0, F, H, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8_16"], dns, (H + 7) / 8);
    gpu_.barrier();
    stamp("moe.down");
  }

  HcCombinePush hc2{R("res"), R("yd"), 0, R("wts"), 0, R("hc_inj"), nextNormW, R("xn"),
                    nextNormW ? R("a8") : 0ull, H, E, nextNormW ? Rec8k : 0u, c.eps};
  gpu_.dispatch(pipe_["q4_hc_combine_moe_x16"], hc2, 1);
  gpu_.barrier();
  stamp("combine");
}

void Model::qwen4_layer_batch(uint32_t i, uint32_t Tn, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx,
                              bool normDone, uint64_t nextNormW) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK, HC = c.hcCount, HCD = HC * H;
  const uint64_t BA = batch_.address;
  auto R = [&](const char *n) { return BA + boff_[n]; };
  const std::string p = T4(i);

  const bool isPle = pleTable_ && std::find(c.pleLayers.begin(), c.pleLayers.end(), i) != c.pleLayers.end();
  if (isPle) {
    qwen4_linear(p + "ple.key", R("ple_emb"), Tn, R("ple_key"), HCD, 0, 0, 0, true, false);
    gpu_.barrier();
    qwen4_linear(p + "ple.value", R("ple_emb"), Tn, R("ple_val"), H, 0, 0, 0, true, false);
    gpu_.barrier();
    PleGatePush pg{R("ple_key"), R("res"), R("ple_val"),
                   addr(p + "ple.norm_key"), addr(p + "ple.norm_query"), addr(p + "ple.norm_conv"),
                   R("ple_gated"), R("ple_norm"), H, HC, c.eps};
    gpu_.dispatch(pipe_["q4_ple_gate"], pg, HC, Tn);
    gpu_.barrier();
    PleConvPush pc{R("ple_norm"), R("ple_gated"), R("res"), addr(p + "ple.conv1d"),
                   state_.address + pleRingOff_, 0ull, HCD, Tn};
    gpu_.dispatch(pipe_["q4_ple_conv_add"], pc, HCD / 128u);
    gpu_.barrier();
    stamp("ple");
    normDone = false;
  }

  if (!normDone) {
    HcNormPush nm{R("res"), addr(p + "hc_attn.norm"), R("xn"), R("recd"), H, HC, Rec8k, c.eps};
    gpu_.dispatch(pipe_["q4_hc_norm_x16"], nm, Tn);
    gpu_.barrier();
  }
  const sq::Weight &wAttnDi = ck_.weight(p + "hc_attn.down_inject");
  const bool attnInjReady = normDone && !wAttnDi.rotated && unitInScale_.count(wAttnDi.name);
  qwen4_hc_mix(p + "hc_attn", true, R("xn"), Tn, R("cur"), attnInjReady ? 0ull : R("hc_inj"), true, false, true, true);
  stamp("hc.attn");

  if (!c.fullAttention[i]) {
    const uint64_t gdnBytes = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
    const uint64_t st = state_.address + uint64_t(gdnIdx) * gdnBytes;
    const uint64_t ring = st + uint64_t(c.linValueHeads) * 128 * 128 * 4;
    const uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
    const bool coopGdn = gpu_.info().cooperativeMatrix;
    qwen4_linear(p + "gdn.query", R("cur"), Tn, R("big"), C, C, R("z"), c.linValueHeads * 128,
                 true, false, true, coopGdn);
    Bf16BPush ab{addr(p + "gdn.a_projection"), R("cur"), R("ab"), H, 2 * c.linValueHeads, Tn};
    gpu_.dispatch(pipe_["gemm_bf16_h"], ab, (2 * c.linValueHeads + 63) / 64, (Tn + 63) / 64);
    gpu_.barrier();
    stamp("gdn.in");
    ConvBPush cv{R("big"), addr(p + "gdn.convolution"), ring, R("conv"), 0, C, c.linKeyHeads, 128, Tn, C, c.eps};
    gpu_.dispatch(pipe_[coopGdn ? "gdn_conv_b_h" : "gdn_conv_b"], cv, C / 128);
    gpu_.barrier();
    stamp("gdn.conv");
    if (coopGdn) {
      RecBPush rc{R("conv"), R("ab"), addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"),
                  st, R("gated"), addr(p + "gdn.norm"), R("z"),
                  c.linKeyHeads, c.linValueHeads, Tn, C, c.eps};
      gpu_.dispatch(pipe_["gdn_rec_b_q4"], rc, c.linValueHeads);
    } else {
      // RDNA2: sequential FP32 recurrence in place (stateIn == stateOut), same
      // numerics as the decode kernel.
      RecSPush rc{R("conv"), R("ab"), addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"),
                  st, st, R("gated"), addr(p + "gdn.norm"), R("z"),
                  c.linKeyHeads, c.linValueHeads, Tn, C, c.linValueHeads * 128, c.eps};
      qwen4_gdn_rec(&rc);
    }
    gpu_.barrier();
    stamp("gdn.rec");
    qwen4_linear(p + "gdn.output", R("gated"), Tn, R("tmp"), H, 0, 0, 0, true, false, coopGdn, true);
    gpu_.barrier();
    stamp("gdn.out");
  } else {
    qwen4_record_qsa_layer(p, attnIdx, R("cur"), Tn, pos0, R("tmp"), true, false, true, true);
  }

  const uint32_t LR = c.hcLowrank;
  const sq::Weight &wFfnDi = ck_.weight(p + "hc_ffn.down_inject");
  const bool fuseFfnInj = (!wFfnDi.rotated && unitInScale_.count(wFfnDi.name));
  HcCombinePush hc1{R("res"), R("tmp"), 0, 0, 0, R("hc_inj"), addr(p + "hc_ffn.norm"), R("xn"), R("recd"),
                    H, 0, Rec8k, c.eps,
                    fuseFfnInj ? (addr(wFfnDi.core) + uint64_t(LR) * HCD) : 0ull,
                    fuseFfnInj ? (addr(wFfnDi.outputScale) + uint64_t(LR) * 2u) : 0ull,
                    fuseFfnInj ? R("hc_inj2") : 0ull};
  gpu_.dispatch(pipe_["q4_hc_combine_h_x16"], hc1, Tn);
  gpu_.barrier();
  qwen4_hc_mix(p + "hc_ffn", true, R("xn"), Tn, R("cur"), fuseFfnInj ? 0ull : R("hc_inj2"), true, false, true, true);
  stamp("hc.ffn");

  // MoE + shared expert (grouped WMMA GEMM, shared expert fully overlapped with router/routed MoE!)
  const sq::Weight &gw = ck_.weight(p + "moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight(p + "moe.experts.0.down");
  const sq::Weight &sgw = ck_.weight(p + "moe.shared.gate");
  const sq::Weight &sdw = ck_.weight(p + "moe.shared.down");
  const uint64_t sgSi = unitInScale_.count(sgw.name) ? 0ull : addr(sgw.inputScale);
  const uint64_t sdSi = unitInScale_.count(sdw.name) ? 0ull : addr(sdw.inputScale);

  Bf16BPush rt{addr(p + "moe.router"), R("cur"), R("rlog"), H, c.experts + 1, Tn};
  gpu_.dispatch(pipe_["gemm_bf16_h"], rt, (c.experts + 1 + 63) / 64, (Tn + 63) / 64);
  QuantPush qsg{R("cur"), sgw.rotated ? addr(sgw.signs) : 0ull, sgSi, 0, 0, 0, R("recd"), H, H, 0, 0, Rec4k};
  gpu_.dispatch(pipe_["quant_h_2048"], qsg, Tn);
  gpu_.barrier();

  TopkPush tk{R("rlog"), R("sel"), R("wts"), c.experts, E};
  gpu_.dispatch(pipe_["topk"], tk, Tn);
  struct { uint64_t a8, ucols; uint32_t T, K; } unSg{R("recd"), R("ucols"), Tn, H};
  gpu_.dispatch(pipe_["outlier_union"], unSg, 1);
  gpu_.barrier();

  const bool isExl3Moe = (gw.codec == sq::Codec::EXL3);
  const bool use128 = gpu_.info().cooperativeMatrix && (Tn >= 512u);
  const uint32_t moeTm = use128 ? 128u : 64u;
  const uint32_t gxGu = isExl3Moe ? ((F + 127u) / 128u) : ((2 * F + 127) / 128);
  const uint32_t gxDn = (H + 127) / 128;
  GroupPush gr{R("sel"), R("cnt"), R("off"), R("rtok"), R("rexp"), R("pos"), R("ind"), R("tiles"),
               Tn, E, c.experts, gxGu, gxDn, moeTm};
  const bool moeSmall = isExl3Moe && !use128 && pipe_.count("group_s") &&
                        pipe_.count("exl3_moe_" + std::to_string(gw.exl3Bits) + "_sh") &&
                        pipe_.count("exl3_moe_" + std::to_string(dw.exl3Bits) + "_sh");
  if (moeSmall) {
    GroupSPush gs{gr, R("smallExp"), R("sind")};
    gpu_.dispatch(pipe_["group_s"], gs, 1);
  } else {
    gpu_.dispatch(pipe_["group"], gr, 1);
  }
  struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } gaSg{addr(sgw.core), R("ucols"), R("wu"), H, 0, 2 * F};
  gpu_.dispatch(pipe_["outlier_gather"], gaSg, (2 * F + 31u) / 32u, H / 32u);
  gpu_.barrier();
  qwen4_log_experts(i, batch_, boff_["cnt"], c.experts, true);
  stamp("router");

  if (isExl3Moe) {
    const sq::Weight &uw = ck_.weight(p + "moe.experts.0.up");
    const std::string gmG = "exl3_gemm_" + std::to_string(gw.exl3Bits) + (use128 ? "_128_h" : "_64_h");
    const std::string gmD = "exl3_gemm_" + std::to_string(dw.exl3Bits) + (use128 ? "_128_h" : "_64_h");
    const uint32_t gStrideB = expert_stride(uint64_t(H) * F * gw.exl3Bits / 8u);
    const uint32_t dStrideB = expert_stride(uint64_t(F) * H * dw.exl3Bits / 8u);
    const uint64_t receG = R("rece");
    const uint64_t receU = R("rece") + uint64_t(Tn) * E * Exl3Rec2k;

    Exl3QuantGuPush qgu{R("cur"), addr(gw.suh), addr(uw.suh), R("sel"), R("pos"), receG, receU, H, E, H, Exl3Rec2k};
    gpu_.dispatch(pipe_["exl3_qgu_t_h_r0"], qgu, Tn);
    gpu_.barrier();
    stamp("moe.quant1");

    Exl3GemmPush gu{addr(gw.core), receG, addr(gw.svh), R("gu"), R("cnt"), R("off"), R("tiles"),
                    H, F, gStrideB, Exl3Rec2k, 2 * F, 0u};
    gpu_.dispatch_indirect(pipe_.at(gmG), gu, batch_, boff_["ind"]);
    Exl3GemmPush uu{addr(uw.core), receU, addr(uw.svh), R("gu"), R("cnt"), R("off"), R("tiles"),
                    H, F, gStrideB, Exl3Rec2k, 2 * F, F};
    gpu_.dispatch_indirect(pipe_.at(gmG), uu, batch_, boff_["ind"]);
    if (moeSmall) {
      const auto &sp = pipe_.at("exl3_moe_" + std::to_string(gw.exl3Bits) + "_sh");
      Exl3MoePush sg{addr(gw.core), receG, addr(gw.svh), R("gu"), R("smallExp"), R("cnt"), R("off"), 0ull,
                     H, F, gStrideB, Exl3Rec2k, 2 * F, 0u, 0};
      gpu_.dispatch_indirect(sp, sg, batch_, boff_["sind"]);
      Exl3MoePush su{addr(uw.core), receU, addr(uw.svh), R("gu"), R("smallExp"), R("cnt"), R("off"), 0ull,
                     H, F, gStrideB, Exl3Rec2k, 2 * F, F, 0};
      gpu_.dispatch_indirect(sp, su, batch_, boff_["sind"]);
    }
    {
      const bool sg128 = gpu_.info().cooperativeMatrix && (Tn >= 128u);
      const uint32_t tm = sg128 ? 128u : 64u;
      GemmPush gsg{addr(sgw.core), R("recd"), addr(sgw.outputScale), R("gus"), 0, 0, R("wu"), 0,
                   H, 2 * F, 0, 0, Tn, 2 * F, 0, 2 * F, 0};
      gpu_.dispatch(pipe_.at(sg128 ? "gemm_i8_128_h" : "gemm8_32_h"), gsg, (2 * F + 127u) / 128u, (Tn + tm - 1u) / tm, 1);
    }
    gpu_.barrier();
    stamp("moe.gateup");

    Exl3QuantPush qd{R("gu"), addr(dw.suh), R("rexp"), 0, R("rece"), F, 2 * F, Exl3Rec512, 0};
    gpu_.dispatch(pipe_["exl3_q512_sw_h_r0"], qd, Tn * E);
    QuantPush qsd{R("gus"), sdw.rotated ? addr(sdw.signs) : 0ull, sdSi, 0, 0, 0, R("recd"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_h_512"], qsd, Tn);
    gpu_.barrier();
    struct { uint64_t a8, ucols; uint32_t T, K; } unSd{R("recd"), R("ucols"), Tn, F};
    gpu_.dispatch(pipe_["outlier_union"], unSd, 1);
    gpu_.barrier();
    struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } gaSd{addr(sdw.core), R("ucols"), R("wu"), F, 0, H};
    gpu_.dispatch(pipe_["outlier_gather"], gaSd, (H + 31u) / 32u, F / 32u);
    gpu_.barrier();
    stamp("moe.quant2");

    Exl3GemmPush dn{addr(dw.core), R("rece"), addr(dw.svh), R("yd"), R("cnt"), R("off"), R("tiles"),
                    F, H, dStrideB, Exl3Rec512, H, 0u};
    gpu_.dispatch_indirect(pipe_.at(gmD), dn, batch_, boff_["ind"] + 12);
    if (moeSmall) {
      Exl3MoePush sd{addr(dw.core), R("rece"), addr(dw.svh), R("yd"), R("smallExp"), R("cnt"), R("off"), 0ull,
                     F, H, dStrideB, Exl3Rec512, H, 0u, 0};
      gpu_.dispatch_indirect(pipe_.at("exl3_moe_" + std::to_string(dw.exl3Bits) + "_sh"), sd, batch_, boff_["sind"] + 12);
    }
    {
      const bool sd128 = gpu_.info().cooperativeMatrix && (Tn >= 128u);
      const uint32_t tm = sd128 ? 128u : 64u;
      GemmPush gsd{addr(sdw.core), R("recd"), addr(sdw.outputScale), R("ys"), 0, 0, R("wu"), 0,
                   F, H, 0, 0, Tn, H, 0, H, 0};
      gpu_.dispatch(pipe_.at(sd128 ? "gemm_i8_128_h" : "gemm8_32_h"), gsd, (H + 127u) / 128u, (Tn + tm - 1u) / tm, 1);
    }
    gpu_.barrier();
    stamp("moe.down");
  } else {
    QuantMoePush q1{R("cur"), addr(gw.signs), addr(gw.inputScale), R("sel"), scale_map(gw), R("pos"),
                    R("rece"), H, E, Rec4k};
    gpu_.dispatch(pipe_["quant_moe_h_2048"], q1, Tn);
    gpu_.barrier();
    stamp("moe.quant1");

    const std::string gpGu = use128 ? "gemm128_h_14" : "gemm14_32_h";
    GemmPush gu{addr(gw.core), R("rece"), addr(gw.outputScale), R("gu"), R("cnt"), R("off"),
                addr(gw.corrections), R("tiles"), H, 2 * F, 2 * F, 0, Tn * E, 2 * F, 0, 0, 0};
    gpu_.dispatch_indirect(pipe_.at(gpGu), gu, batch_, boff_["ind"]);
    {
      const bool sg128 = gpu_.info().cooperativeMatrix && (Tn >= 128u);
      const uint32_t tm = sg128 ? 128u : 64u;
      GemmPush gsg{addr(sgw.core), R("recd"), addr(sgw.outputScale), R("gus"), 0, 0, R("wu"), 0,
                   H, 2 * F, 0, 0, Tn, 2 * F, 0, 2 * F, 0};
      gpu_.dispatch(pipe_.at(sg128 ? "gemm_i8_128_h" : "gemm8_32_h"), gsg, (2 * F + 127u) / 128u, (Tn + tm - 1u) / tm, 1);
    }
    gpu_.barrier();
    stamp("moe.gateup");

    QuantPush q2{R("gu"), addr(dw.signs), addr(dw.inputScale), R("rexp"), scale_map(dw), 0,
                 R("rece"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_h_512"], q2, Tn * E);
    QuantPush qsd{R("gus"), sdw.rotated ? addr(sdw.signs) : 0ull, sdSi, 0, 0, 0, R("recd"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_h_512"], qsd, Tn);
    gpu_.barrier();
    struct { uint64_t a8, ucols; uint32_t T, K; } unSd{R("recd"), R("ucols"), Tn, F};
    gpu_.dispatch(pipe_["outlier_union"], unSd, 1);
    gpu_.barrier();
    struct { uint64_t w, ucols, wu; uint32_t K, row0, rows; } gaSd{addr(sdw.core), R("ucols"), R("wu"), F, 0, H};
    gpu_.dispatch(pipe_["outlier_gather"], gaSd, (H + 31u) / 32u, F / 32u);
    gpu_.barrier();
    stamp("moe.quant2");

    const std::string gpDn = use128 ? "gemm128_h_14" : "gemm14_32_h";
    GemmPush dn{addr(dw.core), R("rece"), addr(dw.outputScale), R("yd"), R("cnt"), R("off"),
                addr(dw.corrections), R("tiles"), F, H, H, 0, Tn * E, H, 0, 0, 0};
    gpu_.dispatch_indirect(pipe_.at(gpDn), dn, batch_, boff_["ind"] + 12);
    {
      const bool sd128 = gpu_.info().cooperativeMatrix && (Tn >= 128u);
      const uint32_t tm = sd128 ? 128u : 64u;
      GemmPush gsd{addr(sdw.core), R("recd"), addr(sdw.outputScale), R("ys"), 0, 0, R("wu"), 0,
                   F, H, 0, 0, Tn, H, 0, H, 0};
      gpu_.dispatch(pipe_.at(sd128 ? "gemm_i8_128_h" : "gemm8_32_h"), gsd, (H + 127u) / 128u, (Tn + tm - 1u) / tm, 1);
    }
    gpu_.barrier();
    stamp("moe.down");
  }

  const bool nextIsLayer = (nextNormW != 0 && i + 1 < c.layers);
  uint64_t nxtInjW = 0, nxtInjS = 0, nxtInjO = 0;
  if (nextIsLayer) {
    const sq::Weight &wNxtDi = ck_.weight(T4(i + 1) + "hc_attn.down_inject");
    if (!wNxtDi.rotated && unitInScale_.count(wNxtDi.name)) {
      nxtInjW = addr(wNxtDi.core) + uint64_t(LR) * HCD;
      nxtInjS = addr(wNxtDi.outputScale) + uint64_t(LR) * 2u;
      nxtInjO = R("hc_inj");
    }
  }
  HcCombinePush hc2{R("res"), R("yd"), R("ys"), R("wts"), R("pos"), R("hc_inj2"), nextNormW, R("xn"),
                    nextIsLayer ? R("recd") : 0ull, H, E, nextIsLayer ? Rec8k : 0u, c.eps,
                    nxtInjW, nxtInjS, nxtInjO};
  gpu_.dispatch(pipe_["q4_hc_combine_moe_h_x16"], hc2, Tn);
  gpu_.barrier();
  stamp("combine");
}

void Model::qwen4_layer_verify(uint32_t i, uint32_t Tn, uint32_t pos0, uint32_t gdnIdx, uint32_t attnIdx,
                               bool normDone, uint64_t nextNormW) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK, HC = c.hcCount, HCD = HC * H;
  const uint64_t BA = batch_.address;
  auto R = [&](const char *n) { return BA + boff_[n]; };
  const std::string p = T4(i);

  const bool isPle = pleTable_ && std::find(c.pleLayers.begin(), c.pleLayers.end(), i) != c.pleLayers.end();
  if (isPle) {
    qwen4_linear(p + "ple.key", R("ple_emb"), Tn, R("ple_key"), HCD, 0, 0, 0, false, true);
    gpu_.barrier();
    qwen4_linear(p + "ple.value", R("ple_emb"), Tn, R("ple_val"), H, 0, 0, 0, false, true);
    gpu_.barrier();
    PleGatePush pg{R("ple_key"), R("res"), R("ple_val"),
                   addr(p + "ple.norm_key"), addr(p + "ple.norm_query"), addr(p + "ple.norm_conv"),
                   R("ple_gated"), specPleNorm_.address, H, HC, c.eps};
    gpu_.dispatch(pipe_["q4_ple_gate"], pg, HC, Tn);
    gpu_.barrier();
    PleConvPush pc{specPleNorm_.address, R("ple_gated"), R("res"), addr(p + "ple.conv1d"),
                   state_.address + pleRingOff_, specState_.address + pleRingOff_, HCD, Tn};
    gpu_.dispatch(pipe_["q4_ple_conv_add"], pc, HCD / 128u);
    gpu_.barrier();
    stamp("ple");
    normDone = false;
  }

  if (!normDone) {
    HcNormPush nm{R("res"), addr(p + "hc_attn.norm"), R("xn"), R("recd"), H, HC, Rec8k, c.eps};
    gpu_.dispatch(pipe_["q4_hc_norm_x16"], nm, Tn);
    gpu_.barrier();
  }
  qwen4_hc_mix(p + "hc_attn", true, R("xn"), Tn, R("cur"), R("hc_inj"), false, true, true);
  stamp("hc.attn");

  if (!c.fullAttention[i]) {
    const uint64_t gdnStride = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
    const uint64_t stIn = state_.address + uint64_t(gdnIdx) * gdnStride;
    const uint64_t stOut = specState_.address + uint64_t(gdnIdx) * gdnStride;
    const uint64_t ringIn = stIn + uint64_t(c.linValueHeads) * 128 * 128 * 4;
    const uint64_t ringOut = stOut + uint64_t(c.linValueHeads) * 128 * 128 * 4;
    const uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
    const uint64_t qkvDst = specGdnQkv_.address + uint64_t(gdnIdx) * MaxVerify * C * 4;
    const uint64_t abDst = specGdnAb_.address + uint64_t(gdnIdx) * MaxVerify * 2 * c.linValueHeads * 4;

    Bf16BatchedPush ab{addr(p + "gdn.a_projection"), R("cur"), abDst, 0ull, H, H, H, 2 * c.linValueHeads, 2 * c.linValueHeads};
    gpu_.dispatch(pipe_.at("gemv_bf16_b" + std::to_string(Tn)), ab, (2 * c.linValueHeads + 3) / 4);
    qwen4_linear(p + "gdn.query", R("cur"), Tn, qkvDst, C, C, R("z"), c.linValueHeads * 128, false, true);
    gpu_.barrier();
    stamp("gdn.in");

    ConvBPush cv{qkvDst, addr(p + "gdn.convolution"), ringIn, R("conv"), ringOut, C, c.linKeyHeads, 128, Tn, C, c.eps};
    gpu_.dispatch(pipe_["gdn_conv_b"], cv, C / 128);
    gpu_.barrier();
    RecSPush rc{R("conv"), abDst, addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"),
                stIn, stOut, R("gated"), addr(p + "gdn.norm"), R("z"),
                c.linKeyHeads, c.linValueHeads, Tn, C, c.linValueHeads * 128, c.eps};
    qwen4_gdn_rec(&rc);
    gpu_.barrier();
    stamp("gdn.core");

    qwen4_linear(p + "gdn.output", R("gated"), Tn, R("tmp"), H, 0, 0, 0, false, true);
    gpu_.barrier();
    stamp("gdn.out");
  } else {
    qwen4_record_qsa_layer(p, attnIdx, R("cur"), Tn, pos0, R("tmp"), false, true, false);
  }

  HcCombinePush hc1{R("res"), R("tmp"), 0, 0, 0, R("hc_inj"), addr(p + "hc_ffn.norm"), R("xn"), R("recd"), H, 0, Rec8k, c.eps};
  gpu_.dispatch(pipe_["q4_hc_combine_x16"], hc1, Tn);
  gpu_.barrier();
  qwen4_hc_mix(p + "hc_ffn", true, R("xn"), Tn, R("cur"), R("hc_inj"), false, true, true);
  stamp("hc.ffn");

  const sq::Weight &gw = ck_.weight(p + "moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight(p + "moe.experts.0.down");
  const sq::Weight &sgw = ck_.weight(p + "moe.shared.gate");
  const sq::Weight &sdw = ck_.weight(p + "moe.shared.down");
  const uint64_t sgSi = unitInScale_.count(sgw.name) ? 0ull : addr(sgw.inputScale);
  const uint64_t sdSi = unitInScale_.count(sdw.name) ? 0ull : addr(sdw.inputScale);
  const auto &i8Bt = pipe_.at("gemv_i8_b" + std::to_string(Tn));

  const bool isExl3Moe = (gw.codec == sq::Codec::EXL3);
  Bf16BatchedPush rt{addr(p + "moe.router"), R("cur"), R("rlog"), 0ull, H, H, H, c.experts + 1, c.experts + 1};
  gpu_.dispatch(pipe_.at("gemv_bf16_b" + std::to_string(Tn)), rt, (c.experts + 1 + 3) / 4);
  if (!isExl3Moe) {
    H512Push hr{R("cur"), addr(gw.signs), R("xrot"), H};
    gpu_.dispatch(pipe_["h512_rot"], hr, Tn);
  }
  QuantPush qsg{R("cur"), sgw.rotated ? addr(sgw.signs) : 0ull, sgSi, 0, 0, 0, R("recd"), H, H, 0, 0, Rec4k};
  gpu_.dispatch(pipe_["quant_2048"], qsg, Tn);
  gpu_.barrier();
  TopkPush tk{R("rlog"), R("sel"), R("wts"), c.experts, E};
  gpu_.dispatch(pipe_["topk"], tk, Tn);
  gpu_.barrier();
  const uint32_t gxGu = isExl3Moe ? (F / 128u) : ((2 * F) / 4);
  const uint32_t gxDn = isExl3Moe ? (H / 128u) : (H / 8);
  // ENGINE_HOST_FIRST=1: the experts in host memory before the others. Slower
  // (gate and up 12.4 -> 14.2 ms a round; last is as slow): bus reads hold up the
  // VRAM reads beside them least when they are spread among them.
  const bool onePass = isExl3Moe && !exl3_moe_res() && pipe_.count("exl3_moe_" + std::to_string(gw.exl3Bits) + "_s") != 0;
  const bool cpu = onePass && cpuPool_ && cpuSeq_ != 0;
  const uint64_t box = cpu ? cpuBox_.address : 0;
  if (cpu) {
    GroupCpuPush gr{R("sel"), R("cnt"), R("off"), R("rtok"), R("rexp"), R("pos"), R("actExp"), R("ind"), addr(gw.core),
                    box + CpuHeaderOff, R("cpuRows"), Tn, E, gxGu, gxDn, cpuMaxExperts_, cpuMaxRows_};
    gpu_.dispatch(pipe_.at("group_cpu"), gr, 1);
  } else if (onePass) {
    static const bool hostFirst = [] { const char *e = std::getenv("ENGINE_HOST_FIRST"); return e && e[0] == '1'; }();
    GroupSmallPfPush gr{R("sel"), R("cnt"), R("off"), R("rtok"), R("rexp"), R("pos"), R("actExp"), R("ind"),
                        addr(gw.core), Tn, E, c.experts, gxGu, gxDn, hostFirst && expertTbl_.buffer ? 1u : 0u};
    gpu_.dispatch(pipe_["group_small_pf"], gr, 1);
  } else {
    GroupSmallPush gr{R("sel"), R("cnt"), R("off"), R("rtok"), R("rexp"), R("pos"), R("actExp"),
                      R("ind"), Tn, E, c.experts, gxGu, gxDn};
    gpu_.dispatch(pipe_["group_small"], gr, 1);
  }
  gpu_.barrier();
  qwen4_log_experts(i, batch_, boff_["sel"], Tn * E, false);
  stamp("router");

  if (isExl3Moe) {
    const sq::Weight &uw = ck_.weight(p + "moe.experts.0.up");
    const bool mr = exl3_moe_res();
    const std::string qgu = mr ? "exl3_qgu_s_r1" : "exl3_qgu_s_r0";
    const std::string q512 = mr ? "exl3_q512_sw_r1" : "exl3_q512_sw_r0";
    const std::string gPipe = "exl3_gemv_b2_" + std::to_string(gw.exl3Bits) + (mr ? "_r1" : "_r0");
    const std::string dPipe = "exl3_gemv_b2_" + std::to_string(dw.exl3Bits) + (mr ? "_r1" : "_r0");
    const uint32_t gStrideB = expert_stride(uint64_t(H) * F * gw.exl3Bits / 8u);
    const uint32_t dStrideB = expert_stride(uint64_t(F) * H * dw.exl3Bits / 8u);
    const uint64_t receG = R("rece");
    const uint64_t receU = R("rece") + uint64_t(Tn) * E * Rec4k;

    Exl3QuantGuPush qg{R("cur"), addr(gw.suh), addr(uw.suh), R("rexp"), R("rtok"), receG, receU, H, E, H, Rec4k};
    gpu_.dispatch(pipe_.at(qgu), qg, Tn * E);
    gpu_.barrier();
    stamp("moe.quant1");

    auto experts = [&](const sq::Weight &w, const std::string &portable, uint64_t recs, uint64_t out, uint32_t K, uint32_t N,
                       uint32_t strideB, uint32_t outStride, uint32_t colOff, bool down, uint32_t list) {
      if (onePass) { // list 0: the active experts in host memory, 1: those in VRAM (group_small_pf)
        const uint64_t cs = qwen4_col_sum(w);
        Exl3MoePush mp{addr(w.core), recs, addr(w.svh), out, R("actExp") + list * 128 * 4, R("cnt"), R("off"), cs,
                       K, N, strideB, Rec4k, outStride, colOff, expertSumCentre_};
        gpu_.dispatch_indirect(pipe_.at("exl3_moe_" + std::to_string(w.exl3Bits) + (cs ? "_u" : "_s")), mp, batch_,
                               boff_["ind"] + (down ? 24 : 0) + list * 12);
      } else if (list == 0) {
        Exl3GemvBPush gb{addr(w.core), recs, addr(w.svh), out, R("actExp"), R("cnt"), R("off"),
                         K, N, strideB, Rec4k, outStride, colOff, Tn};
        gpu_.dispatch_indirect(pipe_.at(portable), gb, batch_, boff_["ind"] + (down ? 12 : 0));
      }
    };
    // The CPU's part: its rows' codes go to host memory, then the request's number.
    auto cpuPost = [&](bool down) {
      CpuPostPush cp{down ? R("rece") : receG, down ? 0ull : receU, box + (down ? CpuCodesDnOff : CpuCodesGuOff), R("cpuRows"),
                     down ? F : H, Rec4k};
      gpu_.dispatch_indirect(pipe_.at("cpu_post"), cp, batch_, boff_["ind"] + 12 * 4);
      gpu_.host_barrier();
      gpu_.barrier();
      gpu_.dispatch(pipe_.at("cpu_flag"), CpuFlagPush{box, cpuSeq_ + 2 * i + (down ? 1u : 0u), 0u}, 1);
      gpu_.host_barrier();
    };
    // Its sums are in: the card finishes those rows.
    auto cpuFinish = [&](const sq::Weight &w, uint64_t recs, uint64_t out, uint32_t N, uint32_t width, uint32_t colOff, bool down) {
      CpuFinPush cf{box + (down ? CpuSumsDnOff : CpuSumsGuOff) + uint64_t(colOff) * 4, recs, addr(w.svh), out, R("cpuRows"),
                    N, 4 * width, width, Rec4k, width, colOff};
      gpu_.dispatch_indirect(pipe_.at("cpu_fin"), cf, batch_, boff_["ind"] + (down ? 18 : 15) * 4);
    };
    auto cpuCompare = [&](uint64_t out, uint32_t width) {
      gpu_.barrier();
      gpu_.dispatch_indirect(pipe_.at("cpu_cmp"), CpuCmpPush{out, R("cpuChk"), R("cpuRows"), R("cpuBad"), width, 0u}, batch_,
                             boff_["ind"] + 12 * 4);
    };
    if (cpu) cpuPost(false);
    for (uint32_t list = cpu ? 1u : 0u; list < 2; ++list) {
      experts(gw, gPipe, receG, R("gu"), H, F, gStrideB, 2 * F, 0u, false, list);
      experts(uw, gPipe, receU, R("gu"), H, F, gStrideB, 2 * F, F, false, list);
    }
    if (cpu && cpuCheck_) {
      experts(gw, gPipe, receG, R("cpuChk"), H, F, gStrideB, 2 * F, 0u, false, 0);
      experts(uw, gPipe, receU, R("cpuChk"), H, F, gStrideB, 2 * F, F, false, 0);
    }
    GemvI8BPush gsg{addr(sgw.core), R("recd"), addr(sgw.outputScale), R("gus"), H, 2 * F, Rec4k, 2 * F};
    gpu_.dispatch(i8Bt, gsg, (2 * F + 3) / 4);
    gpu_.barrier();
    if (cpu) {
      stamp("moe.gateup");
      gpu_.wait_event(cpuEvents_[2 * i]);
      cpuFinish(gw, receG, R("gu"), F, 2 * F, 0u, false);
      cpuFinish(uw, receU, R("gu"), F, 2 * F, F, false);
      if (cpuCheck_) cpuCompare(R("gu"), 2 * F);
      gpu_.barrier();
      stamp("cpu.gateup");
    } else {
      stamp("moe.gateup");
    }

    Exl3QuantPush qd{R("gu"), addr(dw.suh), R("rexp"), 0, R("rece"), F, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_.at(q512), qd, Tn * E);
    QuantPush qsd{R("gus"), sdw.rotated ? addr(sdw.signs) : 0ull, sdSi, 0, 0, 0, R("recd"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], qsd, Tn);
    gpu_.barrier();
    stamp("moe.quant2");

    if (cpu) cpuPost(true);
    for (uint32_t list = cpu ? 1u : 0u; list < 2; ++list)
      experts(dw, dPipe, R("rece"), R("yd"), F, H, dStrideB, H, 0u, true, list);
    if (cpu && cpuCheck_)
      experts(dw, dPipe, R("rece"), R("cpuChk"), F, H, dStrideB, H, 0u, true, 0);
    GemvI8BPush gsd{addr(sdw.core), R("recd"), addr(sdw.outputScale), R("ys"), F, H, Rec4k, H};
    gpu_.dispatch(i8Bt, gsd, (H + 3) / 4);
    gpu_.barrier();
    if (cpu) {
      stamp("moe.down");
      gpu_.wait_event(cpuEvents_[2 * i + 1]);
      cpuFinish(dw, R("rece"), R("yd"), H, H, 0u, true);
      if (cpuCheck_) cpuCompare(R("yd"), H);
      gpu_.barrier();
      stamp("cpu.down");
    } else {
      stamp("moe.down");
    }
  } else {
    QuantPush q1{R("xrot"), 0, addr(gw.inputScale), R("rexp"), scale_map(gw), R("rtok"),
                 R("rece"), H, H, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_2048"], q1, Tn * E);
    gpu_.barrier();
    stamp("moe.quant1");

    GemvShi4BPush gu{addr(gw.core), addr(gw.corrections), R("rece"), addr(gw.outputScale), R("gu"),
                     R("actExp"), R("cnt"), R("off"), H, 2 * F, Rec4k, 2 * F, Tn};
    gpu_.dispatch_indirect(pipe_["shi4b_32"], gu, batch_, boff_["ind"]);
    GemvI8BPush gsg{addr(sgw.core), R("recd"), addr(sgw.outputScale), R("gus"), H, 2 * F, Rec4k, 2 * F};
    gpu_.dispatch(i8Bt, gsg, (2 * F + 3) / 4);
    gpu_.barrier();
    stamp("moe.gateup");

    QuantPush q2{R("gu"), addr(dw.signs), addr(dw.inputScale), R("rexp"), scale_map(dw), 0,
                 R("rece"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2, Tn * E);
    QuantPush qsd{R("gus"), sdw.rotated ? addr(sdw.signs) : 0ull, sdSi, 0, 0, 0, R("recd"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], qsd, Tn);
    gpu_.barrier();
    stamp("moe.quant2");

    GemvShi4BPush dn{addr(dw.core), addr(dw.corrections), R("rece"), addr(dw.outputScale), R("yd"),
                     R("actExp"), R("cnt"), R("off"), F, H, Rec4k, H, Tn};
    gpu_.dispatch_indirect(pipe_["shi4b_16"], dn, batch_, boff_["ind"] + 12);
    GemvI8BPush gsd{addr(sdw.core), R("recd"), addr(sdw.outputScale), R("ys"), F, H, Rec4k, H};
    gpu_.dispatch(i8Bt, gsd, (H + 3) / 4);
    gpu_.barrier();
    stamp("moe.down");
  }

  HcCombinePush hc2{R("res"), R("yd"), R("ys"), R("wts"), R("pos"), R("hc_inj"), nextNormW, R("xn"),
                    nextNormW ? R("recd") : 0ull, H, E, nextNormW ? Rec8k : 0u, c.eps};
  gpu_.dispatch(pipe_["q4_hc_combine_moe_x16"], hc2, Tn);
  gpu_.barrier();
  stamp("combine");
}

void Model::qwen4_head(uint64_t xnAddr, uint32_t T, uint64_t outLogits, bool batchMode, bool verifyMode,
                       bool a8Ready) {
  const auto &c = ck_.config();
  const uint64_t base = (batchMode || verifyMode) ? batch_.address : scratch_.address;
  const auto &om = (batchMode || verifyMode) ? boff_ : off_;
  uint64_t cur = base + om.at("cur");

  qwen4_hc_mix("text.hc_head", false, xnAddr, T, cur, 0ull, batchMode, verifyMode, a8Ready);
  const sq::Weight &hw = ck_.weight("text.output_head");
  if (hw.codec == sq::Codec::EXL3) {
    const uint32_t H = c.hidden;
    const uint64_t recs = base + om.at((batchMode || verifyMode) ? "recd" : "a8");
    Exl3QuantPush q{cur, addr(hw.suh), 0, 0, recs, H, H, Rec4k, 0};
    gpu_.dispatch(pipe_["exl3_q2048_r1"], q, T);
    gpu_.barrier();
    const std::string sb = std::to_string(hw.exl3Bits);
    if (T == 1u) {
      Exl3GemvPush hd{addr(hw.core), recs, addr(hw.svh), outLogits, 0, H, c.vocab, 0u, Rec4k, c.vocab, 0u};
      gpu_.dispatch(pipe_.at("exl3_gemv_" + sb + "_r1"), hd, c.vocab / 128u, 1u);
    } else {
      Exl3GemvBPush hd{addr(hw.core), recs, addr(hw.svh), outLogits, 0, 0, 0,
                       H, c.vocab, 0u, Rec4k, c.vocab, 0u, T};
      gpu_.dispatch(pipe_.at("exl3_gemv_bt" + std::to_string(T) + "_" + sb + "_r1"), hd, c.vocab / 128u, 1u);
    }
  } else if (hw.codec == sq::Codec::SQ6) {
    const uint32_t H = c.hidden;
    const uint64_t recs = base + om.at((batchMode || verifyMode) ? "recd" : "a8");
    const uint64_t signs = hw.rotated ? addr(hw.signs) : 0ull;
    const uint64_t siAddr = unitInScale_.count(hw.name) ? 0ull : addr(hw.inputScale);
    QuantPush q{cur, signs, siAddr, 0, 0, 0, recs, H, H, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_2048"], q, T);
    gpu_.barrier();
    if (T == 1u) {
      GemvSqPush hd{addr(hw.core), recs, addr(hw.outputScale), outLogits, 0, H, c.vocab, Rec4k, c.vocab};
      gpu_.dispatch(pipe_["sq6_32"], hd, (c.vocab + 3u) / 4u, 1u);
    } else {
      GemvSqBPush hd{addr(hw.core), recs, addr(hw.outputScale), outLogits, 0, 0, 0,
                     H, c.vocab, Rec4k, c.vocab, T};
      gpu_.dispatch(pipe_["sqb6_32"], hd, (c.vocab + 3u) / 4u, 1u);
    }
  } else {
    qwen4_linear("text.output_head", cur, T, outLogits, c.vocab, 0, 0, 0, batchMode, verifyMode);
  }
  gpu_.barrier();
}

void Model::qwen4_mtp_kv(uint64_t embAddr, uint64_t hidAddr, uint32_t T, uint32_t mtpPos0,
                         bool batchMode, bool verifyMode) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, HC = c.hcCount;
  const uint64_t base = (batchMode || verifyMode) ? batch_.address : scratch_.address;
  const auto &om = (batchMode || verifyMode) ? boff_ : off_;
  auto R = [&](const char *n) { return base + om.at(n); };

  // 1. Full hc*H hidden norm + H embedding norm -> [enorm(e) ; hnorm(h)_s] -> eh_proj -> res_hc [T, 4, 2048]
  Q4MtpPrepPush mp{embAddr, hidAddr, addr("mtp.embedding_norm"), addr("mtp.hidden_norm"),
                   R("mtp_cat"), H, HC, c.eps};
  gpu_.dispatch(pipe_["q4_mtp_prep"], mp, T);
  gpu_.barrier();
  // eh_proj operates on T*4 rows of width 4096 -> output T*4 rows of width 2048
  if (batchMode) {
    qwen4_linear("mtp.input_projection", R("mtp_cat"), T * HC, R("res"), H, 0, 0, 0, true, false);
  } else if (T == 1) {
    // 4 rows (the 4 HC streams) in one gemv_i8_b4 dispatch!
    const uint64_t recs = batch_.address + boff_["recd"];
    const sq::Weight &eh = ck_.weight("mtp.input_projection");
    QuantPush q{R("mtp_cat"), 0, unitInScale_.count(eh.name) ? 0ull : addr(eh.inputScale),
                0, 0, 0, recs, 2 * H, 2 * H, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_4096"], q, HC);
    gpu_.barrier();
    GemvI8BPush g{addr(eh.core), recs, addr(eh.outputScale), R("res"), 2 * H, H, Rec4k, H};
    gpu_.dispatch(pipe_["gemv_i8_b4"], g, (H + 3) / 4);
  } else {
    // Small batch T = 2..5 -> T*4 rows (8..20 rows) via prefill gemm8_32!
    qwen4_linear("mtp.input_projection", R("mtp_cat"), T * HC, R("res"), H, 0, 0, 0, true, false);
  }
  gpu_.barrier();

  // 2. MTP layer 0 hc_attn mix -> QKV + indexer QK -> KV cache & QSA rawK/pooledK append
  const uint64_t recsAddr = base + om.at((batchMode || verifyMode) ? "recd" : "a8");
  HcNormPush nm{R("res"), addr("mtp.layers.0.hc_attn.norm"), R("xn"),
                recsAddr, H, HC, Rec8k, c.eps};
  gpu_.dispatch(pipe_["q4_hc_norm_x16"], nm, T);
  gpu_.barrier();
  qwen4_hc_mix("mtp.layers.0.hc_attn", true, R("xn"), T, R("cur"), 0ull, batchMode, verifyMode, true);

  const uint32_t QW = (2 * c.heads + 2 * c.kvHeads) * 256;
  if (!batchMode) {
    if (verifyMode) {
      Bf16BatchedPush iq{addr("mtp.layers.0.indexer.qk_proj"), R("cur"), R("iqk"), 0ull, H, H, H, 640u, 640u};
      gpu_.dispatch(pipe_.at("gemv_bf16_b" + std::to_string(T)), iq, (640u + 3u) / 4u);
    } else {
      Bf16Push iq{addr("mtp.layers.0.indexer.qk_proj"), R("cur"), R("iqk"), H, 640u};
      gpu_.dispatch(pipe_["gemv_bf16"], iq, (640u + 3u) / 4u);
    }
    qwen4_linear("mtp.layers.0.attention.query", R("cur"), T, R("big"), QW, 0, 0, 0, false, verifyMode);
  } else {
    qwen4_linear("mtp.layers.0.attention.query", R("cur"), T, R("big"), QW, 0, 0, 0, true, false);
    Bf16BPush iq{addr("mtp.layers.0.indexer.qk_proj"), R("cur"), R("iqk"), H, 640u, T};
    gpu_.dispatch(pipe_["gemm_bf16"], iq, (640u + 63u) / 64u, (T + 63u) / 64u);
  }
  gpu_.barrier();

  const uint64_t kvBytes = uint64_t(c.kvHeads) * opt_.capacity * kvElemBytes_;
  const uint64_t kc = kv_layer_addr(mtpKvLayer_, kv_layer_bytes()), vc = kc + kvBytes;
  const uint64_t ks = kv_scale_addr(mtpKvLayer_, false), vs = kv_scale_addr(mtpKvLayer_, true);
  const uint64_t rawK = qsaRawK_.address + uint64_t(mtpKvLayer_) * uint64_t(opt_.capacity) * 256u;
  const uint64_t pooledK = qsaPooledK_.address + uint64_t(mtpKvLayer_) * uint64_t(opt_.capacity / 4u) * 256u;
  const uint64_t rpBuf = mropeActive_ ? ropePosBuf_.address : 0ull;
  PrepPush pp{R("big"), addr("mtp.layers.0.attention.query_norm"), addr("mtp.layers.0.attention.key_norm"),
              R("q"), kc, vc, 0ull, c.heads, c.kvHeads, mtpPos0, opt_.capacity, c.rotaryDim, QW, c.eps, c.ropeTheta,
              rpBuf, 0, 0u};
  pp.kscale = ks;
  pp.vscale = vs;
  gpu_.dispatch(pipe_["attn_prep"], pp, c.heads + 2 * c.kvHeads, T);
  QsaPrepPush qp{R("iqk"), addr("mtp.layers.0.indexer.q_norm"), R("iqr"), rawK,
                 mtpPos0, c.rotaryDim, 640u, c.eps, c.ropeTheta, rpBuf, 0, 0u};
  gpu_.dispatch(pipe_["q4_qsa_prep"], qp, 5u, T);
  gpu_.barrier();

  const uint32_t prevPools = mtpPos0 >> 2;
  const uint32_t newPools = (mtpPos0 + T) >> 2;
  if (newPools > prevPools) {
    QsaPoolPush pl{rawK, addr("mtp.layers.0.indexer.k_norm"), pooledK, prevPools, c.rotaryDim, c.eps, c.ropeTheta,
                   rpBuf, 0, 0u};
    gpu_.dispatch(pipe_["q4_qsa_pool"], pl, newPools - prevPools);
    gpu_.barrier();
  }
}

void Model::qwen4_mtp_draft_forward(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                                    bool useShortlist, bool gpuArgmax) {
  // ENGINE_DRAFT_TIMES=1: where a draft's wall time goes, every 64 drafts.
  static const bool draftTimes = std::getenv("ENGINE_DRAFT_TIMES") != nullptr;
  struct DraftTimer {
    bool on;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now(), t1 = t0;
    Model *m;
    std::chrono::steady_clock::time_point tRec{}, tSub{}, tSubEnd{}, tWait{}; // after the embedding, at submit, submit returned, after the wait
    ~DraftTimer() {
      if (!on) return;
      static double tick = 0, all = 0, in = 0, moe = 0, head = 0, emb = 0, rec = 0, sw = 0, after = 0, subOnly = 0;
      static uint32_t n = 0;
      const auto t2 = std::chrono::steady_clock::now();
      auto d = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
      emb += d(t1, tRec), rec += d(tRec, tSub), sw += d(tSub, tWait), after += d(tWait, t2), subOnly += d(tSub, tSubEnd);
      tick += std::chrono::duration<double>(t1 - t0).count();
      all += std::chrono::duration<double>(t2 - t0).count();
      static double attn = 0; // the attention code's own stamps (attn.in, attn.core, attn.out)
      for (auto &[k, v] : m->last_timing()) {
        if (k == "mtp.in") in += v;
        else if (k == "mtp.moe") moe += v;
        else if (k == "mtp.head") head += v;
        else if (k.rfind("attn.", 0) == 0) attn += v;
      }
      if ((++n & 63u) == 0) {
        std::fprintf(stderr, "drafts: %.2f ms each = cache tick %.2f + GPU (in %.2f, attention %.2f, layer %.2f, head %.2f) + the rest %.2f\n",
                     1e3 * all / 64, 1e3 * tick / 64, in / 64, attn / 64, moe / 64, head / 64,
                     1e3 * (all - tick) / 64 - (in + attn + moe + head) / 64);
        std::fprintf(stderr, "drafts, CPU side: embedding %.3f, recording %.3f, submit to wait's end %.3f (the submit call %.3f, GPU %.3f), after %.3f ms\n",
                     1e3 * emb / 64, 1e3 * rec / 64, 1e3 * sw / 64, 1e3 * subOnly / 64, (in + attn + moe + head) / 64, 1e3 * after / 64);
        tick = all = in = moe = head = emb = rec = sw = after = subOnly = attn = 0;
      }
    }
  } draftTimer{draftTimes, std::chrono::steady_clock::now(), std::chrono::steady_clock::now(), this};
  // The cache is brought up to date once a round, before the verify step; a
  // tick before every draft too cost 1.8 ms each for the same swaps
  // (ENGINE_EXPERT_TICK_DRAFTS=1 puts it back).
  static const bool tickDrafts = std::getenv("ENGINE_EXPERT_TICK_DRAFTS") != nullptr;
  if (tickDrafts)
    qwen4_expert_cache_tick();
  draftTimer.t1 = std::chrono::steady_clock::now();
  if (!mtpEnabled_) throw sq::Error("mtp_draft called with MTP disabled");
  if (mtpPos >= opt_.capacity) throw sq::Error("mtp context capacity exhausted");
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK, HC = c.hcCount, HCD = HC * H;
  const uint64_t S = scratch_.address;
  auto R = [&](const char *n) { return S + off_[n]; };

  std::vector<float> emb(H);
  embed_token(token, emb.data());
  std::memcpy(io_.map, emb.data(), H * 4);

  const bool doShort = useShortlist && !mtpVocabIds_.empty() && mtpHeadCore_.buffer != VK_NULL_HANDLE;
  const uint32_t outRows = doShort ? uint32_t(mtpVocabIds_.size()) : c.vocab;
  if (draftTimes) draftTimer.tRec = std::chrono::steady_clock::now();
  ensure_kv(mtpPos + 1);
  DmaHold hold(gpu_); // only the draft head's own experts
  if (mropeActive_) {
    uint32_t rp = uint32_t(int64_t(mtpPos) + ropeDelta_);
    std::array<uint32_t, 4> c4{rp, rp, rp, 0u};
    if (ropeCoords_.size() <= mtpPos) ropeCoords_.resize(mtpPos + 1u);
    ropeCoords_[mtpPos] = c4;
    gpu_.upload(ropePosBuf_, uint64_t(mtpPos) * 16u, c4.data(), 16u);
  }

  gpu_.begin();
  stamps_.clear();
  timing_.clear();
  stamp("start");
  gpu_.copy(io_, 0, scratch_, off_["mtp_emb"], H * 4);
  gpu_.barrier();

  // 1. MTP prep + eh_proj across 4 HC streams -> res [4, 2048]
  Q4MtpPrepPush mp{R("mtp_emb"), R(useChainHidden ? "mtp_chain_h" : "mtp_last_h"),
                   addr("mtp.embedding_norm"), addr("mtp.hidden_norm"), R("mtp_cat"), H, HC, c.eps};
  gpu_.dispatch(pipe_["q4_mtp_prep"], mp, 1);
  gpu_.barrier();
  {
    const uint64_t recs = batch_.address + boff_["recd"];
    const sq::Weight &eh = ck_.weight("mtp.input_projection");
    QuantPush q{R("mtp_cat"), 0, unitInScale_.count(eh.name) ? 0ull : addr(eh.inputScale),
                0, 0, 0, recs, 2 * H, 2 * H, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_4096"], q, HC);
    gpu_.barrier();
    GemvI8BPush g{addr(eh.core), recs, addr(eh.outputScale), R("res"), 2 * H, H, Rec4k, H};
    gpu_.dispatch(pipe_["gemv_i8_b4"], g, (H + 3) / 4);
    gpu_.barrier();
  }
  stamp("mtp.in");

  // 2. MTP layer 0 HC attn + QSA attn + HC combine
  HcNormPush nm{R("res"), addr("mtp.layers.0.hc_attn.norm"), R("xn"), R("a8"), H, HC, Rec8k, c.eps};
  gpu_.dispatch(pipe_["q4_hc_norm_x16"], nm, 1);
  gpu_.barrier();
  qwen4_hc_mix("mtp.layers.0.hc_attn", true, R("xn"), 1, R("cur"), R("hc_inj"), false, false, true);
  qwen4_record_qsa_layer("mtp.layers.0.", mtpKvLayer_, R("cur"), 1, mtpPos, R("tmp"), false, false, false);

  HcCombinePush hc1{R("res"), R("tmp"), 0, 0, 0, R("hc_inj"), addr("mtp.layers.0.hc_ffn.norm"), R("xn"), R("a8"), H, 0, Rec8k, c.eps};
  gpu_.dispatch(pipe_["q4_hc_combine_x16"], hc1, 1);
  gpu_.barrier();
  qwen4_hc_mix("mtp.layers.0.hc_ffn", true, R("xn"), 1, R("cur"), R("hc_inj"), false, false, true);

  // 3. MTP layer 0 MoE (overlap 1-WG shared-gate quant with router!)
  const sq::Weight &gw = ck_.weight("mtp.layers.0.moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight("mtp.layers.0.moe.experts.0.down");
  const sq::Weight &sg = ck_.weight("mtp.layers.0.moe.shared.gate");
  const sq::Weight &sd = ck_.weight("mtp.layers.0.moe.shared.down");
  const uint64_t sgA8 = R("a8") + uint64_t(gw.codec == sq::Codec::EXL3 ? 2u * E : E) * Rec4k;
  Bf16Push rt{addr("mtp.layers.0.moe.router"), R("cur"), R("rlog"), H, c.experts + 1};
  gpu_.dispatch(pipe_["gemv_bf16"], rt, (c.experts + 1 + 3) / 4);
  QuantPush q1s{R("cur"), 0, unitInScale_.count(sg.name) ? 0ull : addr(sg.inputScale), 0, 0, 0,
                sgA8, H, 0, 0, 0, Rec4k};
  gpu_.dispatch(pipe_["quant_2048"], q1s, 1);
  gpu_.barrier();
  TopkPush tk{R("rlog"), R("sel"), R("wts"), c.experts, E};
  gpu_.dispatch(pipe_["topk"], tk, 1);
  gpu_.barrier();
  qwen4_log_experts(c.layers, scratch_, off_["sel"], E, false);

  if (gw.codec == sq::Codec::EXL3) {
    const sq::Weight &uw = ck_.weight("mtp.layers.0.moe.experts.0.up");
    const bool mr = exl3_moe_res();
    const std::string qgu = mr ? "exl3_qgu_s_r1" : "exl3_qgu_s_r0";
    const std::string q512 = mr ? "exl3_q512_sw_r1" : "exl3_q512_sw_r0";
    const std::string gPipe = "exl3_gemv_" + std::to_string(gw.exl3Bits) + (mr ? "_r1" : "_r0");
    const std::string dPipe = "exl3_gemv_" + std::to_string(dw.exl3Bits) + (mr ? "_r1" : "_r0");
    const uint32_t gStrideB = expert_stride(uint64_t(H) * F * gw.exl3Bits / 8u);
    const uint32_t dStrideB = expert_stride(uint64_t(F) * H * dw.exl3Bits / 8u);
    const uint64_t a8G = R("a8");
    const uint64_t a8U = R("a8") + uint64_t(E) * Rec4k;

    Exl3QuantGuPush qg{R("cur"), addr(gw.suh), addr(uw.suh), R("sel"), 0, a8G, a8U, H, E, 0u, Rec4k};
    gpu_.dispatch(pipe_.at(qgu), qg, E);
    gpu_.barrier();
    Exl3GemvPush gu{addr(gw.core), a8G, addr(gw.svh), R("gu"), R("sel"), H, F, gStrideB, Rec4k, 2 * F, 0u};
    gpu_.dispatch(pipe_.at(gPipe), gu, F / 128u, E);
    Exl3GemvPush uu{addr(uw.core), a8U, addr(uw.svh), R("gu"), R("sel"), H, F, gStrideB, Rec4k, 2 * F, F};
    gpu_.dispatch(pipe_.at(gPipe), uu, F / 128u, E);
    GemvI8Push gus{addr(sg.core), sgA8, addr(sg.outputScale),
                   R("gu") + uint64_t(E) * 2 * F * 4, 0, H, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8"], gus, (2 * F + 3) / 4);
    gpu_.barrier();
    Exl3QuantPush qd{R("gu"), addr(dw.suh), R("sel"), 0, R("a8"), F, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_.at(q512), qd, E);
    QuantPush q2s{R("gu") + uint64_t(E) * 2 * F * 4, 0, unitInScale_.count(sd.name) ? 0ull : addr(sd.inputScale),
                  0, 0, 0, R("a8") + uint64_t(E) * Rec4k, F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2s, 1);
    gpu_.barrier();
    Exl3GemvPush dn{addr(dw.core), R("a8"), addr(dw.svh), R("yd"), R("sel"), F, H, dStrideB, Rec4k, H, 0u};
    gpu_.dispatch(pipe_.at(dPipe), dn, H / 128u, E);
    GemvI8Push dns{addr(sd.core), R("a8") + uint64_t(E) * Rec4k, addr(sd.outputScale),
                   R("yd") + uint64_t(E) * H * 4, 0, F, H, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8_16"], dns, (H + 7) / 8);
    gpu_.barrier();
  } else {
    QuantPush q1{R("cur"), addr(gw.signs), addr(gw.inputScale), R("sel"), scale_map(gw), 0,
                 R("a8"), H, 0, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_2048"], q1, E);
    gpu_.barrier();
    GemvShi4Push gu{addr(gw.core), addr(gw.corrections), R("a8"), addr(gw.outputScale), R("gu"),
                    R("sel"), H, 2 * F, Rec4k, 2 * F};
    gpu_.dispatch(pipe_["shi4_32"], gu, (2 * F) / 4, E);
    GemvI8Push gus{addr(sg.core), R("a8") + uint64_t(E) * Rec4k, addr(sg.outputScale),
                   R("gu") + uint64_t(E) * 2 * F * 4, 0, H, 2 * F, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8"], gus, (2 * F + 3) / 4);
    gpu_.barrier();
    QuantPush q2{R("gu"), addr(dw.signs), addr(dw.inputScale), R("sel"), scale_map(dw), 0,
                 R("a8"), F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2, E);
    QuantPush q2s{R("gu") + uint64_t(E) * 2 * F * 4, 0, unitInScale_.count(sd.name) ? 0ull : addr(sd.inputScale),
                  0, 0, 0, R("a8") + uint64_t(E) * Rec4k, F, 2 * F, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_swiglu_512"], q2s, 1);
    gpu_.barrier();
    GemvShi4Push dn{addr(dw.core), addr(dw.corrections), R("a8"), addr(dw.outputScale), R("yd"),
                    R("sel"), F, H, Rec4k, H};
    gpu_.dispatch(pipe_["shi4_16"], dn, H / 8, E);
    GemvI8Push dns{addr(sd.core), R("a8") + uint64_t(E) * Rec4k, addr(sd.outputScale),
                   R("yd") + uint64_t(E) * H * 4, 0, F, H, Rec4k, 0};
    gpu_.dispatch(pipe_["gemv_i8_16"], dns, (H + 7) / 8);
    gpu_.barrier();
  }

  // 4. HC combine + fused mtp.hc_head.norm; save updated res_hc to mtp_chain_h for chaining
  HcCombinePush hc2{R("res"), R("yd"), 0, R("wts"), 0, R("hc_inj"), addr("mtp.hc_head.norm"), R("xn"), R("a8"), H, E, Rec8k, c.eps};
  gpu_.dispatch(pipe_["q4_hc_combine_moe_x16"], hc2, 1);
  gpu_.barrier();
  gpu_.copy(scratch_, off_["res"], scratch_, off_["mtp_chain_h"], uint64_t(HCD) * 4);
  qwen4_hc_mix("mtp.hc_head", false, R("xn"), 1, R("cur"), 0ull, false, false, true);
  stamp("mtp.moe");

  // 5. Output head (packed I8/SQ6 shortlist or full vocab) + optional GPU argmax
  const sq::Weight &hw = ck_.weight("text.output_head");
  const uint64_t logitsAddr = io_.address + ioLogitsOff_;
  if (hw.codec == sq::Codec::EXL3 && !doShort) {
    Exl3QuantPush qh{R("cur"), addr(hw.suh), 0, 0, R("a8"), H, 0, Rec4k, 0};
    gpu_.dispatch(pipe_["exl3_q2048_r1"], qh, 1);
    gpu_.barrier();
    Exl3GemvPush hd{addr(hw.core), R("a8"), addr(hw.svh), logitsAddr, 0, H, outRows, 0u, Rec4k, outRows, 0u};
    gpu_.dispatch(pipe_.at("exl3_gemv_" + std::to_string(hw.exl3Bits) + "_r1"), hd, outRows / 128u, 1u);
  } else {
    const bool unrotatedShort = (doShort && hw.codec == sq::Codec::EXL3);
    QuantPush qh{R("cur"), (!unrotatedShort && hw.rotated) ? addr(hw.signs) : 0ull,
                 (unrotatedShort || unitInScale_.count(hw.name)) ? 0ull : addr(hw.inputScale),
                 0, 0, 0, R("a8"), H, 0, 0, 0, Rec4k};
    gpu_.dispatch(pipe_["quant_2048"], qh, 1);
    gpu_.barrier();
    if (hw.codec == sq::Codec::EXL3) {
      GemvSqPush hd{mtpHeadCore_.address, R("a8"), mtpHeadScale_.address, logitsAddr, 0, H, outRows, Rec4k, 0};
      gpu_.dispatch(pipe_["sq4_32"], hd, (outRows + 3u) / 4u, 1u);
    } else if (hw.codec == sq::Codec::SQ6) {
      GemvSqPush hd{doShort ? mtpHeadCore_.address : addr(hw.core), R("a8"),
                    doShort ? mtpHeadScale_.address : addr(hw.outputScale),
                    logitsAddr, 0, H, outRows, Rec4k, 0};
      gpu_.dispatch(pipe_["sq6_32"], hd, (outRows + 3u) / 4u, 1u);
    } else {
      GemvI8Push hd{doShort ? mtpHeadCore_.address : addr(hw.core), R("a8"),
                    doShort ? mtpHeadScale_.address : addr(hw.outputScale),
                    logitsAddr, 0, H, outRows, Rec4k, 0};
      gpu_.dispatch(pipe_["gemv_i8"], hd, (outRows + 3u) / 4u);
    }
  }
  if (gpuArgmax) {
    gpu_.barrier();
    const uint32_t numWg = std::min<uint32_t>(256u, (outRows + 255u) / 256u);
    const uint64_t abuf = mtpArgmaxBuf_.address;
    MtpArgmaxP1Push p1{logitsAddr, abuf, abuf + 1024ull, abuf + 2048ull, outRows, numWg * 256u};
    gpu_.dispatch(pipe_["mtp_argmax_p1"], p1, numWg);
    gpu_.barrier();
    MtpArgmaxP2Push p2{abuf, abuf + 1024ull, abuf + 2048ull, abuf + 3072ull, numWg};
    gpu_.dispatch(pipe_["mtp_argmax_p2"], p2, 1);
    gpu_.barrier();
    gpu_.copy(mtpArgmaxBuf_, 3072ull, io_, ioLogitsOff_, 8ull);
  }
  int32_t prefPrev[2] = {useChainHidden ? mtpPleRing_[0] : pleTokenRing_[0],
                         useChainHidden ? mtpPleRing_[1] : pleTokenRing_[1]};
  mtpPleRing_[0] = prefPrev[1];
  mtpPleRing_[1] = int32_t(token);

  stamp("mtp.head");
  gpu_.host_barrier();
  if (draftTimes) draftTimer.tSub = std::chrono::steady_clock::now();
  gpu_.submit();
  if (draftTimes) draftTimer.tSubEnd = std::chrono::steady_clock::now();
  if (pleTable_) pleTable_->prefetch(token, prefPrev);
  gpu_.wait();
  if (draftTimes) draftTimer.tWait = std::chrono::steady_clock::now();
  collect_timing();
  static const bool countEach = !(std::getenv("ENGINE_DRAFT_COUNT") && std::getenv("ENGINE_DRAFT_COUNT")[0] == '0');
  if (countEach)
    qwen4_expert_cache_tick(false, true);
}

std::vector<float> Model::qwen4_step(uint32_t token, int stopAfter) {
#ifdef _WIN32
  gpu_.set_spin(true); // writing: keep the core awake between GPU waits (see Gpu::wait)
#endif
  qwen4_expert_cache_tick();
  qwen4_guests_fill_step(96);
  const auto &c = ck_.config();
  if (pos_ >= opt_.capacity) throw sq::Error("context capacity exhausted");
  ensure_kv(pos_ + 1);
  const uint32_t H = c.hidden, HC = c.hcCount, HCD = HC * H;
  if (mropeActive_) {
    uint32_t rp = uint32_t(int64_t(pos_) + ropeDelta_);
    std::array<uint32_t, 4> c4{rp, rp, rp, 0u};
    if (ropeCoords_.size() <= pos_) ropeCoords_.resize(pos_ + 1u);
    ropeCoords_[pos_] = c4;
    gpu_.upload(ropePosBuf_, uint64_t(pos_) * 16u, c4.data(), 16u);
  }

  // Prepare token embedding (replicated across 4 HC streams) + PLE n-gram embedding
  float *ioBase = reinterpret_cast<float *>(io_.map);
  embed_token(token, ioBase);
  for (uint32_t s = 1; s < HC; ++s)
    std::memcpy(ioBase + uint64_t(s) * H, ioBase, H * 4);
  const uint32_t last = stopAfter >= 0 ? uint32_t(stopAfter) : c.layers - 1;
  const uint64_t pleIoOff = ioEmbedOff_;
  const bool overlapPle =
      pleTable_ && last >= 1 &&
      std::find(c.pleLayers.begin(), c.pleLayers.end(), 0u) == c.pleLayers.end();
  if (pleTable_ && !overlapPle) {
    pleTable_->gather(&token, 1, pleTokenRing_,
                      reinterpret_cast<float *>(static_cast<char *>(io_.map) + pleIoOff));
  }

  const uint64_t S = scratch_.address;
  stamps_.clear();
  timing_.clear();
  if (overlapPle) gpu_.begin_aux();
  else gpu_.begin();
  stamp("start");
  if (mtpEnabled_ && pos_ > 0 && stopAfter < 0) {
    gpu_.copy(io_, 0, scratch_, off_["mtp_emb"], H * 4);
    gpu_.barrier();
    qwen4_mtp_kv(S + off_["mtp_emb"], S + off_["mtp_last_h"], 1, pos_ - 1, false, false);
  }
  gpu_.copy(io_, 0, scratch_, off_["res"], uint64_t(HCD) * 4);
  if (pleTable_ && !overlapPle) gpu_.copy(io_, pleIoOff, scratch_, off_["ple_emb"], H * 4);
  gpu_.barrier();

  const uint64_t traceOff = ioLogitsOff_ + uint64_t(mtpEnabled_ ? MaxVerify : 1u) * c.vocab * 4;
  uint32_t gdnIdx = 0, attnIdx = 0;
  bool normDone = false;
  for (uint32_t i = 0; i <= last; ++i) {
    bool nextIsPle = pleTable_ && (i + 1 < c.layers) &&
                     (std::find(c.pleLayers.begin(), c.pleLayers.end(), i + 1) != c.pleLayers.end());
    uint64_t nextNormW = 0;
    if (i < last && !nextIsPle) nextNormW = addr(T4(i + 1) + "hc_attn.norm");
    else if (i == last && stopAfter < 0) nextNormW = addr("text.hc_head.norm");
    qwen4_layer_decode(i, pos_, gdnIdx, attnIdx, normDone, nextNormW);
    normDone = (nextNormW != 0);
    if (c.fullAttention[i]) ++attnIdx;
    else ++gdnIdx;
    if (opt_.trace)
      gpu_.copy(scratch_, off_["res"], io_, traceOff + uint64_t(i) * H * 4, H * 4);
    if (overlapPle && i == 0) {
      gpu_.submit_aux();
      pleTable_->gather(&token, 1, pleTokenRing_,
                        reinterpret_cast<float *>(static_cast<char *>(io_.map) + pleIoOff));
      gpu_.begin_cont();
      gpu_.copy(io_, pleIoOff, scratch_, off_["ple_emb"], H * 4);
      gpu_.barrier();
    }
  }

  if (stopAfter >= 0) {
    gpu_.copy(scratch_, off_["res"], io_, 0, H * 4);
  } else {
    if (mtpEnabled_)
      gpu_.copy(scratch_, off_["res"], scratch_, off_["mtp_last_h"], uint64_t(HCD) * 4);
    qwen4_head(S + off_["xn"], 1, io_.address + ioLogitsOff_, false, false);
    stamp("head");
  }
  gpu_.host_barrier();
  gpu_.submit_wait();

  pleTokenRing_[0] = pleTokenRing_[1];
  pleTokenRing_[1] = int32_t(token);
  ++pos_;
  collect_timing();

  if (opt_.trace) {
    trace_.resize(uint64_t(last + 1) * H);
    std::memcpy(trace_.data(), static_cast<const char *>(io_.map) + traceOff, trace_.size() * 4);
  }
  if (stopAfter >= 0) {
    std::vector<float> out(H);
    std::memcpy(out.data(), io_.map, H * 4);
    return out;
  }
  std::vector<float> logits(c.vocab);
  std::memcpy(logits.data(), static_cast<const char *>(io_.map) + ioLogitsOff_, uint64_t(c.vocab) * 4);
  lastLogits_ = logits;
  return logits;
}

// Copy layer `layer`'s host-memory experts into the VRAM stage and point its
// table rows there (recorded into the open command buffer). The true rows are
// kept beside the staged ones for qwen4_unstage_layer().
void Model::qwen4_stage_copies(uint32_t layer, const vk::Buffer &into, bool beside, uint32_t units) {
  const uint32_t X = ck_.config().experts;
  std::vector<uint8_t> take(X, 1);
  if (units < X) {
    std::vector<uint32_t> host;
    for (uint32_t e = 0; e < X; ++e) {
      take[e] = 0;
      if (!expert_served(expertUnit_[size_t(layer) * X + e])) host.push_back(e);
    }
    const size_t k = std::min<size_t>(units, host.size());
    const double *heat = expertHeat_.data() + size_t(layer) * X;
    std::partial_sort(host.begin(), host.begin() + long(k), host.end(),
                      [&](uint32_t a, uint32_t b) { return heat[a] > heat[b]; });
    for (size_t i = 0; i < k; ++i) take[host[i]] = 1;
    if (stagedMark_.size() != expertUnit_.size()) stagedMark_.assign(expertUnit_.size(), 0);
    for (uint32_t e = 0; e < X; ++e) stagedMark_[size_t(layer) * X + e] = take[e];
  }
  const size_t tblRows = expertTblHost_.size();
  uint64_t *st = static_cast<uint64_t *>(expertStageTbl_.map);
  uint64_t at = 0;
  // A unit's three tensors lie one behind the other on both sides: one copy.
  const vk::Buffer *from = nullptr;
  uint64_t so = 0, dof = 0, len = 0;
  auto flush = [&] {
    if (len) beside ? gpu_.dma_copy(*from, so, into, dof, len) : gpu_.copy(*from, so, into, dof, len);
    len = 0;
  };
  for (uint32_t e = 0; e < X; ++e) {
    const ExpertUnit &eu = expertUnit_[size_t(layer) * X + e];
    for (uint32_t t = 0; t < 3; ++t) {
      const size_t row = (size_t(layer) * 3 + t) * X + e;
      st[tblRows + row] = expertTblHost_[row];
      if (expert_served(eu) || !take[e]) { // in VRAM already, or not worth the copy
        st[row] = expertTblHost_[row];
      } else {
        const uint64_t bytes = pad64(eu.bytes[t]);
        const vk::Buffer &hb = expertHost_[eu.arena];
        if (!len || from->buffer != hb.buffer || so + len != eu.off[t]) {
          flush();
          from = &hb;
          so = eu.off[t];
          dof = at;
        }
        len += bytes;
        st[row] = into.address + at;
        at += bytes;
      }
    }
  }
  flush();
}

// Point the layer's table rows at what qwen4_stage_copies() prepared (recorded).
void Model::qwen4_stage_rows(uint32_t layer) {
  const uint32_t X = ck_.config().experts;
  const size_t row0 = size_t(layer) * 3 * X, nRows = size_t(3) * X;
  gpu_.copy(expertStageTbl_, row0 * 8, expertTbl_, row0 * 8, nRows * 8);
  gpu_.barrier();
}

void Model::qwen4_unstage_layer(uint32_t layer) {
  const uint32_t X = ck_.config().experts;
  const size_t row0 = size_t(layer) * 3 * X, nRows = size_t(3) * X, tblRows = expertTblHost_.size();
  gpu_.barrier();
  gpu_.copy(expertStageTbl_, (tblRows + row0) * 8, expertTbl_, row0 * 8, nRows * 8);
  gpu_.barrier();
}

// Prefill ids[c0, c0 + n) layer by layer: each layer runs over every chunk of
// the range before the next layer starts. The same kernels see the same inputs
// in the same order per layer as in the chunk-by-chunk loop, so the results are
// the same bits; what changes is that a layer's host-memory experts are read
// across the bus once for the whole range. The regions a chunk carries from
// layer to layer (res, xn, recd, hc_inj) and its embeddings live in
// prefillStore_, one slot a chunk; boff_ is pointed at the slot in use.
void Model::qwen4_prefill_layer_major(const std::vector<uint32_t> &ids, uint32_t c0, uint32_t n) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, HC = c.hcCount, HCD = HC * H;
  const uint32_t nAll = uint32_t(ids.size());
  const uint32_t B = opt_.chunk;
  const uint32_t nCh = (n + B - 1) / B;
  const bool lastRange = (c0 + n == nAll);
  const uint32_t posBase = pos_;
  const uint64_t BA = batch_.address;
  // With a copy queue and a second stage, layer i + 1's experts cross the bus
  // while layer i runs. A short prompt uses few of a layer's experts once each,
  // so only the most used of the missing ones are worth that; how many grows
  // with its length.
  const bool beside = gpu_.has_dma() && expertStageB_.buffer;
  static const uint32_t unitsEnv = [] {
    const char *e = std::getenv("ENGINE_STAGE_UNITS");
    return (e && e[0]) ? uint32_t(std::atoi(e)) : 0u;
  }();
  // Fastest of 24 / 48 / 80 / 120 / all on fresh prompts: 24 to 48 at 150 tokens,
  // 48 at 300, 80 to 120 at 600, 120 or more at 1,024; of 25 / 40 / 55 / 75 / 100
  // inside a chat: 25 at 71, 40 at 124, 55 to 75 at 238, 100 at 396.
  const uint32_t stageUnits = !beside ? ~0u : unitsEnv ? unitsEnv : n >= 1200u ? ~0u : 14u + n * 31u / 200u;
  // The stages, the store's slots and the scratch rows of these chunks are
  // needed for what they were made for. One chunk alone stays in the scratch.
  const bool inStore = nCh > 1;
  qwen4_guests_evict(true, std::min(B, n), inStore ? uint64_t(nCh) * prefillSlotBytes_ : 0ull,
                     stageUnits == ~0u ? ~0ull : uint64_t(stageUnits) * expertUnitMax_);
  const vk::Buffer *const stages[2] = {&expertStage_, beside ? &expertStageB_ : &expertStage_};
  struct HoldEnd {
    vk::Gpu &g;
    ~HoldEnd() { g.dma_hold(false); }
  } holdEnd{gpu_};
  auto stage_beside = [&](uint32_t layer) {
    gpu_.dma_begin();
    qwen4_stage_copies(layer, *stages[layer & 1u], true, stageUnits);
    gpu_.dma_submit();
    gpu_.dma_hold(true); // what is submitted before that layer starts need not wait
  };
  if (beside)
    stage_beside(0);
  static const char *const names[6] = {"res", "xn", "recd", "hc_inj", "ple_emb", "mtp_emb"};
  struct Restore {
    std::map<std::string, uint64_t> &m;
    uint64_t saved[6];
    ~Restore() {
      for (int k = 0; k < 6; ++k) m[names[k]] = saved[k];
    }
  } restore{boff_, {}};
  for (int k = 0; k < 6; ++k) restore.saved[k] = boff_.at(names[k]);
  const vk::Buffer &store = inStore ? prefillStore_ : batch_;
  auto slot_off = [&](uint32_t s, int k) {
    return inStore ? uint64_t(s) * prefillSlotBytes_ + prefillSlotOff_[k] : restore.saved[k];
  };
  auto select = [&](uint32_t s) { // BA + boff_[name] lands in slot s of the store
    if (!inStore) return;
    for (int k = 0; k < 6; ++k) boff_[names[k]] = prefillStore_.address - BA + slot_off(s, k);
  };
  auto chunk_tokens = [&](uint32_t s) { return std::min(B, n - s * B); };

  uint32_t firstPleLayer = c.layers;
  if (pleTable_)
    for (uint32_t l : c.pleLayers)
      if (l < firstPleLayer) firstPleLayer = l;
  const bool usePle = (pleTable_ != nullptr && firstPleLayer < c.layers);
  std::future<void> pleFut;
  if (usePle) {
    std::array<int32_t, 2> prev2;
    if (c0 == 0) prev2 = {pleTokenRing_[0], pleTokenRing_[1]};
    else if (c0 == 1) prev2 = {pleTokenRing_[1], int32_t(ids[0])};
    else prev2 = {int32_t(ids[c0 - 2]), int32_t(ids[c0 - 1])};
    float *dst = static_cast<float *>(prefillPleHost_.map);
    pleFut = std::async(std::launch::async, [this, &ids, c0, n, prev2, dst]() {
      pleTable_->gather(&ids[c0], n, prev2.data(), dst);
    });
  }

  // Embeddings of every chunk into its slot, replicated across the streams.
  float *embHost = reinterpret_cast<float *>(static_cast<char *>(io_.map) + ioEmbedOff_);
  for (uint32_t s = 0; s < nCh; ++s) {
    const uint32_t Tn = chunk_tokens(s), t0c = c0 + s * B;
    const uint32_t nTh = std::max(1u, std::min<uint32_t>(std::min(16u, std::thread::hardware_concurrency()), Tn / 16u));
    std::vector<std::thread> eth;
    auto runSlice = [&](uint32_t ti) {
      uint32_t a = uint32_t((uint64_t(Tn) * ti) / nTh), b = uint32_t((uint64_t(Tn) * (ti + 1u)) / nTh);
      for (uint32_t t = a; t < b; ++t)
        embed_token(ids[t0c + t], embHost + uint64_t(t) * H);
    };
    for (uint32_t ti = 1; ti < nTh; ++ti) eth.emplace_back(runSlice, ti);
    runSlice(0);
    for (auto &th : eth) th.join();
    select(s);
    gpu_.begin();
    stamps_.clear();
    stamp("start");
    gpu_.copy(io_, ioEmbedOff_, store, slot_off(s, 5), uint64_t(Tn) * H * 4);
    gpu_.barrier();
    HcReplicatePush rp{BA + boff_["mtp_emb"], BA + boff_["res"], H, 0u};
    gpu_.dispatch(pipe_["q4_hc_replicate"], rp, Tn);
    gpu_.barrier();
    gpu_.submit_wait();
    collect_timing();
  }

  uint32_t gdnIdx = 0, attnIdx = 0;
  bool normDone = false, pleUploaded = !usePle;
  for (uint32_t i = 0; i < c.layers; ++i) {
    gpu_.begin();
    stamps_.clear();
    stamp("start");
    if (!pleUploaded && i == firstPleLayer) {
      pleFut.get();
      for (uint32_t s = 0; s < nCh; ++s)
        gpu_.copy(prefillPleHost_, uint64_t(s) * B * H * 4, store, slot_off(s, 4),
                  uint64_t(chunk_tokens(s)) * H * 4);
      gpu_.barrier();
      pleUploaded = true;
    }
    if (!beside)
      qwen4_stage_copies(i, expertStage_, false), gpu_.barrier();
    qwen4_stage_rows(i);
    stamp("moe.stage");
    bool nextIsPle = usePle && (i + 1 < c.layers) &&
                     (std::find(c.pleLayers.begin(), c.pleLayers.end(), i + 1) != c.pleLayers.end());
    uint64_t nextNormW = 0;
    if (i + 1 < c.layers && !nextIsPle) nextNormW = addr(T4(i + 1) + "hc_attn.norm");
    else if (i + 1 == c.layers) nextNormW = addr("text.hc_head.norm");
    for (uint32_t s = 0; s < nCh; ++s) {
      select(s);
      qwen4_layer_batch(i, chunk_tokens(s), posBase + s * B, gdnIdx, attnIdx, normDone, nextNormW);
      if (s + 1 == nCh) qwen4_unstage_layer(i);
      if (s + 1 == nCh && lastRange && std::getenv("ENGINE_RES_DUMP")) {
        const uint64_t traceOff = ioLogitsOff_ + uint64_t(mtpEnabled_ ? MaxVerify : 1u) * c.vocab * 4;
        gpu_.barrier();
        gpu_.copy(store, slot_off(s, 0) + uint64_t(chunk_tokens(s) - 1) * HCD * 4, io_,
                  traceOff + uint64_t(i) * H * 4, H * 4);
        gpu_.host_barrier();
      }
      if (beside && s == 0) {
        gpu_.dma_hold(false);
        gpu_.submit(); // waits for this layer's experts
        if (i + 1 < c.layers)
          stage_beside(i + 1);
        gpu_.wait();
      } else {
        gpu_.submit_wait();
      }
      collect_timing();
      if (s + 1 < nCh) {
        gpu_.begin();
        stamps_.clear();
        stamp("start");
      }
    }
    normDone = (nextNormW != 0);
    if (c.fullAttention[i]) ++attnIdx;
    else ++gdnIdx;
    emit_prefill_progress(c0, n, nAll, i + 1, c.layers + 1);
  }

  // The draft head's KV for every chunk in order, then the last token's logits.
  gpu_.begin();
  stamps_.clear();
  stamp("start");
  for (uint32_t s = 0; s < nCh; ++s) {
    const uint32_t Tn = chunk_tokens(s), pos0 = posBase + s * B;
    const bool lastChunk = lastRange && (s + 1 == nCh);
    select(s);
    if (mtpEnabled_) {
      if (pos0 > 0)
        qwen4_mtp_kv(BA + boff_["mtp_emb"], scratch_.address + off_["mtp_last_h"], 1, pos0 - 1, false, false);
      gpu_.copy(store, slot_off(s, 0) + uint64_t(Tn - 1) * HCD * 4,
                scratch_, off_["mtp_last_h"], uint64_t(HCD) * 4);
      gpu_.barrier();
      if (Tn > 1) {
        qwen4_mtp_kv(BA + boff_["mtp_emb"] + uint64_t(H) * 4, BA + boff_["res"], Tn - 1, pos0, true, false);
        stamp("mtp.kv");
      }
    }
    if (lastChunk) {
      qwen4_head(BA + boff_["xn"] + uint64_t(Tn - 1) * HCD * 2, 1, io_.address + ioLogitsOff_, false, false, false);
      stamp("head");
      gpu_.host_barrier();
    }
    gpu_.submit_wait();
    collect_timing();
    if (lastChunk) {
      lastLogits_.resize(c.vocab);
      std::memcpy(lastLogits_.data(), static_cast<const char *>(io_.map) + ioLogitsOff_, uint64_t(c.vocab) * 4);
    }
    if (s + 1 < nCh) {
      gpu_.begin();
      stamps_.clear();
      stamp("start");
    }
  }
  emit_prefill_progress(c0, n, nAll, c.layers + 1, c.layers + 1);
  pleTokenRing_[0] = int32_t(ids[c0 + n - 2]);
  pleTokenRing_[1] = int32_t(ids[c0 + n - 1]);
  pos_ += n;
}

void Model::qwen4_prefill(const std::vector<uint32_t> &ids, const std::vector<ImageSpan> *images) {
  if (ids.empty()) return;
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, HC = c.hcCount, HCD = HC * H;
  if (pos_ + ids.size() > opt_.capacity) throw sq::Error("context capacity exhausted");
  gpu_.set_spin(false); // reading: the waits are long and the CPU has nothing to hurry for
  // The KV cache grows pass by pass below, not for the whole prompt here: a long
  // prompt would otherwise take the prefill's own buffers before its first token
  // is read (126K tokens: 312 tok/s throughout).
  static const bool kvUpFront = std::getenv("ENGINE_KV_UP_FRONT") != nullptr;
  ensure_kv(pos_ + (kvUpFront ? uint32_t(ids.size()) : 1u));
  if (const char *fs = std::getenv("ENGINE_FORCE_SHRINK"); fs && pos_ == 0) // test hook: as if the KV cache had asked
    for (int i = 0; i < std::atoi(fs); ++i) qwen4_shrink_prefill(~0ull);

  const uint32_t nAll = uint32_t(ids.size());
  const bool hasImages = images && !images->empty();
  if (lpTargets_) lpOut_.assign(nAll, 0.0f);
  // For tiny prefills without images or logprobs, step sequentially (avoids GEMM overhead)
  if (nAll == 1 && !hasImages && !lpTargets_) {
    qwen4_step(ids[0], -1);
    qwen4_guests_fill(true);
    return;
  }
  // A few tokens behind a context go through the verify step, up to max_verify()
  // at a time: about 60 ms each, and the guests stay where they are. Through
  // the 40-layer pass below, 5 tokens took 280 to 350 ms, and the server ends
  // every prompt with such a piece (the opening of the assistant's turn, after
  // its snapshot). ENGINE_FEED_VERIFY: up to how many tokens (default 20, 0 off).
  static const uint32_t feedVerify = [] {
    const char *e = std::getenv("ENGINE_FEED_VERIFY");
    return (e && e[0]) ? uint32_t(std::atoi(e)) : 20u;
  }();
  if (mtpEnabled_ && pos_ > 0 && nAll <= feedVerify && !hasImages && !lpTargets_ && !opt_.trace &&
      !gpu_.info().cooperativeMatrix && !std::getenv("ENGINE_SERIAL_PREFILL")) {
    std::vector<std::vector<float>> lg;
    for (uint32_t at = 0; at < nAll;) {
      uint32_t t = std::min(max_verify(), nAll - at);
      if (nAll - at - t == 1 && t > 2) --t; // a verify step takes at least two
      const std::vector<uint32_t> part(ids.begin() + at, ids.begin() + at + t);
      if (t == 1) {
        qwen4_step(part[0], -1);
      } else {
        qwen4_verify_forward(part, lg);
        qwen4_verify_commit(part, t, lg[t - 1], false);
      }
      at += t;
      emit_prefill_progress(at - t, t, nAll, 1u, 1u);
    }
    return;
  }
  // ENGINE_SERIAL_PREFILL forces the one-token-at-a-time decode path (used by
  // --check-decode to compare the batched prefill against decode).
  if (std::getenv("ENGINE_SERIAL_PREFILL")) {
    if (hasImages)
      throw sq::Error("multimodal prefill requires VK_KHR_cooperative_matrix");
    for (uint32_t k = 0; k < nAll; ++k) {
      auto logits = qwen4_step(ids[k], -1);
      if (lpTargets_ && k < lpOut_.size() && (*lpTargets_)[k] < logits.size()) {
        double m = *std::max_element(logits.begin(), logits.end()), z = 0.0;
        for (float v : logits) z += std::exp(double(v) - m);
        lpOut_[k] = float(logits[(*lpTargets_)[k]] - m - std::log(z));
      }
      emit_prefill_progress(k, 1u, nAll, 1u, 1u);
    }
    return;
  }

  std::vector<const ImageSpan *> sortedImgs;
  if (hasImages) {
    sortedImgs.reserve(images->size());
    for (const auto &im : *images) {
      if (im.nx == 0 || im.ny == 0 || uint64_t(im.tokenOffset) + uint64_t(im.nx) * im.ny > nAll)
        throw sq::Error("image span out of range of prefill tokens");
      if (im.emb.size() != size_t(im.nx) * im.ny * H)
        throw sq::Error("image span embedding size mismatch");
      sortedImgs.push_back(&im);
    }
    std::sort(sortedImgs.begin(), sortedImgs.end(),
              [](const ImageSpan *a, const ImageSpan *b) { return a->tokenOffset < b->tokenOffset; });
    for (size_t i = 1; i < sortedImgs.size(); ++i) {
      uint32_t prevEnd = sortedImgs[i - 1]->tokenOffset + sortedImgs[i - 1]->nx * sortedImgs[i - 1]->ny;
      if (sortedImgs[i]->tokenOffset < prevEnd)
        throw sq::Error("overlapping image spans in prefill");
    }
    if (!mropeActive_) {
      if (!ropePosBuf_.buffer)
        ropePosBuf_ = gpu_.alloc(uint64_t(opt_.capacity) * 16u, "qwen4 rope pos");
      mropeActive_ = true;
      ropeCoords_.resize(pos_);
      for (uint32_t i = 0; i < pos_; ++i) ropeCoords_[i] = {i, i, i, 0u};
      if (pos_ > 0) gpu_.upload(ropePosBuf_, 0, ropeCoords_.data(), uint64_t(pos_) * 16u);
    }
  }

  if (mropeActive_) {
    uint32_t curRp = uint32_t(int64_t(pos_) + ropeDelta_);
    size_t imgCursor = 0;
    ropeCoords_.resize(pos_ + nAll);
    for (uint32_t k = 0; k < nAll;) {
      if (imgCursor < sortedImgs.size() && sortedImgs[imgCursor]->tokenOffset == k) {
        const auto *im = sortedImgs[imgCursor++];
        const uint32_t nImg = im->nx * im->ny;
        for (uint32_t j = 0; j < nImg; ++j)
          ropeCoords_[pos_ + k + j] = {curRp, curRp + j / im->nx, curRp + j % im->nx, 0u};
        curRp += std::max(im->nx, im->ny);
        k += nImg;
      } else {
        ropeCoords_[pos_ + k] = {curRp, curRp, curRp, 0u};
        ++curRp;
        ++k;
      }
    }
    ropeDelta_ = int32_t(curRp) - int32_t(pos_ + nAll);
    gpu_.upload(ropePosBuf_, uint64_t(pos_) * 16u, ropeCoords_.data() + pos_, uint64_t(nAll) * 16u);
  }

  timing_.clear();
  uint64_t BA = batch_.address; // (moves when making room for the KV cache halves the chunk)
  const uint32_t lps = std::max(1u, opt_.layersPerSubmit);
  const uint64_t pleSlotBytes = uint64_t(opt_.chunk) * H * 4;
  const uint64_t pleSlotOff[2] = {ioEmbedOff_ + pleSlotBytes, ioEmbedOff_ + 2ull * pleSlotBytes};

  uint32_t firstPleLayer = c.layers;
  if (pleTable_) {
    for (uint32_t l : c.pleLayers)
      if (l < firstPleLayer) firstPleLayer = l;
  }
  const bool usePle = (pleTable_ != nullptr && firstPleLayer < c.layers);

  auto ring_before = [&](uint32_t start) -> std::array<int32_t, 2> {
    if (start == 0) return {pleTokenRing_[0], pleTokenRing_[1]};
    if (start == 1) return {pleTokenRing_[1], int32_t(ids[0])};
    return {int32_t(ids[start - 2]), int32_t(ids[start - 1])};
  };

  auto launch_ple = [&](uint32_t start, uint32_t count, uint32_t slot) -> std::future<void> {
    std::array<int32_t, 2> prev2 = ring_before(start);
    float *dst = reinterpret_cast<float *>(static_cast<char *>(io_.map) + pleSlotOff[slot]);
    return std::async(std::launch::async, [this, &ids, start, count, prev2, dst]() {
      pleTable_->gather(&ids[start], count, prev2.data(), dst);
    });
  };

  // Ranges of three chunks or more go layer by layer where that is set up
  // (qwen4_prefill_layer_major); a last short chunk, logprobs, images and
  // traces take the chunk-by-chunk loop below.
  static const bool laterOk = !(std::getenv("ENGINE_FILL_LATER") && std::getenv("ENGINE_FILL_LATER")[0] == '0');
  const bool refillLater = laterOk && gpu_.has_dma() && !lpTargets_ && !expertGuest_.empty();
  const bool layerMajorOk = !lpTargets_ && !hasImages && !opt_.trace && !mropeActive_;
  std::future<void> pleFut;

  for (uint32_t chunkIdx = 0, c0 = 0; c0 < nAll; ++chunkIdx, c0 += opt_.chunk) {
    // Room for this pass; it may shrink the chunk and the layer-major buffers,
    // so everything below reads them afresh.
    ensure_kv(pos_ + std::min(nAll - c0, std::max(1u, prefillSlots_) * opt_.chunk));
    BA = batch_.address;
    const bool layerMajor = layerMajorOk && prefillSlots_ >= 2;
    // With a copy queue the refill after the prompt picks its units by what the
    // prompt used, so nothing is swapped here with the GPU waiting (up to 256
    // swaps, 90 ms, a pass).
    qwen4_expert_cache_tick(false, refillLater);
    // From three chunks up: below that, staging every expert of every layer
    // costs as much as the chunks' own reads of the experts they use.
    // With the second stage the copies hide behind the layers' own work, and a
    // short prompt stages only what it will likely use: it pays from 64 tokens.
    // ENGINE_PREFILL_LM_MIN overrides.
    static const uint32_t lmMin = [] {
      const char *e = std::getenv("ENGINE_PREFILL_LM_MIN");
      return (e && e[0]) ? uint32_t(std::strtoul(e, nullptr, 10)) : 0u;
    }();
    const uint32_t lmFrom = lmMin ? lmMin : (gpu_.has_dma() && expertStageB_.buffer) ? 64u : 3 * opt_.chunk;
    if (layerMajor && nAll - c0 >= std::max(2u, lmFrom)) {
      const uint32_t n = std::min(nAll - c0, prefillSlots_ * opt_.chunk);
      qwen4_prefill_layer_major(ids, c0, n);
      c0 += n;
      c0 -= opt_.chunk; // the loop adds a chunk (c0 may wrap below zero in between)
      continue;
    }
    const uint32_t Tn = std::min(opt_.chunk, nAll - c0);
    const uint32_t pos0 = pos_;
    const bool lastChunk = (c0 + Tn == nAll);
    const uint32_t slot = chunkIdx & 1u;
    qwen4_guests_evict(false, Tn); // this chunk writes the first Tn rows of the scratch regions
    if (usePle && !pleFut.valid())
      pleFut = launch_ple(c0, Tn, slot);

    // 1. CPU embed runs concurrently with async NVMe PLE gather (parallelized for EXL3 ngram_codec!)
    float *embHost = reinterpret_cast<float *>(static_cast<char *>(io_.map) + ioEmbedOff_);
    if (ck_.is_exl3() && Tn >= 32u) {
      const uint32_t nTh = std::min<uint32_t>(std::max(1u, std::min(16u, std::thread::hardware_concurrency())), Tn / 16u);
      std::vector<std::thread> eth;
      eth.reserve(nTh > 1 ? nTh - 1 : 0);
      auto runSlice = [&](uint32_t ti) {
        uint32_t t0 = uint32_t((uint64_t(Tn) * ti) / nTh);
        uint32_t t1 = uint32_t((uint64_t(Tn) * (ti + 1u)) / nTh);
        for (uint32_t t = t0; t < t1; ++t)
          embed_token(ids[c0 + t], embHost + uint64_t(t) * H);
      };
      for (uint32_t ti = 1; ti < nTh; ++ti) eth.emplace_back(runSlice, ti);
      runSlice(0);
      for (auto &th : eth) th.join();
    } else {
      for (uint32_t t = 0; t < Tn; ++t)
        embed_token(ids[c0 + t], embHost + uint64_t(t) * H);
    }
    for (const ImageSpan *im : sortedImgs) {
      const uint32_t imStart = im->tokenOffset;
      const uint32_t imEnd = imStart + im->nx * im->ny;
      const uint32_t ovStart = std::max(c0, imStart);
      const uint32_t ovEnd = std::min(c0 + Tn, imEnd);
      if (ovStart < ovEnd) {
        const uint32_t cnt = ovEnd - ovStart;
        std::memcpy(embHost + uint64_t(ovStart - c0) * H,
                    im->emb.data() + uint64_t(ovStart - imStart) * H,
                    uint64_t(cnt) * H * 4u);
      }
    }

    // If PLE is already finished (typical for chunk 1+ or warm cache) or needed at layer 0,
    // upload it in the initial command buffer and immediately start prefetching the next chunk.
    bool pleUploaded = !usePle;
    if (usePle && (firstPleLayer == 0 ||
                   pleFut.wait_for(std::chrono::seconds(0)) == std::future_status::ready)) {
      pleFut.get();
      if (!lastChunk)
        pleFut = launch_ple(c0 + Tn, std::min(opt_.chunk, nAll - (c0 + Tn)), slot ^ 1u);
      pleUploaded = true;
    }

    // 2. Upload embeddings once + replicate across HC=4 streams in 1 dispatch!
    gpu_.begin();
    stamps_.clear();
    stamp("start");
    gpu_.copy(io_, ioEmbedOff_, batch_, boff_["mtp_emb"], uint64_t(Tn) * H * 4);
    if (usePle && pleUploaded)
      gpu_.copy(io_, pleSlotOff[slot], batch_, boff_["ple_emb"], uint64_t(Tn) * H * 4);
    gpu_.barrier();
    HcReplicatePush rp{BA + boff_["mtp_emb"], BA + boff_["res"], H, 0u};
    gpu_.dispatch(pipe_["q4_hc_replicate"], rp, Tn);
    gpu_.barrier();

    // If pos0 > 0 and MTP enabled, refresh MTP KV for token 0 using previous chunk's mtp_last_h
    if (mtpEnabled_ && pos0 > 0) {
      qwen4_mtp_kv(BA + boff_["mtp_emb"], scratch_.address + off_["mtp_last_h"], 1, pos0 - 1, false, false);
      // Restore batch res[0] (qwen4_mtp_kv with T=1 used scratch_["res"], not batch_["res"]!)
    }

    // 3. Run all 40 layers in submissions of `lps` layers
    uint32_t gdnIdx = 0, attnIdx = 0;
    bool normDone = false;
    for (uint32_t i = 0; i < c.layers; ++i) {
      if (usePle && !pleUploaded && i == firstPleLayer) {
        // Overlap cold NVMe PLE gather behind layer 0..firstPleLayer-1 on GPU!
        gpu_.submit_wait();
        collect_timing();
        pleFut.get();
        if (!lastChunk)
          pleFut = launch_ple(c0 + Tn, std::min(opt_.chunk, nAll - (c0 + Tn)), slot ^ 1u);
        gpu_.begin();
        stamps_.clear();
        stamp("start");
        gpu_.copy(io_, pleSlotOff[slot], batch_, boff_["ple_emb"], uint64_t(Tn) * H * 4);
        gpu_.barrier();
        pleUploaded = true;
      } else if (i > 0 && (i % lps) == 0) {
        gpu_.submit_wait();
        collect_timing();
        emit_prefill_progress(c0, Tn, nAll, i, c.layers);
        gpu_.begin();
        stamps_.clear();
        stamp("start");
      }
      bool nextIsPle = usePle && (i + 1 < c.layers) &&
                       (std::find(c.pleLayers.begin(), c.pleLayers.end(), i + 1) != c.pleLayers.end());
      uint64_t nextNormW = 0;
      if (i + 1 < c.layers && !nextIsPle) nextNormW = addr(T4(i + 1) + "hc_attn.norm");
      else if (i + 1 == c.layers) nextNormW = addr("text.hc_head.norm");
      qwen4_layer_batch(i, Tn, pos0, gdnIdx, attnIdx, normDone, nextNormW);
      normDone = (nextNormW != 0);
      if (c.fullAttention[i]) ++attnIdx;
      else ++gdnIdx;
      if ((opt_.trace || std::getenv("ENGINE_RES_DUMP")) && lastChunk) { // the last token's residual after each layer, as step() keeps it
        const uint64_t traceOff = ioLogitsOff_ + uint64_t(mtpEnabled_ ? MaxVerify : 1u) * c.vocab * 4;
        gpu_.copy(batch_, boff_["res"] + uint64_t(Tn - 1) * HCD * 4, io_, traceOff + uint64_t(i) * H * 4, H * 4);
        batchTraced_ = true;
      }
    }

    // 4. Save final res_hc[Tn-1] for MTP, and refresh MTP KV for tokens 1..Tn-1
    if (mtpEnabled_ && !lpTargets_) { // it overwrites xn, of which scoring (--ppl) reads every row
      gpu_.copy(batch_, boff_["res"] + uint64_t(Tn - 1) * HCD * 4,
                scratch_, off_["mtp_last_h"], uint64_t(HCD) * 4);
      gpu_.barrier();
      if (Tn > 1) {
        // Note: qwen4_mtp_kv writes to batch_["res"], so save res[0..Tn-2] -> ple_key?
        // Better: pass hidAddr = batch_["res"], wait - qwen4_mtp_kv writes to batch_["res"] AFTER reading hidAddr
        // in q4_mtp_prep into mtp_cat! Because q4_mtp_prep completes before mtp.input_projection writes res,
        // passing batch_["res"] as hidAddr is 100% race-free!
        if (!gpu_.info().cooperativeMatrix && Tn > 2048) {
          // RDNA2 tail-IB insurance: drain the last layer submission before the
          // MTP KV pass so it never shares an IB with a near-timeout QSA submit.
          gpu_.submit_wait();
          collect_timing();
          gpu_.begin();
          stamps_.clear();
          stamp("start");
        }
        qwen4_mtp_kv(BA + boff_["mtp_emb"] + uint64_t(H) * 4, BA + boff_["res"],
                     Tn - 1, pos0, true, false);
        stamp("mtp.kv");
      }
    }

    // 5. Logits: either per-token logprobs (--ppl) or last token of final chunk
    if (lpTargets_) {
      gpu_.host_barrier();
      gpu_.submit_wait();
      collect_timing();
      for (uint32_t t = 0; t < Tn; ++t) {
        if (t % 32 == 0) gpu_.begin();
        qwen4_head(BA + boff_["xn"] + uint64_t(t) * HCD * 2, 1, io_.address + ioLogitsOff_, false, false, false);
        LogprobPush lp{io_.address + ioLogitsOff_, scratch_.address + off_["lp"],
                       c.vocab, (*lpTargets_)[c0 + t], t % 32};
        gpu_.dispatch(pipe_["logprob"], lp, 1);
        gpu_.barrier();
        if (t % 32 == 31 || t + 1 == Tn) {
          gpu_.host_barrier();
          gpu_.submit_wait();
          float v[32];
          gpu_.download(scratch_, off_["lp"], v, 32 * 4);
          uint32_t base = t - (t % 32);
          for (uint32_t j = 0; j <= t % 32; ++j) lpOut_[c0 + base + j] = v[j];
        }
      }
    } else if (lastChunk) {
      qwen4_head(BA + boff_["xn"] + uint64_t(Tn - 1) * HCD * 2, 1, io_.address + ioLogitsOff_, false, false, false);
      stamp("head");
      gpu_.host_barrier();
      gpu_.submit_wait();
      collect_timing();
      lastLogits_.resize(c.vocab);
      std::memcpy(lastLogits_.data(), static_cast<const char *>(io_.map) + ioLogitsOff_,
                  uint64_t(c.vocab) * 4);
    } else {
      gpu_.submit_wait();
      collect_timing();
    }
    emit_prefill_progress(c0, Tn, nAll, c.layers, c.layers);

    // Update PLE token ring with last 2 tokens of this chunk
    if (Tn >= 2) {
      pleTokenRing_[0] = int32_t(ids[c0 + Tn - 2]);
      pleTokenRing_[1] = int32_t(ids[c0 + Tn - 1]);
    } else {
      pleTokenRing_[0] = pleTokenRing_[1];
      pleTokenRing_[1] = int32_t(ids[c0]);
    }
    pos_ += Tn;
  }
  if (std::getenv("ENGINE_BUS_LOG") && expertLog_.buffer && nAll <= opt_.chunk) { // what one pass had to bring across the bus
    const uint32_t X = c.experts;
    const uint32_t *log = static_cast<const uint32_t *>(expertLog_.map);
    uint64_t used = 0, missed = 0, bytes = 0, right = 0, ahead = 0;
    for (size_t u = 0; u < stagedMark_.size() && u < size_t(c.layers) * X; ++u) ahead += stagedMark_[u];
    for (uint32_t l = 0; l < c.layers; ++l)
      if (expertLogKind_[l] == 2)
        for (uint32_t e = 0; e < X; ++e)
          if (log[size_t(l) * 256u + e]) {
            const ExpertUnit &eu = expertUnit_[size_t(l) * X + e];
            ++used;
            if (!stagedMark_.empty() && stagedMark_[size_t(l) * X + e]) ++right;
            if (!expert_served(eu)) ++missed, bytes += uint64_t(eu.bytes[0]) + eu.bytes[1] + eu.bytes[2];
          }
    std::fprintf(stderr, "bus: %u tokens used %llu units, %llu not in VRAM: %.0f MiB to bring in; copied ahead %llu, %llu of them used\n", nAll,
                 (unsigned long long)used, (unsigned long long)missed, bytes / 1048576.0, (unsigned long long)ahead, (unsigned long long)right);
  }
  if (refillLater)
    qwen4_expert_cache_tick(false, true);
  qwen4_guests_fill(!lpTargets_); // back into the store and stages a layer-major pass used
  if (const char *rd = std::getenv("ENGINE_RES_DUMP")) { // debug: the last token's residual after every layer
    const uint64_t traceOff = ioLogitsOff_ + uint64_t(mtpEnabled_ ? MaxVerify : 1u) * c.vocab * 4;
    if (FILE *f = std::fopen(rd, "wb")) {
      std::fwrite(static_cast<const char *>(io_.map) + traceOff, 1, size_t(c.layers) * H * 4, f);
      std::fclose(f);
    }
  }
}

// ---- Experts on the CPU (cpu_experts.hpp) ----

static double cpu_speed_probe_us();

void Model::qwen4_cpu_setup() {
  const char *e = std::getenv("ENGINE_CPU_EXPERTS");
  const auto &c = ck_.config();
  if (!pipe_.count("group_cpu") || !expertTbl_.buffer || !pipe_.count("exl3_moe_3_s"))
    return;
  const sq::Weight &w = ck_.weight(T4(0) + "moe.experts.0.gate");
  if (w.exl3Bits != 3 || c.hidden != 2048 || c.expertFf != 512 || exl3_moe_res()) {
    std::fprintf(stderr, "cpu experts: only for 3-bit experts of 2048 x 512; off\n");
    return;
  }
  auto num = [](const char *name, uint32_t dflt, uint32_t most) {
    const char *v = std::getenv(name);
    return std::min(most, v && v[0] ? uint32_t(std::atoi(v)) : dflt);
  };
  cpuMaxExperts_ = num("ENGINE_CPU_MAX", cpux::MaxExperts, cpux::MaxExperts); // a layer's most; the rest crosses the bus
  cpuMaxRows_ = num("ENGINE_CPU_MAX_ROWS", cpux::MaxRows, cpux::MaxRows);
  cpuCheck_ = std::getenv("ENGINE_CPU_CHECK") != nullptr;
  cpuBox_ = gpu_.alloc_host(CpuBoxBytes, "cpu experts");
  std::memset(cpuBox_.map, 0, cpuBox_.size);
  cpuEvents_.resize(size_t(c.layers) * 2);
  VkEventCreateInfo eci{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
  for (VkEvent &ev : cpuEvents_)
    if (vkCreateEvent(gpu_.device_handle(), &eci, nullptr, &ev) != VK_SUCCESS)
      throw sq::Error("vkCreateEvent failed");
  cpux::leaving::on_timeout([this] {
    for (VkEvent ev : cpuEvents_) vkSetEvent(gpu_.device_handle(), ev);
  });
  const uint32_t X = c.experts;
  cpuPool_ = std::make_unique<cpux::Pool>(
      gpu_.device_handle(), num("ENGINE_CPU_EXPERTS", 0, 64), static_cast<const volatile uint32_t *>(cpuBox_.map), c.hidden,
      c.expertFf, [this, X](uint32_t l, uint32_t x, uint32_t part) {
        const ExpertUnit &u = expertUnit_[size_t(l) * X + x];
        return reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(expertHost_[u.arena].map) + u.off[part]);
      });
  // ENGINE_CPU_ADAPT=0: always cpuMaxExperts_ (see qwen4_cpu_adapt).
  if (const char *a = std::getenv("ENGINE_CPU_ADAPT"); gpu_.info().amdProprietary && !(a && a[0] == '0') && cpuMaxExperts_ > 0) {
    cpuAdapt_.on = true;
    cpuAdapt_.max = cpuAdapt_.cur = cpuMaxExperts_;
    cpuAdapt_.best = cpu_speed_probe_us(); // while loading: the CPU at its own clock
  }
  if (const char *m = std::getenv("ENGINE_CPU_MAIN"); !(m && m[0] == '0')) // the thread that polls the fence helps
    gpu_.set_spin_work([this] { return cpuPool_ && cpuSeq_ != 0 && cpuPool_->help(); });
  if (opt_.verbose)
    std::fprintf(stderr, "cpu experts: %s threads, up to %u experts a layer\n", e, cpuMaxExperts_);
}

// The requests the coming verify step will make, one for gate and up and one for
// down in every layer, and their events unset.
void Model::qwen4_cpu_arm() {
  if (!cpuPool_)
    return;
  if (cpuMaxExperts_ == 0) { // off for now (set_cpu_max_experts): the threads sleep, every expert goes to the card
    cpuSeq_ = 0;
    return;
  }
  const uint32_t layers = ck_.config().layers;
  static uint32_t next = 1;
  if (next > 0xF0000000u) next = 1;
  cpuSeq_ = next;
  next += layers * 2;
  auto *m = static_cast<uint8_t *>(cpuBox_.map);
  std::vector<cpux::Stage> st(size_t(layers) * 2);
  for (uint32_t i = 0; i < st.size(); ++i) {
    vkResetEvent(gpu_.device_handle(), cpuEvents_[i]);
    const bool down = i & 1;
    st[i] = {cpuEvents_[i], cpuSeq_ + i, i / 2, down, reinterpret_cast<const cpux::Header *>(m + CpuHeaderOff),
             reinterpret_cast<const int8_t *>(m + (down ? CpuCodesDnOff : CpuCodesGuOff)),
             reinterpret_cast<int32_t *>(m + (down ? CpuSumsDnOff : CpuSumsGuOff))};
  }
  cpuPool_->arm(std::move(st));
}

// The CPU's speed now: a dependent chain of 20,000 multiply-adds (about 80,000 cycles),
// the faster of two tries, in microseconds.
static double cpu_speed_probe_us() {
  static volatile uint64_t sink = 0;
  double bestUs = 1e30;
  for (int k = 0; k < 2; ++k) {
    uint64_t x = sink + 0x9E3779B97F4A7C15ull;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20000; ++i)
      x = x * 6364136223846793005ull + 1442695040888963407ull;
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    sink = x;
    bestUs = std::min(bestUs, us);
  }
  return bestUs;
}

// Called after every verify step with its time. Blocks of 16 rounds. Untriggered: the
// set number, and the CPU's speed is checked once a block. A block's time is the mean of
// its middle 8 rounds, and a new request (the position jumps) starts the block and any
// comparison over, so a block never mixes two answers or the slow rounds after a read. Triggered (the CPU slower than
// 1.8 times its best; released below 1.5): a block at the current number, one at a
// neighbour, one at the current again; the neighbour is taken if 3% faster than each of
// the two around it (the card switches between a fast and a slow state when hot, some
// rounds taking 70 ms and others 115: one switch inside a comparison then cannot pass for
// a gain), then 3 blocks are held before the next probe (6, then 12, after probes that
// found nothing better, so a CPU slow enough to trigger but already at its best number
// spends about one block in 15 on probes). The experts' results are the
// same to the bit wherever they are computed, so the rounds compared write the same text.
void Model::qwen4_cpu_adapt(double verifySec) {
  CpuAdapt &a = cpuAdapt_;
  if (!a.on || !cpuPool_)
    return;
  constexpr uint32_t Block = 16;
  const uint32_t pos = pos_;
  const bool fresh = pos < a.lastPos || pos > a.lastPos + 64;
  a.lastPos = pos;
  if (fresh) { // another request: start the block over, and a comparison under way
    a.n = 0;
    if (a.phase == 1 || a.phase == 2) {
      a.phase = 0;
      cpuMaxExperts_ = a.trig ? a.cur : a.max;
    }
    return;
  }
  a.t[a.n] = verifySec;
  if (++a.n < Block)
    return;
  a.n = 0;
  double sorted[Block];
  std::copy(a.t, a.t + Block, sorted);
  std::sort(sorted, sorted + Block);
  double mean = 0;
  for (uint32_t k = Block / 4; k < Block - Block / 4; ++k) mean += sorted[k];
  mean /= double(Block / 2);
  const double us = cpu_speed_probe_us();
  a.best = std::min(a.best, us);
  a.ratio = us / a.best;
  // ENGINE_CPU_ADAPT_LOG=1: its choices; =2: also every block's CPU speed and verify time.
  static const int logLevel = [] { const char *e = std::getenv("ENGINE_CPU_ADAPT_LOG"); return e && e[0] ? std::atoi(e) : 0; }();
  const bool log = logLevel >= 1;
  if (logLevel >= 2)
    std::fprintf(stderr, "cpu adapt: block: CPU at 1/%.2f of its best (%.1f us, best %.1f), verify %.1f ms, %u a layer%s\n",
                 a.ratio, us, a.best, 1e3 * mean, cpuMaxExperts_, a.trig ? ", triggered" : "");
  if (!a.trig) {
    if (a.ratio > 1.8) {
      a.trig = true;
      a.phase = 0;
      a.dir = -1;
      if (log) std::fprintf(stderr, "cpu adapt: CPU at 1/%.1f of its best speed: choosing by round time\n", a.ratio);
    }
    cpuMaxExperts_ = a.max;
    return;
  }
  if (a.ratio < 1.5) {
    a.trig = false;
    a.fails = 0;
    a.cur = cpuMaxExperts_ = a.max;
    if (log) std::fprintf(stderr, "cpu adapt: CPU back to 1/%.1f of its best: %u experts a layer\n", a.ratio, a.max);
    return;
  }
  switch (a.phase) {
  case 0: { // a block at the current number ends: try a neighbour
    a.tA = mean;
    int p = int(a.cur) + a.dir;
    if (p < 0 || p > int(a.max)) { a.dir = -a.dir; p = int(a.cur) + a.dir; }
    if (p < 0 || p > int(a.max)) { a.phase = 3; a.hold = 3; break; }
    a.probe = uint32_t(p);
    cpuMaxExperts_ = a.probe;
    a.phase = 1;
    break;
  }
  case 1: // the neighbour's block ends
    a.tB = mean;
    cpuMaxExperts_ = a.cur;
    a.phase = 2;
    break;
  case 2: { // the current number again
    const double around = std::min(a.tA, mean);
    if (log) std::fprintf(stderr, "cpu adapt: probe %u against %u: %.1f against %.1f ms (CPU at 1/%.1f)\n", a.probe, a.cur,
                          1e3 * a.tB, 1e3 * around, a.ratio);
    if (a.tB < 0.97 * around) {
      if (log) std::fprintf(stderr, "cpu adapt: %u -> %u experts a layer (verify %.1f -> %.1f ms, CPU at 1/%.1f)\n",
                            a.cur, a.probe, 1e3 * around, 1e3 * a.tB, a.ratio);
      a.cur = a.probe; // keep going the same way next time
      a.fails = 0;
    } else {
      a.dir = -a.dir;
      a.fails = std::min(a.fails + 1, 2u);
    }
    cpuMaxExperts_ = a.cur;
    a.phase = 3;
    a.hold = 3u << a.fails;
    break;
  }
  default: // holding
    cpuMaxExperts_ = a.cur;
    if (--a.hold == 0) a.phase = 0;
    break;
  }
}

// Lend the elastic picture encoder VRAM: the guests of the layer-major prefill's store and
// stages and of the scratch tails are evicted (as a prefill evicts them; the read after the
// pictures uses those buffers next) and the encoder is placed in them. If it does not fit
// (the KV cache took those buffers), guest arenas are given up for buffers of its own.
void Model::vision_begin(uint32_t maxPatches) {
  if (!vision_ || !vision_->elastic())
    return;
  const auto t0 = std::chrono::steady_clock::now();
  vision_->unplace();
  qwen4_guests_evict(true, UINT32_MAX);
  std::vector<VisionModel::Span> spans;
  for (const vk::Buffer *b : {&prefillStore_, &expertStage_, &expertStageB_})
    if (b->buffer && b->deviceLocal) spans.push_back({*b, 0, b->size});
  if (batch_.deviceLocal)
    for (const BatchLend &r : batchLend_) {
      const uint64_t from = r.off + uint64_t(r.firstRow) * r.rowBytes;
      if (r.off + r.bytes > from) spans.push_back({batch_, from, r.off + r.bytes - from});
    }
  visionOwn_ = !vision_->place(spans, maxPatches);
  if (visionOwn_) {
    const uint64_t need = vision_->weight_bytes() + vision_->scratch_bytes(maxPatches);
    while (gpu_.device_local_free() < need + vramReserve_ && qwen4_guest_arena_free_one()) {
    }
    vision_->place_own(maxPatches);
  }
  if (opt_.verbose) {
    uint64_t lent = 0;
    for (const auto &s : spans) lent += s.size;
    std::fprintf(stderr, "vision: %.0f MiB for pictures of up to %u patches %s, in %.0f ms\n",
                 (vision_->weight_bytes() + vision_->scratch_bytes(maxPatches)) / 1048576.0, maxPatches,
                 visionOwn_ ? "in buffers of its own (the prefill's were too small)" : "lent from the prefill's buffers",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
}

void Model::vision_end() {
  if (!vision_ || !vision_->elastic() || !vision_->placed())
    return;
  vision_->unplace();
  if (visionOwn_)
    qwen4_guest_arenas_grow(); // the VRAM it had back to guests
  visionOwn_ = false;
}

void Model::qwen4_cpu_stop() {
  if (!cpuPool_)
    return;
  cpuPool_->finish();
  cpuSeq_ = 0;
  if (cpuCheck_) {
    const auto *n = reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(cpuBox_.map) + CpuBadOff);
    cpuWrongValues_ += n[0];
    cpuCheckedValues_ += n[1];
  }
}

void Model::qwen4_verify_forward(const std::vector<uint32_t> &tokens,
                                 std::vector<std::vector<float>> &outLogits) {
#ifdef _WIN32
  gpu_.set_spin(true); // writing: keep the core awake between GPU waits (see Gpu::wait)
#endif
  qwen4_expert_cache_tick();
  qwen4_guests_fill_step(192); // beside this step
  const uint32_t Tn = uint32_t(tokens.size());
  if (Tn < 2 || Tn > max_verify())
    throw sq::Error("qwen4_verify_forward: bad batch size " + std::to_string(Tn));
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, HC = c.hcCount, HCD = HC * H;
  if (pos_ + Tn > opt_.capacity) throw sq::Error("context capacity exhausted");
  ensure_kv(pos_ + Tn);
  if (mropeActive_) {
    if (ropeCoords_.size() < pos_ + Tn) ropeCoords_.resize(pos_ + Tn);
    for (uint32_t t = 0; t < Tn; ++t) {
      uint32_t rp = uint32_t(int64_t(pos_ + t) + ropeDelta_);
      ropeCoords_[pos_ + t] = {rp, rp, rp, 0u};
    }
    gpu_.upload(ropePosBuf_, uint64_t(pos_) * 16u, ropeCoords_.data() + pos_, uint64_t(Tn) * 16u);
  }

  float *embHost = reinterpret_cast<float *>(static_cast<char *>(io_.map) + ioEmbedOff_);
  for (uint32_t t = 0; t < Tn; ++t)
    embed_token(tokens[t], embHost + uint64_t(t) * H);
  const uint64_t pleIoOff = ioEmbedOff_ + uint64_t(opt_.chunk) * H * 4;
  float *pleHost = reinterpret_cast<float *>(static_cast<char *>(io_.map) + pleIoOff);
  const bool overlapPle =
      pleTable_ && c.layers >= 2 &&
      std::find(c.pleLayers.begin(), c.pleLayers.end(), 0u) == c.pleLayers.end();
  if (pleTable_ && !overlapPle) {
    pleTable_->gather(tokens.data(), Tn, pleTokenRing_, pleHost);
  }

  cpux::leaving::enter();
  const auto adaptT0 = std::chrono::steady_clock::now();
  qwen4_cpu_arm();
  stamps_.clear();
  timing_.clear();
  if (overlapPle) gpu_.begin_aux();
  else gpu_.begin();
  stamp("start");
  gpu_.copy(io_, ioEmbedOff_, batch_, boff_["mtp_emb"], uint64_t(Tn) * H * 4);
  if (cpuCheck_) gpu_.copy(cpuBox_, CpuZeroOff, batch_, boff_["cpuBad"], 8);
  if (pleTable_ && !overlapPle) gpu_.copy(io_, pleIoOff, batch_, boff_["ple_emb"], uint64_t(Tn) * H * 4);
  gpu_.barrier();
  HcReplicatePush rp{batch_.address + boff_["mtp_emb"], batch_.address + boff_["res"], H, 0u};
  gpu_.dispatch(pipe_["q4_hc_replicate"], rp, Tn);
  gpu_.barrier();

  uint32_t gdnIdx = 0, attnIdx = 0;
  bool normDone = false;
  for (uint32_t i = 0; i < c.layers; ++i) {
    bool nextIsPle = pleTable_ && (i + 1 < c.layers) &&
                     (std::find(c.pleLayers.begin(), c.pleLayers.end(), i + 1) != c.pleLayers.end());
    uint64_t nextNormW = 0;
    if (i + 1 < c.layers && !nextIsPle) nextNormW = addr(T4(i + 1) + "hc_attn.norm");
    else if (i + 1 == c.layers) nextNormW = addr("text.hc_head.norm");
    qwen4_layer_verify(i, Tn, pos_, gdnIdx, attnIdx, normDone, nextNormW);
    normDone = (nextNormW != 0);
    if (c.fullAttention[i]) ++attnIdx;
    else ++gdnIdx;
    // Every few layers go to the GPU while the next ones are recorded
    // (ENGINE_VERIFY_SEGMENT layers a submission, 0 = one submission as before).
    static const uint32_t seg = [] {
      const char *e = std::getenv("ENGINE_VERIFY_SEGMENT");
      return (e && e[0]) ? uint32_t(std::atoi(e)) : 2u;
    }();
    if (seg && i > 0 && i + 1 < c.layers && (i % seg) == 0)
      gpu_.submit_continue();
    if (overlapPle && i == 0) {
      gpu_.submit_aux();
      pleTable_->gather(tokens.data(), Tn, pleTokenRing_, pleHost);
      gpu_.begin_cont();
      gpu_.copy(io_, pleIoOff, batch_, boff_["ple_emb"], uint64_t(Tn) * H * 4);
      gpu_.barrier();
    }
  }

  // Save all Tn res_hc states for MTP commit, then compute batched LM head
  gpu_.copy(batch_, boff_["res"], specHiddens_, 0, uint64_t(Tn) * HCD * 4);
  qwen4_head(batch_.address + boff_["xn"], Tn, io_.address + ioLogitsOff_, false, true);
  stamp("head");
  if (cpuCheck_) gpu_.copy(batch_, boff_["cpuBad"], cpuBox_, CpuBadOff, 8);
  gpu_.host_barrier();
  gpu_.submit_wait();
  collect_timing();
  qwen4_cpu_stop();
  cpux::leaving::exit();
  qwen4_cpu_adapt(std::chrono::duration<double>(std::chrono::steady_clock::now() - adaptT0).count());

  lastVerifyT_ = Tn;
  // The picks are in: swap experts on the copy queue while the CPU samples and
  // the commit and the next drafts run. ENGINE_EXPERT_BESIDE=0: before the next
  // verify step, with the GPU otherwise idle, as without a copy queue.
  static const bool beside = !(std::getenv("ENGINE_EXPERT_BESIDE") && std::getenv("ENGINE_EXPERT_BESIDE")[0] == '0');
  if (beside && gpu_.has_dma())
    qwen4_expert_cache_tick(true);
  qwen4_guests_fill_step(64); // beside the commit and the drafts
  if (outLogits.size() < Tn) // grow only: the callers keep these 1 MB vectors from round to round
    outLogits.resize(Tn);
  const float *src = reinterpret_cast<const float *>(static_cast<const char *>(io_.map) + ioLogitsOff_);
  for (uint32_t t = 0; t < Tn; ++t) {
    outLogits[t].resize(c.vocab);
    std::memcpy(outLogits[t].data(), src + uint64_t(t) * c.vocab, uint64_t(c.vocab) * 4);
  }
}

void Model::qwen4_verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                                const std::vector<float> &finalLogits, bool mtpHasFirst) {
  if (keep == 0 || keep > lastVerifyT_ || tokens.size() != lastVerifyT_)
    throw sq::Error("qwen4_verify_commit: invalid keep count");
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, HC = c.hcCount, HCD = HC * H;
  const uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;

  // Prepare embeddings for tokens needing MTP KV refresh
  const uint32_t firstMtp = mtpHasFirst ? 1u : 0u;
  const uint32_t nMtp = (keep > firstMtp) ? (keep - firstMtp) : 0u;
  if (nMtp > 0) {
    float *embHost = reinterpret_cast<float *>(static_cast<char *>(io_.map) + ioEmbedOff_);
    for (uint32_t k = 0; k < nMtp; ++k)
      embed_token(tokens[firstMtp + k], embHost + uint64_t(k) * H);
  }

  DmaHold hold(gpu_); // touches no expert
  gpu_.begin();
  if (keep == lastVerifyT_) {
    // Full accept: zero-copy swap of state_ and specState_ (covers all 30 GDN states + PLE conv ring!)
    std::swap(state_, specState_);
  } else {
    // Partial accept: replay 30 GDN layers in parallel for `keep` tokens + shift PLE conv ring!
    const uint64_t gdnStride = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
    const uint64_t convBase = batch_.address + boff_["conv"];
    uint32_t gdnIdx = 0;
    for (uint32_t i = 0; i < c.layers; ++i) {
      if (c.fullAttention[i]) continue;
      uint64_t st = state_.address + uint64_t(gdnIdx) * gdnStride;
      uint64_t ring = st + uint64_t(c.linValueHeads) * 128 * 128 * 4;
      uint64_t qkvSrc = specGdnQkv_.address + uint64_t(gdnIdx) * MaxVerify * C * 4;
      uint64_t convSlot = convBase + uint64_t(gdnIdx) * MaxVerify * C * 4;
      ConvBPush cv{qkvSrc, addr(T4(i) + "gdn.convolution"), ring, convSlot, ring,
                   C, c.linKeyHeads, 128, keep, C, c.eps};
      gpu_.dispatch(pipe_["gdn_conv_b"], cv, C / 128);
      ++gdnIdx;
    }
    gpu_.barrier();
    gdnIdx = 0;
    for (uint32_t i = 0; i < c.layers; ++i) {
      if (c.fullAttention[i]) continue;
      uint64_t st = state_.address + uint64_t(gdnIdx) * gdnStride;
      uint64_t abSrc = specGdnAb_.address + uint64_t(gdnIdx) * MaxVerify * 2 * c.linValueHeads * 4;
      uint64_t convSlot = convBase + uint64_t(gdnIdx) * MaxVerify * C * 4;
      RecSPush rc{convSlot, abSrc, addr(T4(i) + "gdn.a_log"), addr(T4(i) + "gdn.dt_bias"),
                  st, st, 0ull, 0ull, 0ull, c.linKeyHeads, c.linValueHeads, keep, C, 0u, c.eps};
      qwen4_gdn_rec(&rc);
      ++gdnIdx;
    }
    // Exact PLE conv ring rollback: shift old ring[keep..8] -> ring[0..8-keep] via temp, append specPleNorm_[0..keep-1]
    if (pleTable_) {
      const uint64_t slotBytes = uint64_t(HCD) * 4;
      const uint64_t keepOld = uint64_t(9u - keep) * slotBytes;
      gpu_.copy(state_, pleRingOff_ + uint64_t(keep) * slotBytes, batch_, boff_["ple_norm"], keepOld);
      gpu_.barrier();
      gpu_.copy(batch_, boff_["ple_norm"], state_, pleRingOff_, keepOld);
      gpu_.copy(specPleNorm_, 0, state_, pleRingOff_ + keepOld, uint64_t(keep) * slotBytes);
    }
    gpu_.barrier();
  }

  // Refresh MTP KV for accepted tokens
  if (nMtp > 0) {
    gpu_.copy(io_, ioEmbedOff_, batch_, boff_["mtp_emb"], uint64_t(nMtp) * H * 4);
    gpu_.barrier();
    uint32_t idx = 0;
    if (!mtpHasFirst && pos_ > 0) {
      qwen4_mtp_kv(batch_.address + boff_["mtp_emb"], scratch_.address + off_["mtp_last_h"],
                   1, pos_ - 1, false, false);
      idx = 1;
    }
    if (idx < nMtp) {
      uint32_t rem = nMtp - idx;
      // RDNA: the verify kernels for 2-5 tokens at once (small-batch projections,
      // the draft head's cache only: the drafts may change, the text cannot).
      // ENGINE_MTP_KV_BATCH=0: one token at a time as before.
      static const bool kvBatch = !(std::getenv("ENGINE_MTP_KV_BATCH") && std::getenv("ENGINE_MTP_KV_BATCH")[0] == '0');
      if (rem > 1 && !gpu_.info().cooperativeMatrix && kvBatch && rem <= std::max(5u, max_verify())) {
        qwen4_mtp_kv(batch_.address + boff_["mtp_emb"] + uint64_t(idx) * H * 4,
                     specHiddens_.address, rem, pos_, false, true);
      } else if (rem > 1 && !gpu_.info().cooperativeMatrix) {
        // RDNA2: qwen4_mtp_kv's batched path is a WMMA GEMM; run it per token,
        // advancing both the embedding and the hidden-state source.
        for (uint32_t k = 0; k < rem; ++k) {
          qwen4_mtp_kv(batch_.address + boff_["mtp_emb"] + uint64_t(idx + k) * H * 4,
                       specHiddens_.address + uint64_t(k) * HCD * 4, 1, pos_ + k, false, false);
        }
      } else {
        qwen4_mtp_kv(batch_.address + boff_["mtp_emb"] + uint64_t(idx) * H * 4,
                     specHiddens_.address, rem, pos_, rem > 1, false);
      }
    }
  }

  // Update mtp_last_h to specHiddens_[keep - 1]
  gpu_.copy(specHiddens_, uint64_t(keep - 1) * HCD * 4, scratch_, off_["mtp_last_h"], uint64_t(HCD) * 4);
  gpu_.submit_wait();

  for (uint32_t k = 0; k < keep; ++k) {
    pleTokenRing_[0] = pleTokenRing_[1];
    pleTokenRing_[1] = int32_t(tokens[k]);
  }
  pos_ += keep;
  if (mropeActive_) ropeCoords_.resize(pos_);
  lastLogits_ = finalLogits;
  lastVerifyT_ = 0;
}

} // namespace eng
