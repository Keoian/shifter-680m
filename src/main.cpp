// engine: run Qwen3.6-35B-A3B SQ4 on the GPU from token IDs.
//   engine --model M.gguf --ids 760,6511,314 [--gen N] [--logits FILE]
//          [--hidden LAYER FILE] [--timing] [--capacity N] [--spv DIR]
// Greedy continuation IDs go to stdout; per-token timing to stderr.
#include "model.hpp"
#include "sampler.hpp"
#include "serve.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

static std::vector<uint32_t> parse_ids(const std::string &s) {
  std::vector<uint32_t> ids;
  if (!s.empty() && s[0] == '@') { // --ids @FILE: IDs separated by commas or white space
    std::ifstream in(s.substr(1));
    if (!in) throw std::runtime_error("cannot open " + s.substr(1));
    std::string text((std::istreambuf_iterator<char>(in)), {});
    for (char &ch : text)
      if (ch == '\n' || ch == '\r' || ch == ' ' || ch == '\t') ch = ',';
    return parse_ids(text);
  }
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ','))
    if (!item.empty())
      ids.push_back(uint32_t(std::stoul(item)));
  return ids;
}

int main(int argc, char **argv) try {
  bool checkDecode = false, checkMtp = false, checkVerify = false, checkSnapshot = false;
  std::string model, spv, logitsFile, hiddenFile, traceFile, probeW, probeIn, probeOut;
  uint32_t probeE = 0;
  bool serve = false, prefillMode = false;
  std::string pplFile;
  uint32_t pplCtx = 512;
  int pplChunks = 0;
  uint32_t pplVerify = 0; // --ppl-verify T: score through the speculative verify path, T tokens a step
  std::string layersIn, layersOut, probeA4;
  std::string probeVisIn, probeVisOut;
  uint32_t probeVisW = 0, probeVisH = 0;
  std::vector<uint32_t> ids;
  int gen = 0, hiddenLayer = -1;
  eng::Options o;
  o.verbose = true;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model") model = next();
    else if (a == "--spv") spv = next();
    else if (a == "--ids") ids = parse_ids(next());
    else if (a == "--gen") gen = std::stoi(next());
    else if (a == "--logits") logitsFile = next();
    else if (a == "--hidden") { hiddenLayer = std::stoi(next()); hiddenFile = next(); }
    else if (a == "--probe") { probeW = next(); probeE = uint32_t(std::stoul(next())); probeIn = next(); probeOut = next(); }
    else if (a == "--layers") { layersIn = next(); layersOut = next(); }
    else if (a == "--serve") serve = true;
    else if (a == "--ppl") pplFile = next();
    else if (a == "--ppl-ctx") pplCtx = uint32_t(std::stoul(next()));
    else if (a == "--ppl-chunks") pplChunks = std::stoi(next());
    else if (a == "--ppl-verify") { pplVerify = uint32_t(std::stoul(next())); o.mtp = true; }
    else if (a == "--a4") o.a4 = true;
    else if (a == "--probe-a4") { probeA4 = next(); probeIn = next(); probeOut = next(); }
    else if (a == "--a4-hsa") o.a4 = o.a4hsa = true;
    else if (a == "--timing") o.timing = true;
    else if (a == "--trace") { o.trace = true; traceFile = next(); }
    else if (a == "--capacity") o.capacity = uint32_t(std::stoul(next()));
    else if (a == "--chunk") { o.chunk = uint32_t(std::stoul(next())); o.chunkSet = true; }
    else if (a == "--layers-per-submit") o.layersPerSubmit = uint32_t(std::stoul(next()));
    else if (a == "--prefill") prefillMode = true;
    else if (a == "--check-decode") checkDecode = true;
    else if (a == "--mtp") o.mtp = true;
    else if (a == "--draft") { o.draft = next(); o.mtp = true; }
    else if (a == "--engram") o.engram = next();
    else if (a == "--expert-profile") o.expertProfile = next();
    else if (a == "--mmproj") o.mmproj = next();
    else if (a == "--probe-vision") {
      probeVisIn = next();
      probeVisW = uint32_t(std::stoul(next()));
      probeVisH = uint32_t(std::stoul(next()));
      probeVisOut = next();
    }
    else if (a == "--spec-k") { o.specK = uint32_t(std::stoul(next())); if (o.specK) o.mtp = true; }
    else if (a == "--mtp-vocab") { o.mtpVocab = uint32_t(std::stoul(next())); o.mtpVocabSet = true; }
    else if (a == "--check-mtp") { checkMtp = true; o.mtp = true; }
    else if (a == "--check-verify") { checkVerify = true; o.mtp = true; }
    else if (a == "--check-snapshot") checkSnapshot = true;
    else throw std::runtime_error("unknown argument " + a);
  }
  if (!layersIn.empty()) {
    // Teacher forcing: IN holds [layers][H] residual inputs (ref x before
    // each layer); run each layer alone at position 0 on fresh state.
    if (spv.empty()) spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();
    eng::Model lm(model, spv, o);
    const uint32_t H = lm.config().hidden;
    std::ifstream in(layersIn, std::ios::binary);
    std::ofstream out(layersOut, std::ios::binary);
    for (uint32_t L = 0; L < lm.config().layers; ++L) {
      std::vector<float> x(H);
      in.read(reinterpret_cast<char *>(x.data()), std::streamsize(H * 4));
      lm.reset();
      std::vector<uint32_t> ex;
      auto y = lm.layer_once(L, x, &ex);
      out.write(reinterpret_cast<const char *>(y.data()), std::streamsize(H * 4));
      out.write(reinterpret_cast<const char *>(lm.lastMixer_.data()), std::streamsize(H * 4));
      std::fprintf(stderr, "layer %u experts", L);
      for (auto e : ex) std::fprintf(stderr, " %u", e);
      std::fprintf(stderr, "\n");
    }
    return 0;
  }
  if (!pplFile.empty()) {
    // Perplexity as llama-perplexity: chunks of pplCtx tokens, each from a
    // fresh state, scoring positions [ctx/2, ctx) (predicting tokens ctx/2+1..).
    if (spv.empty()) spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();
    std::ifstream in(pplFile, std::ios::binary | std::ios::ate);
    std::vector<uint32_t> toks(size_t(in.tellg()) / 4);
    in.seekg(0);
    in.read(reinterpret_cast<char *>(toks.data()), std::streamsize(toks.size() * 4));
    o.capacity = std::max(o.capacity, pplCtx);
    eng::Model pm(model, spv, o);
    size_t chunks = toks.size() / pplCtx;
    if (pplChunks > 0) chunks = std::min<size_t>(chunks, size_t(pplChunks));
    double nll = 0;
    size_t count = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t ch = 0; ch < chunks; ++ch) {
      std::vector<uint32_t> ids(toks.begin() + ch * pplCtx, toks.begin() + (ch + 1) * pplCtx - 1);
      std::vector<uint32_t> tg(toks.begin() + ch * pplCtx + 1, toks.begin() + (ch + 1) * pplCtx);
      pm.reset();
      std::vector<float> lp;
      if (pplVerify >= 2) {
        // Teacher-forced through verify_forward/verify_commit: what speculative
        // decoding leaves in the KV cache and the recurrent state.
        lp.resize(ids.size());
        for (size_t i = 0; i < ids.size(); i += pplVerify) {
          std::vector<uint32_t> batch(ids.begin() + long(i), ids.begin() + long(std::min(ids.size(), i + pplVerify)));
          if (batch.size() < 2) {
            auto lg = pm.step(batch[0]);
            double mx = *std::max_element(lg.begin(), lg.end()), sum = 0;
            for (float v : lg) sum += std::exp(double(v) - mx);
            lp[i] = float(double(lg[tg[i]]) - mx - std::log(sum));
            break;
          }
          std::vector<std::vector<float>> tl;
          pm.verify_forward(batch, tl);
          for (size_t j = 0; j < batch.size(); ++j) {
            const auto &lg = tl[j];
            double mx = *std::max_element(lg.begin(), lg.end()), sum = 0;
            for (float v : lg) sum += std::exp(double(v) - mx);
            lp[i + j] = float(double(lg[tg[i + j]]) - mx - std::log(sum));
          }
          pm.verify_commit(batch, uint32_t(batch.size()), tl.back(), false);
        }
      } else {
        lp = pm.prefill_logprobs(ids, tg);
      }
      for (size_t i = pplCtx / 2 - 1; i < lp.size(); ++i) nll -= lp[i], ++count;
      if (const char *d = std::getenv("ENGINE_PPL_DUMP")) { // every token's log probability, float32 (last chunk)
        std::ofstream f(d, std::ios::binary);
        f.write(reinterpret_cast<const char *>(lp.data()), std::streamsize(lp.size() * 4));
      }
      std::fprintf(stderr, "[%zu/%zu] ppl %.4f  (%.0f s)\n", ch + 1, chunks, std::exp(nll / double(count)),
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::printf("PPL %.4f over %zu tokens (%zu chunks of %u)\n", std::exp(nll / double(count)), count, chunks, pplCtx);
    return 0;
  }
  if (!probeA4.empty()) {
    if (spv.empty()) spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();
    o.a4 = true;
    eng::Model pm(model, spv, o);
    const auto &w = pm.checkpoint().weight(probeA4);
    std::ifstream in(probeIn, std::ios::binary | std::ios::ate);
    uint32_t Tn = uint32_t(size_t(in.tellg()) / 4 / w.k);
    std::vector<float> x(size_t(Tn) * w.k);
    in.seekg(0);
    in.read(reinterpret_cast<char *>(x.data()), std::streamsize(x.size() * 4));
    auto y = pm.probe_a4(probeA4, x, Tn);
    std::ofstream(probeOut, std::ios::binary).write(reinterpret_cast<const char *>(y.data()), std::streamsize(y.size() * 4));
    return 0;
  }
  if (!probeVisIn.empty()) {
    if (o.mmproj.empty()) throw std::runtime_error("--probe-vision requires --mmproj");
    if (spv.empty()) spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();
    vk::Gpu gpu(o.verbose);
    eng::VisionModel vm(gpu, o.mmproj, spv, o.verbose);
    std::ifstream in(probeVisIn, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + probeVisIn);
    size_t sz = size_t(in.tellg());
    if (sz != size_t(probeVisW) * probeVisH * 3u)
      throw std::runtime_error("raw RGB file size mismatch");
    std::vector<uint8_t> rgb(sz);
    in.seekg(0);
    in.read(reinterpret_cast<char *>(rgb.data()), std::streamsize(sz));
    std::vector<float> emb;
    // ENGINE_PROBE_REPS=n: encode n times (the first pays for the scratch buffer)
    const int reps = std::getenv("ENGINE_PROBE_REPS") ? std::max(1, std::atoi(std::getenv("ENGINE_PROBE_REPS"))) : 1;
    for (int rep = 0; rep < reps; ++rep) {
      auto t0 = std::chrono::steady_clock::now();
      vm.encode_rgb_u8(rgb.data(), probeVisW, probeVisH, emb);
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "vision encode %ux%u -> %zu floats in %.2f ms\n",
                   probeVisW, probeVisH, emb.size(), ms);
    }
    std::ofstream(probeVisOut, std::ios::binary).write(reinterpret_cast<const char *>(emb.data()),
                                                       std::streamsize(emb.size() * 4u));
    return 0;
  }
  if (!probeW.empty()) {
    if (spv.empty()) spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();
    eng::Model pm(model, spv, o);
    std::ifstream in(probeIn, std::ios::binary);
    std::vector<float> x(pm.checkpoint().weight(probeW).k);
    in.read(reinterpret_cast<char *>(x.data()), std::streamsize(x.size() * 4));
    auto y = pm.probe(probeW, probeE, x);
    std::ofstream(probeOut, std::ios::binary).write(reinterpret_cast<const char *>(y.data()), std::streamsize(y.size() * 4));
    return 0;
  }
  if (serve) {
    if (spv.empty()) spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();
    eng::Model sm(model, spv, o);
    return eng::serve_stdio(sm);
  }
  if (model.empty() || ids.empty())
    throw std::runtime_error("usage: engine --model M.gguf --ids a,b,c [--gen N]");
  if (spv.empty())
    spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();

  auto t0 = std::chrono::steady_clock::now();
  eng::Model m(model, spv, o);
  auto t1 = std::chrono::steady_clock::now();
  std::fprintf(stderr, "load %.1f s\n", std::chrono::duration<double>(t1 - t0).count());

  std::ofstream lf, hf;
  if (!logitsFile.empty()) lf.open(logitsFile, std::ios::binary);
  if (!hiddenFile.empty()) hf.open(hiddenFile, std::ios::binary);

  uint32_t tok = 0;
  std::vector<float> logits;
  auto run = [&](uint32_t id, bool record) {
    auto s = std::chrono::steady_clock::now();
    if (hiddenLayer >= 0) {
      auto h = m.step(id, hiddenLayer);
      hf.write(reinterpret_cast<const char *>(h.data()), std::streamsize(h.size() * 4));
      return;
    }
    logits = m.step(id);
    if (o.trace) {
      std::ofstream tf(traceFile, std::ios::binary | std::ios::app);
      tf.write(reinterpret_cast<const char *>(m.last_trace().data()), std::streamsize(m.last_trace().size() * 4));
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count();
    if (record && lf) lf.write(reinterpret_cast<const char *>(logits.data()), std::streamsize(logits.size() * 4));
    tok = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::fprintf(stderr, "pos %u  %.2f ms  -> %u\n", m.position() - 1, ms, tok);
    if (o.timing) {
      for (auto &[k, v] : m.last_timing()) std::fprintf(stderr, "   %-12s %8.3f ms\n", k.c_str(), v);
    }
  };
  if (checkDecode) {
    // Decode-vs-prefill consistency at the end of a long prompt: the last
    // token through the decode path (attn_dec) and through the batched path
    // (flash attention), from the same prefix state.
    // (Two tokens: a one-token prefill would itself take the decode path.)
    // ENGINE_CHECK_DECODE_K: how many trailing tokens go through the decode
    // path (default 2); more shows how the two paths drift apart.
    size_t tailN = 2;
    if (const char *ck = std::getenv("ENGINE_CHECK_DECODE_K"); ck && ck[0])
      tailN = std::min<size_t>(ids.size() - 1, std::max<size_t>(2, std::strtoull(ck, nullptr, 10)));
    std::vector<uint32_t> head(ids.begin(), ids.end() - long(tailN));
    std::vector<uint32_t> tail(ids.end() - long(tailN), ids.end());
    // ENGINE_CHECK_FRESH=1: no shared prefix and no snapshot: every token
    // through the decode path from a reset, against one batch from a reset.
    const bool fresh = std::getenv("ENGINE_CHECK_FRESH") != nullptr;
    if (fresh) {
      head.clear();
      tail = ids;
    } else {
      m.prefill(head);
      m.snapshot(0, true);
    }
    std::vector<float> a;
    for (uint32_t t : tail) a = m.step(t);
    std::vector<float> traceD = o.trace ? m.last_trace() : std::vector<float>();
    if (fresh) m.reset();
    else m.restore(0);
    m.prefill(tail);
    std::vector<float> b = m.current_logits();
    if (o.trace) { // --trace FILE --check-decode: where the two paths part, layer by layer
      std::vector<float> traceB = m.batch_trace();
      const size_t H = m.config().hidden;
      for (size_t L = 0; L * H < traceD.size() && L * H < traceB.size(); ++L) {
        double num = 0, den = 0;
        for (size_t d = 0; d < H; ++d) {
          double x = traceD[L * H + d], y = traceB[L * H + d];
          num += (x - y) * (x - y);
          den += y * y;
        }
        std::printf("layer %2zu%s  rel diff %.3e  |batch| %.3f\n", L, m.config().fullAttention[L] ? " attn" : " gdn ",
                    std::sqrt(num / std::max(den, 1e-30)), std::sqrt(den));
      }
    }
    auto lsm = [](const std::vector<float> &x) {
      double mx = *std::max_element(x.begin(), x.end()), s = 0;
      for (float v : x) s += std::exp(v - mx);
      std::vector<double> r(x.size());
      for (size_t i = 0; i < x.size(); ++i) r[i] = x[i] - mx - std::log(s);
      return r;
    };
    auto la = lsm(a), lb = lsm(b);
    double kl = 0;
    for (size_t i = 0; i < la.size(); ++i) kl += std::exp(lb[i]) * (lb[i] - la[i]);
    size_t ta = std::max_element(a.begin(), a.end()) - a.begin(), tb = std::max_element(b.begin(), b.end()) - b.begin();
    std::printf("check-decode n=%zu KL(prefill||decode)=%.3e argmax %zu %zu\n", ids.size(), kl, ta, tb);
    return 0;
  }
  if (checkMtp) {
    // Measure MTP step-1, step-2, step-3 greedy acceptance against main model.
    if (!m.mtp_enabled())
      throw std::runtime_error("model has no MTP weights");
    auto s0 = std::chrono::steady_clock::now();
    m.prefill(ids);
    double psec = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
    std::fprintf(stderr, "prefill %zu tokens %.3f s (%.1f tok/s)\n", ids.size(), psec, ids.size() / psec);
    int ngen = gen > 0 ? gen : 32;
    auto argmax = [](const std::vector<float> &v) -> uint32_t {
      return uint32_t(std::max_element(v.begin(), v.end()) - v.begin());
    };
    const auto &sl = m.mtp_shortlist();
    auto draft_tok = [&](uint32_t token, uint32_t mtpPos, bool chain, bool useShort, double &msOut) -> uint32_t {
      auto dt0 = std::chrono::steady_clock::now();
      uint32_t tokOut = m.mtp_draft_greedy(token, mtpPos, chain, useShort);
      msOut = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
      return tokOut;
    };
    uint32_t cur = argmax(m.current_logits());
    if (m.dspark_enabled()) {
      const uint32_t K = m.spec_k() ? std::min(7u, m.spec_k()) : 7u;
      std::vector<uint32_t> mainToks{cur};
      std::vector<std::vector<uint32_t>> props(ngen);
      double msTot = 0;
      std::map<std::string, double> dsAcc, stepAcc;
      for (int g = 0; g < ngen; ++g) {
        auto dt0 = std::chrono::steady_clock::now();
        props[g] = m.dspark_draft_block(cur, K, nullptr, false);
        msTot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
        if (o.timing)
          for (auto &[k, v] : m.dspark_timing()) dsAcc[k] += v;
        cur = argmax(m.step(cur));
        if (o.timing)
          for (auto &[k, v] : m.last_timing()) stepAcc[k] += v;
        mainToks.push_back(cur);
      }
      int hit1 = 0;
      std::vector<int> hits(K, 0);
      double expAcc = 0;
      int fullN = std::max(1, ngen - int(K) + 1);
      for (int g = 0; g < fullN; ++g) {
        bool ok = true;
        double acc = 1.0;
        for (uint32_t d = 0; d < K; ++d) {
          ok = ok && (props[g][d] == mainToks[g + 1 + int(d)]);
          if (ok) {
            hits[d]++;
            acc += 1.0;
            if (d == 0) hit1++;
          } else {
            break;
          }
        }
        expAcc += acc;
      }
      std::printf("check-dspark n=%d K=%u shortlist=%zu (%.2f ms/block): step1=%d/%d (%.1f%%)",
                  fullN, K, sl.size(), msTot / ngen, hit1, fullN, 100.0 * hit1 / fullN);
      for (uint32_t d = 1; d < K; ++d)
        std::printf(" c%u=%.1f%%", d + 1, 100.0 * hits[d] / fullN);
      std::printf(" avg_toks=%.2f\n", expAcc / fullN);
      if (o.timing) {
        std::fprintf(stderr, "dspark avg timing (%d blocks):\n", ngen);
        for (auto &[k, v] : dsAcc)
          std::fprintf(stderr, "   %-14s %8.3f ms\n", k.c_str(), v / ngen);
        std::fprintf(stderr, "main step avg timing (%d steps, dspark.ctx=%.3f ms):\n",
                     ngen, stepAcc["dspark.ctx"] / ngen);
      }
      return 0;
    }
    std::vector<uint32_t> mainToks{cur};
    std::vector<uint32_t> d1Full, d1Short, d2Short, d3Short;
    double msFull = 0, msShort = 0;
    std::map<std::string, double> fullAcc, shortAcc;
    for (int g = 0; g < ngen; ++g) {
      uint32_t mp = m.position() - 1;
      double mf = 0, ms1 = 0, ms2 = 0, ms3 = 0;
      uint32_t p1f = draft_tok(cur, mp, false, false, mf);
      if (o.timing)
        for (auto &[k, v] : m.last_timing()) fullAcc[k] += v;
      uint32_t p1s = draft_tok(cur, mp, false, true, ms1);
      if (o.timing)
        for (auto &[k, v] : m.last_timing()) shortAcc[k] += v;
      uint32_t p2s = draft_tok(p1s, mp + 1, true, true, ms2);
      uint32_t p3s = draft_tok(p2s, mp + 2, true, true, ms3);
      msFull += mf;
      msShort += ms1;
      d1Full.push_back(p1f);
      d1Short.push_back(p1s);
      d2Short.push_back(p2s);
      d3Short.push_back(p3s);
      auto lg = m.step(cur);
      cur = argmax(lg);
      mainToks.push_back(cur);
    }
    int hit1f = 0, hit1s = 0, hit2s = 0, hit3s = 0;
    double expAcc3 = 0;
    for (int g = 0; g < ngen; ++g) {
      bool h1f = (d1Full[g] == mainToks[g + 1]);
      bool h1s = (d1Short[g] == mainToks[g + 1]);
      bool h2s = h1s && (g + 2 < int(mainToks.size())) && (d2Short[g] == mainToks[g + 2]);
      bool h3s = h2s && (g + 3 < int(mainToks.size())) && (d3Short[g] == mainToks[g + 3]);
      hit1f += h1f;
      hit1s += h1s;
      if (g + 2 < int(mainToks.size())) hit2s += h2s;
      if (g + 3 < int(mainToks.size())) hit3s += h3s;
      expAcc3 += 1.0 + (h1s ? 1.0 : 0.0) + (h2s ? 1.0 : 0.0) + (h3s ? 1.0 : 0.0);
    }
    std::printf("check-mtp n=%d shortlist=%zu: step1_full=%d/%d (%.1f%%, %.2f ms) "
                "step1_short=%d/%d (%.1f%%, %.2f ms) chain2=%d/%d (%.1f%%) chain3=%d/%d (%.1f%%) "
                "avg_toks(K=3)=%.2f\n",
                ngen, sl.size(), hit1f, ngen, 100.0 * hit1f / ngen, msFull / ngen,
                hit1s, ngen, 100.0 * hit1s / ngen, msShort / ngen,
                hit2s, std::max(1, ngen - 1), 100.0 * hit2s / std::max(1, ngen - 1),
                hit3s, std::max(1, ngen - 2), 100.0 * hit3s / std::max(1, ngen - 2),
                expAcc3 / ngen);
    if (o.timing) {
      std::fprintf(stderr, "qwen mtp avg timing (%d drafts, short vs full):\n", ngen);
      for (auto &[k, v] : shortAcc)
        std::fprintf(stderr, "   %-14s %8.3f ms (full %8.3f ms)\n", k.c_str(), v / ngen, fullAcc[k] / ngen);
    }
    return 0;
  }
  if (checkSnapshot) {
    // Does a snapshot bring the cache back? The prompt but its last token, a
    // snapshot and a step; then a different prompt over the same positions; then
    // the snapshot again and the same step. Same path both times: the same bits.
    if (ids.size() < 64)
      throw std::runtime_error("check-snapshot needs at least 64 ids");
    std::vector<uint32_t> head(ids.begin(), ids.end() - 1), other(head.rbegin(), head.rend());
    m.prefill(head);
    m.snapshot(0, true);
    std::vector<float> a = m.step(ids.back());
    m.reset();
    m.prefill(other);
    if (!m.restore(0))
      throw std::runtime_error("check-snapshot: restore failed");
    std::vector<float> b = m.step(ids.back());
    size_t differ = 0;
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      differ += a[i] != b[i];
      worst = std::max(worst, double(std::fabs(a[i] - b[i])));
    }
    std::printf("check-snapshot: %zu of %zu logits differ after the restore (largest difference %.3g)\n", differ, a.size(), worst);
    return differ ? 1 : 0;
  }
  if (checkVerify) {
    // Check verify_forward(T=2..maxV) + state rollback against sequential step().
    const uint32_t maxV = m.max_verify();
    if (ids.size() < size_t(maxV) + 5)
      throw std::runtime_error("check-verify needs at least " + std::to_string(maxV + 5) + " ids");
    std::vector<uint32_t> prefix(ids.begin(), ids.end() - (maxV + 1));
    std::vector<uint32_t> tail(ids.end() - (maxV + 1), ids.end()); // maxV verify + 1 post-rollback
    m.prefill(prefix);
    m.snapshot(0, true);
    auto lsm = [](const std::vector<float> &x) {
      double mx = *std::max_element(x.begin(), x.end()), s = 0;
      for (float v : x) s += std::exp(v - mx);
      std::vector<double> r(x.size());
      for (size_t i = 0; i < x.size(); ++i) r[i] = x[i] - mx - std::log(s);
      return r;
    };
    auto kl_div = [&](const std::vector<float> &a, const std::vector<float> &b) {
      auto la = lsm(a), lb = lsm(b);
      double kl = 0;
      for (size_t i = 0; i < la.size(); ++i) kl += std::exp(lb[i]) * (lb[i] - la[i]);
      return kl;
    };
    auto argmax = [](const std::vector<float> &x) {
      return size_t(std::max_element(x.begin(), x.end()) - x.begin());
    };
    // Reference: (maxV + 1) sequential step() calls.
    std::vector<std::vector<float>> ref(maxV + 1);
    for (uint32_t i = 0; i < maxV + 1; ++i)
      ref[i] = m.step(tail[i]);
    for (uint32_t T = 2; T <= maxV; ++T) {
      m.restore(0);
      std::vector<uint32_t> batch(tail.begin(), tail.begin() + T);
      std::vector<std::vector<float>> vlg;
      auto vt0 = std::chrono::steady_clock::now();
      m.verify_forward(batch, vlg);
      double vms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vt0).count();
      double maxKl = 0;
      bool allArgmax = true;
      std::fprintf(stderr, "  T=%u per-tok KL:", T);
      for (uint32_t i = 0; i < T; ++i) {
        double k = kl_div(vlg[i], ref[i]);
        std::fprintf(stderr, " [%u]=%.2e(%zu/%zu)", i, k, argmax(vlg[i]), argmax(ref[i]));
        maxKl = std::max(maxKl, k);
        if (argmax(vlg[i]) != argmax(ref[i])) allArgmax = false;
      }
      std::fprintf(stderr, "\n");
      if (o.timing && T == 4) {
        for (auto &[k, v] : m.last_timing())
          std::fprintf(stderr, "   %-12s %8.3f ms\n", k.c_str(), v);
      }
      // Test partial rollback: keep = T / 2 (strictly < T), then step(tail[keep]).
      uint32_t keep = std::max(1u, T / 2);
      auto ct0 = std::chrono::steady_clock::now();
      m.verify_commit(batch, keep, vlg[keep - 1], false);
      double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ct0).count();
      auto after = m.step(tail[keep]);
      double rbKl = kl_div(after, ref[keep]);
      bool rbMatch = (argmax(after) == argmax(ref[keep]));
      std::printf("check-verify T=%u (pos=%zu): verify=%.2f ms maxKL=%.2e argmax=%s | "
                  "rollback(keep=%u)=%.2f ms nextKL=%.2e argmax=%s\n",
                  T, prefix.size(), vms, maxKl, allArgmax ? "OK" : "DIFF",
                  keep, cms, rbKl, rbMatch ? "OK" : "DIFF");
    }
    return 0;
  }
  if (prefillMode) {
    // Batched prompt, then greedy continuation from its last logits.
    auto s = std::chrono::steady_clock::now();
    m.prefill(ids);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count();
    std::fprintf(stderr, "prefill %zu tokens %.3f s (%.1f tok/s)\n", ids.size(), sec, ids.size() / sec);
    if (o.timing)
      for (auto &[k, v] : m.last_timing()) std::fprintf(stderr, "   %-12s %8.1f ms\n", k.c_str(), v);
    logits = m.current_logits();
    if (lf) lf.write(reinterpret_cast<const char *>(logits.data()), std::streamsize(logits.size() * 4));
    tok = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
  } else {
    for (std::size_t i = 0; i < ids.size(); ++i)
      run(ids[i], i + 1 == ids.size() || !lf ? i + 1 == ids.size() : false);
  }
  if (hiddenLayer >= 0) return 0;
  std::vector<uint32_t> out{tok};
  if (o.specK > 0 && m.mtp_enabled() && gen > 1) {
    auto argmax = [](const std::vector<float> &v) -> uint32_t {
      return uint32_t(std::max_element(v.begin(), v.end()) - v.begin());
    };
    const auto &sl = m.mtp_shortlist();
    const bool useShort = !sl.empty();
    uint32_t totalDrafted = 0, totalAccepted = 0, rounds = 0;
    double verifySec = 0, commitSec = 0;
    uint64_t verifyTokens = 0;
    std::map<std::string, double> verifyAcc;
    auto gt0 = std::chrono::steady_clock::now();
    uint32_t nextTok = tok;
    // ENGINE_ALT=<rounds>: rotate settings every that many rounds, listed in ENGINE_ALT_CPU
    // (experts a layer on the CPU) and ENGINE_ALT_SPIN (1/0: poll the fence), and report the
    // time a token under each. Neither changes the tokens, so all settings see the same text
    // and the same heat.
    const char *altEnv = std::getenv("ENGINE_ALT");
    const uint32_t altPeriod = altEnv ? uint32_t(std::max(1, std::atoi(altEnv))) : 0u;
    auto parseList = [](const char *e) {
      std::vector<int> v;
      for (const char *p = e; p && *p;) { v.push_back(std::atoi(p)); p = std::strchr(p, ','); if (p) ++p; }
      return v;
    };
    const std::vector<int> altCpu = parseList(std::getenv("ENGINE_ALT_CPU")), altSpin = parseList(std::getenv("ENGINE_ALT_SPIN"));
    const size_t altN = std::max<size_t>({1, altCpu.size(), altSpin.size()});
    std::vector<double> altSec(altN, 0.0);
    std::vector<size_t> altTok(altN, 0), altRounds(altN, 0);
    int altCur = -1;
    size_t altOut0 = 0;
    auto altT0 = std::chrono::steady_clock::now();
    auto altClose = [&] {
      if (altCur < 0) return;
      altSec[altCur] += std::chrono::duration<double>(std::chrono::steady_clock::now() - altT0).count();
      altTok[altCur] += out.size() - altOut0;
      ++altRounds[altCur];
    };
    while (int(out.size()) < gen && m.position() < m.capacity()) {
      if (altPeriod) {
        altClose();
        altCur = int((rounds / altPeriod) % altN);
        if (!altCpu.empty()) m.set_cpu_max_experts(uint32_t(altCpu[altCur % altCpu.size()]));
        if (!altSpin.empty()) m.force_spin(altSpin[altCur % altSpin.size()]);
        altOut0 = out.size();
        altT0 = std::chrono::steady_clock::now();
      }
      uint32_t rem = uint32_t(gen - int(out.size()));
      uint32_t remCap = m.capacity() - m.position();
      uint32_t K = (m.position() > 0 && rem > 1 && remCap > 1)
                       ? std::min({m.spec_k(), m.max_verify() - 1, rem, remCap - 1})
                       : 0u;
      if (K == 0) {
        auto lg = m.step(nextTok);
        nextTok = argmax(lg);
        out.push_back(nextTok);
        ++rounds;
        continue;
      }
      std::vector<uint32_t> batch{nextTok};
      uint32_t cur = nextTok;
      if (m.dspark_enabled()) {
        auto props = m.dspark_draft_block(nextTok, K);
        for (uint32_t p : props) batch.push_back(p);
      } else {
        const auto specConf = eng::spec_conf_thresholds();
        const bool useConf = specConf[0] > 0.f || specConf[1] > 0.f || specConf[2] > 0.f;
        float cumConf = 1.0f;
        for (uint32_t d = 0; d < K; ++d) {
          float peak = 1.0f;
          uint32_t dtok = m.mtp_draft_greedy(cur, m.position() - 1 + d, d > 0, useShort,
                                             useConf ? &peak : nullptr);
          if (useConf) {
            cumConf *= peak;
            float dropThr = (d == 0) ? specConf[2] : specConf[1];
            if (dropThr > 0.f && cumConf < dropThr) break;
            batch.push_back(dtok);
            cur = dtok;
            if (specConf[0] > 0.f && cumConf < specConf[0]) break;
          } else {
            batch.push_back(dtok);
            cur = dtok;
          }
        }
      }
      uint32_t drafted = uint32_t(batch.size() - 1);
      if (drafted == 0) {
        auto lg = m.step(nextTok);
        nextTok = argmax(lg);
        out.push_back(nextTok);
        ++rounds;
        continue;
      }
      // Kept from round to round: a new 5 MB of pages for every round cost about 2 ms.
      static std::vector<std::vector<float>> tlogits;
      auto vt0 = std::chrono::steady_clock::now();
      m.verify_forward(batch, tlogits);
      verifySec += std::chrono::duration<double>(std::chrono::steady_clock::now() - vt0).count();
      verifyTokens += batch.size();
      if (o.timing)
        for (auto &[k, v] : m.last_timing()) verifyAcc[k] += v;
      uint32_t keep = 1, acc = 0;
      uint32_t corr = 0;
      bool rejected = false;
      for (uint32_t d = 0; d < drafted; ++d) {
        uint32_t pred = argmax(tlogits[d]);
        if (pred == batch[d + 1]) {
          ++acc;
          ++keep;
          out.push_back(pred);
          if (int(out.size()) >= gen) break;
        } else {
          corr = pred;
          rejected = true;
          break;
        }
      }
      auto ct0 = std::chrono::steady_clock::now();
      m.verify_commit(batch, keep, tlogits[keep - 1], true);
      commitSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - ct0).count();
      totalDrafted += drafted;
      totalAccepted += acc;
      ++rounds;
      if (int(out.size()) >= gen) break;
      nextTok = rejected ? corr : argmax(tlogits[keep - 1]);
      out.push_back(nextTok);
    }
    double gsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - gt0).count();
    if (altPeriod) {
      altClose();
      for (size_t i = 0; i < altN; ++i)
        std::fprintf(stderr, "alt cpu=%d spin=%d: %zu rounds, %zu tokens in %.3f s: %.2f ms a round, %.1f tok/s\n",
                     altCpu.empty() ? -1 : altCpu[i % altCpu.size()], altSpin.empty() ? -1 : altSpin[i % altSpin.size()],
                     altRounds[i], altTok[i], altSec[i], 1e3 * altSec[i] / std::max<size_t>(1, altRounds[i]),
                     altTok[i] / std::max(1e-9, altSec[i]));
    }
    std::fprintf(stderr, "spec decode (K=%u, vocab=%zu): %zu tokens in %.3f s (%.1f tok/s), "
                 "rounds=%u avg=%.2f tok/round accept=%u/%u (%.1f%%)\n",
                 m.spec_k(), sl.size(), out.size() - 1, gsec, (out.size() - 1) / gsec,
                 rounds, double(out.size() - 1) / std::max(1u, rounds),
                 totalAccepted, totalDrafted,
                 totalDrafted ? 100.0 * totalAccepted / totalDrafted : 0.0);
    if (rounds)
      std::fprintf(stderr, "  per round: %.1f ms = verify %.1f (%.2f tokens) + commit %.1f + drafts and the rest %.1f\n",
                   1e3 * gsec / rounds, 1e3 * verifySec / rounds, double(verifyTokens) / rounds,
                   1e3 * commitSec / rounds, 1e3 * (gsec - verifySec - commitSec) / rounds);
    if (o.timing)
      for (auto &[k, v] : verifyAcc) std::fprintf(stderr, "   verify %-12s %8.3f ms/round\n", k.c_str(), v / std::max(1u, rounds));
  } else {
    auto gt0 = std::chrono::steady_clock::now();
    for (int g = 1; g < gen; ++g) {
      run(tok, true);
      out.push_back(tok);
    }
    if (gen > 1) {
      double gsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - gt0).count();
      std::fprintf(stderr, "decode: %d tokens in %.3f s (%.1f tok/s)\n",
                   gen - 1, gsec, (gen - 1) / gsec);
    }
  }
  for (std::size_t i = 0; i < out.size(); ++i)
    std::printf("%s%u", i ? "," : "", out[i]);
  std::printf("\n");
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
