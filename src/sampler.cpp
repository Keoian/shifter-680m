#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace eng {

SparseDist sample_dist(std::span<const float> logits, std::span<const uint32_t> idMap,
                       const SampleParams &p, const std::unordered_set<uint32_t> &seen) {
  const uint32_t n = uint32_t(logits.size());
  const bool mapped = !idMap.empty();
  auto tokId = [&](uint32_t i) -> uint32_t { return mapped ? idMap[i] : i; };
  // Penalised tokens are marked in a byte map (a hash lookup per logit cost
  // several milliseconds a token over 248,320 logits).
  const bool pen = ((p.repetition != 1.0f && p.repetition > 0.0f) || p.presence != 0.0f) && !seen.empty();
  static thread_local std::vector<uint8_t> mark;
  if (pen)
    for (uint32_t id : seen) {
      if (id >= mark.size()) mark.resize(size_t(id) + 1, 0);
      mark[id] = 1;
    }
  struct Unmark {
    const std::unordered_set<uint32_t> &seen;
    bool on;
    ~Unmark() {
      if (on)
        for (uint32_t id : seen) mark[id] = 0;
    }
  } unmark{seen, pen};
  const uint8_t *const mk = mark.data(); // (not through the thread-local in the loop)
  const size_t mkN = mark.size();
  const float *const lg = logits.data();
  auto value = [&](uint32_t i) -> float {
    float v = lg[i];
    if (pen) {
      const uint32_t t = tokId(i);
      if (t < mkN && mk[t]) {
        if (p.repetition != 1.0f && p.repetition > 0.0f)
          v = (v < 0.0f) ? (v * p.repetition) : (v / p.repetition);
        if (p.presence != 0.0f)
          v -= p.presence;
      }
    }
    return v;
  };
  // Penalised values once, into a buffer the passes below read.
  static thread_local std::vector<float> valsBuf;
  const float *vals = lg;
  if (pen) {
    valsBuf.resize(n);
    float *vb = valsBuf.data();
    if (!mapped) { // copy, then touch only the penalised ids
      std::memcpy(vb, lg, size_t(n) * 4);
      for (uint32_t id : seen)
        if (id < n) vb[id] = value(id);
    } else {
      for (uint32_t i = 0; i < n; ++i) vb[i] = value(i);
    }
    vals = vb;
  }
  SparseDist out;
  if (p.temperature <= 0) { // the largest; among equals the lowest token id
    float bv = vals[0];
    for (uint32_t i = 1; i < n; ++i) bv = std::max(bv, vals[i]);
    uint32_t best = ~0u;
    for (uint32_t i = 0; i < n; ++i)
      if (vals[i] == bv) best = std::min(best, tokId(i));
    out.items.push_back({best, 1.0});
    return out;
  }
  uint32_t k = p.topK ? std::min(p.topK, n) : std::min<uint32_t>(n, 1024);
  // The k largest without sorting the vocabulary (it was a 248,320-element
  // partial sort per sampled token, most of a round's CPU time at temperature
  // > 0): a histogram of the values finds a floor that at least k of them
  // reach, and only those are sorted. Same k, same order.
  std::vector<std::pair<float, uint32_t>> c;
  if (n > 4u * k) {
    float lo = vals[0], hi = lo;
    for (uint32_t i = 1; i < n; ++i) {
      lo = std::min(lo, vals[i]);
      hi = std::max(hi, vals[i]);
    }
    constexpr uint32_t Bins = 4096;
    uint32_t hist[Bins] = {};
    const float scale = (hi > lo) ? float(Bins - 1) / (hi - lo) : 0.0f;
    for (uint32_t i = 0; i < n; ++i)
      ++hist[uint32_t((vals[i] - lo) * scale)];
    uint32_t bin = Bins - 1, have = hist[Bins - 1];
    while (bin > 0 && have < k)
      have += hist[--bin];
    const float cut = lo + float(bin) / std::max(scale, 1e-30f) - 1e-3f * std::abs(hi - lo) / float(Bins); // just under the bin's edge
    c.reserve(have + 64);
    for (uint32_t i = 0; i < n; ++i)
      if (vals[i] >= cut && uint32_t((vals[i] - lo) * scale) >= bin)
        c.push_back({vals[i], tokId(i)});
  } else {
    c.resize(n);
    for (uint32_t i = 0; i < n; ++i)
      c[i] = {vals[i], tokId(i)};
  }
  k = std::min<uint32_t>(k, uint32_t(c.size()));
  std::partial_sort(c.begin(), c.begin() + k, c.end(), [](auto &a, auto &b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  });
  c.resize(k);
  double mx = c[0].first, z = 0;
  std::vector<double> pr(k);
  for (uint32_t i = 0; i < k; ++i)
    z += pr[i] = std::exp((c[i].first - mx) / p.temperature);
  for (auto &v : pr)
    v /= z;
  uint32_t keep = k;
  if (p.topP < 1.0f) {
    double cum = 0;
    for (uint32_t i = 0; i < k; ++i)
      if ((cum += pr[i]) >= p.topP) {
        keep = i + 1;
        break;
      }
  }
  if (p.minP > 0)
    while (keep > 1 && pr[keep - 1] < p.minP * pr[0])
      --keep;
  double total = 0;
  for (uint32_t i = 0; i < keep; ++i)
    total += pr[i];
  out.items.reserve(keep);
  for (uint32_t i = 0; i < keep; ++i)
    out.items.push_back({c[i].second, pr[i] / total});
  return out;
}

uint32_t draw_dist(const SparseDist &d, std::mt19937_64 &rng) {
  if (d.items.size() <= 1)
    return d.items[0].first;
  std::uniform_real_distribution<double> u(0.0, 1.0);
  double r = u(rng);
  for (const auto &[tok, pr] : d.items)
    if ((r -= pr) <= 0.0)
      return tok;
  return d.items.back().first;
}

bool verify_sample(uint32_t tok, const SparseDist &q, const SparseDist &p,
                   std::mt19937_64 &rng, uint32_t &correction) {
  if (q.items.size() == 1 && p.items.size() == 1) {
    if (tok == p.items[0].first)
      return true;
    correction = p.items[0].first;
    return false;
  }
  auto prob_of = [](const SparseDist &d, uint32_t id) -> double {
    for (const auto &[t, pr] : d.items)
      if (t == id)
        return pr;
    return 0.0;
  };
  double pTok = prob_of(p, tok);
  double qTok = prob_of(q, tok);
  if (pTok >= qTok && pTok > 0.0)
    return true;
  if (qTok > 0.0) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    if (u(rng) * qTok < pTok)
      return true;
  }
  // Rejected: resample from normalize(max(0, p - q)).
  std::vector<std::pair<uint32_t, double>> res;
  res.reserve(p.items.size());
  std::unordered_map<uint32_t, double> qOf; // (a scan of q per item of p was a million steps)
  qOf.reserve(q.items.size() * 2);
  for (const auto &[t, pr] : q.items) qOf.emplace(t, pr);
  double sum = 0.0;
  for (const auto &[t, pr] : p.items) {
    auto it = qOf.find(t);
    double diff = pr - (it == qOf.end() ? 0.0 : it->second);
    if (diff > 0.0) {
      res.push_back({t, diff});
      sum += diff;
    }
  }
  if (sum <= 1e-12) {
    correction = draw_dist(p, rng);
    return false;
  }
  std::uniform_real_distribution<double> u(0.0, sum);
  double r = u(rng);
  for (const auto &[t, pr] : res)
    if ((r -= pr) <= 0.0) {
      correction = t;
      return false;
    }
  correction = res.back().first;
  return false;
}

uint32_t sample(std::span<const float> logits, const SampleParams &p, std::mt19937_64 &rng,
                const std::unordered_set<uint32_t> &seen) {
  return draw_dist(sample_dist(logits, {}, p, seen), rng);
}

float draft_confidence(std::span<const float> logits) {
  if (logits.empty())
    return 0.0f;
  float mx = *std::max_element(logits.begin(), logits.end());
  float sum = 0.0f;
  for (float v : logits) {
    float d = v - mx;
    if (d > -20.0f)
      sum += std::exp(d);
  }
  return sum > 0.0f ? (1.0f / sum) : 0.0f;
}

std::array<float, 3> spec_conf_thresholds() {
  static const auto thr = []() {
    std::array<float, 3> v{0.40f, 0.15f, 0.25f};
    if (const char *e = std::getenv("ENGINE_SPEC_CONF")) {
      v = {0.0f, 0.0f, 0.0f};
      std::sscanf(e, "%f,%f,%f", &v[0], &v[1], &v[2]);
    }
    return v;
  }();
  return thr;
}

} // namespace eng
