#include "vk.hpp"

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace vk {

void check(VkResult r, const char *what) {
  if (r != VK_SUCCESS)
    throw Error(std::string(what) + " failed: VkResult " + std::to_string(r));
}

namespace {
constexpr std::size_t stagingBytes = 64ull << 20;
constexpr uint32_t maxTimestamps = 2048;

bool has_ext(const std::vector<VkExtensionProperties> &all, const char *name) {
  for (auto &e : all)
    if (!std::strcmp(e.extensionName, name))
      return true;
  return false;
}
} // namespace

Gpu::Gpu(bool verbose) {
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "shifter-780m";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

  uint32_t n = 0;
  vkEnumeratePhysicalDevices(instance_, &n, nullptr);
  if (!n)
    throw Error("no Vulkan device");
  std::vector<VkPhysicalDevice> devs(n);
  vkEnumeratePhysicalDevices(instance_, &n, devs.data());
  phys_ = devs[0];
  // ENGINE_GPU_DEVICE=<part of the device name> picks a GPU on machines with
  // several (a laptop with an Intel iGPU and a Radeon); default: the first GPU.
  const char *wantDev = std::getenv("ENGINE_GPU_DEVICE");
  bool foundDev = false;
  for (auto d : devs) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(d, &p);
    if (wantDev && wantDev[0]) {
      if (std::strstr(p.deviceName, wantDev)) {
        phys_ = d;
        foundDev = true;
        break;
      }
      continue;
    }
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
        p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
      phys_ = d;
      break;
    }
  }
  if (wantDev && wantDev[0] && !foundDev)
    throw Error(std::string("no Vulkan device named like ENGINE_GPU_DEVICE=") + wantDev);

  VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceShaderIntegerDotProductProperties dotp{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES, &drv};
  VkPhysicalDeviceMaintenance4Properties m4{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES, &dotp};
  VkPhysicalDeviceMaintenance3Properties m3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES, &m4};
  VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &m3};
  vkGetPhysicalDeviceProperties2(phys_, &props);
  if (m4.maxBufferSize)
    info_.maxBufferBytes = m4.maxBufferSize;
  if (m3.maxMemoryAllocationSize)
    info_.maxBufferBytes = std::min<uint64_t>(info_.maxBufferBytes, m3.maxMemoryAllocationSize);
  info_.name = props.properties.deviceName;
  info_.discrete = props.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  info_.amdProprietary = drv.driverID == VK_DRIVER_ID_AMD_PROPRIETARY;
  // The accumulating INT8 dot (common.glsl, DOT_ACCSAT): on for AMD's own
  // compiler, where it was measured; ENGINE_DOT_ACCSAT=0/1 overrides.
  dotAccSat_ = info_.amdProprietary;
  if (const char *e = std::getenv("ENGINE_DOT_ACCSAT"); e && e[0])
    dotAccSat_ = e[0] != '0';
  skipIdleTiles_ = info_.amdProprietary;
  if (const char *e = std::getenv("ENGINE_SKIP_IDLE_TILES"); e && e[0])
    skipIdleTiles_ = e[0] != '0';
  info_.maxPush = props.properties.limits.maxPushConstantsSize;
  info_.integerDot4x8Accelerated = dotp.integerDotProduct4x8BitPackedSignedAccelerated;
  tsPeriod_ = props.properties.limits.timestampPeriod;

  uint32_t ne = 0;
  vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> exts(ne);
  vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, exts.data());
  std::vector<const char *> want;
  // ENGINE_NO_WMMA=1 forces the RDNA2 (no cooperative matrix) code path on
  // hardware that does expose it, so RDNA3/780M maintainers can exercise the
  // fallbacks without a 680M.
  if (!std::getenv("ENGINE_NO_WMMA") &&
      has_ext(exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
    want.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    info_.cooperativeMatrix = true;
  }
  if (has_ext(exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
    want.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    hasBudget_ = true;
  }
  if (has_ext(exts, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) &&
      has_ext(exts, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME)) {
    want.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    want.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    canExport_ = true;
  }
  if (const char *ds = std::getenv("SHIFTER_DUMP_STATS"); ds && ds[0] && ds[0] != '0')
    dumpStats_ = true;
  if (const char *di = std::getenv("SHIFTER_DUMP_ISA"); di && di[0])
    dumpIsaFilter_ = di;
  if ((dumpStats_ || !dumpIsaFilter_.empty()) &&
      has_ext(exts, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
    want.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    hasExecProps_ = true;
  }
  const char *prioExt = nullptr;
  // ENGINE_SHADER_CLOCK=1 (benchmarks): lets a shader read the card's own clocks.
  const char *clkEnv = std::getenv("ENGINE_SHADER_CLOCK");
  const bool shaderClock = clkEnv && clkEnv[0] == '1' && has_ext(exts, VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
  if (shaderClock)
    want.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
  if (has_ext(exts, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME))
    prioExt = VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME;
  else if (has_ext(exts, VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME))
    prioExt = VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME;
  if (prioExt)
    want.push_back(prioExt);

  vkGetPhysicalDeviceMemoryProperties(phys_, &mem_);
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                        &budget};
  vkGetPhysicalDeviceMemoryProperties2(phys_, &mp2);
  for (uint32_t i = 0; i < mem_.memoryHeapCount; ++i) {
    bool local = mem_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
    (local ? info_.deviceLocalBytes : info_.hostBytes) += mem_.memoryHeaps[i].size;
    (local ? info_.deviceLocalBudget : info_.hostBudget) += budget.heapBudget[i];
  }

  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties2(phys_, &nq, nullptr);
  std::vector<VkQueueFamilyGlobalPriorityPropertiesKHR> qgp(
      nq, VkQueueFamilyGlobalPriorityPropertiesKHR{
              VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR});
  std::vector<VkQueueFamilyProperties2> qf2(nq);
  for (uint32_t i = 0; i < nq; ++i)
    qf2[i] = {VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2, prioExt ? &qgp[i] : nullptr};
  vkGetPhysicalDeviceQueueFamilyProperties2(phys_, &nq, qf2.data());

  const char *queueEnv = std::getenv("ENGINE_GPU_QUEUE");
  const bool preferGfx = queueEnv && std::strcmp(queueEnv, "gfx") == 0;
  uint32_t asyncFam = UINT32_MAX, gfxFam = UINT32_MAX, anyFam = UINT32_MAX;
  for (uint32_t i = 0; i < nq; ++i) {
    const auto &p = qf2[i].queueFamilyProperties;
    if (!(p.queueFlags & VK_QUEUE_COMPUTE_BIT))
      continue;
    if (anyFam == UINT32_MAX)
      anyFam = i;
    if ((p.queueFlags & VK_QUEUE_GRAPHICS_BIT) && gfxFam == UINT32_MAX)
      gfxFam = i;
    if (!(p.queueFlags & VK_QUEUE_GRAPHICS_BIT) && (p.queueFlags & VK_QUEUE_TRANSFER_BIT) &&
        p.timestampValidBits > 0 && asyncFam == UINT32_MAX)
      asyncFam = i;
  }
  family_ = preferGfx ? (gfxFam != UINT32_MAX ? gfxFam : anyFam)
                      : (asyncFam != UINT32_MAX ? asyncFam
                                                : (gfxFam != UINT32_MAX ? gfxFam : anyFam));
  if (family_ == UINT32_MAX)
    throw Error("no compute queue");
  const auto &famProps = qf2[family_].queueFamilyProperties;
  const bool isAsyncCompute = !(famProps.queueFlags & VK_QUEUE_GRAPHICS_BIT);

  VkPhysicalDeviceFeatures availFeats{};
  vkGetPhysicalDeviceFeatures(phys_, &availFeats);
  info_.sparseBuffer = availFeats.sparseBinding && availFeats.sparseResidencyBuffer &&
                       (famProps.queueFlags & VK_QUEUE_SPARSE_BINDING_BIT);

  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR execProps{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
  execProps.pipelineExecutableInfo = VK_TRUE;
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  coop.cooperativeMatrix = VK_TRUE;
  void *tail = nullptr;
  VkPhysicalDeviceShaderClockFeaturesKHR clk{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
  clk.shaderSubgroupClock = clk.shaderDeviceClock = VK_TRUE;
  if (shaderClock)
    tail = &clk;
  if (hasExecProps_) {
    execProps.pNext = tail;
    tail = &execProps;
  }
  if (info_.cooperativeMatrix) {
    coop.pNext = tail;
    tail = &coop;
  }
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  f13.pNext = tail;
  f13.synchronization2 = VK_TRUE;
  f13.subgroupSizeControl = VK_TRUE;
  f13.computeFullSubgroups = VK_TRUE;
  f13.shaderIntegerDotProduct = VK_TRUE;
  f13.maintenance4 = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
  f12.bufferDeviceAddress = VK_TRUE;
  f12.storageBuffer8BitAccess = VK_TRUE;
  f12.shaderInt8 = VK_TRUE;
  f12.shaderFloat16 = VK_TRUE;
  f12.scalarBlockLayout = VK_TRUE;
  f12.vulkanMemoryModel = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
  f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
  f2.features.shaderInt64 = VK_TRUE;
  f2.features.shaderInt16 = VK_TRUE;
  f2.features.shaderFloat64 = VK_TRUE;
  if (info_.sparseBuffer) {
    f2.features.sparseBinding = VK_TRUE;
    f2.features.sparseResidencyBuffer = VK_TRUE;
  }

  const char *prioEnv = std::getenv("ENGINE_GPU_PRIORITY");
  const bool wantMedium =
      prioEnv && (std::strcmp(prioEnv, "medium") == 0 || std::strcmp(prioEnv, "normal") == 0);
  bool useLowPrio = false;
  if (prioExt && !wantMedium) {
    for (uint32_t j = 0; j < qgp[family_].priorityCount; ++j)
      if (qgp[family_].priorities[j] == VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR)
        useLowPrio = true;
  }
  VkDeviceQueueGlobalPriorityCreateInfoKHR gpci{
      VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR};
  gpci.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR;

  float prio = useLowPrio ? 0.0f : 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                              useLowPrio ? &gpci : nullptr};
  qci.queueFamilyIndex = family_;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  // A copy-only queue (the card's DMA engine) beside the compute queue: copies
  // over the bus while the shaders run. On for AMD's own driver on a discrete
  // card; ENGINE_DMA=0/1 overrides.
  bool wantDma = info_.amdProprietary && info_.discrete;
  if (const char *e = std::getenv("ENGINE_DMA"); e && e[0])
    wantDma = e[0] != '0';
  dmaFamily_ = UINT32_MAX;
  if (wantDma)
    for (uint32_t i = 0; i < qf2.size(); ++i) {
      const VkQueueFlags f = qf2[i].queueFamilyProperties.queueFlags;
      if (i != family_ && (f & VK_QUEUE_TRANSFER_BIT) && !(f & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT))) {
        dmaFamily_ = i;
        break;
      }
    }
  const float dmaPrio = 1.0f;
  VkDeviceQueueCreateInfo qcis[2] = {qci, {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
  qcis[1].queueFamilyIndex = dmaFamily_;
  qcis[1].queueCount = 1;
  qcis[1].pQueuePriorities = &dmaPrio;
  f12.timelineSemaphore = dmaFamily_ != UINT32_MAX ? VK_TRUE : VK_FALSE;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
  dci.queueCreateInfoCount = dmaFamily_ != UINT32_MAX ? 2u : 1u;
  dci.pQueueCreateInfos = qcis;
  dci.enabledExtensionCount = uint32_t(want.size());
  dci.ppEnabledExtensionNames = want.data();
  check(vkCreateDevice(phys_, &dci, nullptr, &device_), "vkCreateDevice");
  vkGetDeviceQueue(device_, family_, 0, &queue_);
  if (canExport_)
    getMemoryFd_ = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(device_, "vkGetMemoryFdKHR"));
  if (hasExecProps_) {
    getExecProps_ = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutablePropertiesKHR"));
    getExecStats_ = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableStatisticsKHR"));
    getExecIRs_ = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableInternalRepresentationsKHR"));
  }

  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pci.queueFamilyIndex = family_;
  check(vkCreateCommandPool(device_, &pci, nullptr, &pool_), "vkCreateCommandPool");
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = pool_;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 2;
  VkCommandBuffer cbs[2] = {};
  check(vkAllocateCommandBuffers(device_, &cai, cbs), "vkAllocateCommandBuffers");
  cmdMain_ = cbs[0];
  cmdAux_ = cbs[1];
  cmd_ = cmdMain_;
  cai.commandBufferCount = uint32_t(cmdRing_.size()); // for submit_continue()
  check(vkAllocateCommandBuffers(device_, &cai, cmdRing_.data()), "vkAllocateCommandBuffers(ring)");
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  check(vkCreateFence(device_, &fci, nullptr, &fence_), "vkCreateFence");
  if (dmaFamily_ != UINT32_MAX) {
    vkGetDeviceQueue(device_, dmaFamily_, 0, &dmaQueue_);
    VkCommandPoolCreateInfo dpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    dpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    dpi.queueFamilyIndex = dmaFamily_;
    check(vkCreateCommandPool(device_, &dpi, nullptr, &dmaPool_), "vkCreateCommandPool(dma)");
    VkCommandBufferAllocateInfo dai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    dai.commandPool = dmaPool_;
    dai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    dai.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(device_, &dai, &dmaCmd_), "vkAllocateCommandBuffers(dma)");
    VkSemaphoreTypeCreateInfo sti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    sti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &sti};
    check(vkCreateSemaphore(device_, &sci, nullptr, &dmaSem_), "vkCreateSemaphore(dma)");
  }

  for (int i = 0; i < 5; ++i) {
    VkPushConstantRange r{VK_SHADER_STAGE_COMPUTE_BIT, 0, layoutPush_[i]};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &r;
    if (layoutPush_[i] <= info_.maxPush)
      check(vkCreatePipelineLayout(device_, &lci, nullptr, &layouts_[i]), "vkCreatePipelineLayout");
  }
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpi.queryCount = maxTimestamps;
  check(vkCreateQueryPool(device_, &qpi, nullptr, &timestamps_), "vkCreateQueryPool");

  // Persistent disk pipeline cache (speeds up shader creation across runs).
  {
    const char *xdg = std::getenv("XDG_CACHE_HOME");
    const char *home = std::getenv("HOME");
    if (xdg && xdg[0])
      pipeCachePath_ = std::filesystem::path(xdg) / "shifter-780m" / "pipeline.cache";
    else if (home && home[0])
      pipeCachePath_ = std::filesystem::path(home) / ".cache" / "shifter-780m" / "pipeline.cache";
    else if (const char *lad = std::getenv("LOCALAPPDATA"); lad && lad[0])
      pipeCachePath_ = std::filesystem::path(lad) / "shifter-780m" / "pipeline.cache";
    std::vector<char> cacheBytes;
    if (!pipeCachePath_.empty()) {
      std::ifstream cin(pipeCachePath_, std::ios::binary);
      if (cin)
        cacheBytes.assign((std::istreambuf_iterator<char>(cin)), {});
    }
    pipeCacheInitSize_ = cacheBytes.size();
    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    pcci.initialDataSize = cacheBytes.size();
    pcci.pInitialData = cacheBytes.empty() ? nullptr : cacheBytes.data();
    if (vkCreatePipelineCache(device_, &pcci, nullptr, &pipeCache_) != VK_SUCCESS)
      pipeCache_ = VK_NULL_HANDLE;
  }

  staging_ = alloc_host(stagingBytes, "staging");
  if (verbose)
    std::fprintf(stderr,
                 "vk: %s, device-local %.2f GiB (budget %.2f), host %.2f GiB (budget %.2f), "
                 "int8 dot accelerated %d, cooperative matrix %d, sparse %d, push %u, "
                 "queue %s (prio %s)\n",
                 info_.name.c_str(), info_.deviceLocalBytes / 1073741824.0,
                 info_.deviceLocalBudget / 1073741824.0, info_.hostBytes / 1073741824.0,
                 info_.hostBudget / 1073741824.0, info_.integerDot4x8Accelerated,
                 info_.cooperativeMatrix, info_.sparseBuffer, info_.maxPush,
                 isAsyncCompute ? "async-compute" : "gfx", useLowPrio ? "low" : "medium");
}

Gpu::~Gpu() {
  if (!device_)
    return;
  vkDeviceWaitIdle(device_);
  if (dmaSem_) vkDestroySemaphore(device_, dmaSem_, nullptr);
  if (dmaPool_) vkDestroyCommandPool(device_, dmaPool_, nullptr);
  if (pipeCache_) {
    if (!pipeCachePath_.empty()) {
      std::size_t sz = 0;
      if (vkGetPipelineCacheData(device_, pipeCache_, &sz, nullptr) == VK_SUCCESS &&
          sz > 0 && sz != pipeCacheInitSize_) {
        std::vector<char> data(sz);
        if (vkGetPipelineCacheData(device_, pipeCache_, &sz, data.data()) == VK_SUCCESS) {
          std::error_code ec;
          std::filesystem::create_directories(pipeCachePath_.parent_path(), ec);
          auto tmp = pipeCachePath_;
          tmp += ".tmp";
          std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
          if (out.write(data.data(), std::streamsize(sz))) {
            out.close();
            std::filesystem::rename(tmp, pipeCachePath_, ec);
          }
        }
      }
    }
    vkDestroyPipelineCache(device_, pipeCache_, nullptr);
  }
  free(staging_);
  for (auto p : pipelines_)
    vkDestroyPipeline(device_, p, nullptr);
  for (auto m : modules_)
    vkDestroyShaderModule(device_, m, nullptr);
  for (auto l : layouts_)
    if (l)
      vkDestroyPipelineLayout(device_, l, nullptr);
  vkDestroyQueryPool(device_, timestamps_, nullptr);
  vkDestroyFence(device_, fence_, nullptr);
  vkDestroyCommandPool(device_, pool_, nullptr);
  vkDestroyDevice(device_, nullptr);
  vkDestroyInstance(instance_, nullptr);
}

uint32_t Gpu::find_memory(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
  for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i) {
    auto f = mem_.memoryTypes[i].propertyFlags;
    if ((bits & (1u << i)) && (f & want) == want && !(f & avoid))
      return i;
  }
  return UINT32_MAX;
}

Buffer Gpu::make(std::size_t bytes, VkMemoryPropertyFlags props, uint32_t type, const char *what,
                 bool exportable, VkMemoryPropertyFlags avoid) {
#ifdef _WIN32
  // Windows charges GPU memory (VRAM and shared) to the commit limit. When a
  // large allocation meets a full page file the driver's memory manager
  // stalls, and on the Radeon Pro 5500M the card then times out on every
  // submit until the driver is restarted. Refuse first, with the reason.
  if (bytes >= (64ull << 20)) {
    const unsigned long long avail = shifter_commit_available();
    if (avail < bytes + (1536ull << 20))
      throw Error(std::string("not enough Windows commit (page file) for ") + what + ": " +
                  std::to_string(bytes >> 20) + " MiB wanted, " + std::to_string(avail >> 20) +
                  " MiB left. Close programs or enlarge the page file.");
  }
#endif
  if (bytes > info_.maxBufferBytes)
    throw Error(std::string(what) + " needs one buffer of " + std::to_string(bytes >> 20) +
                " MiB; this driver allows " + std::to_string(info_.maxBufferBytes >> 20) +
                " MiB (use a smaller --chunk or --capacity)");
  Buffer b;
  b.size = bytes;
  VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, exportable ? &ext : nullptr};
  bci.size = bytes;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
              VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
              VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
  const uint32_t families[2] = {family_, dmaFamily_};
  if (dmaQueue_) { // used by both queues, without ownership transfers
    bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
    bci.queueFamilyIndexCount = 2;
    bci.pQueueFamilyIndices = families;
  }
  check(vkCreateBuffer(device_, &bci, nullptr, &b.buffer), what);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(device_, b.buffer, &req);
  if (type == UINT32_MAX)
    type = find_memory(req.memoryTypeBits, props, avoid);
  if (type == UINT32_MAX)
    throw Error(std::string("no memory type for ") + what);
  VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, exportable ? &exp : nullptr};
  flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = type;
  VkResult r = vkAllocateMemory(device_, &mai, nullptr, &b.memory);
  if (r != VK_SUCCESS) {
    vkDestroyBuffer(device_, b.buffer, nullptr);
    b.buffer = VK_NULL_HANDLE;
    return b;
  }
  check(vkBindBufferMemory(device_, b.buffer, b.memory, 0), what);
  b.deviceLocal = mem_.memoryHeaps[mem_.memoryTypes[type].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
  VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  ai.buffer = b.buffer;
  b.address = vkGetBufferDeviceAddress(device_, &ai);
  if (mem_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
    check(vkMapMemory(device_, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
  allocated_ += bytes;
  if (b.deviceLocal)
    allocatedLocal_ += bytes;
#ifdef _WIN32
  // Windows hands out VRAM and host memory with whatever was in it; Linux
  // zeroes new pages, and the engine's scratch buffers count on that.
  // ENGINE_NO_ZERO_ALLOC=1 skips it.
  if (!std::getenv("ENGINE_NO_ZERO_ALLOC")) {
    if (b.map) {
      if (!(avoid & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) // alloc_shared callers write every byte
        std::memset(b.map, 0, bytes);
    } else if (!recording_ && staging_.buffer) {
      begin();
      vkCmdFillBuffer(cmd_, b.buffer, 0, VK_WHOLE_SIZE, 0);
      submit_wait();
    }
  }
#endif
  if (std::getenv("ENGINE_ALLOC_LOG"))
    std::fprintf(stderr, "alloc %-22s %12zu B (%8.1f MiB, req %llu, align %llu) %s type %u addr 0x%llx\n", what, bytes,
                 bytes / 1048576.0, (unsigned long long)req.size, (unsigned long long)req.alignment,
                 b.deviceLocal ? "vram" : "host", type, (unsigned long long)b.address);
  return b;
}

uint64_t Gpu::device_local_free() const {
  uint32_t heap = UINT32_MAX;
  for (uint32_t i = 0; i < mem_.memoryHeapCount; ++i)
    if ((mem_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
        (heap == UINT32_MAX || mem_.memoryHeaps[i].size > mem_.memoryHeaps[heap].size))
      heap = i;
  if (heap == UINT32_MAX)
    return 0;
  if (hasBudget_) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                          &budget};
    vkGetPhysicalDeviceMemoryProperties2(phys_, &mp2);
    return budget.heapBudget[heap] > budget.heapUsage[heap]
               ? budget.heapBudget[heap] - budget.heapUsage[heap]
               : 0;
  }
  const uint64_t size = mem_.memoryHeaps[heap].size;
  return size > allocatedLocal_ ? size - allocatedLocal_ : 0;
}

Buffer Gpu::alloc_local(std::size_t bytes, const char *what, uint64_t keepFree) {
  bytes = (bytes + 255) & ~std::size_t(255);
  if (device_local_free() < bytes + keepFree)
    return Buffer{};
  return make(bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, UINT32_MAX, what, false,
              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
}

Buffer Gpu::alloc_shared(std::size_t bytes, const char *what, bool cpuReads) {
  bytes = (bytes + 255) & ~std::size_t(255);
  Buffer b = make(bytes,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                      (cpuReads ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0),
                  UINT32_MAX, what, false, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (!b.buffer)
    throw Error(std::string("out of host memory allocating ") + what + " (" +
                std::to_string(bytes >> 20) + " MiB)");
  return b;
}

Buffer Gpu::alloc(std::size_t bytes, const char *what) {
  bytes = (bytes + 255) & ~std::size_t(255);
  Buffer b;
  if (!localReserve_ || device_local_free() >= bytes + localReserve_)
    b = make(bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, UINT32_MAX, what);
  if (!b.buffer) {
    // Device-local heap is full: GTT (host-visible) memory is the same DRAM on an APU.
    b = make(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
             UINT32_MAX, what);
  }
  if (!b.buffer)
    throw Error(std::string("out of GPU memory allocating ") + what + " (" +
                std::to_string(bytes >> 20) + " MiB)");
  return b;
}

Buffer Gpu::alloc_exportable(std::size_t bytes, const char *what) {
  if (!canExport_)
    throw Error("dma-buf export not supported by this Vulkan driver");
  bytes = (bytes + 4095) & ~std::size_t(4095);
  Buffer b = make(bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, UINT32_MAX, what, true);
  if (!b.buffer)
    b = make(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
             UINT32_MAX, what, true);
  if (!b.buffer)
    throw Error(std::string("out of GPU memory allocating ") + what);
  return b;
}

int Gpu::export_fd(const Buffer &b) {
  VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gi.memory = b.memory;
  gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  int fd = -1;
  check(getMemoryFd_(device_, &gi, &fd), "vkGetMemoryFdKHR");
  return fd;
}

Buffer Gpu::alloc_host(std::size_t bytes, const char *what) {
  bytes = (bytes + 255) & ~std::size_t(255);
  Buffer b = make(bytes,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                  UINT32_MAX, what);
  if (!b.buffer)
    b = make(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
             UINT32_MAX, what);
  if (!b.buffer)
    throw Error(std::string("out of host memory allocating ") + what);
  return b;
}

Buffer Gpu::alloc_sparse(std::size_t virtualBytes, const char *what) {
  // A sparse buffer above the driver's buffer limit was created without an
  // error by AMD's Windows driver, and the first write into it hung the card
  // until the driver was restarted.
  if (virtualBytes > info_.maxBufferBytes)
    throw Error(std::string(what) + " needs a sparse buffer of " + std::to_string(virtualBytes >> 20) +
                " MiB; this driver allows " + std::to_string(info_.maxBufferBytes >> 20) +
                " MiB (use a smaller --capacity)");
  Buffer b;
  b.size = virtualBytes;
  b.sparse = true;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
  bci.size = virtualBytes;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
              VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  check(vkCreateBuffer(device_, &bci, nullptr, &b.buffer), what);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(device_, b.buffer, &req);
  uint32_t t = find_memory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  if (t == UINT32_MAX)
    t = find_memory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
  if (t == UINT32_MAX) {
    vkDestroyBuffer(device_, b.buffer, nullptr);
    throw Error(std::string("no device-local sparse memory type for ") + what);
  }
  b.sparseMemType = t;
  b.sparseAlign = req.alignment;
  if (std::getenv("ENGINE_ALLOC_LOG"))
    std::fprintf(stderr, "sparse %-21s %12zu B virtual (%8.1f MiB, align %llu)\n", what, virtualBytes,
                 virtualBytes / 1048576.0, (unsigned long long)req.alignment);
  VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  ai.buffer = b.buffer;
  b.address = vkGetBufferDeviceAddress(device_, &ai);
  return b;
}

void Gpu::bind_sparse_slices(Buffer &b, uint32_t nSlices, uint64_t sliceStride,
                             uint64_t oldOff, uint64_t newOff, const char *what) {
  if (!b.sparse || newOff <= oldOff)
    return;
  const uint64_t perSlice = newOff - oldOff;
  if ((sliceStride % b.sparseAlign) != 0 || (oldOff % b.sparseAlign) != 0 ||
      (perSlice % b.sparseAlign) != 0)
    throw Error(std::string("unaligned sparse bind for ") + what);
  const uint64_t slabBytes = uint64_t(nSlices) * perSlice;
  VkMemoryAllocateFlagsInfo mafi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &mafi};
  mai.allocationSize = slabBytes;
  mai.memoryTypeIndex = b.sparseMemType;
  while (makeRoom_ && device_local_free() < slabBytes + localReserve_)
    if (!makeRoom_(slabBytes + localReserve_ - device_local_free()))
      break;
#ifdef _WIN32
  if (shifter_commit_available() < slabBytes + (1536ull << 20))
    throw Error(std::string("not enough Windows commit (page file) for ") + what);
#endif
  VkDeviceMemory slab = VK_NULL_HANDLE;
  check(vkAllocateMemory(device_, &mai, nullptr, &slab), what);
  if (std::getenv("ENGINE_ALLOC_LOG"))
    std::fprintf(stderr, "slab  %-22s %12llu B (%8.1f MiB) %u slices of %llu at +%llu\n", what,
                 (unsigned long long)slabBytes, slabBytes / 1048576.0, nSlices, (unsigned long long)perSlice,
                 (unsigned long long)oldOff);

  std::vector<VkSparseMemoryBind> binds(nSlices);
  for (uint32_t s = 0; s < nSlices; ++s) {
    binds[s].resourceOffset = uint64_t(s) * sliceStride + oldOff;
    binds[s].size = perSlice;
    binds[s].memory = slab;
    binds[s].memoryOffset = uint64_t(s) * perSlice;
    binds[s].flags = 0;
  }
  VkSparseBufferMemoryBindInfo bbi{};
  bbi.buffer = b.buffer;
  bbi.bindCount = nSlices;
  bbi.pBinds = binds.data();
  VkBindSparseInfo bsi{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
  bsi.bufferBindCount = 1;
  bsi.pBufferBinds = &bbi;
  check(vkResetFences(device_, 1, &fence_), "vkResetFences");
  check(vkQueueBindSparse(queue_, 1, &bsi, fence_), "vkQueueBindSparse");
  check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
  // Leave the fence unsignaled, as wait() does. A fence that is still signaled
  // when the next submit takes it makes that submit's wait return at once on
  // AMD's Windows driver (Mesa clears it at submit): the zero fill below was
  // then never waited for, the command buffer was reset while it ran and the
  // staging buffer rewritten under the copy. That lost uploads (the output
  // head's scale: garbage logits), timed the card out at load on the
  // compute-only queue, and lost the device whenever the KV cache grew.
  check(vkResetFences(device_, 1, &fence_), "vkResetFences");
  // Zero newly bound physical pages so uninitialized VRAM (e.g. NaNs) can never
  // enter WMMA tiles or readback paths.
  begin();
  for (uint32_t s = 0; s < nSlices; ++s)
    vkCmdFillBuffer(cmd_, b.buffer, uint64_t(s) * sliceStride + oldOff, perSlice, 0);
  submit_wait();
  b.sparseSlabs.push_back(slab);
  b.sparseCommitted += slabBytes;
  allocated_ += slabBytes;
}

void Gpu::free(Buffer &b) {
  if (!b.buffer)
    return;
  dma_wait(); // a copy may still be using it
  if (b.map)
    vkUnmapMemory(device_, b.memory);
  vkDestroyBuffer(device_, b.buffer, nullptr);
  if (b.sparse) {
    for (auto m : b.sparseSlabs)
      vkFreeMemory(device_, m, nullptr);
    allocated_ -= b.sparseCommitted;
  } else {
    vkFreeMemory(device_, b.memory, nullptr);
    allocated_ -= b.size;
    if (b.deviceLocal)
      allocatedLocal_ -= b.size;
  }
  b = Buffer{};
}

void Gpu::begin() {
  if (recording_)
    throw Error("begin() while recording");
  cmd_ = cmdMain_;
  check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
  vkCmdResetQueryPool(cmd_, timestamps_, 0, maxTimestamps);
  recording_ = true;
}

void Gpu::begin_aux() {
  if (recording_)
    throw Error("begin_aux() while recording");
  cmd_ = cmdAux_;
  check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
  vkCmdResetQueryPool(cmd_, timestamps_, 0, maxTimestamps);
  recording_ = true;
}

// The copy queue. dma_begin() .. dma_copy() .. dma_submit() runs copies beside
// the compute queue; the next compute submission waits for them on the GPU,
// unless dma_hold(true) says that what is being submitted does not touch
// anything the copies do.
void Gpu::dma_begin() {
  dma_wait();
  check(vkResetCommandBuffer(dmaCmd_, 0), "vkResetCommandBuffer(dma)");
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(dmaCmd_, &bi), "vkBeginCommandBuffer(dma)");
}

void Gpu::dma_copy(const Buffer &src, std::size_t so, const Buffer &dst, std::size_t dof, std::size_t n) {
  VkBufferCopy c{so, dof, n};
  vkCmdCopyBuffer(dmaCmd_, src.buffer, dst.buffer, 1, &c);
}

void Gpu::dma_barrier() {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(dmaCmd_, &di);
}

void Gpu::dma_submit(bool independent) {
  check(vkEndCommandBuffer(dmaCmd_), "vkEndCommandBuffer(dma)");
  const uint64_t value = ++dmaValue_;
  VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  ti.signalSemaphoreValueCount = 1;
  ti.pSignalSemaphoreValues = &value;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ti};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &dmaCmd_;
  si.signalSemaphoreCount = 1;
  si.pSignalSemaphores = &dmaSem_;
  check(vkQueueSubmit(dmaQueue_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit(dma)");
  dmaInFlight_ = true;
  if (!independent)
    dma_publish();
}

void Gpu::dma_wait() {
  if (!dmaInFlight_)
    return;
  VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
  wi.semaphoreCount = 1;
  wi.pSemaphores = &dmaSem_;
  wi.pValues = &dmaValue_;
  check(vkWaitSemaphores(device_, &wi, UINT64_MAX), "vkWaitSemaphores(dma)");
  dmaInFlight_ = false;
}

void Gpu::attach_dma_wait(VkSubmitInfo &si, DmaWait &w) {
  if (!dmaUnseen_ || dmaHold_)
    return;
  w.value = dmaNeed_;
  w.ti.waitSemaphoreValueCount = 1;
  w.ti.pWaitSemaphoreValues = &w.value;
  w.ti.pNext = si.pNext;
  si.pNext = &w.ti;
  si.waitSemaphoreCount = 1;
  si.pWaitSemaphores = &dmaSem_;
  si.pWaitDstStageMask = &w.stage;
  dmaUnseen_ = false; // later submissions of the compute queue come after this one
}

void Gpu::submit_aux() {
  check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
  recording_ = false;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  DmaWait dw;
  attach_dma_wait(si, dw);
  check(vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit(aux)");
}

// Hand what is recorded so far to the GPU without waiting and keep recording
// in another command buffer: the GPU works while the CPU records the rest
// (recording 1,100 dispatches of a verify step takes about 5 ms). The final
// submit() / submit_wait() covers everything, since a queue runs its
// submissions in order. At most cmdRing_.size() times between two waits;
// after that it does nothing and recording simply goes on.
void Gpu::submit_continue() {
  if (!recording_)
    throw Error("submit_continue() while not recording");
  if (ringNext_ >= cmdRing_.size())
    return;
  check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  DmaWait dw;
  attach_dma_wait(si, dw);
  check(vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit(continue)");
  cmd_ = cmdRing_[ringNext_++];
  check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
  barrier();
}

void Gpu::begin_cont() {
  if (recording_)
    throw Error("begin_cont() while recording");
  cmd_ = cmdMain_;
  check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
  recording_ = true;
  barrier();
}

// ENGINE_SUBMIT_LOG=1: number every submit and report the ones the GPU takes
// more than half a second over (a hung submit is the one before a device
// loss); =2 also lists every buffer copy.
static bool submit_log() {
  static const bool on = std::getenv("ENGINE_SUBMIT_LOG") != nullptr;
  return on;
}
static unsigned long long g_submitNo = 0;
static std::chrono::steady_clock::time_point g_submitAt;

void Gpu::submit() {
  check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
  recording_ = false;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  DmaWait dw;
  attach_dma_wait(si, dw);
  ++g_submitNo;
  if (submit_log())
    g_submitAt = std::chrono::steady_clock::now();
  VkResult r = vkQueueSubmit(queue_, 1, &si, fence_);
  if (r != VK_SUCCESS && submit_log())
    std::fprintf(stderr, "submit #%llu refused: VkResult %d\n", g_submitNo, int(r));
  check(r, "vkQueueSubmit");
}

void Gpu::wait() {
  // While writing (set_spin(true)) the fence is polled instead of slept on:
  // a thread that sleeps through each 50 ms verify step wakes on a core that
  // has dropped its clock, and the CPU's share of a round (sampling, recording,
  // the commit) then takes two to three times as long. One core stays busy
  // while tokens are generated; +6% writing through the server.
  // ENGINE_SPIN_WAIT=0 turns it off, =1 forces it everywhere.
  static const int spinEnv = [] {
    const char *e = std::getenv("ENGINE_SPIN_WAIT");
    return (e && e[0]) ? (e[0] == '0' ? 0 : 1) : -1;
  }();
  if (spinForce_ >= 0 ? spinForce_ == 1 : (spinEnv == 1 || (spinEnv == -1 && spin_))) {
    while (vkGetFenceStatus(device_, fence_) == VK_NOT_READY)
      for (int i = 0; i < 64; ++i) {
        if (spinWork_ && spinWork_()) break; // did a piece of work: look at the fence again
        _mm_pause();
      }
  }
  VkResult r = vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);
  if (submit_log()) {
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_submitAt).count();
    if (ms > 500.0 || r != VK_SUCCESS)
      std::fprintf(stderr, "submit #%llu took %.0f ms (VkResult %d)\n", g_submitNo, ms, int(r));
  }
  check(r, "vkWaitForFences");
  check(vkResetFences(device_, 1, &fence_), "vkResetFences");
  ringNext_ = 0; // every earlier submission of this queue is done too
}

void Gpu::submit_wait() {
  submit();
  wait();
}

void Gpu::barrier() {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
  mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                     VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                     VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(cmd_, &di);
}

void Gpu::wait_event(VkEvent e) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdWaitEvents(cmd_, 1, &e, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 1, &mb, 0, nullptr, 0,
                  nullptr);
}

void Gpu::host_barrier() {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(cmd_, &di);
}

void Gpu::copy(const Buffer &src, std::size_t so, const Buffer &dst, std::size_t dof, std::size_t n) {
  if (submit_log() && std::getenv("ENGINE_SUBMIT_LOG")[0] == '2')
    std::fprintf(stderr, "  copy for submit #%llu: %zu B, %s+%zu (of %zu) -> %s+%zu (of %zu)\n",
                 g_submitNo + 1, n, src.deviceLocal ? "vram" : "host", so, src.size,
                 dst.deviceLocal ? "vram" : "host", dof, dst.size);
  VkBufferCopy c{so, dof, n};
  vkCmdCopyBuffer(cmd_, src.buffer, dst.buffer, 1, &c);
}

void Gpu::upload(const Buffer &dst, std::size_t offset, const void *src, std::size_t n) {
  if (dst.map) {
    std::memcpy(static_cast<char *>(dst.map) + offset, src, n);
    return;
  }
  auto *p = static_cast<const char *>(src);
  // ENGINE_VERIFY_UPLOADS=1: read every upload back and compare (slow; a test
  // for drivers that lose writes).
  static const bool verify = std::getenv("ENGINE_VERIFY_UPLOADS") != nullptr;
  while (n) {
    std::size_t step = std::min(n, staging_.size);
    std::memcpy(staging_.map, p, step);
    begin();
    copy(staging_, 0, dst, offset, step);
    submit_wait();
    if (verify) {
      std::vector<char> back(step);
      download(dst, offset, back.data(), step);
      ++verifiedUploads_;
      if (std::memcmp(back.data(), p, step) != 0) {
        ++lostUploads_;
        std::fprintf(stderr, "upload LOST: %zu B at +%zu of a %zu B buffer (0x%llx)\n", step, offset, dst.size,
                     (unsigned long long)dst.address);
      }
    }
    p += step;
    offset += step;
    n -= step;
  }
}

void Gpu::download(const Buffer &src, std::size_t offset, void *dst, std::size_t n) {
  if (src.map) {
    std::memcpy(dst, static_cast<const char *>(src.map) + offset, n);
    return;
  }
  auto *p = static_cast<char *>(dst);
  while (n) {
    std::size_t step = std::min(n, staging_.size);
    begin();
    copy(src, offset, staging_, 0, step);
    host_barrier();
    submit_wait();
    std::memcpy(p, staging_.map, step);
    p += step;
    offset += step;
    n -= step;
  }
}

void Gpu::fill_zero(const Buffer &dst) {
  begin();
  vkCmdFillBuffer(cmd_, dst.buffer, 0, VK_WHOLE_SIZE, 0);
  submit_wait();
}

void Gpu::fill_zero_slices(const Buffer &dst, uint32_t nSlices, uint64_t sliceStride,
                           uint64_t sliceBytes) {
  if (sliceBytes == 0)
    return;
  begin();
  for (uint32_t s = 0; s < nSlices; ++s)
    vkCmdFillBuffer(cmd_, dst.buffer, uint64_t(s) * sliceStride, sliceBytes, 0);
  submit_wait();
}

Pipeline Gpu::pipeline(const std::filesystem::path &spv, uint32_t pushBytes,
                       std::vector<uint32_t> specialization) {
  std::ifstream in(spv, std::ios::binary);
  if (!in)
    throw Error("cannot open shader " + spv.string());
  std::vector<char> code((std::istreambuf_iterator<char>(in)), {});
  VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  sci.codeSize = code.size();
  sci.pCode = reinterpret_cast<const uint32_t *>(code.data());
  VkShaderModule module;
  check(vkCreateShaderModule(device_, &sci, nullptr, &module), spv.string().c_str());
  modules_.push_back(module);

  int bucket = 0;
  while (bucket < 5 && layoutPush_[bucket] < pushBytes)
    ++bucket;
  if (bucket == 5 || !layouts_[bucket])
    throw Error("push constants too large for " + spv.string());

  // Constant 31 is common.glsl's DOT_ACCSAT; a shader without it ignores the entry.
  std::vector<uint32_t> specData(specialization);
  std::vector<VkSpecializationMapEntry> entries;
  for (uint32_t i = 0; i < specialization.size(); ++i)
    entries.push_back({i, i * 4, 4});
  if (dotAccSat_) {
    entries.push_back({31u, uint32_t(specData.size() * 4), 4});
    specData.push_back(1u);
  }
  if (kv8_) { // constant 20: kv8.glsl's KV8
    entries.push_back({20u, uint32_t(specData.size() * 4), 4});
    specData.push_back(1u);
  }
  if (v4_) { // constant 21: kv8.glsl's V4
    entries.push_back({21u, uint32_t(specData.size() * 4), 4});
    specData.push_back(1u);
  }
  if (skipIdleTiles_) { // constant 30: exl3_gemm_rdna2's SKIP_IDLE
    entries.push_back({30u, uint32_t(specData.size() * 4), 4});
    specData.push_back(1u);
  }
  VkSpecializationInfo spec{uint32_t(entries.size()), entries.data(),
                            specData.size() * 4, specData.data()};

  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sub{
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  sub.requiredSubgroupSize = 32;
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  bool wantIsa = hasExecProps_ && !dumpIsaFilter_.empty() &&
                 (dumpIsaFilter_ == "*" ||
                  spv.filename().string().find(dumpIsaFilter_) != std::string::npos);
  if (hasExecProps_ && (dumpStats_ || wantIsa)) {
    cpi.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    if (wantIsa)
      cpi.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
  }
  cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sub};
  cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = module;
  cpi.stage.pName = "main";
  cpi.stage.pSpecializationInfo = entries.empty() ? nullptr : &spec;
  cpi.layout = layouts_[bucket];
  Pipeline p;
  VkPipelineCache cache = (hasExecProps_ && (dumpStats_ || wantIsa)) ? VK_NULL_HANDLE : pipeCache_;
  check(vkCreateComputePipelines(device_, cache, 1, &cpi, nullptr, &p.pipeline),
        spv.string().c_str());
  pipelines_.push_back(p.pipeline);
  p.push = pushBytes;
  p.name = spv.filename().string();
  p.layout = layouts_[bucket];
  if (hasExecProps_ && (dumpStats_ || wantIsa))
    dump_pipeline_info(p.pipeline, p.name, specialization);
  return p;
}

void Gpu::dump_pipeline_info(VkPipeline pipe, const std::string &name,
                             const std::vector<uint32_t> &spec) const {
  if (!getExecProps_ || !getExecStats_)
    return;
  VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
  pi.pipeline = pipe;
  uint32_t ne = 0;
  if (getExecProps_(device_, &pi, &ne, nullptr) != VK_SUCCESS || ne == 0)
    return;
  std::vector<VkPipelineExecutablePropertiesKHR> props(
      ne, VkPipelineExecutablePropertiesKHR{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
  if (getExecProps_(device_, &pi, &ne, props.data()) != VK_SUCCESS)
    return;
  std::string label = name;
  if (!spec.empty()) {
    label += "[";
    for (size_t i = 0; i < spec.size(); ++i) {
      if (i) label += ",";
      label += std::to_string(spec[i]);
    }
    label += "]";
  }
  for (uint32_t ei = 0; ei < ne; ++ei) {
    VkPipelineExecutableInfoKHR eiInfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
    eiInfo.pipeline = pipe;
    eiInfo.executableIndex = ei;
    uint32_t ns = 0;
    if (getExecStats_(device_, &eiInfo, &ns, nullptr) == VK_SUCCESS && ns > 0) {
      std::vector<VkPipelineExecutableStatisticKHR> st(
          ns, VkPipelineExecutableStatisticKHR{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
      if (getExecStats_(device_, &eiInfo, &ns, st.data()) == VK_SUCCESS) {
        std::fprintf(stderr, "pipe-stats %-34s sg=%2u", label.c_str(), props[ei].subgroupSize);
        for (auto &s : st) {
          switch (s.format) {
          case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
            std::fprintf(stderr, " | %s=%lld", s.name, static_cast<long long>(s.value.i64));
            break;
          case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
            std::fprintf(stderr, " | %s=%llu", s.name, static_cast<unsigned long long>(s.value.u64));
            break;
          case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
            std::fprintf(stderr, " | %s=%.2f", s.name, s.value.f64);
            break;
          case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
            std::fprintf(stderr, " | %s=%u", s.name, s.value.b32);
            break;
          default:
            break;
          }
        }
        std::fprintf(stderr, "\n");
      }
    }
    bool wantIsa = !dumpIsaFilter_.empty() &&
                   (dumpIsaFilter_ == "*" || name.find(dumpIsaFilter_) != std::string::npos);
    if (wantIsa && getExecIRs_) {
      uint32_t nr = 0;
      if (getExecIRs_(device_, &eiInfo, &nr, nullptr) == VK_SUCCESS && nr > 0) {
        std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(
            nr, VkPipelineExecutableInternalRepresentationKHR{
                    VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
        if (getExecIRs_(device_, &eiInfo, &nr, irs.data()) == VK_SUCCESS) {
          for (auto &r : irs) {
            if (!r.isText || r.dataSize == 0) continue;
            if (std::strstr(r.name, "Disassembly") == nullptr &&
                std::strstr(r.name, "Assembly") == nullptr && std::strstr(r.name, "ISA") == nullptr)
              continue;
            std::string buf(r.dataSize, '\0');
            r.pData = buf.data();
            if (getExecIRs_(device_, &eiInfo, &nr, irs.data()) == VK_SUCCESS) {
              std::fprintf(stderr, "=== ISA %s (%s) ===\n%s\n", label.c_str(), r.name, buf.c_str());
            }
            break;
          }
        }
      }
    }
  }
}

void Gpu::dispatch(const Pipeline &p, const void *push, uint32_t gx, uint32_t gy, uint32_t gz) {
  if (p.pipeline == VK_NULL_HANDLE)
    throw Error("attempted dispatch of unavailable pipeline (requires cooperativeMatrix): " +
                p.name);
  vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
  vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push, push);
  vkCmdDispatch(cmd_, gx, gy, gz);
  // ENGINE_SERIALIZE=1: a barrier after every dispatch, to tell a missing
  // barrier (a race between two dispatches) from a wrong kernel.
  static const bool serialize = std::getenv("ENGINE_SERIALIZE") != nullptr;
  if (serialize)
    barrier();
}

void Gpu::dispatch_indirect(const Pipeline &p, const void *push, const Buffer &buf,
                            std::size_t off) {
  if (p.pipeline == VK_NULL_HANDLE)
    throw Error("attempted dispatch of unavailable pipeline (requires cooperativeMatrix): " +
                p.name);
  vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
  vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push, push);
  vkCmdDispatchIndirect(cmd_, buf.buffer, off);
}

void Gpu::write_ts(uint32_t index) {
  vkCmdWriteTimestamp2(cmd_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestamps_, index);
}

std::vector<double> Gpu::read_ts(uint32_t count) {
  std::vector<uint64_t> raw(count);
  check(vkGetQueryPoolResults(device_, timestamps_, 0, count, count * 8, raw.data(), 8,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
        "vkGetQueryPoolResults");
  std::vector<double> ns(count);
  for (uint32_t i = 0; i < count; ++i)
    ns[i] = double(raw[i] - raw[0]) * tsPeriod_;
  return ns;
}

} // namespace vk
