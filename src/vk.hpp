// Minimal Vulkan compute layer: one device, one queue, buffers addressed by
// buffer device address (shaders take 64-bit pointers in push constants, so
// there are no descriptor sets), pipelines compiled from SPIR-V files.
#pragma once

#include <array>
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace vk {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void check(VkResult r, const char *what);

struct Buffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceAddress address = 0;
  std::size_t size = 0;
  void *map = nullptr; // host-visible buffers only
  bool deviceLocal = false; // allocated from a device-local heap
  bool sparse = false;
  uint32_t sparseMemType = 0;
  VkDeviceSize sparseAlign = 0;
  std::size_t sparseCommitted = 0;
  std::vector<VkDeviceMemory> sparseSlabs;
};

struct Pipeline {
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  uint32_t push = 0;
  std::string name;
};

struct Info {
  std::string name;
  uint64_t deviceLocalBytes = 0, deviceLocalBudget = 0;
  uint64_t hostBytes = 0, hostBudget = 0;
  bool integerDot4x8Accelerated = false;
  bool cooperativeMatrix = false;
  bool sparseBuffer = false;
  uint64_t maxBufferBytes = ~0ull; // the smaller of maxBufferSize and maxMemoryAllocationSize
  bool discrete = false; // a card with its own VRAM: host memory is across the bus
  bool amdProprietary = false; // AMD's own driver (Windows, or amdgpu-pro), not Mesa
  uint32_t maxPush = 0;
};

class Gpu {
public:
  explicit Gpu(bool verbose = false);
  ~Gpu();
  Gpu(const Gpu &) = delete;
  Gpu &operator=(const Gpu &) = delete;

  const Info &info() const { return info_; }

  // Device-local (preferred) storage buffer; falls back to host-visible
  // memory when the device-local heap cannot hold it.
  Buffer alloc(std::size_t bytes, const char *what);
  // Device-local memory exportable as a dma-buf (for HSA interop). Throws if
  // the driver lacks VK_EXT_external_memory_dma_buf.
  Buffer alloc_exportable(std::size_t bytes, const char *what);
  int export_fd(const Buffer &b); // new dma-buf fd; caller closes
  bool can_export() const { return canExport_; }
  // Device-local only: an empty Buffer when the heap (less `keepFree` bytes of
  // its budget) cannot hold it. For discrete cards, where the fallback of
  // alloc() is system RAM across the bus.
  Buffer alloc_local(std::size_t bytes, const char *what, uint64_t keepFree = 0);
  // System RAM the GPU can read (not device-local), persistently mapped.
  // Write-combined unless cpuReads: the CPU reads that at a fraction of the speed.
  Buffer alloc_shared(std::size_t bytes, const char *what, bool cpuReads = false);
  // Budget minus usage of the largest device-local heap (VK_EXT_memory_budget;
  // heap size minus this process's allocations without it).
  uint64_t device_local_free() const;
  // Discrete cards: keep `reserve` bytes of VRAM free. alloc() then goes to
  // host memory instead of filling VRAM, and a sparse commit that needs VRAM
  // first calls `makeRoom(bytes)` (true = it freed some; call again if short).
  void set_local_reserve(uint64_t reserve, std::function<bool(uint64_t)> makeRoom) {
    localReserve_ = reserve;
    makeRoom_ = std::move(makeRoom);
  }
  // Host-visible, host-coherent, persistently mapped (staging and readback).
  Buffer alloc_host(std::size_t bytes, const char *what);
  // Sparse virtual device-local buffer (commits physical pages on demand).
  Buffer alloc_sparse(std::size_t virtualBytes, const char *what);
  void bind_sparse_slices(Buffer &b, uint32_t nSlices, uint64_t sliceStride,
                          uint64_t oldOff, uint64_t newOff, const char *what);
  void free(Buffer &b);
  uint64_t allocated() const { return allocated_; }
  // With ENGINE_VERIFY_UPLOADS=1: uploads read back, and how many differed.
  uint64_t verified_uploads() const { return verifiedUploads_; }
  uint64_t lost_uploads() const { return lostUploads_; }

  // Synchronous copies through a staging ring (blocking).
  void upload(const Buffer &dst, std::size_t offset, const void *src, std::size_t n);
  void download(const Buffer &src, std::size_t offset, void *dst, std::size_t n);
  void fill_zero(const Buffer &dst);
  void fill_zero_slices(const Buffer &dst, uint32_t nSlices, uint64_t sliceStride, uint64_t sliceBytes);

  Pipeline pipeline(const std::filesystem::path &spv, uint32_t pushBytes,
                    std::vector<uint32_t> specialization = {});

  // Command recording into the single command buffer.
  void begin();
  void begin_aux();  // start auxiliary cmdbuf (submitted without CPU wait via submit_aux)
  void submit_aux(); // end & submit auxiliary cmdbuf without waiting; pair with begin_cont()
  void begin_cont(); // resume recording in main cmdbuf after submit_aux() (keeps timestamps)
  void submit_continue(); // submit what is recorded, keep recording (see vk.cpp)
  bool has_dma() const { return dmaQueue_ != VK_NULL_HANDLE; }
  void dma_begin();
  void dma_copy(const Buffer &src, std::size_t so, const Buffer &dst, std::size_t dof, std::size_t n);
  void dma_barrier();
  // independent: no compute submission waits for these copies; whoever makes
  // their results reachable calls dma_wait() first and then dma_publish().
  void dma_submit(bool independent = false);
  void dma_publish() { dmaNeed_ = dmaValue_; dmaUnseen_ = true; }
  void dma_wait();                              // on the CPU
  void dma_hold(bool on) { dmaHold_ = on; }     // submissions from here on need not wait for the copies
  void set_spin(bool on) { spin_ = on; } // poll the fence in wait() (the writing path)
  void force_spin(int v) { spinForce_ = v; } // -1: as set_spin and ENGINE_SPIN_WAIT say; 0 off; 1 on
  void dispatch(const Pipeline &p, const void *push, uint32_t gx, uint32_t gy = 1,
                uint32_t gz = 1);
  void dispatch_indirect(const Pipeline &p, const void *push, const Buffer &buf, std::size_t off);
  void barrier(); // compute -> compute/transfer memory barrier
  // The command processor waits until the CPU has set `e`, then shaders see what
  // the CPU wrote before it. Whoever records this must see to it that the event
  // is set whatever happens: the card waits for it without a limit.
  void wait_event(VkEvent e);
  // The attention cache in 8 bits (kv8.glsl): before the pipelines that read it are made.
  void set_kv8(bool on) { kv8_ = on; }
  void set_v4(bool on) { v4_ = on; }
  // What a polling wait() does between two looks at the fence (a piece of work of
  // some 20 us, true if there was one); see set_spin. Empty: nothing.
  void set_spin_work(std::function<bool()> f) { spinWork_ = std::move(f); }
  // For benchmarks that record what this class has no call for.
  VkDevice device_handle() const { return device_; }
  VkCommandBuffer command_buffer() const { return cmd_; }
  void host_barrier(); // make shader/transfer writes visible to host reads
  void copy(const Buffer &src, std::size_t so, const Buffer &dst, std::size_t dof, std::size_t n);
  void submit();      // end & submit main cmdbuf with fence_ (caller must call wait())
  void wait();        // wait & reset fence_ after submit()
  void submit_wait();
  // Timestamps (GPU ticks to ns), for profiling: write_ts(i) inside a recording.
  void write_ts(uint32_t index);
  std::vector<double> read_ts(uint32_t count); // nanoseconds since slot 0

  template <class T> void dispatch(const Pipeline &p, const T &push, uint32_t gx,
                                   uint32_t gy = 1, uint32_t gz = 1) {
    // Checked before sizeof(T) != p.push: pipe_[key] default-inserts an empty
    // pipeline (push == 0), so an unavailable pipeline must fail on its own.
    if (p.pipeline == VK_NULL_HANDLE)
      throw Error("attempted dispatch of unavailable pipeline (requires cooperativeMatrix): " +
                  p.name);
    if (sizeof(T) != p.push)
      throw Error("push constant size mismatch for " + p.name);
    dispatch(p, static_cast<const void *>(&push), gx, gy, gz);
  }
  template <class T> void dispatch_indirect(const Pipeline &p, const T &push, const Buffer &buf,
                                            std::size_t off) {
    if (p.pipeline == VK_NULL_HANDLE)
      throw Error("attempted dispatch of unavailable pipeline (requires cooperativeMatrix): " +
                  p.name);
    if (sizeof(T) != p.push)
      throw Error("push constant size mismatch for " + p.name);
    dispatch_indirect(p, static_cast<const void *>(&push), buf, off);
  }

private:
  uint32_t find_memory(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid);
  Buffer make(std::size_t bytes, VkMemoryPropertyFlags props, uint32_t type, const char *what,
              bool exportable = false, VkMemoryPropertyFlags avoid = 0);
  bool hasBudget_ = false;
  uint64_t allocatedLocal_ = 0;
  uint64_t localReserve_ = 0;
  uint64_t verifiedUploads_ = 0, lostUploads_ = 0;
  std::function<bool(uint64_t)> makeRoom_;
  bool canExport_ = false;
  PFN_vkGetMemoryFdKHR getMemoryFd_ = nullptr;
  bool hasExecProps_ = false;
  bool dumpStats_ = false;
  std::string dumpIsaFilter_;
  bool dotAccSat_ = false; // set spec constant 31 (DOT_ACCSAT) on every pipeline
  bool skipIdleTiles_ = false; // set spec constant 30 (SKIP_IDLE) on every pipeline
  bool kv8_ = false;           // set spec constant 20 (KV8, kv8.glsl) on every pipeline
  bool v4_ = false;            // set spec constant 21 (V4, kv8.glsl: values in 4 bits) on every pipeline
  PFN_vkGetPipelineExecutablePropertiesKHR getExecProps_ = nullptr;
  PFN_vkGetPipelineExecutableStatisticsKHR getExecStats_ = nullptr;
  PFN_vkGetPipelineExecutableInternalRepresentationsKHR getExecIRs_ = nullptr;
  void dump_pipeline_info(VkPipeline pipe, const std::string &name,
                          const std::vector<uint32_t> &spec) const;

  VkInstance instance_ = VK_NULL_HANDLE;
  VkPhysicalDevice phys_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t family_ = 0;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  std::function<bool()> spinWork_;
  VkCommandBuffer cmdMain_ = VK_NULL_HANDLE;
  std::array<VkCommandBuffer, 24> cmdRing_{};
  size_t ringNext_ = 0;
  bool spin_ = false;
  int spinForce_ = -1;
  uint32_t dmaFamily_ = UINT32_MAX;
  VkQueue dmaQueue_ = VK_NULL_HANDLE;
  VkCommandPool dmaPool_ = VK_NULL_HANDLE;
  VkCommandBuffer dmaCmd_ = VK_NULL_HANDLE;
  VkSemaphore dmaSem_ = VK_NULL_HANDLE; // timeline
  uint64_t dmaValue_ = 0, dmaNeed_ = 0; // the last submission; the last one compute work must wait for
  bool dmaInFlight_ = false; // the CPU has not seen the last copies finish
  bool dmaUnseen_ = false;   // no compute submission waits for them yet
  bool dmaHold_ = false;
  struct DmaWait {
    VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    uint64_t value = 0;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  };
  void attach_dma_wait(VkSubmitInfo &si, DmaWait &w);
  VkCommandBuffer cmdAux_ = VK_NULL_HANDLE;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
  VkPipelineLayout layouts_[5] = {}; // by push size bucket
  uint32_t layoutPush_[5] = {16, 32, 64, 128, 256};
  VkQueryPool timestamps_ = VK_NULL_HANDLE;
  double tsPeriod_ = 1.0;
  VkPhysicalDeviceMemoryProperties mem_{};
  Buffer staging_;
  bool recording_ = false;
  uint64_t allocated_ = 0;
  Info info_;
  VkPipelineCache pipeCache_ = VK_NULL_HANDLE;
  std::filesystem::path pipeCachePath_;
  std::size_t pipeCacheInitSize_ = 0;
  std::vector<VkPipeline> pipelines_;
  std::vector<VkShaderModule> modules_;
};

} // namespace vk
