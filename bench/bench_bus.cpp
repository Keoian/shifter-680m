// Raw Vulkan: host -> VRAM throughput with 1..3 queues at once, each from its
// own source and to its own destination.
#include <vulkan/vulkan.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#define CK(x) do { VkResult r_ = (x); if (r_) { std::printf("%s = %d\n", #x, r_); return 1; } } while (0)
int main() {
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &ai;
  VkInstance inst; CK(vkCreateInstance(&ici, nullptr, &inst));
  uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr); std::vector<VkPhysicalDevice> ds(n); vkEnumeratePhysicalDevices(inst, &n, ds.data());
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  for (auto d : ds) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p); if (std::strstr(p.deviceName, "Radeon")) pd = d; }
  if (!pd) return 1;
  float pr[2] = {1, 1};
  VkDeviceQueueCreateInfo q[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}, {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
  q[0].queueFamilyIndex = 1; q[0].queueCount = 1; q[0].pQueuePriorities = pr;
  q[1].queueFamilyIndex = 2; q[1].queueCount = 2; q[1].pQueuePriorities = pr;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 2; dci.pQueueCreateInfos = q;
  VkDevice dev; CK(vkCreateDevice(pd, &dci, nullptr, &dev));
  VkQueue qs[3]; vkGetDeviceQueue(dev, 2, 0, &qs[0]); vkGetDeviceQueue(dev, 2, 1, &qs[1]); vkGetDeviceQueue(dev, 1, 0, &qs[2]);
  const char *names[3] = {"copy queue 1", "copy queue 2", "compute queue"};
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  const VkDeviceSize S = VkDeviceSize(384) << 20, piece = 1205760;
  uint32_t fams[2] = {1, 2};
  auto buf = [&](bool host, VkBuffer &b, VkDeviceMemory &m, void **map) -> int {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = S; bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_CONCURRENT; bi.queueFamilyIndexCount = 2; bi.pQueueFamilyIndices = fams;
    CK(vkCreateBuffer(dev, &bi, nullptr, &b));
    VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev, b, &r);
    VkMemoryPropertyFlags want = host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    uint32_t t = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount && t == ~0u; ++i)
      if ((r.memoryTypeBits >> i & 1) && (mp.memoryTypes[i].propertyFlags & want) == want && !(host && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) t = i;
    VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; a.allocationSize = r.size; a.memoryTypeIndex = t;
    CK(vkAllocateMemory(dev, &a, nullptr, &m)); CK(vkBindBufferMemory(dev, b, m, 0));
    if (host) CK(vkMapMemory(dev, m, 0, S, 0, map));
    return 0;
  };
  VkBuffer src[3], dst[3]; VkDeviceMemory ms[3], md[3]; uint8_t *map[3];
  for (int i = 0; i < 3; ++i) {
    if (buf(true, src[i], ms[i], (void **)&map[i]) || buf(false, dst[i], md[i], nullptr)) return 1;
    for (VkDeviceSize k = 0; k < S; k += 4) *reinterpret_cast<uint32_t *>(map[i] + k) = uint32_t(k * 2654435761u + i);
  }
  VkCommandPool cp[2]; VkCommandBuffer cb[3]; VkFence f[3];
  for (int i = 0; i < 2; ++i) { VkCommandPoolCreateInfo c{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; c.queueFamilyIndex = i ? 1 : 2; c.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; CK(vkCreateCommandPool(dev, &c, nullptr, &cp[i])); }
  for (int i = 0; i < 3; ++i) {
    VkCommandBufferAllocateInfo a{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; a.commandPool = cp[i == 2]; a.commandBufferCount = 1; CK(vkAllocateCommandBuffers(dev, &a, &cb[i]));
    VkCommandBufferBeginInfo bb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bb.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT; CK(vkBeginCommandBuffer(cb[i], &bb));
    for (VkDeviceSize at = 0; at + piece <= S; at += piece) { VkBufferCopy c{at, at, piece}; vkCmdCopyBuffer(cb[i], src[i], dst[i], 1, &c); }
    CK(vkEndCommandBuffer(cb[i]));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; CK(vkCreateFence(dev, &fi, nullptr, &f[i]));
  }
  for (int mask = 1; mask < 8; ++mask) {
    double best = 1e9; int k = 0;
    for (int rep = 0; rep < 5; ++rep) {
      for (int i = 0; i < 3; ++i) // new contents every time: nothing can be served from a cache
        if (mask >> i & 1) for (VkDeviceSize j = 0; j < S; j += 64) *reinterpret_cast<uint32_t *>(map[i] + j) += 7;
      VkFence w[3]; k = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 3; ++i) if (mask >> i & 1) { VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb[i]; CK(vkQueueSubmit(qs[i], 1, &si, f[i])); w[k++] = f[i]; }
      CK(vkWaitForFences(dev, k, w, VK_TRUE, UINT64_MAX));
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      CK(vkResetFences(dev, k, w));
    }
    std::printf("%5.2f GB/s :", double(S / piece * piece) * k / best / 1e9);
    for (int i = 0; i < 3; ++i) if (mask >> i & 1) std::printf(" %s", names[i]);
    std::printf("\n");
  }
  return 0;
}
