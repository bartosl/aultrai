// Minimal Vulkan compute context: one device, one queue, one descriptor set, one reusable cmd buffer.
#pragma once
#include "../common.h"
#include <vulkan/vulkan.h>
#include <vector>
#include <string>
#include <map>

namespace aul {

// binding layout: 0=wq0 1=ws 2=wf 3=act 4=aq 5=asc 6=dyn 7=kc 8=vc, 9..15=wq1..wq7
static const int kBindingCount = 32; // 24 = activation block sums (Q4_K)
static const int kWqChunks = 16;
static const int kWqChunkShift = 27; // 2 GiB in uvec4 units (16 B each)
static const uint64_t kWqChunkBytes = 1ull << 31;

#define VKCHK(x)                                                                      \
    do {                                                                              \
        VkResult _r = (x);                                                            \
        if (_r != VK_SUCCESS) fail("%s -> VkResult %d (%s:%d)", #x, (int)_r, __FILE__, __LINE__); \
    } while (0)

struct GpuBuffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* ptr = nullptr;
    bool coherent = false;
    VkDeviceSize size = 0;

    template <typename T>
    T* as() { return reinterpret_cast<T*>(ptr); }
};

struct VkCtx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkQueue queue2 = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memprops{};
    VkCommandPool cmdpool = VK_NULL_HANDLE;
    VkDescriptorPool descpool = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkPipelineCache pcache = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool fence_in_flight = false; // fence was submitted and not yet waited
    VkQueryPool qpool = VK_NULL_HANDLE;
    float timestamp_period = 1.0f;
    bool uma = false;
    uint32_t subgroup_size = 64;
    uint32_t max_shared = 32768;
    bool int8dot = false;
    bool coopmat = false;      // VK_KHR_cooperative_matrix enabled
    uint32_t cm_m = 0, cm_n = 0, cm_k = 0; // chosen fp16 tile shape
    bool validation = false;
    VkDeviceSize max_alloc = 0;

    void init(bool enable_validation);
    void shutdown();

    // cpu_read = the host reads this buffer every token (prefer HOST_CACHED memory)
    GpuBuffer alloc(VkDeviceSize size, const char* name, bool cpu_read = false);
    // Import memory owned by the host (mmap'd file): the GPU reads the page cache
    // directly, so the driver never has to commit the whole weight blob.
    GpuBuffer import_host(void* ptr, VkDeviceSize size, const char* name);

    void release(GpuBuffer& b);

    uint32_t memory_type(uint32_t type_bits, VkMemoryPropertyFlags flags) const;
    uint32_t memory_type_device_local() const;

    void bind_all(const std::vector<GpuBuffer*>& buffers); // update descriptor set (bindings in order)

    VkPipeline make_pipeline(const char* spv_name, uint32_t push_bytes);
    // Same, but a missing embedded SPIR-V blob is a warning + VK_NULL_HANDLE
    // instead of a fatal error (used for kernels that merge before their shader).
    VkPipeline make_pipeline_optional(const char* spv_name, uint32_t push_bytes);
    // Debug/replay aid: the SPIR-V name a pipeline was created from ("" if unknown).
    const char* pipeline_name(VkPipeline p) const;
    VkShaderModule make_module(const char* spv_name);

    VkCommandBuffer begin(bool one_time = true);
    void end(VkCommandBuffer cb);
    void submit(VkCommandBuffer cb);
    void submit2(VkCommandBuffer cb0, VkCommandBuffer cb1);
    void wait();
    void barrier(VkCommandBuffer cb);
    void flush(GpuBuffer& b);
    void flush_range(GpuBuffer& b, uint64_t off, uint64_t bytes);
    void invalidate(GpuBuffer& b);
    void invalidate_range(GpuBuffer& b, uint64_t off, uint64_t bytes);

    void load_pipeline_cache(const char* path);
    void save_pipeline_cache(const char* path);

    double mem_used_mb = 0;
    std::map<VkPipeline, std::string> pipeline_names; // debug/replay name lookup
    std::string spv_dir;     // AULTRAI_SPV_DIR hot-swap (empty = embedded blobs)
    int spv_swaps = 0;       // pipelines loaded from spv_dir
};

} // namespace aul



