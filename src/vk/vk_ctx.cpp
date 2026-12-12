#include "vk_ctx.h"
#include "shaders_spv.h"
#include "model/load_error.h"

#include <cstring>
#include <algorithm>
#include <fstream>
#include <iterator>

namespace aul {

// Queried once in VkCtx::init (LIN-004). Kept out of vk_ctx.h so this item
// touches only vk_ctx.cpp; weights.cpp declares the getters.
static uint64_t g_host_import_align = 1;
static bool g_host_import_available = false;

// PORT-3 test hooks: cap the cumulative allocation budget so an out-of-memory
// load can be reproduced on a large GPU. Read once at the first VkCtx::init;
// 0 = no cap. `AULTRAI_OOM_FAILS` (default 1) is how many loads the cap fails
// before it removes itself, so a retry in the same process can succeed.
static uint64_t g_cap_device_bytes = 0;
static uint64_t g_cap_host_bytes = 0;
static uint64_t g_device_heap_bytes = 0;
static bool g_caps_loaded = false;
static int g_oom_fail_budget = 0;

static uint64_t env_cap_bytes(const char* name) {
    const char* e = getenv(name);
    if (!e || !*e) return 0;
    const long long mb = atoll(e);
    return mb > 0 ? ((uint64_t)mb << 20) : 0;
}

// Translate a failed Vulkan allocation into the structured load error. Only
// memory/handle results are recoverable; everything else is a programming error
// and keeps going through fail().
[[noreturn]] static void throw_alloc_error(VkResult r, const char* stage, uint64_t needed,
                                           uint64_t budget, const char* detail) {
    LoadError e;
    switch (r) {
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: e.code = "out_of_device_memory"; break;
        case VK_ERROR_OUT_OF_HOST_MEMORY: e.code = "out_of_host_memory"; break;
        case VK_ERROR_INVALID_EXTERNAL_HANDLE: e.code = "invalid_external_handle"; break;
        case VK_ERROR_MEMORY_MAP_FAILED: e.code = "memory_map_failed"; break;
        case VK_ERROR_TOO_MANY_OBJECTS: e.code = "too_many_objects"; break;
        default: e.code = "vulkan_error"; break;
    }
    e.stage = stage;
    e.needed_bytes = needed;
    e.budget_bytes = budget;
    char msg[512];
    snprintf(msg, sizeof(msg), "%s(%s): %s (needs %.0f MB, budget %.0f MB)", stage,
             detail ? detail : "?", e.code.c_str(), (double)needed / 1048576.0,
             (double)budget / 1048576.0);
    e.message = msg;
    throw LoadFailure(std::move(e));
}

// Cap check before a successful allocation is committed. `used` is the bytes
// already allocated through this VkCtx; the cap is the test budget.
static void check_cap(uint64_t used, uint64_t add, uint64_t cap, const char* stage,
                      const char* detail) {
    if (cap && used + add > cap) {
        if (g_oom_fail_budget > 0 && --g_oom_fail_budget == 0) {
            logi("[mem] simulated OOM cap disabled after its failure budget was used");
            g_cap_device_bytes = g_cap_host_bytes = 0;
        }
        throw_alloc_error(VK_ERROR_OUT_OF_DEVICE_MEMORY, stage, used + add, cap, detail);
    }
}

uint64_t host_import_alignment(const VkCtx&) { return g_host_import_align; }
bool host_import_available(const VkCtx&) { return g_host_import_available; }

static const char* vk_result_str(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        default: return "VK_ERROR_OTHER";
    }
}

void VkCtx::init(bool enable_validation) {
    validation = enable_validation;
    if (!g_caps_loaded) {
        g_caps_loaded = true;
        g_cap_device_bytes = env_cap_bytes("AULTRAI_MAX_DEVICE_MB");
        g_cap_host_bytes = env_cap_bytes("AULTRAI_MAX_HOST_MB");
        if (g_cap_device_bytes || g_cap_host_bytes) {
            const char* f = getenv("AULTRAI_OOM_FAILS");
            g_oom_fail_budget = (f && *f) ? atoi(f) : 1;
            if (g_oom_fail_budget < 1) g_oom_fail_budget = 1;
        }
    }
    if (g_cap_device_bytes)
        logi("[mem] AULTRAI_MAX_DEVICE_MB cap = %.0f MB (simulated OOM, %d load(s))",
             (double)g_cap_device_bytes / 1048576.0, g_oom_fail_budget);
    if (g_cap_host_bytes)
        logi("[mem] AULTRAI_MAX_HOST_MB cap = %.0f MB (simulated OOM, %d load(s))",
             (double)g_cap_host_bytes / 1048576.0, g_oom_fail_budget);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "aultrai";
    app.applicationVersion = 1;
    app.pEngineName = "aultrai";
    app.engineVersion = 1;
    // Never request more than the loader supports: a 1.2-only loader would
    // otherwise fail instance creation before we can fall back.
    uint32_t loader_api = VK_API_VERSION_1_0;
    auto enum_instance_version = (PFN_vkEnumerateInstanceVersion)vkGetInstanceProcAddr(
        nullptr, "vkEnumerateInstanceVersion");
    if (enum_instance_version) enum_instance_version(&loader_api);
    app.apiVersion = std::min(VK_API_VERSION_1_3, loader_api);
    const uint32_t inst_api = app.apiVersion;
    if (inst_api < VK_API_VERSION_1_2)
        fail("Vulkan loader/instance 1.2 or newer is required (got %u.%u)", 
             VK_API_VERSION_MAJOR(inst_api), VK_API_VERSION_MINOR(inst_api));

    std::vector<const char*> layers, exts;
    if (validation) {
        layers.push_back("VK_LAYER_KHRONOS_validation");
        exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledLayerCount = (uint32_t)layers.size();
    ici.ppEnabledLayerNames = layers.data();
    ici.enabledExtensionCount = (uint32_t)exts.size();
    ici.ppEnabledExtensionNames = exts.data();
    VkResult r = vkCreateInstance(&ici, nullptr, &inst);
    if (r != VK_SUCCESS) fail("vkCreateInstance: %s", vk_result_str(r));

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    if (!n) fail("No Vulkan devices");
    std::vector<VkPhysicalDevice> gpus(n);
    vkEnumeratePhysicalDevices(inst, &n, gpus.data());

    int best = -1, best_score = -1;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(gpus[i], &p);
        int score = 0;
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 1000;
        else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 500;
        score += (int)(p.limits.maxComputeWorkGroupInvocations / 64);
        if (p.apiVersion < VK_API_VERSION_1_2) score = -1;
        logi("[vk] GPU%d: %s (%s, api %u.%u.%u)", i, p.deviceName,
             p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? "iGPU" :
             p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? "dGPU" : "other",
             VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion),
             VK_API_VERSION_PATCH(p.apiVersion));
        if (score > best_score) { best_score = score; best = (int)i; }
    }
    if (best < 0) fail("No suitable Vulkan device");
    gpu = gpus[(size_t)best];
    vkGetPhysicalDeviceProperties(gpu, &props);
    vkGetPhysicalDeviceMemoryProperties(gpu, &memprops);
    g_device_heap_bytes = 0;
    for (uint32_t i = 0; i < memprops.memoryHeapCount; i++) {
        const VkMemoryHeap& h = memprops.memoryHeaps[i];
        if ((h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && h.size > g_device_heap_bytes)
            g_device_heap_bytes = h.size;
    }
    uma = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    max_shared = (uint32_t)props.limits.maxComputeSharedMemorySize;
    subgroup_size = 64;

    // queue family with compute
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qn, qf.data());
    int chosen = -1;
    for (uint32_t i = 0; i < qn; i++) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            if (!(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { chosen = (int)i; break; }
            if (chosen < 0) chosen = (int)i;
        }
    }
    if (chosen < 0) fail("No compute queue");
    qfam = (uint32_t)chosen;

    // Extension support must be known BEFORE querying features: chaining an
    // extension's feature struct on a device that does not advertise the
    // extension is invalid usage (same for core-1.3 structs on a 1.2 device).
    const char* dev_exts[4] = {nullptr, nullptr, nullptr, nullptr};
    int n_dev_exts = 0;
    bool use_pipeline_binary = false, use_host_mem = false, use_coopmat = false;
    bool use_khr_dot = false;
    {
        uint32_t en = 0;
        vkEnumerateDeviceExtensionProperties(gpu, nullptr, &en, nullptr);
        std::vector<VkExtensionProperties> ea(en);
        vkEnumerateDeviceExtensionProperties(gpu, nullptr, &en, ea.data());
        for (auto& e : ea) {
            if (strcmp(e.extensionName, VK_KHR_PIPELINE_BINARY_EXTENSION_NAME) == 0) use_pipeline_binary = true;
            if (strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) use_host_mem = true;
            if (strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) use_coopmat = true;
            if (strcmp(e.extensionName, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) == 0)
                use_khr_dot = true;
        }
    }

    // features: the Vulkan13 struct only exists on a 1.3 device. On a 1.2
    // device int8 dot comes from VK_KHR_shader_integer_dot_product instead.
    const bool api13 = props.apiVersion >= VK_API_VERSION_1_3 && inst_api >= VK_API_VERSION_1_3;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dot12{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11;
    f11.pNext = &f12;
    if (api13) {
        f12.pNext = &f13;
        f13.pNext = use_coopmat ? &cmf : nullptr;
    } else {
        if (!use_khr_dot)
            fail("Device is Vulkan 1.2 without VK_KHR_shader_integer_dot_product (required)");
        f12.pNext = &dot12;
        dot12.pNext = use_coopmat ? &cmf : nullptr;
    }
    vkGetPhysicalDeviceFeatures2(gpu, &f2);

    if (!f11.storageBuffer16BitAccess) fail("Device lacks storageBuffer16BitAccess");
    if (!f12.storageBuffer8BitAccess) fail("Device lacks storageBuffer8BitAccess (required)");
    const bool has_dot = api13 ? f13.shaderIntegerDotProduct : dot12.shaderIntegerDotProduct;
    if (!has_dot) fail("Device lacks shaderIntegerDotProduct (required)");
    if (!f12.shaderFloat16) logi("[vk] warning: no shaderFloat16 (kv cache stays f16 storage only)");
    int8dot = true;
    f11.storageBuffer16BitAccess = VK_TRUE;
    f12.storageBuffer8BitAccess = VK_TRUE;
    if (api13) f13.shaderIntegerDotProduct = VK_TRUE;
    else dot12.shaderIntegerDotProduct = VK_TRUE;

    // The engine only ever submits to queue 0; asking for 2 broke on drivers
    // that expose a single compute queue (RADV/ANV). Request exactly one.
    float prios[1] = {1.0f};
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = prios;

    {
        // fp16 cooperative matrices are the prefill lever: the reference uses them,
        // our GEMMs use int8 DP4A. Only enable when the driver reports both the
        // extension and a 16x16x16 f16->f32 config.
        if (use_coopmat && cmf.cooperativeMatrix) {
            auto get_cm = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
                inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
            uint32_t pc = 0;
            if (get_cm && get_cm(gpu, &pc, nullptr) == VK_SUCCESS && pc) {
                std::vector<VkCooperativeMatrixPropertiesKHR> props(
                    pc, VkCooperativeMatrixPropertiesKHR{
                            VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
                if (get_cm(gpu, &pc, props.data()) == VK_SUCCESS) {
                    bool found = false;
                    for (auto& p : props) {
                        if (p.scope == VK_SCOPE_SUBGROUP_KHR && p.MSize == 16 && p.NSize == 16 &&
                            p.KSize == 16 && p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                            p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                            cm_m = p.MSize; cm_n = p.NSize; cm_k = p.KSize;
                            found = true;
                            break;
                        }
                    }
                    // Full shape dump: decides whether an s8->s32 MoE kernel is a
                    // hardware option here (and is the first thing to print on every
                    // new vendor card in the multi-vendor plan, T-060).
                    for (auto& p : props) {
                        const char* at = "?"; const char* bt = "?"; const char* rt = "?"; const char* ct = "?";
                        auto nm = [](VkComponentTypeKHR t) -> const char* {
                            switch (t) {
                                case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
                                case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
                                case VK_COMPONENT_TYPE_SINT8_KHR: return "s8";
                                case VK_COMPONENT_TYPE_UINT8_KHR: return "u8";
                                case VK_COMPONENT_TYPE_SINT32_KHR: return "s32";
                                case VK_COMPONENT_TYPE_FLOAT64_KHR: return "f64";
                                case VK_COMPONENT_TYPE_SINT16_KHR: return "s16";
                                case VK_COMPONENT_TYPE_SINT64_KHR: return "s64";
                                default: return "?";
                            }
                        };
                        at = nm(p.AType); bt = nm(p.BType); ct = nm(p.CType); rt = nm(p.ResultType);
                        logi("[vk] coopmat %ux%ux%u  A=%s B=%s C=%s res=%s%s", p.MSize, p.NSize, p.KSize,
                             at, bt, ct, rt, p.scope == VK_SCOPE_SUBGROUP_KHR ? "" : " (non-subgroup)");
                    }
                    if (found) {
                        cmf.cooperativeMatrix = VK_TRUE;
                        dev_exts[n_dev_exts++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
                        coopmat = true;
                    }
                }
            }
        }
        if (use_pipeline_binary) dev_exts[n_dev_exts++] = VK_KHR_PIPELINE_BINARY_EXTENSION_NAME;
        if (use_host_mem) dev_exts[n_dev_exts++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
        if (!api13) dev_exts[n_dev_exts++] = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
    }
    if (!coopmat) {  // don't pass the KHR struct without the extension
        if (api13) f13.pNext = nullptr;
        else dot12.pNext = nullptr;
    }

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.ppEnabledExtensionNames = n_dev_exts ? dev_exts : nullptr;
    dci.enabledExtensionCount = (uint32_t)n_dev_exts;
    r = vkCreateDevice(gpu, &dci, nullptr, &dev);
    if (r != VK_SUCCESS) fail("vkCreateDevice: %s", vk_result_str(r));
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qfam;
    VKCHK(vkCreateCommandPool(dev, &cpci, nullptr, &cmdpool));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VKCHK(vkCreateFence(dev, &fci, nullptr, &fence));

    // descriptor set layout: 9 core buffers + 7 extra weight-blob chunks
    // (a single allocation is capped by maxMemoryAllocationSize, 2 GiB on AMD/Windows)
    VkDescriptorSetLayoutBinding binds[kBindingCount]{};
    for (int i = 0; i < kBindingCount; i++) {
        binds[i].binding = (uint32_t)i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = kBindingCount;
    dslci.pBindings = binds;
    VKCHK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kBindingCount};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    VKCHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &descpool));

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = descpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VKCHK(vkAllocateDescriptorSets(dev, &dsai, &ds));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 48;
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VKCHK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 8192;
    VKCHK(vkCreateQueryPool(dev, &qpci, nullptr, &qpool));
    timestamp_period = props.limits.timestampPeriod;

    {
        VkPhysicalDeviceMaintenance3Properties m3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hm{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &m3;
        if (use_host_mem) m3.pNext = &hm;
        vkGetPhysicalDeviceProperties2(gpu, &p2);
        max_alloc = (VkDeviceSize)m3.maxMemoryAllocationSize;
        uint64_t a = (uint64_t)hm.minImportedHostPointerAlignment;
        if (a < 1) a = 1;
        uint64_t p = 1;
        while (p < a && p < (1ull << 62)) p <<= 1;
        g_host_import_align = p;
        g_host_import_available = use_host_mem;
        logi("[vk] maxMemoryAllocationSize = %.0f MB | host-import align = %llu (%s)",
             max_alloc / 1048576.0, (unsigned long long)p,
             use_host_mem ? "VK_EXT_external_memory_host" : "unavailable");
    }
    logi("[vk] using: %s | uma=%d | subgroup=%u | shared=%u | int8dot=%d coopmat=%d", props.deviceName,
         (int)uma, subgroup_size, max_shared, (int)int8dot, (int)coopmat);
    if (coopmat) logi("[vk] coopmat: f16 %ux%ux%u -> f32 (subgroup scope)", cm_m, cm_n, cm_k);
}

void VkCtx::shutdown() {
    if (spv_swaps > 0)
        logi("[spv] hot-swap: %d pipelines from %s", spv_swaps, spv_dir.c_str());
    if (dev) {
        vkDeviceWaitIdle(dev);
        if (pcache) vkDestroyPipelineCache(dev, pcache, nullptr);
        if (qpool) vkDestroyQueryPool(dev, qpool, nullptr);
        if (descpool) vkDestroyDescriptorPool(dev, descpool, nullptr);
        if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        fence_in_flight = false;
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (cmdpool) vkDestroyCommandPool(dev, cmdpool, nullptr);
        vkDestroyDevice(dev, nullptr);
        dev = VK_NULL_HANDLE;
    }
    if (inst) vkDestroyInstance(inst, nullptr);
}

uint32_t VkCtx::memory_type(uint32_t type_bits, VkMemoryPropertyFlags flags) const {
    for (uint32_t i = 0; i < memprops.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && (memprops.memoryTypes[i].propertyFlags & flags) == flags) return i;
    }
    return UINT32_MAX;
}

GpuBuffer VkCtx::alloc(VkDeviceSize size, const char* name, bool cpu_read) {
    GpuBuffer b;
    b.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult cr = vkCreateBuffer(dev, &bci, nullptr, &b.buf);
    if (cr != VK_SUCCESS) throw_alloc_error(cr, "alloc", size, g_cap_device_bytes, name);

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.buf, &req);

    // AULTRAI_MAX_DEVICE_MB: deterministic simulated OOM, checked before the
    // allocation so a test on a large GPU fails exactly like a real one.
    const uint64_t used = (uint64_t)(mem_used_mb * 1048576.0);
    if (g_cap_device_bytes && used + (uint64_t)req.size > g_cap_device_bytes) {
        vkDestroyBuffer(dev, b.buf, nullptr);
        check_cap(used, (uint64_t)req.size, g_cap_device_bytes, "alloc", name);
    }

    struct Cand { uint32_t idx; uint64_t heap; int devlocal; int coherent; int cached; };
    std::vector<Cand> cands;
    for (uint32_t i = 0; i < memprops.memoryTypeCount; i++) {
        if (!(req.memoryTypeBits & (1u << i))) continue;
        VkMemoryPropertyFlags f = memprops.memoryTypes[i].propertyFlags;
        if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
        Cand c;
        c.idx = i;
        c.heap = memprops.memoryHeaps[memprops.memoryTypes[i].heapIndex].size;
        c.devlocal = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? 1 : 0;
        c.coherent = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? 1 : 0;
        c.cached = (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? 1 : 0;
        cands.push_back(c);
    }
    std::sort(cands.begin(), cands.end(), [cpu_read](const Cand& a, const Cand& b2) {
        // Buffers the CPU reads every token (activations, logits) must be cached;
        // device-local mappings on an APU are usually write-combined and make a
        // 600 KB logits scan cost hundreds of milliseconds.
        if (cpu_read) {
            if (a.cached != b2.cached) return a.cached > b2.cached;
            if (a.devlocal != b2.devlocal) return a.devlocal > b2.devlocal;
        } else {
            if (a.devlocal != b2.devlocal) return a.devlocal > b2.devlocal;
            if (a.cached != b2.cached) return a.cached > b2.cached;
        }
        return a.heap > b2.heap;
    });

    VkResult last = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    for (auto& c : cands) {
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = c.idx;
        VkResult r = vkAllocateMemory(dev, &mai, nullptr, &b.mem);
        if (size > (1ull << 30))
            logi("[mem] %s %.0f MB -> type %u (heap %.0f MB, devlocal=%d cached=%d): %d", name,
                 size / 1048576.0, c.idx, c.heap / 1048576.0, c.devlocal, c.cached, (int)r);
        if (r == VK_SUCCESS) {
            b.coherent = c.coherent != 0;
            if (size >= (64ull << 20))
                logi("[mem] %-4s %.0f MB: memory type %u (devlocal=%d cached=%d)", name, size / 1048576.0,
                     c.idx, c.devlocal, c.cached);
            VkResult br = vkBindBufferMemory(dev, b.buf, b.mem, 0);
            if (br != VK_SUCCESS) {
                vkFreeMemory(dev, b.mem, nullptr);
                b.mem = VK_NULL_HANDLE;
                vkDestroyBuffer(dev, b.buf, nullptr);
                b.buf = VK_NULL_HANDLE;
                throw_alloc_error(br, "bind", used + (uint64_t)req.size,
                                  g_cap_device_bytes ? g_cap_device_bytes : g_device_heap_bytes,
                                  name);
            }
            VkResult mr = vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.ptr);
            if (mr != VK_SUCCESS) {
                vkFreeMemory(dev, b.mem, nullptr);
                b.mem = VK_NULL_HANDLE;
                vkDestroyBuffer(dev, b.buf, nullptr);
                b.buf = VK_NULL_HANDLE;
                throw_alloc_error(mr, "map", used + (uint64_t)req.size,
                                  g_cap_device_bytes ? g_cap_device_bytes : g_device_heap_bytes,
                                  name);
            }
            break;
        }
        last = r;
        b.mem = VK_NULL_HANDLE;
    }
    if (b.mem == VK_NULL_HANDLE) {
        for (uint32_t i = 0; i < memprops.memoryTypeCount; i++) {
            auto& mt = memprops.memoryTypes[i];
            logi("  memtype %u: flags=0x%x heap=%u size=%.0f MB", i, mt.propertyFlags, mt.heapIndex,
                 memprops.memoryHeaps[mt.heapIndex].size / 1048576.0);
        }
        vkDestroyBuffer(dev, b.buf, nullptr);
        b.buf = VK_NULL_HANDLE;
        throw_alloc_error(last, "alloc", used + (uint64_t)req.size,
                          g_cap_device_bytes ? g_cap_device_bytes : g_device_heap_bytes, name);
    }
    memset(b.ptr, 0, (size_t)std::min<VkDeviceSize>(size, 64ull << 20));
    mem_used_mb += (double)size / (1024.0 * 1024.0);
    return b;
}

void VkCtx::release(GpuBuffer& b) {
    if (b.mem) {
        vkUnmapMemory(dev, b.mem);
        vkFreeMemory(dev, b.mem, nullptr);
        mem_used_mb -= (double)b.size / (1024.0 * 1024.0);
        if (mem_used_mb < 0) mem_used_mb = 0;
    }
    if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
    b = {};
}

GpuBuffer VkCtx::import_host(void* ptr, VkDeviceSize size, const char* name) {
    auto fn = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(
        dev, "vkGetMemoryHostPointerPropertiesEXT");
    if (!fn) fail("VK_EXT_external_memory_host not available (%s); set AULTRAI_NO_HOST_IMPORT=1 for the RAM fallback", name);

    const uint64_t align = g_host_import_align;
    if (align > 1) {
        if ((uintptr_t)ptr % align != 0)
            fail("import_host(%s): pointer %p is not %llu-byte aligned", name, ptr,
                 (unsigned long long)align);
        if ((uint64_t)size % align != 0)
            fail("import_host(%s): size %llu is not a multiple of alignment %llu", name,
                 (unsigned long long)size, (unsigned long long)align);
    }
    if (max_alloc && (uint64_t)size > (uint64_t)max_alloc) {
        LoadError e;
        e.code = "exceeds_max_allocation";
        e.stage = "import";
        e.needed_bytes = (uint64_t)size;
        e.budget_bytes = (uint64_t)max_alloc;
        char msg[256];
        snprintf(msg, sizeof(msg), "import_host(%s): %llu MB exceeds maxMemoryAllocationSize %llu MB",
                 name, (unsigned long long)(size >> 20), (unsigned long long)(max_alloc >> 20));
        e.message = msg;
        throw LoadFailure(std::move(e));
    }
    // AULTRAI_MAX_HOST_MB: same deterministic simulated-OOM hook for the
    // host-imported (streaming) path.
    if (g_cap_host_bytes) {
        const uint64_t used = (uint64_t)(mem_used_mb * 1048576.0);
        check_cap(used, (uint64_t)size, g_cap_host_bytes, "import", name);
    }

    GpuBuffer b;
    b.size = size;
    b.ptr = ptr;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult cr = vkCreateBuffer(dev, &bci, nullptr, &b.buf);
    if (cr != VK_SUCCESS) throw_alloc_error(cr, "import", size, 0, name);

    VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    VkResult hr = fn(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &hp);
    if (hr != VK_SUCCESS) {
        vkDestroyBuffer(dev, b.buf, nullptr);
        b.buf = VK_NULL_HANDLE;
        throw_alloc_error(hr, "import", size, 0, name);
    }

    uint32_t type = UINT32_MAX;
    bool coherent = false, cached = false;
    for (uint32_t i = 0; i < memprops.memoryTypeCount; i++) {
        if (!(hp.memoryTypeBits & (1u << i))) continue;
        VkMemoryPropertyFlags f = memprops.memoryTypes[i].propertyFlags;
        if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
        if (type == UINT32_MAX) {
            type = i;
            coherent = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            cached = (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
        }
        if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
            type = i;
            coherent = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            cached = true;
            break;
        }
    }
    if (type == UINT32_MAX) fail("no host-visible memory type for imported host pointer (%s)", name);
    b.coherent = coherent;

    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = ptr;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &imp;
    ai.allocationSize = size;
    ai.memoryTypeIndex = type;
    VkResult ar = vkAllocateMemory(dev, &ai, nullptr, &b.mem);
    if (ar != VK_SUCCESS) {
        vkDestroyBuffer(dev, b.buf, nullptr);
        b.buf = VK_NULL_HANDLE;
        throw_alloc_error(ar, "import", size, 0, name);
    }
    VkResult br = vkBindBufferMemory(dev, b.buf, b.mem, 0);
    if (br != VK_SUCCESS) {
        vkFreeMemory(dev, b.mem, nullptr);
        b.mem = VK_NULL_HANDLE;
        vkDestroyBuffer(dev, b.buf, nullptr);
        b.buf = VK_NULL_HANDLE;
        throw_alloc_error(br, "bind", size, 0, name);
    }
    mem_used_mb += (double)size / 1048576.0;
    if (size >= (64ull << 20))
        logi("[mem] %-4s %.0f MB: host import type %u coherent=%d cached=%d (align %llu)", name,
             size / 1048576.0, type, (int)coherent, (int)cached,
             (unsigned long long)align);
    return b;
}

void VkCtx::bind_all(const std::vector<GpuBuffer*>& buffers) {
    std::vector<VkDescriptorBufferInfo> info(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (size_t i = 0; i < buffers.size(); i++) {
        info[i].buffer = buffers[i]->buf;
        info[i].offset = 0;
        info[i].range = VK_WHOLE_SIZE;
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = ds;
        writes[i].dstBinding = (uint32_t)i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(dev, (uint32_t)writes.size(), writes.data(), 0, nullptr);
}

VkShaderModule VkCtx::make_module(const char* spv_name) {
    // AULTRAI_SPV_DIR: experimental hot-swap. When set, <dir>/<name>.spv wins
    // over the embedded blob; missing files fall back to the embedded module
    // (so a one-kernel edit needs one glslc run, not a full build). Off by
    // default: the getenv branch is never taken in the shipping path.
    if (const char* d = getenv("AULTRAI_SPV_DIR"); d && *d) {
        std::string path = std::string(d) + "/" + spv_name + ".spv";
        std::ifstream f(path, std::ios::binary);
        if (f) {
            std::vector<char> code((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
            if (code.size() >= 4 && (code.size() % 4) == 0) {
                VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
                smci.codeSize = code.size();
                smci.pCode = (const uint32_t*)code.data();
                VkShaderModule m = VK_NULL_HANDLE;
                VKCHK(vkCreateShaderModule(dev, &smci, nullptr, &m));
                if (spv_dir.empty()) spv_dir = d;
                spv_swaps++;
                logi("[spv] %s <- %s", spv_name, path.c_str());
                return m;
            }
        }
    }
    for (int i = 0; i < kSpvBlobCount; i++) {
        if (strcmp(kSpvBlobs[i].name, spv_name) != 0) continue;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = kSpvBlobs[i].nwords * 4;
        smci.pCode = kSpvBlobs[i].data;
        VkShaderModule m;
        VKCHK(vkCreateShaderModule(dev, &smci, nullptr, &m));
        return m;
    }
    fail("Shader '%s' not embedded (rebuild with shaders present)", spv_name);
}

VkPipeline VkCtx::make_pipeline(const char* spv_name, uint32_t push_bytes) {
    VkShaderModule mod = make_module(spv_name);
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = vkCreateComputePipelines(dev, pcache, 1, &ci, nullptr, &pipe);
    vkDestroyShaderModule(dev, mod, nullptr);
    if (r != VK_SUCCESS) fail("vkCreateComputePipelines(%s): %s", spv_name, vk_result_str(r));
    (void)push_bytes;
    pipeline_names[pipe] = spv_name;
    return pipe;
}

const char* VkCtx::pipeline_name(VkPipeline p) const {
    auto it = pipeline_names.find(p);
    return it == pipeline_names.end() ? "" : it->second.c_str();
}

VkPipeline VkCtx::make_pipeline_optional(const char* spv_name, uint32_t push_bytes) {
    for (int i = 0; i < kSpvBlobCount; i++)
        if (strcmp(kSpvBlobs[i].name, spv_name) == 0)
            return make_pipeline(spv_name, push_bytes);
    if (const char* d = getenv("AULTRAI_SPV_DIR"); d && *d) {
        std::ifstream f(std::string(d) + "/" + spv_name + ".spv", std::ios::binary);
        if (f) return make_pipeline(spv_name, push_bytes);
    }
    logi("[vk] optional pipeline '%s' not embedded yet (kernel item pending)", spv_name);
    return VK_NULL_HANDLE;
}

VkCommandBuffer VkCtx::begin(bool one_time) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = cmdpool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VKCHK(vkAllocateCommandBuffers(dev, &ai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = one_time ? VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT : 0;
    VKCHK(vkBeginCommandBuffer(cb, &bi));
    return cb;
}

void VkCtx::end(VkCommandBuffer cb) { VKCHK(vkEndCommandBuffer(cb)); }

void VkCtx::submit(VkCommandBuffer cb) {
    if (fence_in_flight) fail("VkCtx::submit called while fence is still in-flight (missing wait)");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VKCHK(vkResetFences(dev, 1, &fence));
    VKCHK(vkQueueSubmit(queue, 1, &si, fence));
    fence_in_flight = true;
}

// Two command buffers in one queue submit, ordered by the barrier the second
// command buffer records at its start. One fence wait for the pair.
void VkCtx::submit2(VkCommandBuffer cb0, VkCommandBuffer cb1) {
    if (fence_in_flight) fail("VkCtx::submit2 called while fence is still in-flight (missing wait)");
    VkCommandBuffer cbs[2] = {cb0, cb1};
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 2;
    si.pCommandBuffers = cbs;
    VKCHK(vkResetFences(dev, 1, &fence));
    VKCHK(vkQueueSubmit(queue, 1, &si, fence));
    fence_in_flight = true;
}

void VkCtx::wait() {
    if (!fence_in_flight) return;
    VKCHK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    fence_in_flight = false;
}

void VkCtx::flush(GpuBuffer& b) {
    if (b.coherent || !b.mem) return;
    VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    r.memory = b.mem;
    r.offset = 0;
    r.size = VK_WHOLE_SIZE;
    VKCHK(vkFlushMappedMemoryRanges(dev, 1, &r));
}

// Flush only the host-written slice. The activation arena is hundreds of MB;
// flushing the whole thing after an 8 KB embedding write dominated the
// per-token CPU time on a cold host cache.
void VkCtx::flush_range(GpuBuffer& b, uint64_t off, uint64_t bytes) {
    if (b.coherent || !b.mem || bytes == 0) return;
    uint64_t atom = (uint64_t)props.limits.nonCoherentAtomSize;
    if (atom == 0) atom = 1;
    uint64_t lo = off - off % atom;
    uint64_t hi = off + bytes;
    hi = (hi + atom - 1) / atom * atom;
    if (hi > b.size) hi = b.size;
    if (lo >= hi) return;
    VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    r.memory = b.mem;
    r.offset = lo;
    r.size = hi - lo;
    VKCHK(vkFlushMappedMemoryRanges(dev, 1, &r));
}

void VkCtx::invalidate(GpuBuffer& b) {
    if (b.coherent || !b.mem) return;
    VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    r.memory = b.mem;
    r.offset = 0;
    r.size = VK_WHOLE_SIZE;
    VKCHK(vkInvalidateMappedMemoryRanges(dev, 1, &r));
}

void VkCtx::invalidate_range(GpuBuffer& b, uint64_t off, uint64_t bytes) {
    if (b.coherent || !b.mem || bytes == 0) return;
    uint64_t atom = (uint64_t)props.limits.nonCoherentAtomSize;
    if (atom == 0) atom = 1;
    uint64_t lo = off - off % atom;
    uint64_t hi = off + bytes;
    hi = (hi + atom - 1) / atom * atom;
    if (hi > b.size) hi = b.size;
    if (lo >= hi) return;
    VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    r.memory = b.mem;
    r.offset = lo;
    r.size = hi - lo;
    VKCHK(vkInvalidateMappedMemoryRanges(dev, 1, &r));
}

void VkCtx::barrier(VkCommandBuffer cb) {
    // AULTRAI_BARRIER_LIGHT: narrower access masks. The COMPUTE->COMPUTE stage
    // dependency already orders completion of prior dispatches; the full
    // READ|WRITE dst mask forces a device-wide cache flush on every dispatch
    // (~13 us measured as the decode per-dispatch gap, 2026-10-31 MAXL ladder).
    // Default keeps the original barrier until the A/B is proven parity-clean.
    static const bool light = getenv("AULTRAI_BARRIER_LIGHT") != nullptr;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    if (light) {
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        return;
    }
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkCtx::load_pipeline_cache(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> data;
    if (f) {
        f.seekg(0, std::ios::end);
        size_t n = (size_t)f.tellg();
        f.seekg(0, std::ios::beg);
        data.resize(n);
        f.read(data.data(), (std::streamsize)n);
    }
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    ci.initialDataSize = data.size();
    ci.pInitialData = data.empty() ? nullptr : data.data();
    VkResult r = vkCreatePipelineCache(dev, &ci, nullptr, &pcache);
    if (r != VK_SUCCESS) {
        ci.initialDataSize = 0;
        ci.pInitialData = nullptr;
        VKCHK(vkCreatePipelineCache(dev, &ci, nullptr, &pcache));
    }
}

void VkCtx::save_pipeline_cache(const char* path) {
    if (!pcache) return;
    size_t n = 0;
    vkGetPipelineCacheData(dev, pcache, &n, nullptr);
    if (!n) return;
    std::vector<char> data(n);
    if (vkGetPipelineCacheData(dev, pcache, &n, data.data()) != VK_SUCCESS) return;
    std::ofstream f(path, std::ios::binary);
    f.write(data.data(), (std::streamsize)n);
}

} // namespace aul




