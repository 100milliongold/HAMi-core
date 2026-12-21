#include "vulkan/physdev_index.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "vulkan/dispatch.h"
#include "include/hami_core_export.h"

static int hami_vk_trace_enabled_local(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("HAMI_VK_TRACE");
        cached = (e && e[0] == '1') ? 1 : 0;
    }
    return cached;
}
#define HAMI_TRACE(fmt, ...) do {                                              \
    if (hami_vk_trace_enabled_local()) {                                        \
        fprintf(stderr, "HAMI_VK_TRACE: " fmt "\n", ##__VA_ARGS__);             \
        fflush(stderr);                                                         \
    }                                                                           \
} while (0)

/* The NVML lookup that maps a GPU UUID to a CUDA ordinal lives in HAMi-core
 * (src/hami_core_export.c, backed by the shared-region UUID table). The
 * Vulkan layer no longer carries its own NVML calls; it reads the Vulkan
 * deviceUUID and asks HAMi-core to resolve it. See #471. */

#define HAMI_VK_UUID_CACHE_SIZE 32

typedef struct {
    VkPhysicalDevice handle;
    int index;
} uuid_cache_entry_t;

static uuid_cache_entry_t g_cache[HAMI_VK_UUID_CACHE_SIZE];
static int g_cache_fill = 0;
static pthread_mutex_t g_cache_lock = PTHREAD_MUTEX_INITIALIZER;

static int is_zero_uuid(const uint8_t u[16]) {
    for (int i = 0; i < 16; i++) {
        if (u[i] != 0) return 0;
    }
    return 1;
}

#define HAMI_VK_VENDOR_NVIDIA 0x10DEu

static int resolve_via_vulkan_props(VkPhysicalDevice p, uint8_t out_uuid[16], uint32_t *vendor) {
    /* Read the deviceUUID through the owning instance's next-layer
     * GetPhysicalDeviceProperties2. The dispatch is copied under the
     * registry lock, so destroying another instance meanwhile is safe. */
    hami_instance_dispatch_t inst;
    if (hami_instance_snapshot_for(p, &inst) != 0 || !inst.next_gipa) {
        HAMI_TRACE("resolve_via_vulkan_props: owning instance not registered");
        return -1;
    }
    PFN_vkGetPhysicalDeviceProperties2 get2 =
        (PFN_vkGetPhysicalDeviceProperties2)
            inst.next_gipa(inst.handle, "vkGetPhysicalDeviceProperties2");
    if (!get2) {
        get2 = (PFN_vkGetPhysicalDeviceProperties2)
            inst.next_gipa(inst.handle, "vkGetPhysicalDeviceProperties2KHR");
    }
    if (!get2) {
        HAMI_TRACE("resolve_via_vulkan_props: no vkGetPhysicalDeviceProperties2");
        return -1;
    }
    VkPhysicalDeviceIDProperties id = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
        .pNext = NULL,
    };
    VkPhysicalDeviceProperties2 props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &id,
    };
    get2(p, &props);
    memcpy(out_uuid, id.deviceUUID, 16);
    *vendor = props.properties.vendorID;
    return 0;
}

/* Looks `p` up in the cache. Caller holds g_cache_lock. */
static int cache_find(VkPhysicalDevice p, int *idx) {
    for (int i = 0; i < g_cache_fill; i++) {
        if (g_cache[i].handle == p) {
            *idx = g_cache[i].index;
            return 1;
        }
    }
    return 0;
}

static int resolve(VkPhysicalDevice p) {
    uint8_t vk_uuid[16];
    uint32_t vendor = 0;
    if (resolve_via_vulkan_props(p, vk_uuid, &vendor) != 0) return HAMI_VK_TRANSIENT;
    /* A software renderer or another vendor's GPU is never one HAMi
     * tracks. Decide that before the NVML lookup, which may fail on such a
     * node and would otherwise make the device look transient. */
    if (vendor != HAMI_VK_VENDOR_NVIDIA) {
        HAMI_TRACE("physdev_index vendor=0x%x is not NVIDIA -> no match", vendor);
        return HAMI_VK_NO_MATCH;
    }

    /* Vulkan returned a zero deviceUUID (observed on certain NVIDIA
     * driver+container configurations where the ID properties are not
     * populated). With exactly one GPU visible to this process — the
     * standard HAMi model of one device per container — map to that device.
     * With several GPUs there is no reliable mapping, so retry rather than
     * cache a miss that would let allocations bypass the limit. */
    if (is_zero_uuid(vk_uuid)) {
        int n = hami_core_device_count();
        if (n < 0) {
            HAMI_TRACE("physdev_index zero-uuid: device count not ready -> transient");
            return HAMI_VK_TRANSIENT;
        }
        if (n == 1) {
            int cuda = hami_core_nvml_to_cuda(0);
            HAMI_TRACE("physdev_index zero-uuid single-GPU -> cuda=%d", cuda);
            if (cuda >= 0) return cuda;
            return cuda == -1 ? HAMI_VK_NO_MATCH : HAMI_VK_TRANSIENT;
        }
        HAMI_TRACE("physdev_index zero-uuid + %d GPUs -> transient", n);
        return HAMI_VK_TRANSIENT;
    }

    int cuda = hami_core_cuda_index_for_uuid(vk_uuid);
    HAMI_TRACE("physdev_index uuid -> cuda=%d", cuda);
    if (cuda >= 0) return cuda;
    /* -1: a GPU HAMi does not track or one hidden from CUDA in this
     * process, which HAMi-core keeps no limit for; -2: not initialized
     * yet, retry later. */
    return cuda == -1 ? HAMI_VK_NO_MATCH : HAMI_VK_TRANSIENT;
}

int hami_vk_physdev_index(VkPhysicalDevice p) {
    int idx;
    pthread_mutex_lock(&g_cache_lock);
    int hit = cache_find(p, &idx);
    pthread_mutex_unlock(&g_cache_lock);
    if (hit) return idx;

    idx = resolve(p);
    HAMI_TRACE("physdev_index physDev=%p -> %d", (void *)p, idx);
    if (idx == HAMI_VK_TRANSIENT) return HAMI_VK_TRANSIENT;

    pthread_mutex_lock(&g_cache_lock);
    int cached;
    if (cache_find(p, &cached)) {
        /* Another thread resolved it first; keep one entry. */
        idx = cached;
    } else if (g_cache_fill < HAMI_VK_UUID_CACHE_SIZE) {
        g_cache[g_cache_fill].handle = p;
        g_cache[g_cache_fill].index = idx;
        g_cache_fill++;
    }
    pthread_mutex_unlock(&g_cache_lock);
    return idx;
}
