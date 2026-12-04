/*
 * Copyright 2019 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef VN_RENDERER_H
#define VN_RENDERER_H

#include "vn_common.h"

#include "vn_image.h"

struct vn_renderer_shmem {
   struct vn_refcount refcount;

   uint32_t res_id;
   size_t mmap_size; /* for internal use only (i.e., munmap) */
   void *mmap_ptr;

   struct list_head cache_head;
   int64_t cache_timestamp;
};

struct vn_renderer_bo {
   struct vn_refcount refcount;

   uint32_t res_id;
   /* for internal use only */
   size_t mmap_size;
   void *mmap_ptr;
   /* the size of the blob resource where the backend knows it, else 0 */
   VkDeviceSize blob_size;
};

/*
 * A sync consists of a uint64_t counter.  The counter can be updated by CPU
 * or by GPU.  It can also be waited on by CPU or by GPU until it reaches
 * certain values.
 *
 * This models after timeline VkSemaphore rather than timeline drm_syncobj.
 * The main difference is that drm_syncobj can have unsignaled value 0.
 */
struct vn_renderer_sync {
   union {
      /* for virtgpu backend */
      uint32_t syncobj_handle;
      /* for vtest backend */
      uint32_t sync_id;
   };
};

struct vn_renderer_info {
   struct {
      VkPhysicalDeviceDrmPropertiesEXT props;
   } drm;

   struct {
      uint16_t vendor_id;
      uint16_t device_id;

      bool has_bus_info;
      VkPhysicalDevicePCIBusInfoPropertiesEXT props;
   } pci;

   struct {
      bool has_luid;
      uint32_t node_mask;
      uint8_t luid[VK_LUID_SIZE];
   } id;

   bool has_dma_buf_import;
   bool has_external_sync;
   bool has_timeline_sync;
   bool has_implicit_fencing;
   bool has_guest_vram;
   bool needs_sw_wsi;
   bool needs_implicit_queue_sync;
   bool has_keyed_mutex;

   uint32_t max_timeline_count;

   /* hw capset */
   uint32_t wire_format_version;
   uint32_t vk_xml_version;
   uint32_t vk_ext_command_serialization_spec_version;
   uint32_t vk_mesa_venus_protocol_spec_version;

   /* combined mask for vk_extension_mask1, 2,..., N */
   uint32_t vk_extension_mask[32];
};

struct vn_renderer_submit_batch {
#ifdef VK_USE_PLATFORM_WIN32_KHR
   /* Primary BOs to fence implicitly */
   struct vn_renderer_bo *const *bos;
   uint32_t bo_count;
#endif

   const void *cs_data;
   size_t cs_size;

   /*
    * Submit cs to the timeline identified by ring_idx. A timeline is
    * typically associated with a physical VkQueue and bound to the ring_idx
    * during VkQueue creation. After execution completes on the VkQueue, the
    * timeline sync point is signaled.
    *
    * ring_idx 0 is reserved for the context-specific CPU timeline. sync
    * points on the CPU timeline are signaled immediately after command
    * processing by the renderer.
    */
   uint32_t ring_idx;

   /* syncs to update when the timeline is signaled */
   struct vn_renderer_sync *const *syncs;
   const uint64_t *sync_values;
   uint32_t sync_count;
};

struct vn_renderer_wait {
   bool wait_any;
   uint64_t timeout;

   struct vn_renderer_sync *const *syncs;
   const uint64_t *sync_values;
   uint32_t sync_count;
};

struct vn_renderer_ops {
   void (*destroy)(struct vn_renderer *renderer,
                   const VkAllocationCallbacks *alloc);

   VkResult (*submit)(struct vn_renderer *renderer,
                      const struct vn_renderer_submit_batch *batch);
#ifdef VK_USE_PLATFORM_WIN32_KHR
   /*
    * Same as vn_renderer_ops::submit, but vn_renderer_submit_batch::syncs
    * are considered in-syncobjs, that is, they are waited in guest before
    * submitting the command to host, instead of being signalled when the
    * command completes (out-syncobjs). This is required to make host honor
    * external (non-vk) guest syncobj signals.
    *
    * TODO: support more shared semaphore handle types on Linux and Windows
    * TODO: bool no_explicit_ordering
    */
   VkResult (*submit_wait)(struct vn_renderer *renderer,
                           const struct vn_renderer_submit_batch *batch);
   /*
    * Returns VK_SUCCESS or VK_ERROR_DEVICE_LOST
    */
   VkResult (*get_device_state)(struct vn_renderer *renderer);
#endif
   /*
    * On success, returns VK_SUCCESS or VK_TIMEOUT.  On failure, returns
    * VK_ERROR_DEVICE_LOST or out of device/host memory.
    */
   VkResult (*wait)(struct vn_renderer *renderer,
                    const struct vn_renderer_wait *wait);
};

struct vn_renderer_shmem_ops {
   struct vn_renderer_shmem *(*create)(struct vn_renderer *renderer,
                                       size_t size);
   void (*destroy)(struct vn_renderer *renderer,
                   struct vn_renderer_shmem *shmem);
};

struct vn_renderer_bo_ops {
   VkResult (*create_from_device_memory)(
      struct vn_renderer *renderer,
      struct vn_renderer_submit_batch *batch,
      VkDevice device,
      VkDeviceSize size,
      vn_object_id mem_id,
      VkMemoryPropertyFlags flags,
      VkExternalMemoryHandleTypeFlags external_handles,
      const VkMemoryAllocateInfo *alloc_info,
      struct vn_renderer_bo **out_bo);

#ifdef VK_USE_PLATFORM_WIN32_KHR
   VkResult (*create_from_handle)(
      struct vn_renderer *renderer,
      VkDeviceSize size,
      /* externally allocated handles might not have a valid id */
      vn_object_id mem_id,
      bool is_kmt,
      void *handle,
      VkMemoryPropertyFlags flags,
      const VkMemoryAllocateInfo *alloc_info,
      struct vn_renderer_bo **out_bo);

   VkResult (*acquire)(struct vn_renderer *renderer, struct vn_renderer_bo *bo,
                       uint64_t key, uint32_t timeout);

   VkResult (*release)(struct vn_renderer *renderer, struct vn_renderer_bo *bo,
                       uint64_t key);

   VkResult (*query_info)(
      struct vn_renderer *renderer,
      struct vn_renderer_bo *bo,
      VkImageDrmFormatModifierExplicitCreateInfoEXT *out_mod,
      VkSubresourceLayout out_layouts[VN_MAX_PLANES]);
#else
   VkResult (*create_from_dma_buf)(struct vn_renderer *renderer,
                                   VkDeviceSize size,
                                   int fd,
                                   VkMemoryPropertyFlags flags,
                                   struct vn_renderer_bo **out_bo);
#endif

   bool (*destroy)(struct vn_renderer *renderer, struct vn_renderer_bo *bo);

#ifdef VK_USE_PLATFORM_WIN32_KHR
   void *(*export_handle)(struct vn_renderer *renderer,
                          struct vn_renderer_bo *bo,
                          bool is_kmt);
#else
   int (*export_dma_buf)(struct vn_renderer *renderer,
                         struct vn_renderer_bo *bo);
#endif

   int (*export_sync_file)(struct vn_renderer *renderer,
                           struct vn_renderer_bo *bo);

   /* map is not thread-safe */
   void *(*map)(struct vn_renderer *renderer,
                struct vn_renderer_bo *bo,
                void *placed_addr);

   void (*flush)(struct vn_renderer *renderer,
                 struct vn_renderer_bo *bo,
                 VkDeviceSize offset,
                 VkDeviceSize size);
   void (*invalidate)(struct vn_renderer *renderer,
                      struct vn_renderer_bo *bo,
                      VkDeviceSize offset,
                      VkDeviceSize size);
};

struct vn_renderer_sync_ops {
   VkResult (*create)(struct vn_renderer *renderer,
                      uint64_t initial_val,
                      struct vn_renderer_sync **out_sync);
#ifdef VK_USE_PLATFORM_WIN32_KHR
   VkResult (*create_from_handle)(struct vn_renderer *renderer,
                                  void *handle,
                                  VkExternalSemaphoreHandleTypeFlagBits type,
                                  struct vn_renderer_sync **out_sync);
#else
   VkResult (*create_from_syncobj)(struct vn_renderer *renderer,
                                   int fd,
                                   bool sync_file,
                                   struct vn_renderer_sync **out_sync);
#endif

   void (*destroy)(struct vn_renderer *renderer,
                   struct vn_renderer_sync *sync);

#ifdef VK_USE_PLATFORM_WIN32_KHR
   void *(*export_handle)(
      struct vn_renderer *renderer,
      struct vn_renderer_sync *sync,
      VkExternalSemaphoreHandleTypeFlagBits type,
      /* Valid when type = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT */
      uint64_t async_event_value);
#else
   int (*export_syncobj)(struct vn_renderer *renderer,
                         struct vn_renderer_sync *sync,
                         bool sync_file);
#endif

   /* reset the counter to zero */
   VkResult (*reset)(struct vn_renderer *renderer,
                     struct vn_renderer_sync *sync);

   /* read the current value from the counter */
   VkResult (*read)(struct vn_renderer *renderer,
                    struct vn_renderer_sync *sync,
                    uint64_t *val);

   /* write a new value (larger than the current one) to the counter */
   VkResult (*write)(struct vn_renderer *renderer,
                     struct vn_renderer_sync *sync,
                     uint64_t val);
};

struct vn_renderer {
   struct vn_renderer_info info;
   struct vn_renderer_ops ops;
   struct vn_renderer_shmem_ops shmem_ops;
   struct vn_renderer_bo_ops bo_ops;
   struct vn_renderer_sync_ops sync_ops;
};

#ifdef HAVE_LIBDRM
VkResult
vn_renderer_create_virtgpu(struct vn_instance *instance,
                           const VkAllocationCallbacks *alloc,
                           struct vn_renderer **renderer);
#endif

#ifdef VK_USE_PLATFORM_WIN32_KHR
VkResult
vn_renderer_create_virtgpu_win32(struct vn_instance *instance,
                                 const VkAllocationCallbacks *alloc,
                                 const VkInstanceCreateInfo *pInfo,
                                 struct vn_renderer **renderer);
#endif

VkResult
vn_renderer_create_vtest(struct vn_instance *instance,
                         const VkAllocationCallbacks *alloc,
                         struct vn_renderer **renderer);

static inline VkResult
vn_renderer_create(struct vn_instance *instance,
                   const VkAllocationCallbacks *alloc,
                   const VkInstanceCreateInfo *pCreateInfo,
                   struct vn_renderer **renderer)
{
#ifdef HAVE_LIBDRM
   VkResult result;
   if (VN_DEBUG(VTEST)) {
      result = vn_renderer_create_vtest(instance, alloc, renderer);
      if (result != VK_SUCCESS)
         result = vn_renderer_create_virtgpu(instance, alloc, renderer);
   } else {
      result = vn_renderer_create_virtgpu(instance, alloc, renderer);
      if (result != VK_SUCCESS)
         result = vn_renderer_create_vtest(instance, alloc, renderer);
   }

   return result;
#elif defined(VK_USE_PLATFORM_WIN32_KHR)
   return vn_renderer_create_virtgpu_win32(instance, alloc, pCreateInfo,
                                           renderer);
#else
   return vn_renderer_create_vtest(instance, alloc, renderer);
#endif
}

static inline void
vn_renderer_destroy(struct vn_renderer *renderer,
                    const VkAllocationCallbacks *alloc)
{
   renderer->ops.destroy(renderer, alloc);
}

static inline VkResult
vn_renderer_submit(struct vn_renderer *renderer,
                   const struct vn_renderer_submit_batch *submit)
{
   return renderer->ops.submit(renderer, submit);
}

#ifdef VK_USE_PLATFORM_WIN32_KHR
static inline VkResult
vn_renderer_submit_wait(struct vn_renderer *renderer,
                        const struct vn_renderer_submit_batch *submit)
{
   return renderer->ops.submit_wait(renderer, submit);
}

static inline VkResult
vn_renderer_get_device_state(struct vn_renderer *renderer)
{
   return renderer->ops.get_device_state(renderer);
}
#endif

static inline VkResult
vn_renderer_wait(struct vn_renderer *renderer,
                 const struct vn_renderer_wait *wait)
{
   return renderer->ops.wait(renderer, wait);
}

static inline struct vn_renderer_shmem *
vn_renderer_shmem_create(struct vn_renderer *renderer, size_t size)
{
   VN_TRACE_FUNC();
   struct vn_renderer_shmem *shmem =
      renderer->shmem_ops.create(renderer, size);
   if (shmem) {
      assert(vn_refcount_is_valid(&shmem->refcount));
      assert(shmem->res_id);
      assert(shmem->mmap_size >= size);
      assert(shmem->mmap_ptr);
   }

   return shmem;
}

static inline struct vn_renderer_shmem *
vn_renderer_shmem_ref(struct vn_renderer *renderer,
                      struct vn_renderer_shmem *shmem)
{
   vn_refcount_inc(&shmem->refcount);
   return shmem;
}

static inline void
vn_renderer_shmem_unref(struct vn_renderer *renderer,
                        struct vn_renderer_shmem *shmem)
{
   if (vn_refcount_dec(&shmem->refcount))
      renderer->shmem_ops.destroy(renderer, shmem);
}

static inline VkResult
vn_renderer_bo_create_from_device_memory(
   struct vn_renderer *renderer,
   struct vn_renderer_submit_batch *batch,
   VkDevice device,
   VkDeviceSize size,
   vn_object_id mem_id,
   VkMemoryPropertyFlags flags,
   VkExternalMemoryHandleTypeFlags external_handles,
   const VkMemoryAllocateInfo *alloc_info,
   struct vn_renderer_bo **out_bo)
{
   struct vn_renderer_bo *bo;
   VkResult result = renderer->bo_ops.create_from_device_memory(
      renderer, batch, device, size, mem_id, flags, external_handles,
      alloc_info, &bo);
   if (result != VK_SUCCESS)
      return result;

   assert(vn_refcount_is_valid(&bo->refcount));
   assert(bo->res_id);
   assert(!bo->mmap_size || bo->mmap_size >= size);

   *out_bo = bo;
   return VK_SUCCESS;
}

#ifdef VK_USE_PLATFORM_WIN32_KHR
static inline VkResult
vn_renderer_bo_create_from_handle(struct vn_renderer *renderer,
                                  VkDeviceSize size,
                                  vn_object_id mem_id,
                                  bool is_kmt,
                                  void *handle,
                                  VkMemoryPropertyFlags flags,
                                  const VkMemoryAllocateInfo *alloc_info,
                                  struct vn_renderer_bo **out_bo)
{
   struct vn_renderer_bo *bo;
   VkResult result = renderer->bo_ops.create_from_handle(
      renderer, size, mem_id, is_kmt, handle, flags, alloc_info, &bo);
   if (result != VK_SUCCESS)
      return result;

   assert(vn_refcount_is_valid(&bo->refcount));
   assert(bo->res_id);
   assert(!bo->mmap_size || bo->mmap_size >= size);

   *out_bo = bo;
   return VK_SUCCESS;
}

static inline VkResult
vn_renderer_bo_acquire(struct vn_renderer *renderer, struct vn_renderer_bo *bo,
                       uint64_t key, uint32_t timeout)
{
   return renderer->bo_ops.acquire(renderer, bo, key, timeout);
}

static inline VkResult
vn_renderer_bo_release(struct vn_renderer *renderer, struct vn_renderer_bo *bo,
                       uint64_t key)
{
   return renderer->bo_ops.release(renderer, bo, key);
}

static inline VkResult
vn_renderer_bo_query_info(
   struct vn_renderer *renderer,
   struct vn_renderer_bo *bo,
   VkImageDrmFormatModifierExplicitCreateInfoEXT *out_mod,
   VkSubresourceLayout out_layouts[VN_MAX_PLANES])
{
   return renderer->bo_ops.query_info(renderer, bo, out_mod, out_layouts);
}
#else
static inline VkResult
vn_renderer_bo_create_from_dma_buf(struct vn_renderer *renderer,
                                   VkDeviceSize size,
                                   int fd,
                                   VkMemoryPropertyFlags flags,
                                   struct vn_renderer_bo **out_bo)
{
   struct vn_renderer_bo *bo;
   VkResult result =
      renderer->bo_ops.create_from_dma_buf(renderer, size, fd, flags, &bo);
   if (result != VK_SUCCESS)
      return result;

   assert(vn_refcount_is_valid(&bo->refcount));
   assert(bo->res_id);
   assert(!bo->mmap_size || bo->mmap_size >= size);

   *out_bo = bo;
   return VK_SUCCESS;
}
#endif

static inline struct vn_renderer_bo *
vn_renderer_bo_ref(struct vn_renderer *renderer, struct vn_renderer_bo *bo)
{
   vn_refcount_inc(&bo->refcount);
   return bo;
}

static inline bool
vn_renderer_bo_unref(struct vn_renderer *renderer, struct vn_renderer_bo *bo)
{
   if (vn_refcount_dec(&bo->refcount))
      return renderer->bo_ops.destroy(renderer, bo);
   return false;
}

#ifdef VK_USE_PLATFORM_WIN32_KHR
static inline void *
vn_renderer_bo_export_handle(struct vn_renderer *renderer,
                             struct vn_renderer_bo *bo,
                             bool is_kmt)
{
   return renderer->bo_ops.export_handle(renderer, bo, is_kmt);
}
#else
static inline int
vn_renderer_bo_export_dma_buf(struct vn_renderer *renderer,
                              struct vn_renderer_bo *bo)
{
   return renderer->bo_ops.export_dma_buf(renderer, bo);
}
#endif

static inline int
vn_renderer_bo_export_sync_file(struct vn_renderer *renderer,
                                struct vn_renderer_bo *bo)
{
   return renderer->bo_ops.export_sync_file(renderer, bo);
}

static inline void *
vn_renderer_bo_map(struct vn_renderer *renderer,
                   struct vn_renderer_bo *bo,
                   void *placed_addr)
{
   return renderer->bo_ops.map(renderer, bo, placed_addr);
}

static inline void
vn_renderer_bo_flush(struct vn_renderer *renderer,
                     struct vn_renderer_bo *bo,
                     VkDeviceSize offset,
                     VkDeviceSize end)
{
   renderer->bo_ops.flush(renderer, bo, offset, end);
}

static inline void
vn_renderer_bo_invalidate(struct vn_renderer *renderer,
                          struct vn_renderer_bo *bo,
                          VkDeviceSize offset,
                          VkDeviceSize size)
{
   renderer->bo_ops.invalidate(renderer, bo, offset, size);
}

static inline VkResult
vn_renderer_sync_create(struct vn_renderer *renderer,
                        uint64_t initial_val,
                        struct vn_renderer_sync **out_sync)
{
   return renderer->sync_ops.create(renderer, initial_val, out_sync);
}

#ifdef VK_USE_PLATFORM_WIN32_KHR
static inline VkResult
vn_renderer_sync_create_from_handle(struct vn_renderer *renderer,
                                    void *handle,
                                    VkExternalSemaphoreHandleTypeFlagBits type,
                                    struct vn_renderer_sync **out_sync)
{
   return renderer->sync_ops.create_from_handle(renderer, handle, type,
                                                out_sync);
}
#else
static inline VkResult
vn_renderer_sync_create_from_syncobj(struct vn_renderer *renderer,
                                     int fd,
                                     bool sync_file,
                                     struct vn_renderer_sync **out_sync)
{
   return renderer->sync_ops.create_from_syncobj(renderer, fd, sync_file,
                                                 out_sync);
}
#endif

static inline void
vn_renderer_sync_destroy(struct vn_renderer *renderer,
                         struct vn_renderer_sync *sync)
{
   renderer->sync_ops.destroy(renderer, sync);
}

#ifdef VK_USE_PLATFORM_WIN32_KHR
static inline void *
vn_renderer_sync_export_handle(struct vn_renderer *renderer,
                               struct vn_renderer_sync *sync,
                               VkExternalSemaphoreHandleTypeFlagBits type,
                               uint64_t async_event_value)
{
   return renderer->sync_ops.export_handle(renderer, sync, type,
                                           async_event_value);
}
#else
static inline int
vn_renderer_sync_export_syncobj(struct vn_renderer *renderer,
                                struct vn_renderer_sync *sync,
                                bool sync_file)
{
   return renderer->sync_ops.export_syncobj(renderer, sync, sync_file);
}
#endif

static inline VkResult
vn_renderer_sync_reset(struct vn_renderer *renderer,
                       struct vn_renderer_sync *sync)
{
   return renderer->sync_ops.reset(renderer, sync);
}

static inline VkResult
vn_renderer_sync_read(struct vn_renderer *renderer,
                      struct vn_renderer_sync *sync,
                      uint64_t *val)
{
   return renderer->sync_ops.read(renderer, sync, val);
}

static inline VkResult
vn_renderer_sync_write(struct vn_renderer *renderer,
                       struct vn_renderer_sync *sync,
                       uint64_t val)
{
   return renderer->sync_ops.write(renderer, sync, val);
}

#endif /* VN_RENDERER_H */
