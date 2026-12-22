// ftoverlay: SteamVR background overlay for Frame Tint v2.
//
//   ./ftoverlay <panel width m> <distance m> <opacity 0..1> [poses] [stamped] [sbs] [gaze]
//
// Stdin protocols (little-endian):
//   - "FTV1", w, h, w*h*4 RGBA bytes
//   - "FTV2", w, h, pinned, 12 floats (3x4 head pose), w*h*4 RGBA bytes
//   - "FTS1", w, h, pinned, 12 floats, uint32 slot (RGBA pixels in FT_SHM)
//   - "FTL1", w, h, pinned, 12 floats, uint32 slot, ab_w, ab_h, shift_flags, float vivid, float pad
//     (compact Lab-in-SHM composed directly on GPU via the Vulkan compute shader)
//   - "FTR1", like FTL1 without the two floats, then uint32 cam_w, cam_h, map_w, map_h
//     (raw camera picture in SHM: straightening and contrast also run on the GPU; layout in compose.comp)
//
// If no picture arrives for FT_STALL_MS (default 250) the panel hides itself until the next one: a frozen picture of
// the room in front of someone's eyes is worse than none.
//
// Stdout records (fixed 52-byte records when `poses` is passed):
//   - "FTC1" + uint32 caps (bit 0 = GPU Lab->RGB compose, bit 1 = FTR1); sent again if the GPU path fails later
//   - "FTP1" + 12 floats (head pose, ~100 Hz)
//   - "FTP2" + double CLOCK_MONOTONIC seconds, 6 floats (first two rows of the rotation), 3 floats (position):
//     sent instead of FTP1 when `stamped` is passed
//   - "FTE1" + 3 floats (valid, x/-z, y/-z gaze direction when `gaze` is passed)
//   - "FTA1" (frame handed to SteamVR)
//   - "FTT1" + float (1 = ON, 0 = OFF from dashboard or controller)
//   - "FTQ1" (Quit pressed in dashboard)
//   - "FTD1" + 6 floats (max_gap_ms, p95_gap_ms, avg_submit_ms, bad_poses, fps, avg_swap_ms) every 4 s
//
// Exit code 3 means "SteamVR or the user asked to stop"; anything else is a problem worth a restart.
//
// Overlay initialization & software canvas adapted from Passthrough PiP for Steam Frame (MIT, (c) 2026 Sippbox).
#include <dirent.h>
#include <fcntl.h>
#include <libgen.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <vulkan/vulkan.h>

#include "dash_ui.hpp"
#include "openvr.h"

#include "compose_spv.hpp"  // generated from compose.comp by scripts/build.sh

static constexpr int kExitAsked = 3;

static bool read_all(void *dst, size_t n) { return fread(dst, 1, n, stdin) == n; }

struct ComposeParams {
  int32_t out_w, out_h, eye_w, eye_h, ab_w, ab_h, eye_shift, stereo;
  int32_t raw = 0, mirror = 0, cam_w = 0, cam_h = 0, map_w = 0, map_h = 0;
};

struct Gpu {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t family = 0;
  VkPhysicalDeviceMemoryProperties mem{};
  VkCommandPool pool = VK_NULL_HANDLE;
  VkCommandBuffer cmds[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkFence fences[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  bool fenceInFlight[2] = {false, false};
  VkBuffer staging[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkDeviceMemory stagingMem[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  void *mapped[2] = {nullptr, nullptr};
  VkImage images[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkDeviceMemory imageMem[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkImageView views[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  int w = 0, h = 0, next = 0;
  vr::VRVulkanTextureData_t tex{};

  // Optional Vulkan compute pipeline for FTL1 (Lab->sRGB + SBS)
  bool computeReady = false;
  VkShaderModule shader = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkDescriptorPool descPool = VK_NULL_HANDLE;
  VkDescriptorSet descSets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};

  static std::vector<std::string> Words(const std::string &s) {
    std::vector<std::string> out;
    std::istringstream in(s);
    std::string w;
    while (in >> w) out.push_back(w);
    return out;
  }

  uint32_t MemType(uint32_t bits, VkMemoryPropertyFlags props) const {
    for (uint32_t i = 0; i < mem.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & props) == props) return i;
    return UINT32_MAX;
  }

  const char *Init() {
    vr::IVRCompositor *comp = vr::VRCompositor();
    std::vector<std::string> want;
    if (comp) {
      uint32_t n = comp->GetVulkanInstanceExtensionsRequired(nullptr, 0);
      if (n) {
        std::string s(n, '\0');
        comp->GetVulkanInstanceExtensionsRequired(&s[0], n);
        want = Words(s.c_str());
      }
    }
    uint32_t an = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &an, nullptr);
    std::vector<VkExtensionProperties> avail(an);
    vkEnumerateInstanceExtensionProperties(nullptr, &an, avail.data());
    std::vector<const char *> on;
    for (const std::string &e : want)
      for (const VkExtensionProperties &a : avail)
        if (e == a.extensionName) on.push_back(a.extensionName);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "frametint";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = (uint32_t)on.size();
    ici.ppEnabledExtensionNames = on.data();
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return "vkCreateInstance failed";

    uint64_t hmd = 0;
    if (vr::VRSystem()) vr::VRSystem()->GetOutputDevice(&hmd, vr::TextureType_Vulkan, instance);
    physical = (VkPhysicalDevice)hmd;
    if (!physical) {
      uint32_t n = 1;
      if (vkEnumeratePhysicalDevices(instance, &n, &physical) < 0 || !n) return "no graphics device";
    }
    vkGetPhysicalDeviceMemoryProperties(physical, &mem);

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qn, qf.data());
    bool found = false;
    // Prefer a queue supporting both graphics and compute.
    for (uint32_t i = 0; i < qn && !found; i++)
      if ((qf[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))
        family = i, found = true;
    for (uint32_t i = 0; i < qn && !found; i++)
      if (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) family = i, found = true;
    if (!found) return "no graphics queue";

    std::vector<std::string> dwant;
    if (comp) {
      uint32_t n = comp->GetVulkanDeviceExtensionsRequired(physical, nullptr, 0);
      if (n) {
        std::string s(n, '\0');
        comp->GetVulkanDeviceExtensionsRequired(physical, &s[0], n);
        dwant = Words(s.c_str());
      }
    }
    uint32_t dn = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &dn, nullptr);
    std::vector<VkExtensionProperties> davail(dn);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &dn, davail.data());
    std::vector<const char *> don;
    for (const std::string &e : dwant)
      for (const VkExtensionProperties &a : davail)
        if (e == a.extensionName) don.push_back(a.extensionName);

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)don.size();
    dci.ppEnabledExtensionNames = don.data();
    if (vkCreateDevice(physical, &dci, nullptr, &device) != VK_SUCCESS) return "vkCreateDevice failed";
    vkGetDeviceQueue(device, family, 0, &queue);

    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = family;
    if (vkCreateCommandPool(device, &cp, nullptr, &pool) != VK_SUCCESS) return "command pool failed";
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = pool;
    ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ca.commandBufferCount = 2;
    if (vkAllocateCommandBuffers(device, &ca, cmds) != VK_SUCCESS) return "command buffers failed";
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    for (int i = 0; i < 2; i++)
      if (vkCreateFence(device, &fci, nullptr, &fences[i]) != VK_SUCCESS) return "fence failed";

    if (qf[family].queueFlags & VK_QUEUE_COMPUTE_BIT) InitCompute();
    return nullptr;
  }

  void InitCompute() {
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize = sizeof(kComposeSpv);
    sm.pCode = kComposeSpv;
    if (vkCreateShaderModule(device, &sm, nullptr, &shader) != VK_SUCCESS) return;

    VkDescriptorSetLayoutBinding b[2]{};
    b[0].binding = 0;
    b[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b[0].descriptorCount = 1;
    b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    b[1].binding = 1;
    b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    b[1].descriptorCount = 1;
    b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 2;
    dslci.pBindings = b;
    if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl) != VK_SUCCESS) return;

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(ComposeParams);
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(device, &plci, nullptr, &pipeLayout) != VK_SUCCESS) return;

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = shader;
    cpci.stage.pName = "main";
    cpci.layout = pipeLayout;
    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline) != VK_SUCCESS) return;

    VkDescriptorPoolSize ps[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 2;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = ps;
    if (vkCreateDescriptorPool(device, &dpci, nullptr, &descPool) != VK_SUCCESS) return;

    VkDescriptorSetLayout layouts[2] = {dsl, dsl};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = descPool;
    dsai.descriptorSetCount = 2;
    dsai.pSetLayouts = layouts;
    if (vkAllocateDescriptorSets(device, &dsai, descSets) != VK_SUCCESS) return;
    computeReady = true;
  }

  bool Size(int width, int height) {
    if (width == w && height == h) return true;
    if (w) return false;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = (VkDeviceSize)width * height * 4;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | (computeReady ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : 0);
    VkMemoryRequirements req;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};

    for (int i = 0; i < 2; i++) {
      if (vkCreateBuffer(device, &bci, nullptr, &staging[i]) != VK_SUCCESS) return false;
      vkGetBufferMemoryRequirements(device, staging[i], &req);
      mai.allocationSize = req.size;
      mai.memoryTypeIndex = MemType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(device, &mai, nullptr, &stagingMem[i]) != VK_SUCCESS) return false;
      vkBindBufferMemory(device, staging[i], stagingMem[i], 0);
      if (vkMapMemory(device, stagingMem[i], 0, bci.size, 0, &mapped[i]) != VK_SUCCESS) return false;

      VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      ici.imageType = VK_IMAGE_TYPE_2D;
      ici.format = VK_FORMAT_R8G8B8A8_UNORM;
      ici.extent = {(uint32_t)width, (uint32_t)height, 1};
      ici.mipLevels = 1;
      ici.arrayLayers = 1;
      ici.samples = VK_SAMPLE_COUNT_1_BIT;
      ici.tiling = VK_IMAGE_TILING_OPTIMAL;
      ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  (computeReady ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
      ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      if (vkCreateImage(device, &ici, nullptr, &images[i]) != VK_SUCCESS) return false;
      vkGetImageMemoryRequirements(device, images[i], &req);
      mai.allocationSize = req.size;
      mai.memoryTypeIndex = MemType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(device, &mai, nullptr, &imageMem[i]) != VK_SUCCESS) return false;
      vkBindImageMemory(device, images[i], imageMem[i], 0);

      if (computeReady) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = images[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(device, &ivci, nullptr, &views[i]) != VK_SUCCESS) {
          computeReady = false;
        } else {
          VkDescriptorBufferInfo dbi{staging[i], 0, bci.size};
          VkDescriptorImageInfo dii{VK_NULL_HANDLE, views[i], VK_IMAGE_LAYOUT_GENERAL};
          VkWriteDescriptorSet writes[2]{};
          writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          writes[0].dstSet = descSets[i];
          writes[0].dstBinding = 0;
          writes[0].descriptorCount = 1;
          writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          writes[0].pBufferInfo = &dbi;
          writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          writes[1].dstSet = descSets[i];
          writes[1].dstBinding = 1;
          writes[1].descriptorCount = 1;
          writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
          writes[1].pImageInfo = &dii;
          vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
        }
      }
    }
    w = width;
    h = height;
    return true;
  }

  void Barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkAccessFlags sa, VkAccessFlags da,
               VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = from;
    b.newLayout = to;
    b.srcAccessMask = sa;
    b.dstAccessMask = da;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &b);
  }

  void FillTex(VkImage img, int width, int height, vr::Texture_t *out) {
    tex.m_nImage = (uint64_t)img;
    tex.m_pDevice = device;
    tex.m_pPhysicalDevice = physical;
    tex.m_pInstance = instance;
    tex.m_pQueue = queue;
    tex.m_nQueueFamilyIndex = family;
    tex.m_nWidth = (uint32_t)width;
    tex.m_nHeight = (uint32_t)height;
    tex.m_nFormat = VK_FORMAT_R8G8B8A8_UNORM;
    tex.m_nSampleCount = 1;
    out->handle = &tex;
    out->eType = vr::TextureType_Vulkan;
    out->eColorSpace = vr::ColorSpace_Gamma;
  }

  bool AcquireSlot(int idx) {
    if (fenceInFlight[idx]) {
      if (vkWaitForFences(device, 1, &fences[idx], VK_TRUE, 1000000000ull) != VK_SUCCESS) return false;
      fenceInFlight[idx] = false;
    }
    vkResetFences(device, 1, &fences[idx]);
    return true;
  }

  bool Upload(const uint8_t *rgba, int width, int height, vr::Texture_t *out) {
    if (!Size(width, height)) return false;
    int idx = next;
    next ^= 1;
    if (!AcquireSlot(idx)) return false;
    memcpy(mapped[idx], rgba, (size_t)width * height * 4);
    VkImage img = images[idx];
    VkCommandBuffer cb = cmds[idx];
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(cb, 0);
    vkBeginCommandBuffer(cb, &bi);
    Barrier(cb, img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {(uint32_t)width, (uint32_t)height, 1};
    vkCmdCopyBufferToImage(cb, staging[idx], img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    Barrier(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkEndCommandBuffer(cb);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    if (vkQueueSubmit(queue, 1, &si, fences[idx]) != VK_SUCCESS) return false;
    fenceInFlight[idx] = true;
    FillTex(img, width, height, out);
    return true;
  }

  bool ComposeLab(const uint8_t *labData, size_t labBytes, const ComposeParams &pc, vr::Texture_t *out) {
    if (!computeReady || !Size(pc.out_w, pc.out_h)) return false;
    if (labBytes > (size_t)pc.out_w * pc.out_h * 4) return false;
    int idx = next;
    next ^= 1;
    if (!AcquireSlot(idx)) return false;
    memcpy(mapped[idx], labData, labBytes);
    VkImage img = images[idx];
    VkCommandBuffer cb = cmds[idx];

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(cb, 0);
    vkBeginCommandBuffer(cb, &bi);
    Barrier(cb, img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &descSets[idx], 0, nullptr);
    vkCmdPushConstants(cb, pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ComposeParams), &pc);
    vkCmdDispatch(cb, (uint32_t)(pc.out_w + 15) / 16, (uint32_t)(pc.out_h + 15) / 16, 1);
    Barrier(cb, img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkEndCommandBuffer(cb);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    if (vkQueueSubmit(queue, 1, &si, fences[idx]) != VK_SUCCESS) return false;
    fenceInFlight[idx] = true;
    FillTex(img, pc.out_w, pc.out_h, out);
    return true;
  }
};

static std::atomic<bool> g_run{true};
static std::atomic<bool> g_on{true};
static std::atomic<bool> g_dirty{true};
static std::atomic<uint32_t> g_bad_poses{0};
static std::atomic<int64_t> g_last_picture_ms{0};
static bool g_notes = false;
static std::mutex g_vis_mu;
static bool g_shown = false;  // guarded by g_vis_mu

static double NowS() {  // the clock V4L2 stamps camera frames with
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static int64_t NowMs() { return (int64_t)(NowS() * 1000.0); }

static void SendCaps(uint32_t caps) {
  if (!g_notes) return;
  char rec[52] = {0};
  memcpy(rec, "FTC1", 4);
  memcpy(rec + 4, &caps, 4);
  (void)!write(1, rec, sizeof rec);
}

struct GazeReader {
  float p00[2], p02[2], p11[2], p12[2];
  vr::HmdMatrix34_t eyeToHead[2];
  GazeReader() {
    for (int e = 0; e < 2; e++) {
      const vr::HmdMatrix44_t P = vr::VRSystem()->GetProjectionMatrix((vr::EVREye)e, 0.1f, 100.f);
      p00[e] = P.m[0][0];
      p02[e] = P.m[0][2];
      p11[e] = P.m[1][1];
      p12[e] = P.m[1][2];
      eyeToHead[e] = vr::VRSystem()->GetEyeToHeadTransform((vr::EVREye)e);
    }
  }
  bool Read(float *tx, float *ty) const {
    vr::HmdVector2_t ndc[2];
    if (!vr::VRSystem()->GetEyeTrackedFoveationCenter(&ndc[0], &ndc[1])) return false;
    float s[3] = {0, 0, 0};
    for (int e = 0; e < 2; e++) {
      const float v[3] = {(ndc[e].v[0] + p02[e]) / p00[e], (ndc[e].v[1] + p12[e]) / p11[e], -1.f};
      float h[3];
      for (int r = 0; r < 3; r++)
        h[r] = eyeToHead[e].m[r][0] * v[0] + eyeToHead[e].m[r][1] * v[1] + eyeToHead[e].m[r][2] * v[2];
      const float n = sqrtf(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
      for (int r = 0; r < 3; r++) s[r] += h[r] / n;
    }
    if (s[2] > -0.1f) return false;
    *tx = s[0] / -s[2];
    *ty = s[1] / -s[2];
    return true;
  }
};

static void PoseLoop(bool gaze, bool stamped) {
  GazeReader *gr = gaze ? new GazeReader() : nullptr;
  if (gr) fprintf(stderr, "overlay: sending eye gaze\n");
  while (g_run) {
    if (!g_on) {  // switched off: nobody needs poses
      usleep(50000);
      continue;
    }
    vr::TrackedDevicePose_t p{};
    const double when = NowS();
    vr::VRSystem()->GetDeviceToAbsoluteTrackingPose(vr::TrackingUniverseStanding, 0, &p, 1);
    if (p.bPoseIsValid) {
      char rec[52] = {0};
      const auto &m = p.mDeviceToAbsoluteTracking.m;
      if (stamped) {
        const float f[9] = {m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[0][3], m[1][3], m[2][3]};
        memcpy(rec, "FTP2", 4);
        memcpy(rec + 4, &when, 8);
        memcpy(rec + 12, f, sizeof f);
      } else {
        memcpy(rec, "FTP1", 4);
        memcpy(rec + 4, &m[0][0], 48);
      }
      if (write(1, rec, sizeof rec) != (ssize_t)sizeof rec) break;
    } else {
      g_bad_poses.fetch_add(1, std::memory_order_relaxed);
    }
    if (gr) {
      char rec[52] = {0};
      float g[3] = {0, 0, 0};
      g[0] = gr->Read(&g[1], &g[2]) ? 1.f : 0.f;
      memcpy(rec, "FTE1", 4);
      memcpy(rec + 4, g, sizeof g);
      if (write(1, rec, sizeof rec) != (ssize_t)sizeof rec) break;
    }
    usleep(10000);
  }
  delete gr;
}

static void SetOn(vr::VROverlayHandle_t h, bool on, const char *how) {
  {
    std::lock_guard<std::mutex> lk(g_vis_mu);
    g_on = on;
    g_dirty = true;
    if (!on) {
      vr::VROverlay()->HideOverlay(h);
      g_shown = false;
    }  // switching on shows nothing yet: the main loop shows the panel with the first fresh picture
  }
  fprintf(stderr, "overlay: Frame Tint switched %s from %s\n", on ? "ON" : "OFF", how);
  if (g_notes) {
    char rec[52] = {0};
    memcpy(rec, "FTT1", 4);
    float f = on ? 1.f : 0.f;
    memcpy(rec + 4, &f, 4);
    (void)!write(1, rec, sizeof rec);
  }
}

// Hides the panel when pictures stop arriving, and leaves when SteamVR asks. It has a thread of its own because the
// main loop cannot do either while it waits for the next picture.
static void WatchLoop(vr::VROverlayHandle_t h, int stallMs) {
  while (g_run) {
    vr::VREvent_t ev;
    while (vr::VRSystem()->PollNextEvent(&ev, sizeof ev))
      if (ev.eventType == vr::VREvent_Quit) {
        fprintf(stderr, "overlay: SteamVR requested exit\n");
        vr::VROverlay()->HideOverlay(h);
        _exit(kExitAsked);
      }
    {
      std::lock_guard<std::mutex> lk(g_vis_mu);
      if (g_shown && NowMs() - g_last_picture_ms > stallMs) {
        vr::VROverlay()->HideOverlay(h);
        g_shown = false;
        fprintf(stderr, "overlay: no new picture for %d ms, panel hidden until the next one\n", stallMs);
      }
    }
    usleep(20000);
  }
}

static void SendTune(uint32_t action, float value) {
  if (!g_notes) return;
  char rec[52] = {0};
  memcpy(rec, "FTU1", 4);
  memcpy(rec + 4, &action, 4);
  memcpy(rec + 8, &value, 4);
  (void)!write(1, rec, sizeof rec);
}

static void DashLoop(vr::VROverlayHandle_t view, std::string dir, bool gaze) {
  const std::string fontDir = dir + "/fonts";
  vr::IVROverlay *ov = vr::VROverlay();
  vr::VROverlayHandle_t dash = vr::k_ulOverlayHandleInvalid, thumb = vr::k_ulOverlayHandleInvalid;
  const char *key = getenv("FT_DASH_KEY") ? getenv("FT_DASH_KEY") : "frametint.dashboard.v2";
  vr::EVROverlayError oe = ov->CreateDashboardOverlay(key, "Frame Tint", &dash, &thumb);
  if (oe != vr::VROverlayError_None) {
    fprintf(stderr, "overlay: no dashboard panel (%s)\n", ov->GetOverlayErrorNameFromEnum(oe));
    return;
  }
  ov->SetOverlayWidthInMeters(dash, 2.3f);
  ov->SetOverlayInputMethod(dash, vr::VROverlayInputMethod_Mouse);
  vr::HmdVector2_t scale = {{(float)dashui::W, (float)dashui::H}};
  ov->SetOverlayMouseScale(dash, &scale);

  framepip::Canvas canvas(dashui::W, dashui::H), icon(128, 128);
  std::string err;
  canvas.LoadFonts(fontDir, &err);
  dashui::DrawThumb(icon);
  vr::EVROverlayError te = ov->SetOverlayFromFile(thumb, (dir + "/icon.png").c_str());
  if (te != vr::VROverlayError_None) ov->SetOverlayRaw(thumb, (void *)icon.Pixels(), 128, 128, 4);
  fprintf(stderr, "overlay: dashboard panel ready\n");

  dashui::State st;
  if (getenv("FT_VIVID")) st.vivid = (float)atof(getenv("FT_VIVID"));
  if (getenv("FT_BALANCE")) st.balance = (float)atof(getenv("FT_BALANCE"));
  if (getenv("FT_STEADY")) st.steady = (float)atof(getenv("FT_STEADY"));
  if (getenv("FT_SOLID")) st.solid = strcmp(getenv("FT_SOLID"), "0") != 0;
  st.remoteReady = st.remote = getenv("FT_REMOTE") && getenv("FT_REMOTE")[0] != '\0';
  st.foveaReady = st.fovea = gaze;
  if (getenv("FT_WEB_URL")) st.webUrl = getenv("FT_WEB_URL");
  int64_t msgUntil = 0;

  // Scan <ROOT>/models in the same sorted order as pipeline.py so the dashboard shows the active model name.
  std::vector<std::string> models;
  {
    std::string mdir = dir + "/../models";
    if (DIR *md = opendir(mdir.c_str())) {
      while (dirent *de = readdir(md)) {
        std::string fn = de->d_name;
        if (fn.size() < 5) continue;
        bool okExt = (fn.size() >= 5 && fn.compare(fn.size() - 5, 5, ".onnx") == 0) ||
                     (fn.size() >= 4 && fn.compare(fn.size() - 4, 4, ".mnn") == 0);
        if (!okExt) continue;
        std::string low = fn;
        for (char &ch : low) ch = (char)tolower((unsigned char)ch);
        if (low.find("fastsam") != std::string::npos || low.find("edgesam") != std::string::npos) continue;
        models.push_back(fn);
      }
      closedir(md);
      std::sort(models.begin(), models.end());
    }
  }
  int modelIdx = 0;
  std::string initModel = getenv("FT_MODEL") ? getenv("FT_MODEL") : "ddcolor-fast2-8bit-256.onnx";
  for (int i = 0; i < (int)models.size(); i++)
    if (models[i] == initModel) { modelIdx = i; break; }
  st.modelName = !models.empty() ? models[modelIdx] : initModel;

  auto clampf = [](float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); };

  while (g_run) {
    vr::VREvent_t ev;
    while (ov->PollNextOverlayEvent(dash, &ev, sizeof ev)) {
      if (ev.eventType != vr::VREvent_MouseButtonDown) continue;
      float mx = ev.data.mouse.x;
      float my = dashui::H - ev.data.mouse.y;

      if (dashui::kToggleOn.Hit(mx, my)) {
        SetOn(view, !g_on.load(), "dashboard");
      } else if (dashui::kQuit.Hit(mx, my)) {
        fprintf(stderr, "overlay: Quit pressed in dashboard\n");
        vr::VROverlay()->HideOverlay(view);
        if (g_notes) {
          char rec[52] = {0};
          memcpy(rec, "FTQ1", 4);
          (void)!write(1, rec, sizeof rec);
        }
        _exit(kExitAsked);
      } else if (dashui::kVividDec.Hit(mx, my)) {
        st.vivid = clampf(st.vivid - 0.2f, 0.5f, 3.5f);
        SendTune(1, st.vivid);
        g_dirty = true;
      } else if (dashui::kVividInc.Hit(mx, my)) {
        st.vivid = clampf(st.vivid + 0.2f, 0.5f, 3.5f);
        SendTune(1, st.vivid);
        g_dirty = true;
      } else if (dashui::kBalDec.Hit(mx, my)) {
        st.balance = clampf(st.balance - 0.1f, 0.0f, 1.0f);
        SendTune(2, st.balance);
        g_dirty = true;
      } else if (dashui::kBalInc.Hit(mx, my)) {
        st.balance = clampf(st.balance + 0.1f, 0.0f, 1.0f);
        SendTune(2, st.balance);
        g_dirty = true;
      } else if (dashui::kSteadyDec.Hit(mx, my)) {
        st.steady = clampf(st.steady - 0.1f, 0.05f, 1.0f);
        SendTune(3, st.steady);
        g_dirty = true;
      } else if (dashui::kSteadyInc.Hit(mx, my)) {
        st.steady = clampf(st.steady + 0.1f, 0.05f, 1.0f);
        SendTune(3, st.steady);
        g_dirty = true;
      } else if (dashui::kRemoteBtn.Hit(mx, my)) {
        if (st.remoteReady) {
          st.remote = !st.remote;
          SendTune(4, st.remote ? 1.f : 0.f);
          st.statusMsg = st.remote ? "Switched to PC GPU offload" : "Switched to headset model";
        } else {
          st.statusMsg = "No PC set up: add FT_REMOTE to frametint.conf";
        }
        g_dirty = true;
      } else if (dashui::kFoveaBtn.Hit(mx, my)) {
        if (st.foveaReady) {
          st.fovea = !st.fovea;
          SendTune(5, st.fovea ? 1.f : 0.f);
        } else {
          st.statusMsg = "Eye tracking is off: set FT_FOVEA=1 and restart";
        }
        g_dirty = true;
      } else if (dashui::kSolidBtn.Hit(mx, my)) {
        st.solid = !st.solid;
        SendTune(6, st.solid ? 1.f : 0.f);
        g_dirty = true;
      } else if (dashui::kPreNat.Hit(mx, my)) {
        st.vivid = 1.8f; st.balance = 0.75f; st.steady = 0.25f;
        SendTune(7, 0.f);
        st.statusMsg = "Preset: Natural";
        g_dirty = true;
      } else if (dashui::kPreVivid.Hit(mx, my)) {
        st.vivid = 2.5f; st.balance = 0.65f; st.steady = 0.40f;
        SendTune(7, 1.f);
        st.statusMsg = "Preset: Vivid & Snappy";
        g_dirty = true;
      } else if (dashui::kPreZero.Hit(mx, my)) {
        st.vivid = 1.6f; st.balance = 0.90f; st.steady = 0.20f;
        SendTune(7, 2.f);
        st.statusMsg = "Preset: Zero Sepia";
        g_dirty = true;
      } else if (dashui::kModelPrev.Hit(mx, my)) {
        if (!models.empty()) {
          modelIdx = (modelIdx - 1 + (int)models.size()) % (int)models.size();
          st.modelName = models[modelIdx];
        }
        SendTune(8, -1.f);
        st.statusMsg = "Loading " + st.modelName + "...";
        g_dirty = true;
      } else if (dashui::kModelNext.Hit(mx, my)) {
        if (!models.empty()) {
          modelIdx = (modelIdx + 1) % (int)models.size();
          st.modelName = models[modelIdx];
        }
        SendTune(8, 1.f);
        st.statusMsg = "Loading " + st.modelName + "...";
        g_dirty = true;
      } else if (dashui::kSaveBtn.Hit(mx, my)) {
        SendTune(9, 1.f);
        st.statusMsg = "Saving to frametint.conf";
        g_dirty = true;
      }
    }
    if (!st.statusMsg.empty()) {  // messages make way for the web address after 4 s
      if (!msgUntil) msgUntil = NowMs() + 4000;
      else if (g_dirty) msgUntil = NowMs() + 4000;
      else if (NowMs() > msgUntil) st.statusMsg.clear(), msgUntil = 0, g_dirty = true;
    }
    if (g_dirty.exchange(false)) {
      st.on = g_on.load();
      dashui::Draw(canvas, st);
      ov->SetOverlayRaw(dash, (void *)canvas.Pixels(), dashui::W, dashui::H, 4);
    }
    usleep(20000);
  }
  ov->DestroyOverlay(dash);
}

static void InputLoop(vr::VROverlayHandle_t h, std::string manifest) {
  vr::IVRInput *in = vr::VRInput();
  if (!in) return;
  vr::VRActionSetHandle_t set = vr::k_ulInvalidActionSetHandle;
  vr::VRActionHandle_t act = vr::k_ulInvalidActionHandle;
  vr::EVRInputError e = in->SetActionManifestPath(manifest.c_str());
  if (e == vr::VRInputError_None) e = in->GetActionSetHandle("/actions/frametint", &set);
  if (e == vr::VRInputError_None) e = in->GetActionHandle("/actions/frametint/in/toggle", &act);
  if (e != vr::VRInputError_None) {
    fprintf(stderr, "overlay: toggle button unavailable (SteamVR Input error %d)\n", (int)e);
    return;
  }
  fprintf(stderr, "overlay: toggle button ready (double-tap View on left controller)\n");
  bool down = false;
  while (g_run) {
    vr::VRActiveActionSet_t a{};
    a.ulActionSet = set;
    in->UpdateActionState(&a, sizeof a, 1);
    vr::InputDigitalActionData_t d{};
    const bool now = in->GetDigitalActionData(act, &d, sizeof d, vr::k_ulInvalidInputValueHandle) == vr::VRInputError_None &&
                     d.bActive && d.bState;
    if (now && !down) SetOn(h, !g_on.load(), "controller");
    down = now;
    usleep(16000);
  }
}

// Tracks frame-delivery evenness and SteamVR handover latency over 4-second windows (for stutter diagnosis).
struct DeliveryDiag {
  using Clock = std::chrono::steady_clock;
  Clock::time_point winStart = Clock::now();
  Clock::time_point lastFrame{};
  bool hasLast = false;
  std::vector<float> gapsMs;
  double sumSubmitMs = 0.0, sumSwapMs = 0.0;
  int count = 0;

  void Record(double submitMs, double swapMs, bool sendNote) {
    auto now = Clock::now();
    if (hasLast) {
      float gap = std::chrono::duration<float, std::milli>(now - lastFrame).count();
      gapsMs.push_back(gap);
    }
    lastFrame = now;
    hasLast = true;
    sumSubmitMs += submitMs;
    sumSwapMs += swapMs;
    count++;

    double elapsed = std::chrono::duration<double>(now - winStart).count();
    if (elapsed >= 4.0 && count > 0) {
      float maxGap = 0.f, p95Gap = 0.f;
      if (!gapsMs.empty()) {
        std::sort(gapsMs.begin(), gapsMs.end());
        maxGap = gapsMs.back();
        p95Gap = gapsMs[(size_t)(gapsMs.size() * 0.95) < gapsMs.size() ? (size_t)(gapsMs.size() * 0.95) : gapsMs.size() - 1];
      }
      float avgSubmit = (float)(sumSubmitMs / count);
      float fps = (float)(count / elapsed);
      uint32_t bad = g_bad_poses.exchange(0, std::memory_order_relaxed);
      float avgSwap = (float)(sumSwapMs / count);
      fprintf(stderr, "overlay diag: %.1f fps | gap p95 %.1f ms, max %.1f ms | submit %.2f ms, swap %.2f ms | bad_poses %u\n",
              fps, p95Gap, maxGap, avgSubmit, avgSwap, bad);
      if (sendNote) {
        char rec[52] = {0};
        memcpy(rec, "FTD1", 4);
        float vals[6] = {maxGap, p95Gap, avgSubmit, (float)bad, fps, avgSwap};
        memcpy(rec + 4, vals, sizeof vals);
        (void)!write(1, rec, sizeof rec);
      }
      gapsMs.clear();
      sumSubmitMs = sumSwapMs = 0.0;
      count = 0;
      winStart = now;
    }
  }
};

int main(int argc, char **argv) {
  const float width = argc > 1 ? (float)atof(argv[1]) : 2.3f;
  const float dist = argc > 2 ? (float)atof(argv[2]) : 1.5f;
  const float alpha = argc > 3 ? (float)atof(argv[3]) : 1.0f;

  vr::EVRInitError e = vr::VRInitError_None;
  for (int tries = 0; tries < 15; tries++) {
    vr::VR_Init(&e, vr::VRApplication_Background);
    if (e == vr::VRInitError_None) break;
    sleep(2);
  }
  if (e != vr::VRInitError_None) {
    fprintf(stderr, "PROBLEM (overlay): could not join SteamVR: %s\n", vr::VR_GetVRInitErrorAsEnglishDescription(e));
    return 1;
  }
  vr::IVROverlay *ov = vr::VROverlay();
  vr::VROverlayHandle_t h = vr::k_ulOverlayHandleInvalid;
  vr::EVROverlayError oe = ov ? ov->CreateOverlay("frametint.view", "Frame Tint view", &h) : vr::VROverlayError_RequestFailed;
  if (oe == vr::VROverlayError_KeyInUse && ov) oe = ov->FindOverlay("frametint.view", &h);
  if (oe != vr::VROverlayError_None) {
    fprintf(stderr, "PROBLEM (overlay): could not create panel: %s\n", ov ? ov->GetOverlayErrorNameFromEnum(oe) : "no overlay");
    vr::VR_Shutdown();
    return 1;
  }
  ov->SetOverlayWidthInMeters(h, width);
  vr::HmdMatrix34_t m = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, -dist}}};
  ov->SetOverlayTransformTrackedDeviceRelative(h, vr::k_unTrackedDeviceIndex_Hmd, &m);
  ov->SetOverlayAlpha(h, alpha);

  Gpu gpu;
  const char *gerr = gpu.Init();
  bool useGpu = (gerr == nullptr);
  fprintf(stderr, "overlay: panel ready (%.2f m wide, %.2f m away, opacity %.2f), %s, gpu_compose=%s\n", width, dist, alpha,
          useGpu ? "Vulkan texture path" : "FALLBACK SetOverlayRaw", gpu.computeReady ? "ON" : "OFF");
  if (gerr) fprintf(stderr, "overlay: Vulkan init said: %s\n", gerr);

  bool wantPoses = false, stamped = false, sbs = false, wantGaze = false;
  for (int i = 4; i < argc; i++) {
    if (!strcmp(argv[i], "poses")) wantPoses = true;
    if (!strcmp(argv[i], "stamped")) stamped = true;
    if (!strcmp(argv[i], "sbs")) sbs = true;
    if (!strcmp(argv[i], "gaze")) wantGaze = true;
  }
  if (sbs) {
    const float texel = getenv("FT_TEXEL") ? (float)atof(getenv("FT_TEXEL")) : 1.0f;
    ov->SetOverlayFlag(h, vr::VROverlayFlags_SideBySide_Parallel, true);
    if (texel > 0) ov->SetOverlayTexelAspect(h, texel);
  }

  g_notes = wantPoses;
  SendCaps(gpu.computeReady ? 3u : 0u);

  std::thread poseThread;
  if (wantPoses) poseThread = std::thread(PoseLoop, wantGaze, stamped);
  const int stallMs = getenv("FT_STALL_MS") ? std::max(50, atoi(getenv("FT_STALL_MS"))) : 250;
  std::thread watchThread(WatchLoop, h, stallMs);

  std::thread inputThread, dashThread;
  {
    char exe[4096];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
      exe[n] = 0;
      const std::string bin = dirname(exe);
      std::string dir = getenv("FT_SHARE") ? getenv("FT_SHARE") : bin + "/../share";
      char real[4096];
      if (realpath(dir.c_str(), real)) dir = real;
      std::string manifest = dir + "/input/actions.json";
      if (access(manifest.c_str(), R_OK) == 0) inputThread = std::thread(InputLoop, h, manifest);
      dashThread = std::thread(DashLoop, h, dir, wantGaze);
    }
  }

  const uint8_t *shm = nullptr;
  size_t shmSize = 0;
  if (getenv("FT_SHM")) {
    int fd = open(getenv("FT_SHM"), O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (fd >= 0 && fstat(fd, &st) == 0 && st.st_size > 0) {
      void *mp = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
      if (mp != MAP_FAILED) {
        shm = (const uint8_t *)mp;
        shmSize = (size_t)st.st_size;
      }
    }
    if (fd >= 0) close(fd);
    fprintf(stderr, shm ? "overlay: using shared memory\n" : "overlay: could not open shared memory\n");
  }

  std::vector<uint8_t> pixels;
  DeliveryDiag diag;
  long frames = 0;
  int lastErr = -1;

  for (;;) {
    char magic[4];
    uint32_t wh[2];
    if (!read_all(magic, 4) || !read_all(wh, 8)) break;
    const bool l1 = !memcmp(magic, "FTL1", 4);
    const bool r1 = !memcmp(magic, "FTR1", 4);
    const bool s1 = !memcmp(magic, "FTS1", 4);
    const bool v2 = l1 || r1 || s1 || !memcmp(magic, "FTV2", 4);

    uint32_t hasPose = 0, which = 0, abW = 0, abH = 0, shiftFlags = 0;
    uint32_t rawDims[4] = {0, 0, 0, 0};  // cam_w, cam_h, map_w, map_h
    float hp[12], extra[2] = {0, 0};
    if (v2 && (!read_all(&hasPose, 4) || !read_all(hp, 48))) break;
    if (s1 && !read_all(&which, 4)) break;
    if (l1 && (!read_all(&which, 4) || !read_all(&abW, 4) || !read_all(&abH, 4) || !read_all(&shiftFlags, 4) ||
               !read_all(extra, 8)))
      break;
    if (r1 && (!read_all(&which, 4) || !read_all(&abW, 4) || !read_all(&abH, 4) || !read_all(&shiftFlags, 4) ||
               !read_all(rawDims, 16)))
      break;

    if ((!v2 && memcmp(magic, "FTV1", 4)) || wh[0] == 0 || wh[1] == 0 || wh[0] > 4096 || wh[1] > 4096) {
      fprintf(stderr, "PROBLEM (overlay): unexpected picture header\n");
      break;
    }

    const size_t slotBytes = (size_t)wh[0] * wh[1] * 4;
    const uint8_t *px = nullptr;
    if (s1 || l1 || r1) {
      if (!shm || ((size_t)which + 1) * slotBytes > shmSize) {
        fprintf(stderr, "PROBLEM (overlay): shared slot %u out of range\n", which);
        break;
      }
      px = shm + (size_t)which * slotBytes;
    } else {
      pixels.resize(slotBytes);
      if (!read_all(pixels.data(), pixels.size())) break;
      px = pixels.data();
    }

    // Everything slow happens first: copying, fence waits and GPU submission.
    auto tSubmit0 = DeliveryDiag::Clock::now();
    vr::Texture_t tex{};
    bool ok = false;
    if ((l1 || r1) && useGpu && gpu.computeReady) {
      const bool sane = abW > 0 && abH > 0 && abW <= 4096 && abH <= 4096 &&
                        (!r1 || (rawDims[0] > 0 && rawDims[0] <= 4096 && rawDims[1] > 0 && rawDims[1] <= 4096 &&
                                 rawDims[2] > 1 && rawDims[2] <= 1024 && rawDims[3] > 1 && rawDims[3] <= 1024));
      ComposeParams pc{};
      pc.stereo = (int)((shiftFlags >> 16) & 1u);
      pc.mirror = (int)((shiftFlags >> 17) & 1u);
      pc.eye_shift = (int)(shiftFlags & 0xFFFFu);
      pc.out_w = (int)wh[0], pc.out_h = (int)wh[1];
      pc.eye_w = pc.stereo ? (int)wh[0] / 2 : (int)wh[0], pc.eye_h = (int)wh[1];
      pc.ab_w = (int)abW, pc.ab_h = (int)abH;
      pc.raw = r1;
      pc.cam_w = (int)rawDims[0], pc.cam_h = (int)rawDims[1], pc.map_w = (int)rawDims[2], pc.map_h = (int)rawDims[3];
      const auto pad4 = [](size_t n) { return (n + 3) & ~(size_t)3; };
      const size_t abBytes = (size_t)abW * abH * 2;
      const size_t eyeBytes = r1 ? pad4((size_t)rawDims[2] * rawDims[3] * 8 + 64 * 256 + (size_t)rawDims[0] * rawDims[1]) + pad4(abBytes)
                                 : (size_t)pc.eye_w * pc.eye_h + abBytes;
      ok = sane && gpu.ComposeLab(px, eyeBytes * (pc.stereo && !pc.mirror ? 2 : 1), pc, &tex);
      if (!ok) {  // tell the sender to go back to finished RGBA pictures
        fprintf(stderr, "overlay: GPU compose failed, asking for finished pictures instead\n");
        gpu.computeReady = false;
        SendCaps(0);
      }
    } else if (!l1 && !r1 && useGpu) {
      ok = gpu.Upload(px, (int)wh[0], (int)wh[1], &tex);
    }

    // Then picture and panel position change right after each other. SteamVR has no call that changes both at once, and
    // whatever it draws in between shows one picture at the other one's place: a jump of the whole view while turning.
    bool handed = true;
    if (ok) {
      oe = ov->SetOverlayTexture(h, &tex);
    } else if (!l1 && !r1) {
      if (useGpu) {
        fprintf(stderr, "overlay: Vulkan upload failed, switching to fallback\n");
        useGpu = false;
      }
      oe = ov->SetOverlayRaw(h, (void *)px, wh[0], wh[1], 4);
    } else {
      handed = false;
    }
    auto tSwap1 = DeliveryDiag::Clock::now();
    if (handed) {
      if (v2 && hasPose) {
        vr::HmdMatrix34_t a;
        for (int r = 0; r < 3; r++) {
          for (int c = 0; c < 3; c++) a.m[r][c] = hp[r * 4 + c];
          a.m[r][3] = hp[r * 4 + 3] - hp[r * 4 + 2] * dist;
        }
        ov->SetOverlayTransformAbsolute(h, vr::TrackingUniverseStanding, &a);
      } else {
        ov->SetOverlayTransformTrackedDeviceRelative(h, vr::k_unTrackedDeviceIndex_Hmd, &m);
      }
    }
    using Ms = std::chrono::duration<double, std::milli>;
    const double submitMs = Ms(tSwap1 - tSubmit0).count();                       // copy + GPU + SteamVR accepting it
    const double swapMs = Ms(DeliveryDiag::Clock::now() - tSwap1).count();  // new picture, old place

    if ((int)oe != lastErr) {
      fprintf(stderr, "overlay: frame %ld: SteamVR said %s\n", frames, ov->GetOverlayErrorNameFromEnum(oe));
      lastErr = (int)oe;
    }
    if (handed && oe == vr::VROverlayError_None) {
      std::lock_guard<std::mutex> lk(g_vis_mu);
      g_last_picture_ms = NowMs();
      if (g_on && (!g_shown || !ov->IsOverlayVisible(h))) {
        ov->ShowOverlay(h);
        g_shown = true;
      }
    }
    frames++;
    diag.Record(submitMs, swapMs, wantPoses);
    if (wantPoses) {
      char note[52] = {0};
      memcpy(note, "FTA1", 4);
      if (write(1, note, sizeof note) != (ssize_t)sizeof note) break;
    }
  }

  fprintf(stderr, "overlay: stopped after %ld frames\n", frames);
  g_run = false;
  watchThread.join();
  if (poseThread.joinable()) poseThread.join();
  if (inputThread.joinable()) inputThread.join();
  if (dashThread.joinable()) dashThread.join();
  ov->HideOverlay(h);
  ov->DestroyOverlay(h);
  vr::VR_Shutdown();
  return 0;
}
