// ftmnn.cpp: optimized C ABI wrapper around MNN (Vulkan GPU / ARM82 FP16 CPU) for Python ctypes.
// Pre-allocates reusable host staging tensors to eliminate per-frame heap allocations.
#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct FtMnnHandle {
  std::unique_ptr<MNN::Interpreter> interp;
  MNN::Session *sess = nullptr;
  MNN::Tensor *inTensor = nullptr;
  std::unique_ptr<MNN::Tensor> hostIn;
  std::vector<MNN::Tensor *> outTensors;
  std::vector<std::unique_ptr<MNN::Tensor>> hostOuts;
  int backendUsed = 0;
};

extern "C" {

void *ftmnn_open(const char *path, int use_vulkan, int threads, int *out_backend) {
  if (!path) return nullptr;
  auto *h = new FtMnnHandle();
  h->interp.reset(MNN::Interpreter::createFromFile(path));
  if (!h->interp) {
    delete h;
    return nullptr;
  }

  MNN::ScheduleConfig cfg;
  cfg.type = use_vulkan ? MNN_FORWARD_VULKAN : MNN_FORWARD_CPU;
  // For Vulkan sessions, 1 host thread avoids competing with display/left-eye CPU cores.
  cfg.numThread = use_vulkan ? 1 : (threads > 0 ? threads : 4);
  MNN::BackendConfig bcfg;
  bcfg.precision = MNN::BackendConfig::Precision_Low;  // FP16 on Vulkan & ARM8.2
  bcfg.power = MNN::BackendConfig::Power_High;
  bcfg.memory = MNN::BackendConfig::Memory_Low;
  cfg.backendConfig = &bcfg;

  h->sess = h->interp->createSession(cfg);
  if (!h->sess && use_vulkan) {
    cfg.type = MNN_FORWARD_CPU;
    cfg.numThread = threads > 0 ? threads : 4;
    h->sess = h->interp->createSession(cfg);
  }
  if (!h->sess) {
    delete h;
    return nullptr;
  }

  h->backendUsed = (cfg.type == MNN_FORWARD_VULKAN) ? 7 : 0;
  if (out_backend) *out_backend = h->backendUsed;
  h->inTensor = h->interp->getSessionInput(h->sess, nullptr);
  h->hostIn.reset(new MNN::Tensor(h->inTensor, MNN::Tensor::CAFFE));
  const auto &outs = h->interp->getSessionOutputAll(h->sess);
  for (const auto &kv : outs) {
    h->outTensors.push_back(kv.second);
    h->hostOuts.emplace_back(new MNN::Tensor(kv.second, MNN::Tensor::CAFFE));
  }
  return h;
}

int ftmnn_input_shape(void *handle, int *dims, int max_dims) {
  auto *h = static_cast<FtMnnHandle *>(handle);
  if (!h || !h->inTensor) return 0;
  auto s = h->inTensor->shape();
  int n = (int)s.size();
  if (n > max_dims) n = max_dims;
  for (int i = 0; i < n; i++) dims[i] = s[i];
  return n;
}

int ftmnn_output_shape(void *handle, int idx, int *dims, int max_dims) {
  auto *h = static_cast<FtMnnHandle *>(handle);
  if (!h || idx < 0 || idx >= (int)h->outTensors.size()) return 0;
  auto s = h->outTensors[idx]->shape();
  int n = (int)s.size();
  if (n > max_dims) n = max_dims;
  for (int i = 0; i < n; i++) dims[i] = s[i];
  return n;
}

int ftmnn_run_1(void *handle, const float *in_data, int in_elems, float *out_data, int out_elems) {
  auto *h = static_cast<FtMnnHandle *>(handle);
  if (!h || !h->hostIn || h->outTensors.empty()) return -1;
  if (h->hostIn->elementSize() != in_elems || h->hostOuts[0]->elementSize() != out_elems) return -2;

  std::memcpy(h->hostIn->host<float>(), in_data, (size_t)in_elems * sizeof(float));
  h->inTensor->copyFromHostTensor(h->hostIn.get());
  if (h->interp->runSession(h->sess) != MNN::NO_ERROR) return -3;

  h->outTensors[0]->copyToHostTensor(h->hostOuts[0].get());
  std::memcpy(out_data, h->hostOuts[0]->host<float>(), (size_t)out_elems * sizeof(float));
  return 0;
}

int ftmnn_run_2(void *handle, const float *in_data, int in_elems, float *out0, int out0_elems, float *out1,
                int out1_elems) {
  auto *h = static_cast<FtMnnHandle *>(handle);
  if (!h || !h->hostIn || h->outTensors.size() < 2) return -1;
  if (h->hostIn->elementSize() != in_elems || h->hostOuts[0]->elementSize() != out0_elems ||
      h->hostOuts[1]->elementSize() != out1_elems)
    return -2;

  std::memcpy(h->hostIn->host<float>(), in_data, (size_t)in_elems * sizeof(float));
  h->inTensor->copyFromHostTensor(h->hostIn.get());
  if (h->interp->runSession(h->sess) != MNN::NO_ERROR) return -3;

  h->outTensors[0]->copyToHostTensor(h->hostOuts[0].get());
  h->outTensors[1]->copyToHostTensor(h->hostOuts[1].get());
  std::memcpy(out0, h->hostOuts[0]->host<float>(), (size_t)out0_elems * sizeof(float));
  std::memcpy(out1, h->hostOuts[1]->host<float>(), (size_t)out1_elems * sizeof(float));
  return 0;
}

void ftmnn_close(void *handle) {
  auto *h = static_cast<FtMnnHandle *>(handle);
  if (!h) return;
  h->hostIn.reset();
  h->hostOuts.clear();
  if (h->interp && h->sess) h->interp->releaseSession(h->sess);
  delete h;
}

}  // extern "C"
