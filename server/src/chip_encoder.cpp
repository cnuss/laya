// A C interface to one compiled model on the Hailo chip, with float buffers.
#include <hailo/hailort.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>

#include <sys/mman.h>
#include <unistd.h>

using namespace hailort;

namespace {

constexpr auto RUN_TIMEOUT = std::chrono::seconds(10);

// HailoRT requires page-aligned buffers whose size is a whole number of pages.
struct PageBuffer {
    void *address = MAP_FAILED;
    size_t mapped_size = 0;
    size_t frame_size = 0;

    explicit PageBuffer(size_t size) : frame_size(size) {
        const size_t page_size = sysconf(_SC_PAGESIZE);
        mapped_size = (size + page_size - 1) / page_size * page_size;
        address = mmap(nullptr, mapped_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    }
    ~PageBuffer() {
        if (address != MAP_FAILED) munmap(address, mapped_size);
    }
    PageBuffer(const PageBuffer &) = delete;
};

}  // namespace

struct ChipEncoder {
    std::unique_ptr<VDevice> device;
    std::shared_ptr<InferModel> model;
    ConfiguredInferModel configured_model;
    ConfiguredInferModel::Bindings bindings;
    std::map<std::string, std::unique_ptr<PageBuffer>> inputs;
    std::unique_ptr<PageBuffer> output;
};

namespace {

hailo_status open_encoder(ChipEncoder &encoder, const uint8_t *hef, size_t hef_size) {
    auto device = VDevice::create();
    if (!device) return device.status();
    encoder.device = device.release();
    auto model = encoder.device->create_infer_model(MemoryView::create_const(hef, hef_size));
    if (!model) return model.status();
    encoder.model = model.release();
    for (const auto &name : encoder.model->get_input_names()) {
        encoder.model->input(name)->set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
    }
    auto output = encoder.model->output();
    if (!output) return output.status();
    output->set_format_type(HAILO_FORMAT_TYPE_FLOAT32);

    auto configured_model = encoder.model->configure();
    if (!configured_model) return configured_model.status();
    encoder.configured_model = configured_model.release();
    auto bindings = encoder.configured_model.create_bindings();
    if (!bindings) return bindings.status();
    encoder.bindings = bindings.release();

    for (const auto &name : encoder.model->get_input_names()) {
        auto buffer = std::make_unique<PageBuffer>(encoder.model->input(name)->get_frame_size());
        if (buffer->address == MAP_FAILED) return HAILO_OUT_OF_HOST_MEMORY;
        const auto status = encoder.bindings.input(name)->set_buffer(MemoryView(buffer->address, buffer->frame_size));
        if (status != HAILO_SUCCESS) return status;
        encoder.inputs[name] = std::move(buffer);
    }
    encoder.output = std::make_unique<PageBuffer>(output->get_frame_size());
    if (encoder.output->address == MAP_FAILED) return HAILO_OUT_OF_HOST_MEMORY;
    return encoder.bindings.output()->set_buffer(MemoryView(encoder.output->address, encoder.output->frame_size));
}

}  // namespace

extern "C" {

void chip_encoder_close(ChipEncoder *encoder) { delete encoder; }

// Returns null and writes the HailoRT status to `status` on failure.
ChipEncoder *chip_encoder_open(const uint8_t *hef, size_t hef_size, int *status) {
    auto encoder = std::make_unique<ChipEncoder>();
    *status = open_encoder(*encoder, hef, hef_size);
    return *status == HAILO_SUCCESS ? encoder.release() : nullptr;
}

// Returns null if the model has no input of this name. `length` is in floats.
float *chip_encoder_input(ChipEncoder *encoder, const char *name, size_t *length) {
    const auto found = encoder->inputs.find(name);
    if (found == encoder->inputs.end()) return nullptr;
    *length = found->second->frame_size / sizeof(float);
    return static_cast<float *>(found->second->address);
}

const float *chip_encoder_output(ChipEncoder *encoder, size_t *length) {
    *length = encoder->output->frame_size / sizeof(float);
    return static_cast<const float *>(encoder->output->address);
}

int chip_encoder_run(ChipEncoder *encoder) {
    return encoder->configured_model.run(encoder->bindings, RUN_TIMEOUT);
}

const char *hailo_status_text(int status) { return hailo_get_status_message(static_cast<hailo_status>(status)); }

}
