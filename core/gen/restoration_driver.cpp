// SPDX-License-Identifier: Apache-2.0
#include "restoration_driver.h"

#include "device/device.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <new>

namespace rad::gen {
namespace {

constexpr int64_t channels = 3;

int64_t tile_bytes(const RadRestorationDecl& d) {
    return channels * d.tile_side * d.tile_side * sizeof(uint16_t);
}

bool supported_factor(int factor) {
    return factor == 1 || factor == 2 || factor == 4;
}

} // namespace

RestorationDriver::~RestorationDriver() {
    if (staged_) {
        rad_dev_set(device_);
        rad_dev_free(staged_, RAD_MEM_DEVICE);
    }
    if (input_) rad_dev_free(input_, RAD_MEM_HOST_PINNED);
    if (output_) rad_dev_free(output_, RAD_MEM_HOST_PINNED);
}

int64_t RestorationDriver::device_bytes(const Program& prog) {
    return tile_bytes(prog.restoration) + 2 * sizeof(int32_t);
}

int RestorationDriver::init(const Program& prog, int device, RadStream stream) {
    decl_ = prog.restoration;
    device_ = device;
    stream_ = stream;
    bytes_ = tile_bytes(decl_);
    const auto bytes = device_bytes(prog);
    input_ = static_cast<uint16_t*>(rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED));
    output_ = static_cast<uint16_t*>(rad_dev_alloc(bytes_, RAD_MEM_HOST_PINNED));
    const int status = rad_dev_set(device_);
    if (status < 0) return status;
    staged_ = static_cast<uint16_t*>(rad_dev_alloc(bytes, RAD_MEM_DEVICE));
    if (!input_ || !output_ || !staged_) return RAD_E_NOMEM;

    const int side = decl_.tile_side;
    geometry_[1] = geometry_[2] = side;
    const int32_t rows = (side / decl_.latent_scale) * (side / decl_.latent_scale);
    auto* cu_host = reinterpret_cast<int32_t*>(input_ + bytes_ / sizeof(uint16_t));
    cu_host[0] = 0;
    cu_host[1] = rows;
    const auto* cu_device = reinterpret_cast<int32_t*>(staged_ + bytes_ / sizeof(uint16_t));
    tile_.n_px = 1;
    tile_.px = staged_;
    tile_.px_h = geometry_;
    tile_.px_cu = cu_device;
    tile_.img_cu = cu_device;
    tile_.dec_width = tile_.dec_height = side;
    batch_.gen_b = &tile_;
    batch_.n_tok = rows;
    batch_.n_seq = 1;
    batch_.cu_seqlens = cu_device;
    batch_.n_plugin_words = 1;
    return RAD_OK;
}

int RestorationDriver::submit(RestorationRequest request, std::string* why) {
    if (!request.ticket || !supported_factor(request.factor) ||
        request.width <= 0 || request.height <= 0 ||
        int64_t(request.width) * request.height > restoration_max_pixels / (request.factor * request.factor) ||
        request.pixels.size() != size_t(channels * request.width * request.height)) {
        *why = "invalid restoration geometry, factor or RGB source";
        return RAD_E_INVAL;
    }
    std::lock_guard lock(mutex_);
    if (closed_ || request_) {
        *why = closed_ ? "the restoration engine stopped" : "the restoration engine is busy";
        return RAD_E_STATE;
    }
    request_.emplace(std::move(request));
    return RAD_OK;
}

int64_t RestorationDriver::queued() const {
    std::lock_guard lock(mutex_);
    return !closed_ && request_ && !tiles_;
}

int64_t RestorationDriver::running() const {
    std::lock_guard lock(mutex_);
    return !closed_ && tiles_ != nullptr;
}

void RestorationDriver::finish(int status, const char* why) {
    request_->ticket->finish(status, why);
    tiles_.reset();
    request_.reset();
    tile_index_ = 0;
    pass_ = RAD_GEN_PASS_COND;
    readbacks_.clear();
}

void RestorationDriver::shutdown(const char* why, int status) {
    std::lock_guard lock(mutex_);
    closed_ = true;
    if (request_) request_->ticket->finish(status, why ? why : "the restoration engine stopped");
}

const RadBatch* RestorationDriver::next(int step) {
    std::lock_guard lock(mutex_);
    if (closed_ || !request_) return nullptr;
    if (request_->ticket->cancel.load()) {
        finish(RAD_E_CANCELLED, "the restoration was cancelled");
        return nullptr;
    }
    try {
        if (!tiles_) {
            tiles_ = std::make_unique<RestorationTiles>(
                request_->width, request_->height, request_->factor, decl_.tile_side);
            request_->ticket->started.store(true);
        }
        if (pass_ == RAD_GEN_PASS_COND) {
            const auto pixels = tiles_->prepare(request_->pixels, tile_index_);
            std::transform(pixels.begin(), pixels.end(), input_,
                           [](float v) { return rad_f32_to_bf16(2 * v - 1); });
            fatal_ = rad_memcpy_async(staged_, input_, bytes_ + 2 * sizeof(int32_t), stream_);
            if (fatal_ < 0) return nullptr;
        }
        if (pass_ == RAD_GEN_PASS_DECODE)
            readbacks_.push_back({decl_.output, bytes_, output_});
        batch_.step = step;
        batch_.gen = pass_;
        batch_.plugin_words_h = &request_->factor;
        return &batch_;
    } catch (const std::bad_alloc&) {
        finish(RAD_E_NOMEM, "restoration tile workspace allocation failed");
        return nullptr;
    }
}

void RestorationDriver::publish() {
    const int width = tiles_->width();
    const int height = tiles_->height();
    const auto merged = std::move(*tiles_).finish();
    Image image;
    image.w = width;
    image.h = height;
    image.ch = channels;
    image.px.resize(merged.size());
    std::transform(merged.begin(), merged.end(), image.px.begin(), [](float v) {
        return static_cast<uint8_t>(std::nearbyint(255 * std::min(1.0f, std::max(0.0f, v))));
    });
    request_->ticket->push(std::move(image));
    finish(RAD_OK);
}

int RestorationDriver::done() {
    std::lock_guard lock(mutex_);
    if (closed_) return RAD_OK;
    if (request_->ticket->cancel.load()) {
        finish(RAD_E_CANCELLED, "the restoration was cancelled");
        return RAD_OK;
    }
    if (pass_ == RAD_GEN_PASS_COND) {
        pass_ = RAD_GEN_PASS_DENOISE;
    } else if (pass_ == RAD_GEN_PASS_DENOISE) {
        pass_ = RAD_GEN_PASS_DECODE;
    } else {
        try {
            std::vector<float> pixels(static_cast<size_t>(bytes_) / sizeof(uint16_t));
            std::transform(output_, output_ + pixels.size(), pixels.begin(), [](uint16_t v) {
                return std::clamp(rad_bf16_to_f32(v) * 0.5f + 0.5f, 0.0f, 1.0f);
            });
            tiles_->blend(pixels);
            ++tile_index_;
            request_->ticket->progress.store(static_cast<int>(100 * tile_index_ / tiles_->tile_count()));
            if (tile_index_ == tiles_->tile_count()) publish();
            else pass_ = RAD_GEN_PASS_COND;
        } catch (const std::bad_alloc&) {
            finish(RAD_E_NOMEM, "restoration output allocation failed");
        }
        readbacks_.clear();
    }
    return RAD_OK;
}

} // namespace rad::gen
