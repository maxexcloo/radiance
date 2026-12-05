// SPDX-License-Identifier: Apache-2.0
#include "restoration_driver.h"

#include "device/device.h"
#include "mm/imaging.h"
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

int64_t RestorationDriver::device_bytes(const Program& prog, EncodeGeometry geometry) {
    const int64_t still = tile_bytes(prog.restoration) + 2 * sizeof(int32_t);
    const int64_t frames = rad_meta_geti(&prog.meta, "restoration.clip_frames", 0);
    if (frames == 0) return still;
    const int side = prog.restoration.tile_side;
    const int64_t shape[] = {frames, side, side, channels};
    std::array<int32_t, 25> dims{};
    if (!geometry || frames < 1 || frames > INT32_MAX ||
        geometry(RAD_GEN_PASS_VENCODE, shape, dims.data(), dims.size()) != dims.size() ||
        dims[23] < frames || int64_t(dims[23]) * side * side > INT32_MAX) return RAD_E_SHAPE;
    return std::max<int64_t>(still, int64_t(dims[23]) * side * side * channels * sizeof(float)
                                    + 4 * sizeof(uint32_t) + sizeof(dims));
}

int RestorationDriver::init(const Program& prog, int device, RadStream stream, EncodeGeometry geometry) {
    decl_ = prog.restoration;
    device_ = device;
    stream_ = stream;
    bytes_ = tile_bytes(decl_);
    const auto bytes = device_bytes(prog, geometry);
    if (bytes < 0) return bytes;
    max_frames_ = rad_meta_geti(&prog.meta, "restoration.clip_frames", 0);
    if (max_frames_) {
        clip_geometry_ = geometry;
        clip_capacity_ = bytes - 4 * sizeof(uint32_t) - sizeof(clip_dims_);
        const auto* name = rad_meta_gets(&prog.meta, "restoration.clip_output", "");
        for (size_t i = 1; i < prog.buffers.size(); ++i) {
            const auto& b = prog.buffers[i];
            if (b.name == name && b.decl.rank == 2 && b.decl.dtype == RAD_U8 &&
                b.decl.domain == RAD_DOMAIN_DEVICE && b.decl.shape[1] == channels &&
                b.decl.shape[0] >= int64_t(max_frames_) * decl_.tile_side * decl_.tile_side) {
                clip_output_ = i;
                break;
            }
        }
        if (!clip_output_) return RAD_E_SHAPE;
    }
    input_ = static_cast<uint16_t*>(rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED));
    output_ = static_cast<uint16_t*>(rad_dev_alloc(bytes_, RAD_MEM_HOST_PINNED));
    const int status = rad_dev_set(device_);
    if (status < 0) return status;
    staged_ = static_cast<uint16_t*>(rad_dev_alloc(bytes, RAD_MEM_DEVICE));
    if (!input_ || !output_ || !staged_) return RAD_E_NOMEM;

    const int side = decl_.tile_side;
    geometry_[1] = geometry_[2] = side;
    const int32_t rows = (side / decl_.latent_scale) * (side / decl_.latent_scale);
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
    if (closed_ || request_ || clip_) {
        *why = closed_ ? "the restoration engine stopped" : "the restoration engine is busy";
        return RAD_E_STATE;
    }
    request_.emplace(std::move(request));
    set_pending(true);
    return RAD_OK;
}

int RestorationDriver::submit(ClipRestorationRequest request, std::string* why) {
    if (!clip_output_) {
        *why = "this restoration model does not accept fresh clips";
        return RAD_E_UNSUPPORTED;
    }
    if (!request.ticket || request.frames.empty() || request.frames.size() > size_t(max_frames_) ||
        !supported_factor(request.factor) || !std::isfinite(request.fps) || request.fps <= 0) {
        *why = "invalid restoration frame count, frame rate, factor or ticket";
        return RAD_E_INVAL;
    }
    const auto& first = request.frames.front();
    const int side = decl_.tile_side / request.factor;
    if (first.w < 1 || first.h < 1 || first.w > side || first.h > side ||
        !std::all_of(request.frames.begin(), request.frames.end(), [&](const mm::Frame& f) {
            return f.w == first.w && f.h == first.h && f.rgb.size() == size_t(channels * f.w * f.h);
        })) {
        *why = "all restoration frames must have the same supported RGB geometry";
        return RAD_E_SHAPE;
    }
    const int width = first.w * request.factor, height = first.h * request.factor;
    const int count = static_cast<int>(request.frames.size());
    const int64_t shape[] = {count, height, width, channels};
    decltype(clip_dims_) dims{};
    if (clip_geometry_(RAD_GEN_PASS_VENCODE, shape, dims.data(), dims.size()) != dims.size() ||
        width % decl_.latent_scale || height % decl_.latent_scale || dims[0] != count ||
        dims[1] <= 0 || dims[2] <= 0 || dims[3] < 0 || dims[23] < count || dims[24] <= 0 ||
        int64_t(dims[23]) * width * height * channels * sizeof(float) > uint64_t(clip_capacity_)) {
        *why = "scaled clip does not fit the encoder geometry";
        return RAD_E_SHAPE;
    }
    std::lock_guard lock(mutex_);
    if (closed_ || request_ || clip_) {
        *why = closed_ ? "the restoration engine stopped" : "the restoration engine is busy";
        return RAD_E_STATE;
    }
    clip_dims_ = dims;
    request.ticket->frames = count;
    request.ticket->width = width;
    request.ticket->height = height;
    request.ticket->steps = 1;
    request.ticket->fps = request.fps;
    video_ = {};
    video_.enc_kind = RAD_ENC_VIDEO;
    video_.enc_height = height;
    video_.enc_width = width;
    video_.enc_frames = dims[23];
    video_.geom.frames = video_.n_frames_out = count;
    video_.geom.lat_h = dims[1];
    video_.geom.lat_w = dims[2];
    video_.geom.n_text = dims[3];
    video_.geom.lat_frames = dims[24];
    video_.n_steps = video_.n_chunks = 1;
    clip_batch_ = {};
    clip_batch_.n_seq = 1;
    clip_batch_.phase = RAD_PHASE_PREFILL;
    clip_batch_.vgen_b = &video_;
    clip_.emplace(std::move(request));
    set_pending(true);
    pass_ = RAD_GEN_PASS_VENCODE;
    return RAD_OK;
}

const RadBatch* RestorationDriver::next_clip(int step) {
    const int w = video_.enc_width, h = video_.enc_height;
    const int64_t plane = int64_t(w) * h * channels;
    if (pass_ == RAD_GEN_PASS_VENCODE) {
        auto* pixels = reinterpret_cast<float*>(input_);
        for (const auto& frame : clip_->frames) {
            mm::Frame resized;
            if (frame.w != w || frame.h != h) mm::resize_lanczos_rgb(frame, w, h, &resized);
            const auto& rgb = resized.rgb.empty() ? frame.rgb : resized.rgb;
            pixels = std::copy(rgb.begin(), rgb.end(), pixels);
        }
        for (int i = video_.geom.frames; i < video_.enc_frames; ++i)
            pixels = std::copy_n(pixels - plane, plane, pixels);
        const auto samples = plane * video_.enc_frames;
        auto* seed = reinterpret_cast<uint32_t*>(pixels);
        seed[0] = uint32_t(clip_->seed);
        seed[1] = uint32_t(clip_->seed >> 32);
        seed[2] = seed[0];
        seed[3] = seed[1] ^ 0x80000000u;
        // As in VideoDriver, host-side encoder ops also read this pinned table.
        auto* geom = reinterpret_cast<int32_t*>(seed + 4);
        std::copy(clip_dims_.begin(), clip_dims_.end(), geom);
        video_.enc_geom_d = geom;
        video_.enc_pixels = reinterpret_cast<float*>(staged_);
        video_.seed = reinterpret_cast<uint32_t*>(staged_) + samples;
        fatal_ = rad_memcpy_async(staged_, input_, samples * sizeof(float) + 4 * sizeof(uint32_t), stream_);
        if (fatal_ < 0) return nullptr;
    }
    clip_batch_.n_tok = 0;
    if (pass_ == RAD_GEN_PASS_VSTEP)
        clip_batch_.n_tok = int64_t(video_.geom.lat_frames) * (h / decl_.latent_scale) *
                            (w / decl_.latent_scale) + video_.geom.n_text;
    if (pass_ == RAD_GEN_PASS_VDECODE)
        readbacks_.push_back({clip_output_, plane * video_.n_frames_out, input_});
    clip_batch_.step = step;
    if (!clip_batch_.gen) set_pending(false);
    clip_batch_.gen = pass_;
    return &clip_batch_;
}

int RestorationDriver::done_clip() {
    if (clip_->ticket->cancel.load()) {
        finish(RAD_E_CANCELLED, "the restoration was cancelled");
    } else if (pass_ == RAD_GEN_PASS_VENCODE) {
        pass_ = RAD_GEN_PASS_VSTEP;
    } else if (pass_ == RAD_GEN_PASS_VSTEP) {
        pass_ = RAD_GEN_PASS_VDECODE;
    } else {
        try {
            VideoEvent frames;
            frames.kind = VideoEvent::FRAMES;
            frames.n = video_.n_frames_out;
            const auto* rgb = reinterpret_cast<const uint8_t*>(input_);
            frames.rgb.assign(rgb, rgb + readbacks_.front().bytes);
            clip_->ticket->push(std::move(frames));
            finish(RAD_OK);
        } catch (const std::bad_alloc&) {
            finish(RAD_E_NOMEM, "could not return restored frames");
        }
    }
    return RAD_OK;
}

void RestorationDriver::set_pending(bool pending) {
    if (pending_.exchange(pending) != pending && queue_changed_) queue_changed_();
}

int64_t RestorationDriver::running() const {
    std::lock_guard lock(mutex_);
    return !closed_ && (tiles_ || (clip_ && clip_batch_.gen));
}

void RestorationDriver::finish(int status, const char* why) {
    if (clip_) clip_->ticket->finish(status, why);
    else request_->ticket->finish(status, why);
    set_pending(false);
    clip_.reset();
    tiles_.reset();
    request_.reset();
    tile_index_ = 0;
    pass_ = RAD_GEN_PASS_COND;
    readbacks_.clear();
}

void RestorationDriver::shutdown(const char* why, int status) {
    std::lock_guard lock(mutex_);
    closed_ = true;
    set_pending(false);
    const auto* reason = why ? why : "the restoration engine stopped";
    if (request_) request_->ticket->finish(status, reason);
    if (clip_) clip_->ticket->finish(status, reason);
}

const RadBatch* RestorationDriver::next(int step) {
    std::lock_guard lock(mutex_);
    if (closed_ || (!clip_ && !request_)) return nullptr;
    if (clip_ ? clip_->ticket->cancel.load() : request_->ticket->cancel.load()) {
        finish(RAD_E_CANCELLED, "the restoration was cancelled");
        return nullptr;
    }
    try {
        if (clip_) return next_clip(step);
        if (!tiles_) {
            tiles_ = std::make_unique<RestorationTiles>(
                request_->width, request_->height, request_->factor, decl_.tile_side);
            set_pending(false);
            request_->ticket->started.store(true);
            if (request_->ticket->on_progress) request_->ticket->on_progress();
        }
        if (pass_ == RAD_GEN_PASS_COND) {
            const auto pixels = tiles_->prepare(request_->pixels, tile_index_);
            std::transform(pixels.begin(), pixels.end(), input_,
                           [](float v) { return rad_f32_to_bf16(2 * v - 1); });
            auto* cu = reinterpret_cast<int32_t*>(input_ + bytes_ / sizeof(uint16_t));
            cu[0] = 0;
            cu[1] = batch_.n_tok;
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
        finish(RAD_E_NOMEM, "restoration workspace allocation failed");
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
    if (clip_) return done_clip();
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
            if (request_->ticket->on_progress) request_->ticket->on_progress();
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
