// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gen.h"
#include "pass.h"
#include "restoration_tiles.h"
#include "video.h"

#include <functional>
#include <optional>

namespace rad::gen {

inline constexpr int64_t restoration_max_pixels = 16 * 1024 * 1024;

struct RestorationTicket : Ticket {
    std::atomic<bool> started{false};
    std::atomic<int> progress{0};
    std::function<void()> on_progress;
};

struct RestorationRequest {
    int width = 0, height = 0, factor = 1;
    std::vector<uint8_t> pixels;
    std::shared_ptr<RestorationTicket> ticket;
};

struct ClipRestorationRequest {
    std::vector<mm::Frame> frames;
    int factor = 1;
    uint64_t seed = 0;
    double fps = 0;
    std::shared_ptr<VideoTicket> ticket;
};

class RestorationDriver final : public IPassDriver {
public:
    explicit RestorationDriver(std::function<void()> queue_changed = {})
        : queue_changed_(std::move(queue_changed)) {}
    ~RestorationDriver() override;
    using EncodeGeometry = decltype(&rad_arch_encode_geom);
    static int64_t device_bytes(const Program&, EncodeGeometry = nullptr);
    int init(const Program&, int device, RadStream, EncodeGeometry = nullptr);

    int submit(RestorationRequest, std::string* why);
    int clip_frames() const { return max_frames_; }
    const RadRestorationDecl& geometry() const { return decl_; }
    int submit(ClipRestorationRequest, std::string* why);
    void shutdown(const char* why, int status) override;
    const RadBatch* next(int step) override;
    const RadBatch* batch_for(int) const override { return clip_ ? &clip_batch_ : &batch_; }
    const std::vector<Readback>& readbacks() const override { return readbacks_; }
    int done() override;
    int64_t queued() const override { return pending_.load(); }
    int64_t running() const override;

private:
    void set_pending(bool pending);
    std::atomic<bool> pending_{false};
    const std::function<void()> queue_changed_;

    void finish(int status, const char* why = "");
    void publish();
    const RadBatch* next_clip(int step);
    int done_clip();

    EncodeGeometry clip_geometry_ = nullptr;
    int max_frames_ = 0;
    int64_t clip_capacity_ = 0;
    rad_buf clip_output_ = RAD_NULL_HANDLE;
    std::optional<ClipRestorationRequest> clip_;
    std::array<int32_t, 25> clip_dims_{};
    RadVideoGenBatch video_{};
    RadBatch clip_batch_{};

    int device_ = 0;
    RadStream stream_ = nullptr;
    int64_t bytes_ = 0;
    uint16_t* input_ = nullptr;
    uint16_t* output_ = nullptr;
    uint16_t* staged_ = nullptr;

    int geometry_[3]{};
    RadGenBatch tile_{};
    RadBatch batch_{};
    std::vector<Readback> readbacks_;

    RadRestorationDecl decl_{};
    mutable std::mutex mutex_;
    std::optional<RestorationRequest> request_;
    std::unique_ptr<RestorationTiles> tiles_;
    size_t tile_index_ = 0;
    int pass_ = RAD_GEN_PASS_COND;
    bool closed_ = false;
};

} // namespace rad::gen
