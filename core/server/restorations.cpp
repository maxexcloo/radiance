// SPDX-License-Identifier: Apache-2.0
#include "server.h"

#include "front.h"
#include "media_req.h"
#include "gen/restoration_driver.h"
#include "mm/imaging.h"
#include "mm/mp4.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <ctime>
#include <new>
#include <random>
#include <system_error>

namespace rad::server {
namespace {

constexpr std::string_view prefix = "/v1/upscales/";

std::string field(const HttpRequest& request, const char* name) {
    const auto* part = request.part(name);
    return part ? part->data : "";
}

bool iso_video(std::string_view bytes) {
    return bytes.size() >= 12 && bytes.substr(4, 4) == "ftyp";
}

size_t fingerprint(const HttpRequest& request) {
    const auto* source = request.part("source");
    auto options = field(request, "scale") + ":" + field(request, "size");
    if (source && iso_video(source->data) && request.part("seed")) options += ":" + field(request, "seed");
    return std::hash<std::string_view>{}(source ? source->data : std::string_view{}) ^
           std::hash<std::string_view>{}(options);
}

std::string job_id(const std::string& model, const std::string& key) {
    if (!key.empty()) {
        const auto value = std::hash<std::string>{}(model + '\0' + key);
        return "upscale_key_" + std::to_string(value);
    }
    std::random_device random;
    std::string id = "upscale_";
    for (int i = 0; i < 32; ++i) id += "0123456789abcdef"[random() & 15];
    return id;
}

bool number(std::string_view text, int* out) {
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), *out);
    return error == std::errc{} && end == text.data() + text.size() && *out > 0;
}

bool size(std::string_view text, int* width, int* height) {
    const auto x = text.find('x');
    return x != std::string_view::npos && number(text.substr(0, x), width) &&
           number(text.substr(x + 1), height);
}

bool supported_image(std::string_view bytes) {
    return bytes.starts_with("\x89PNG\r\n\x1a\n") || bytes.starts_with("\xff\xd8\xff") ||
           (bytes.size() >= 12 && bytes.starts_with("RIFF") && bytes.substr(8, 4) == "WEBP");
}

HttpResponse status_error(const HttpRequest& request, int code, const char* type,
                          const std::string& message) {
    return HttpResponse::json_body(code, error_body(request.path, code, type, message));
}

/* Each subscriber reads the latest snapshot. The stream owns no ticket or media. */
struct RestorationUpdates {
    std::mutex mutex;
    std::condition_variable changed;
    uint64_t revision = 1;
    std::string terminal;

    void notify() {
        std::lock_guard lock(mutex);
        ++revision;
        changed.notify_all();
    }
};

} // namespace

struct Server::RestorationJob : std::enable_shared_from_this<RestorationJob> {
    std::string id, model, error;
    std::shared_ptr<gen::RestorationTicket> ticket;
    std::thread worker;
    std::shared_ptr<gen::VideoTicket> clip;
    std::shared_ptr<mm::AacTrack> audio;
    std::string content;
    int frames = 0, fps_num = 0, fps_den = 0;
    std::atomic<bool> clip_started{false};
    std::atomic<bool>& cancellation() const { return clip ? clip->cancel : ticket->cancel; }
    size_t fingerprint = 0;
    int width = 0, height = 0, scale = 1;
    int64_t created = 0, expires = 0;
    int result = RAD_OK;
    bool done = false;
    std::atomic<bool> deleted{false};
    std::shared_ptr<RestorationUpdates> updates = std::make_shared<RestorationUpdates>();

    void request_cancel() {
        if (!cancellation().exchange(true)) updates->notify();
    }

    HttpResponse stream() {
        HttpResponse response;
        init_sse_response(&response);
        if (done) {
            response.body = updates->terminal;
            return response;
        }
        response.next = [feed = updates, job = weak_from_this(), seen = uint64_t{0}]
                        (std::string& chunk) mutable {
            json status;
            {
                std::unique_lock lock(feed->mutex);
                if (!feed->changed.wait_for(lock, std::chrono::seconds(1),
                                            [&] { return seen != feed->revision; })) {
                    chunk = ": keep-alive\n\n";
                    return true;
                }
                seen = feed->revision;
                if (!feed->terminal.empty()) {
                    chunk = feed->terminal;
                    return false;
                }
                auto active = job.lock();
                if (!active) return false;
                status = restoration_json(*active);
            }
            chunk = sse_named_event("upscale.updated", status);
            return true;
        };
        return response;
    }
};

json Server::restoration_json(const RestorationJob& job) {
    const bool cancelled = job.cancellation().load();
    const bool started = job.clip ? job.clip_started.load() : job.ticket->started.load();
    json object = {
        {"id", job.id}, {"object", "upscale"}, {"model", job.model},
        {"created_at", job.created}, {"scale", job.scale}, {"width", job.width}, {"height", job.height},
        {"status", job.done ? (job.result == RAD_OK ? "completed" :
                              job.result == RAD_E_CANCELLED ? "cancelled" : "failed")
                            : (cancelled ? "cancelling" :
                               started ? "in_progress" : "queued")},
        {"progress", job.done && job.result == RAD_OK ? 100 : (job.clip ? 0 : std::min(99, job.ticket->progress.load()))},
    };
    if (job.clip) {
        object["frames"] = job.frames;
        object["fps_num"] = job.fps_num;
        object["fps_den"] = job.fps_den;
    }
    if (job.done) object["expires_at"] = job.expires;
    if (!job.error.empty()) object["error"] = job.error;
    return object;
}

HttpResponse Server::restoration_response(RestorationJob& job, const HttpRequest& request) {
    if (job.deleted.load() || (job.done && job.expires <= std::time(nullptr)))
        return status_error(request, 404, "not_found_error", "the upscale is unavailable");
    if (request.method == "POST" && request.path == "/v1/upscales") {
        if (fingerprint(request) != job.fingerprint)
            return status_error(request, 409, "idempotency_conflict", "the key belongs to another request");
        return HttpResponse::json_body(202, restoration_json(job).dump());
    }
    const auto resource = std::string(prefix) + job.id;
    if (request.method == "DELETE" && request.path == resource) {
        if (!job.done) {
            job.request_cancel();
            return HttpResponse::json_body(202, restoration_json(job).dump());
        }
        job.deleted.store(true);
        return HttpResponse::json_body(200, json{
            {"id", job.id}, {"object", "upscale"}, {"deleted", true}
        }.dump());
    }
    if (request.method == "GET" && request.path == resource + "/content") {
        if (!job.done || job.result != RAD_OK)
            return status_error(request, 409, "upscale_unavailable", "the upscale has no completed content");
        HttpResponse response;
        response.content_type = job.clip ? "video/mp4" : "image/png";
        response.body = job.content;
        return response;
    }
    if (request.method != "GET" || request.path != resource)
        return status_error(request, 404, "not_found_error", "no such upscale route");
    const auto stream = request.query.find("stream");
    if (stream != request.query.end() && stream->second == "true") return job.stream();
    return HttpResponse::json_body(200, restoration_json(job).dump());
}

HttpResponse Server::handle_restoration_create(const HttpRequest& request) {
    if (!deps_.restoration || !mm::decoder_available())
        return error_response(err_not_implemented("this model cannot restore images"), request.peer);
    const std::string model = field(request, "model");
    if (model.empty())
        return error_response(err_bad("model", "an upscale requires a model"), request.peer);
    if (!deps_.front && model != opt_.model_id)
        return status_error(request, 404, "not_found_error", "no such restoration model");
    const auto key = request.header("Idempotency-Key");
    if (key.size() > 128)
        return error_response(err_bad("", "Idempotency-Key may be at most 128 bytes"), request.peer);

    const auto id = job_id(opt_.model_id, key);
    const auto* source = request.part("source");
    const bool video = source && iso_video(source->data);
    if (video && !deps_.restoration->info().clip_frames)
        return error_response(err_bad("source", "this restoration model accepts images only"), request.peer);
    if (video && !mm::h264_roundtrip_available())
        return error_response(err_not_implemented("this build cannot encode a restored H.264 video"), request.peer);
    if (!source || (!video && !supported_image(source->data)))
        return error_response(err_bad("source", "expected PNG, JPEG, WebP or a constant-rate MP4/MOV clip with optional AAC-LC audio"), request.peer);
    const auto requested_scale = field(request, "scale");
    const auto target = field(request, "size");
    int scale = 1, width = 0, height = 0;
    if (!requested_scale.empty() && (!target.empty() || !number(requested_scale, &scale) ||
                                     (scale != 1 && scale != 2 && scale != 4)))
        return error_response(err_bad("scale", "supply scale 1, 2 or 4, or size instead"), request.peer);
    if (!target.empty() && (!size(target, &width, &height) ||
                            int64_t(width) * height > gen::restoration_max_pixels))
        return error_response(err_bad("size", "expected WIDTHxHEIGHT within the pixel limit"), request.peer);

    uint64_t seed = 0;
    if (video && request.part("seed")) {
        const auto raw = field(request, "seed");
        const auto [end, error] = std::from_chars(raw.data(), raw.data() + raw.size(), seed);
        if (error != std::errc{} || end != raw.data() + raw.size())
            return error_response(err_bad("seed", "expected an unsigned 64-bit seed on a video request"), request.peer);
    }

    std::lock_guard lock(restorations_m_);
    const int64_t now = std::time(nullptr);
    auto drop = [](const auto& job) { if (job->worker.joinable()) job->worker.join(); };
    for (auto pos = restorations_.begin(); pos != restorations_.end();) {
        auto& job = *pos;
        if (job->done && (job->deleted.load() || job->expires <= now)) {
            drop(job);
            pos = restorations_.erase(pos);
        } else {
            if (job->id == id) return restoration_response(*job, request);
            ++pos;
        }
    }
    if (deps_.front && !key.empty()) {
        HttpRequest lookup;
        lookup.path = std::string(prefix) + id;
        if (auto kept = deps_.front->kept_job(lookup)) return kept(request);
    }
    if (stopping_.load() ||
        std::any_of(restorations_.begin(), restorations_.end(), [](const auto& j) { return !j->done; }))
        return error_response(err_overloaded("the restoration model is busy"), request.peer);
    mm::Frame frame;
    std::string why;
    gen::ClipRestorationRequest clip;
    std::shared_ptr<mm::AacTrack> audio;
    int fps_num = 0, fps_den = 0;
    const auto* data = reinterpret_cast<const uint8_t*>(source->data.data());
    if (video) {
        const auto& geometry = deps_.restoration->info();
        const int status = mm::decode_restoration_clip(data, source->data.size(), deps_.restoration->info().clip_frames,
            geometry.tile_side / scale, gen::restoration_max_pixels, &clip.frames, &fps_num, &fps_den, &why, &audio);
        if (status < 0) return error_response(err_bad("source", why), request.peer);
        frame.w = clip.frames.front().w;
        frame.h = clip.frames.front().h;
        clip.seed = seed;
        clip.fps = double(fps_num) / fps_den;
    } else if (mm::decode_image(data, source->data.size(), gen::restoration_max_pixels, &frame, &why) < 0) {
        return error_response(err_bad("source", why), request.peer);
    }
    if (width) {
        /* A still is resized to the target after restoration, so the target must be the source
         * scaled by one factor: round(k w) x round(k h) leaves |W h - H w| <= (w + h) / 2. */
        if (!video && 2 * std::abs(int64_t(width) * frame.h - int64_t(height) * frame.w) > int64_t(frame.w) + frame.h)
            return error_response(err_bad("size", "the target must keep the source's aspect ratio"), request.peer);
        for (const int candidate : {1, 2, 4}) {
            scale = candidate;
            if (int64_t(frame.w) * candidate >= width && int64_t(frame.h) * candidate >= height)
                break;
        }
        if (int64_t(frame.w) * scale < width || int64_t(frame.h) * scale < height)
            return error_response(err_bad("size", "the target exceeds four times the source"), request.peer);
    }
    if (int64_t(frame.w) * frame.h > gen::restoration_max_pixels / (scale * scale))
        return error_response(err_bad("source", "the scaled source exceeds the output pixel limit"), request.peer);

    if (video) {
        const auto& geometry = deps_.restoration->info();
        const int w = frame.w * scale, h = frame.h * scale;
        if ((width && (width != w || height != h)) || w > geometry.tile_side || h > geometry.tile_side ||
            w % geometry.latent_scale || h % geometry.latent_scale)
            return error_response(err_bad("size", "clip target must be an aligned 1x, 2x or 4x frame within the model limit"), request.peer);
        clip.factor = scale;
    }
    if (restorations_.size() >= size_t(std::max<int64_t>(opt_.max_videos, 1))) {
        drop(restorations_.front());
        restorations_.erase(restorations_.begin());
    }

    auto job = std::make_shared<RestorationJob>();
    job->id = id;
    job->model = opt_.model_id;
    job->fingerprint = fingerprint(request);
    job->scale = scale;
    job->width = width ? width : frame.w * scale;
    job->height = height ? height : frame.h * scale;
    job->created = now;
    if (video) {
        job->audio = std::move(audio);
        job->clip = clip.ticket = std::make_shared<gen::VideoTicket>();
        job->frames = clip.frames.size();
        job->fps_num = fps_num;
        job->fps_den = fps_den;
    } else {
        job->ticket = std::make_shared<gen::RestorationTicket>();
        job->ticket->on_progress = [feed = job->updates] { feed->notify(); };
    }
    auto lease = deps_.front ? deps_.front->hold_active_job(this) : nullptr;
    restorations_.push_back(job);
    if (auto refused = admit(1, request.peer)) {
        restorations_.pop_back();
        return *refused;
    }
    if (deps_.background) deps_.background->fetch_add(1);
    try {
        gen::RestorationRequest source_image{frame.w, frame.h, scale, std::move(frame.rgb), job->ticket};
        job->worker = std::thread([this, job, input = std::move(source_image),
                                   clip = std::move(clip), hold = std::move(lease)]() mutable {
            if (job->clip) restore_work(job, std::move(clip));
            else restore_work(job, std::move(input));
            if (deps_.background) deps_.background->fetch_sub(1);
            hold.reset();
        });
    } catch (const std::system_error&) {
        restorations_.pop_back();
        if (deps_.background) deps_.background->fetch_sub(1);
        release(1);
        return error_response(err_overloaded("could not start the restoration job"), request.peer);
    }
    auto response = HttpResponse::json_body(202, restoration_json(*job).dump());
    response.set_header("Location", std::string(prefix) + job->id);
    return response;
}

void Server::restore_work(const std::shared_ptr<RestorationJob>& job, gen::RestorationRequest request) {
    std::string why;
    std::string content;
    int status;
    try {
        status = deps_.restoration->submit(std::move(request), &why);
        if (status == RAD_OK) {
            gen::Image result;
            do {
                bool timed_out = false;
                if (job->ticket->next(&result, 200, &timed_out)) break;
                if (!timed_out) break;
            } while (!stopping_.load());
            status = job->ticket->status();
            why = job->ticket->why();
            if (status == RAD_OK && !result.px.empty()) {
                mm::Frame image{result.w, result.h, std::move(result.px)};
                if (image.w != job->width || image.h != job->height) {
                    mm::Frame resized;
                    mm::resize_lanczos_rgb(image, job->width, job->height, &resized);
                    image = std::move(resized);
                }
                std::vector<uint8_t> png;
                status = mm::encode_image(image.rgb.data(), image.w, image.h, 3, "png", 0, &png, &why);
                if (status == RAD_OK) content.assign(png.begin(), png.end());
            }
        }
        if (status == RAD_OK && content.empty()) {
            status = RAD_E_STATE;
            why = "the restoration engine returned no pixels";
        }
    } catch (const std::bad_alloc&) {
        status = RAD_E_NOMEM;
        why = "could not allocate the restoration output";
    }
    finish_restoration(job, status, std::move(content), std::move(why));
}

void Server::restore_work(const std::shared_ptr<RestorationJob>& job, gen::ClipRestorationRequest clip) {
    auto audio = std::move(job->audio);
    std::string why, content;
    int status;
    try {
        status = deps_.restoration->submit(std::move(clip), &why);
        if (status == RAD_OK) {
            job->clip_started.store(true);
            job->updates->notify();
            gen::VideoEvent frames;
            bool timeout;
            while (!job->clip->next(&frames, 200, &timeout) && timeout && !stopping_.load()) {}
            status = job->clip->status();
            why = job->clip->why();
            if (status == RAD_OK && !job->cancellation().load()) {
                if (frames.kind != gen::VideoEvent::FRAMES || frames.first != 0 || frames.n != job->frames ||
                    frames.rgb.size() != size_t(3) * job->width * job->height * job->frames) {
                    status = RAD_E_STATE;
                    why = "the restoration engine returned an incomplete clip";
                } else {
                    mm::Mp4Writer writer(std::move(audio));
                    status = writer.open(job->width, job->height, job->fps_num, job->fps_den, 0, 0, &why);
                    if (status == RAD_OK) status = writer.add_frames(frames.rgb.data(), frames.n, &why);
                    if (status == RAD_OK) status = writer.finish(&content, &why);
                }
            }
        }
    } catch (const std::bad_alloc&) {
        status = RAD_E_NOMEM;
        why = "could not allocate the restored video";
    }
    finish_restoration(job, status, std::move(content), std::move(why));
}

void Server::finish_restoration(const std::shared_ptr<RestorationJob>& job, int status,
                                std::string content, std::string why) {
    release(1);

    std::lock_guard lock(restorations_m_);
    if (job->cancellation().load() || stopping_.load()) {
        status = RAD_E_CANCELLED;
        why = "the upscale was cancelled";
    }
    {
        std::lock_guard progress_lock(job->updates->mutex);
        job->result = status;
        if (status < 0) job->error = why.empty() ? rad_strerror(status) : why;
        else job->content = std::move(content);
        job->expires = std::time(nullptr) + opt_.video_ttl_s;
        job->done = true;
        job->updates->terminal = sse_named_event("upscale.updated", restoration_json(*job));
        ++job->updates->revision;
        job->updates->changed.notify_all();
    }
    if (deps_.front) {
        deps_.front->keep_job(job->id, job->expires, opt_.max_videos,
                              [job](const HttpRequest& q) { return restoration_response(*job, q); });
    }
}

HttpResponse Server::handle_restoration_job(const HttpRequest& request) {
    if (!deps_.restoration)
        return error_response(err_not_implemented("this model cannot restore images"), request.peer);
    const auto id = request.param("id");
    std::lock_guard lock(restorations_m_);
    for (const auto& job : restorations_)
        if (job->id == id) return restoration_response(*job, request);
    return status_error(request, 404, "not_found_error", "no such upscale");
}

void Server::stop_restorations() {
    std::vector<std::thread> workers;
    {
        std::lock_guard lock(restorations_m_);
        for (const auto& job : restorations_) {
            if (!job->done) job->request_cancel();
            if (job->worker.joinable()) workers.push_back(std::move(job->worker));
        }
    }
    for (auto& worker : workers) worker.join();
}

} // namespace rad::server
