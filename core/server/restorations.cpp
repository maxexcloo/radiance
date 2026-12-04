// SPDX-License-Identifier: Apache-2.0
#include "server.h"

#include "front.h"
#include "gen/restoration_driver.h"
#include "mm/imaging.h"

#include <algorithm>
#include <charconv>
#include <ctime>
#include <new>
#include <random>
#include <system_error>

namespace rad::server {
namespace {

constexpr int64_t retention_s = 600;
constexpr int64_t retained_jobs = 8;
constexpr std::string_view prefix = "/v1/upscales/";

std::string field(const HttpRequest& request, const char* name) {
    const auto* part = request.part(name);
    return part ? part->data : "";
}

size_t fingerprint(const HttpRequest& request) {
    const auto* source = request.part("source");
    const auto options = field(request, "scale") + ":" + field(request, "size");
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

} // namespace

struct Server::RestorationJob {
    std::string id, model, error;
    std::shared_ptr<gen::RestorationTicket> ticket;
    std::thread worker;
    std::vector<uint8_t> png;
    size_t fingerprint = 0;
    int width = 0, height = 0, scale = 1;
    int64_t created = 0, expires = 0;
    int result = RAD_OK;
    bool done = false;
    std::atomic<bool> deleted{false};
};

json Server::restoration_json(const RestorationJob& job) {
    const bool cancelled = job.ticket->cancel.load();
    json object = {
        {"id", job.id}, {"object", "upscale"}, {"model", job.model},
        {"created_at", job.created}, {"scale", job.scale}, {"width", job.width}, {"height", job.height},
        {"status", job.done ? (job.result == RAD_OK ? "completed" :
                              job.result == RAD_E_CANCELLED ? "cancelled" : "failed")
                            : (cancelled ? "cancelling" :
                               job.ticket->started.load() ? "in_progress" : "queued")},
        {"progress", job.done && job.result == RAD_OK ? 100 : std::min(99, job.ticket->progress.load())},
    };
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
            job.ticket->cancel.store(true);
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
        response.content_type = "image/png";
        response.body.assign(reinterpret_cast<const char*>(job.png.data()), job.png.size());
        return response;
    }
    if (request.method != "GET" || request.path != resource)
        return status_error(request, 404, "not_found_error", "no such upscale route");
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
    if (!source || !supported_image(source->data))
        return error_response(err_bad("source", "expected a PNG, JPEG or WebP image"), request.peer);
    const auto requested_scale = field(request, "scale");
    const auto target = field(request, "size");
    int scale = 1, width = 0, height = 0;
    if (!requested_scale.empty() && (!target.empty() || !number(requested_scale, &scale) ||
                                     (scale != 1 && scale != 2 && scale != 4)))
        return error_response(err_bad("scale", "supply scale 1, 2 or 4, or size instead"), request.peer);
    if (!target.empty() && (!size(target, &width, &height) ||
                            int64_t(width) * height > gen::restoration_max_pixels))
        return error_response(err_bad("size", "expected WIDTHxHEIGHT within the pixel limit"), request.peer);

    HttpRequest lookup;
    lookup.path = std::string(prefix) + id;
    {
        std::lock_guard lock(restorations_m_);
        for (const auto& job : restorations_)
            if (job->id == id && !job->deleted.load() && (!job->done || job->expires > std::time(nullptr)))
                return restoration_response(*job, request);
        if (deps_.front && !key.empty()) {
            if (auto kept = deps_.front->kept_job(lookup)) return kept(request);
        }
    }

    mm::Frame frame;
    std::string why;
    const int decode = mm::decode_image(reinterpret_cast<const uint8_t*>(source->data.data()),
                                       source->data.size(), gen::restoration_max_pixels, &frame, &why);
    if (decode < 0) return error_response(err_bad("source", why), request.peer);
    if (width) {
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
    if (stopping_.load() ||
        std::any_of(restorations_.begin(), restorations_.end(), [](const auto& j) { return !j->done; }))
        return error_response(err_overloaded("the restoration model is busy"), request.peer);
    if (restorations_.size() >= retained_jobs) {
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
    job->ticket = std::make_shared<gen::RestorationTicket>();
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
                                   hold = std::move(lease)]() mutable {
            restore_work(job, std::move(input));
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
    std::vector<uint8_t> png;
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
                status = mm::encode_image(image.rgb.data(), image.w, image.h, 3, "png", 0, &png, &why);
            }
        }
        if (status == RAD_OK && png.empty()) {
            status = RAD_E_STATE;
            why = "the restoration engine returned no pixels";
        }
    } catch (const std::bad_alloc&) {
        status = RAD_E_NOMEM;
        why = "could not allocate the restoration output";
    }
    release(1);

    std::lock_guard lock(restorations_m_);
    if (job->ticket->cancel.load() || stopping_.load()) {
        status = RAD_E_CANCELLED;
        why = "the upscale was cancelled";
    }
    job->result = status;
    if (status < 0) job->error = why.empty() ? rad_strerror(status) : why;
    else job->png = std::move(png);
    job->expires = std::time(nullptr) + retention_s;
    job->done = true;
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
            if (!job->done) job->ticket->cancel.store(true);
            if (job->worker.joinable()) workers.push_back(std::move(job->worker));
        }
    }
    for (auto& worker : workers) worker.join();
}

} // namespace rad::server
