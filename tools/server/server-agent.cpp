// llama-agent-server: plain turn-based chat API (text, images, tool calls), for programs that control a computer.
// The main program of llama.cpp's own llama-server is not part of this fork; its server library is, and is used here.
// Listens beyond this computer only with an API key (--api-key or LLAMA_API_KEY).
#include "server-common.h"
#include "server-context.h"
#include "server-http.h"

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"

#include <clocale>
#include <exception>

static server_http_context::handler_t guard(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message = "unknown error";
        error_type  type    = ERROR_TYPE_SERVER;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            type = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            message = e.what();
        } catch (...) {
        }
        auto res = std::make_unique<server_http_res>();
        json error = format_error_response(message, type);
        res->status = json_value(error, "code", 500);
        res->data   = safe_json_to_str({{ "error", error }});
        return res;
    };
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    if (params.hostname != "127.0.0.1" && params.api_keys.empty()) {
        fprintf(stderr, "llama-agent-server listens on %s only with an API key: set --api-key or LLAMA_API_KEY\n", params.hostname.c_str());
        return 1;
    }
    if (params.n_parallel < 1) {
        params.n_parallel = 1;
    }
    llama_backend_init();
    llama_numa_init(params.numa);

    server_context      ctx_server;
    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        return 1;
    }
    server_routes routes(params, ctx_server);
    ctx_http.get ("/health",              guard(routes.get_health));
    ctx_http.get ("/props",               guard(routes.get_props));
    ctx_http.get ("/slots",               guard(routes.get_slots));
    ctx_http.get ("/v1/models",           guard(routes.get_models));
    ctx_http.post("/completion",          guard(routes.post_completions));
    ctx_http.post("/v1/chat/completions", guard(routes.post_chat_completions));
    ctx_http.post("/apply-template",      guard(routes.post_apply_template));
    ctx_http.post("/tokenize",            guard(routes.post_tokenize));

    auto finish = [&](int code) {
        ctx_http.stop();
        ctx_server.terminate();
        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join();
        }
        llama_backend_free();
        return code;
    };
    if (!ctx_http.start()) {
        return finish(1);
    }
    if (!ctx_server.load_model(params)) {
        return finish(1);
    }
    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);
    LOG_INF("ready on %s\n", ctx_http.listening_address.c_str());
    ctx_server.start_loop();
    return finish(0);
}
