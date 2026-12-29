#include "server-playground-switch.h"

#include "common.h"
#include "json.h"
#include "log.h"

#include "playground-page.hpp"

#include <cpp-httplib/httplib.h>

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>

#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

static std::atomic<bool> g_requested { false };

static std::string server_exe() {
    std::error_code ec;
    std::string res = std::filesystem::read_symlink("/proc/self/exe", ec).string();
    const std::string deleted = " (deleted)"; // it was built again since: the new one starts
    if (res.size() > deleted.size() && res.compare(res.size() - deleted.size(), deleted.size(), deleted) == 0) {
        res.resize(res.size() - deleted.size());
    }
    return res;
}

static std::string playground_exe() {
    const std::string exe = server_exe();
    const auto path = std::filesystem::path(exe).parent_path() / "llama-server-playground";
    std::error_code ec;
    return !exe.empty() && std::filesystem::is_regular_file(path, ec) ? path.string() : "";
}

struct server_playground_switch::impl {
    std::string           host;
    int                   port;
    std::function<int()>  n_running;
    std::function<void()> stop;
    std::string           error; // why the last playground ended, if not by its stop button
    httplib::Server       svr;
    std::thread           t_listen;
};

static std::string playground_error;

void server_playground_switch::take_error() {
    if (const char * error = getenv("LLAMA_PLAYGROUND_ERROR")) {
        playground_error = error;
#ifndef _WIN32
        unsetenv("LLAMA_PLAYGROUND_ERROR");
#endif
    }
}

server_playground_switch::server_playground_switch(const common_params & params, std::function<int()> n_running, std::function<void()> stop) :
    pimpl(new impl) {
    pimpl->host      = params.playground_host;
    pimpl->port      = params.playground_port;
    pimpl->n_running = std::move(n_running);
    pimpl->stop      = std::move(stop);
    pimpl->error     = playground_error;
}

server_playground_switch::~server_playground_switch() {
    stop();
}

bool server_playground_switch::start() {
    auto & p = *pimpl;
    p.svr.new_task_queue = [] { return new httplib::ThreadPool(2); };
    // only the page can press the button: another website in the same browser cannot send this header
    p.svr.set_pre_routing_handler([](const httplib::Request & req, httplib::Response & res) {
        if (req.method == "GET" || req.has_header("X-Playground")) {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        res.status = 403;
        return httplib::Server::HandlerResponse::Handled;
    });
    p.svr.Get("/", [](const httplib::Request &, httplib::Response & res) {
        res.set_content((const char *) playground_page, sizeof(playground_page), "text/html; charset=utf-8");
    });
    p.svr.Get("/api/state", [&p](const httplib::Request &, httplib::Response & res) {
        const common_json state = {
            {"mode",    "off"},
            {"ready",   !playground_exe().empty()},
            {"error",   p.error},
        };
        res.set_content(state.dump_safe(), "application/json");
    });
    p.svr.Post("/api/record", [&p](const httplib::Request & req, httplib::Response & res) {
        if (playground_exe().empty()) {
            res.status = 503;
            return;
        }
        // answers in progress would end: only if the page says so
        const int n = req.has_param("force") ? 0 : p.n_running();
        if (n > 0) {
            const common_json running = {{"running", n}};
            res.set_content(running.dump_safe(), "application/json");
            return;
        }
        res.set_content("{}", "application/json");
        if (!g_requested.exchange(true)) {
            LOG_INF("playground: llama-server ends and starts the playground\n");
            p.stop();
        }
    });
    if (!p.svr.bind_to_port(p.host, p.port)) {
        LOG_ERR("playground: failed to bind %s:%d\n", p.host.c_str(), p.port);
        return false;
    }
    p.t_listen = std::thread([&p] { p.svr.listen_after_bind(); });
    LOG_INF("playground: listening on http://%s:%d/\n", p.host.c_str(), p.port);
    return true;
}

void server_playground_switch::stop() {
    pimpl->svr.stop();
    if (pimpl->t_listen.joinable()) {
        pimpl->t_listen.join();
    }
}

void server_playground_switch::run_playground(char ** argv) {
#ifdef __linux__
    if (!g_requested) {
        return;
    }
    const std::string back = server_exe();
    const std::string exe  = playground_exe();
    setenv("LLAMA_PLAYGROUND_RETURN", back.c_str(), 1);
    // the memory of the GPUs and the ports are free when the new program starts
    syscall(SYS_close_range, 3u, ~0u, 1u << 2 /* CLOSE_RANGE_CLOEXEC */);
    execv(exe.c_str(), argv);
    fprintf(stderr, "playground: cannot start %s: %s\n", exe.c_str(), strerror(errno));
#else
    (void) argv;
#endif
}
