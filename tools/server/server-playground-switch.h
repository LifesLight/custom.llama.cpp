#pragma once

#include <functional>
#include <memory>

struct common_params;

// what llama-server has of the playground (--playground-port): its page, with a button that ends this server and starts
// llama-server-playground in its place, in the same process and with the same arguments. that one starts llama-server again
// when it stops. everything else of the playground is only in llama-server-playground
class server_playground_switch {
public:
    // n_running: the answers in progress (1 if that is not clear), stop: ends the server as a signal does
    server_playground_switch(const common_params & params, std::function<int()> n_running, std::function<void()> stop);
    ~server_playground_switch();

    bool start();
    void stop();

    // why the playground ended, from the environment: before any thread is started, which could read the environment meanwhile
    static void take_error();

    // after the server ended: if the button was pressed, replaces this process. returns if not, or if that failed
    static void run_playground(char ** argv);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
