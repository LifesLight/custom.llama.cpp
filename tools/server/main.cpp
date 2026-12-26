int llama_server(int argc, char ** argv);

#ifdef LLAMA_PLAYGROUND
#include "server-playground.h"
#endif

int main(int argc, char ** argv) {
#ifdef LLAMA_PLAYGROUND
    return server_playground::run(argc, argv);
#endif
    return llama_server(argc, argv);
}
