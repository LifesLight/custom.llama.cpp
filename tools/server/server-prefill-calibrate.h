#pragma once

// measures once what the prompt passes of a model take with its settings (--prefill-calibrate), for the prefill planner

#include "common.h"
#include "llama.h"
#include "server-prefill-plan.h"

#include <functional>
#include <vector>

// the times of passes from lo to hi rows: one pass at lo, lo x step, lo x step^2 .. hi. where a time is more than 10 % off the line between its
// neighbors, all three are measured again. sample measures a pass of so many rows (us, below 0: it failed). no points: a pass failed
std::vector<std::array<int64_t, 2>> server_prefill_measure_curve(const std::function<int64_t(int64_t rows)> & sample, int64_t lo, int64_t hi, double step);

// server_prefill_costs::cells from the passes of one long prompt, each of so many rows: its cells after the pass, and its time. from the last
// one up to n_ctx cells: a line
server_prefill_pass_cost server_prefill_measure_cells(int64_t rows, const std::vector<std::array<int64_t, 2>> & passes, int64_t n_ctx);

// what the server does around a pass of a prompt of sequence 0, beside llama: it is part of what a prompt takes
struct server_prefill_hooks {
    std::function<void()>                     clear;      // the sequence is empty: a new prompt
    std::function<bool(const common_batch &)> decoded;    // the draft model gets the batch too, as a part of the pass
    std::function<void(int32_t n_tokens)>     between;    // before the next pass of the prompt (checkpoints)
    std::function<int64_t()>                  reserve_us; // the reservations of all contexts so far
};

// all of it: text is what the prompts are made of (several 100k tokens of chats). nothing else may use the context
bool server_prefill_calibrate(llama_context * ctx, const std::vector<llama_token> & text, const server_prefill_model & model, const server_prefill_hooks & hooks,
        server_prefill_times & times);
