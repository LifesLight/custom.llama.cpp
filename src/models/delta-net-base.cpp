#include "models.h"

#include "llama-impl.h"
#include "llama-memory-recurrent.h"

llm_build_delta_net_base::llm_build_delta_net_base(const llm_graph_params & params) : llm_graph_context(params) {}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    // K=1: output carries the final state only. state s is 4D [S_v, S_v, H_v, n_seqs].
    ggml_tensor * result = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, /*K=*/1);
    ggml_tensor * output = ggml_view_4d(ctx0, result,
            S_v, H_v, n_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens), 0);

    ggml_tensor * new_state = ggml_view_4d(ctx0, result,
            S_v, S_v, H_v, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * S_v),
            ggml_row_size(result->type, S_v * S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens * n_seqs));

    return {output, new_state};
}

ggml_tensor * llm_build_delta_net_base::build_conv_state(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        qkv_mixed,
        int64_t              conv_kernel_size,
        int64_t              conv_channels,
        int                  il) {
    const int64_t n_seqs = ubatch.n_seqs;

    ggml_tensor * conv_states = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
    cb(conv_states, "conv_states", il);

    conv_states = ggml_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    cb(conv_states, "conv_states_reshaped", il);

    qkv_mixed = ggml_transpose(ctx0, qkv_mixed);
    cb(qkv_mixed, "qkv_mixed_transposed", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, qkv_mixed, 0);
    cb(conv_input, "conv_input", il);

    build_conv_state_store(inp, conv_states_all, conv_input, conv_kernel_size - 1, 0);

    return conv_input;
}

ggml_tensor * llm_build_delta_net_base::build_recurrent_attn(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    const auto * mctx_cur   = inp->mctx;

    if (mctx_cur->has_tape()) {
        return build_recurrent_attn_tape(inp, ssm_states_all, q, k, v, g, b, il);
    }

    const auto   kv_head    = mctx_cur->get_head();
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t S_v          = s->ne[0];
    const int64_t H_v          = s->ne[2];
    const int64_t n_seqs       = s->ne[3];
    const int64_t n_seq_tokens = q->ne[2];

    const bool keep = cparams.n_rs_seq > 0;

    if (!keep) {
        auto attn_out = build_delta_net(q, k, v, g, b, s);
        ggml_tensor * output    = attn_out.first;
        ggml_tensor * new_state = attn_out.second;
        cb(output, "attn_output", il);
        cb(new_state, "new_state", il);

        ggml_build_forward_expand(gf,
                ggml_cpy(ctx0, new_state,
                    ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                        kv_head * ssm_states_all->nb[1])));

        return output;
    }

    const int64_t D = S_v * S_v * H_v;
    const int64_t K = cparams.n_rs_seq + 1;

    // state s is 4D [S_v, S_v, H_v, n_seqs]; K snapshot slots are written into the output.
    ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, K);
    const int64_t attn_score_elems    = S_v * H_v * n_seq_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H_v * n_seqs;

    ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
        S_v, H_v, n_seq_tokens, n_seqs,
        ggml_row_size(gdn_out->type, S_v),
        ggml_row_size(gdn_out->type, S_v * H_v),
        ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
        0);
    cb(output, "attn_output", il);

    const size_t row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);

    // op writes the last min(n_seq_tokens, K) snapshots; trailing slots are left unwritten
    const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);

    // write the produced snapshots into the recurrent cache (snapshot slot i -> rollback group i)
    ggml_tensor * src = ggml_view_3d(ctx0, gdn_out,
        D, n_seqs, n_written,
        ggml_row_size(gdn_out->type, D),
        ggml_row_size(gdn_out->type, state_size_per_snap),
        ggml_row_size(gdn_out->type, attn_score_elems));

    ggml_tensor * dst = ggml_view_3d(ctx0, ssm_states_all,
        D, n_seqs, n_written,
        ssm_states_all->nb[1],
        (size_t) mem_size * row_size,
        (size_t) kv_head * row_size);

    ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));

    return output;
}

// the state of a cell is the one from before its last short ubatch, plus that ubatch's k, v, g and beta on the tape.
// this graph replays the tape tokens the cell kept (the others have g = beta = 0, which leaves the state bit for bit
// unchanged) through the same kernel, writes the result back, and runs the ubatch from there. a ubatch of up to
// n_rs_seq + 1 tokens keeps the replayed state and puts its own tokens on the tape, a longer one stores its final state
ggml_tensor * llm_build_delta_net_base::build_recurrent_attn_tape(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t S_k          = q->ne[0];
    const int64_t H_k          = q->ne[1];
    const int64_t n_seq_tokens = q->ne[2];
    const int64_t n_seqs       = q->ne[3];
    const int64_t S_v          = v->ne[0];
    const int64_t H_v          = v->ne[1];
    const int64_t G            = g->ne[0];

    const int64_t D     = S_v * S_v * H_v;
    const int64_t n_rs  = mctx_cur->get_n_rs();
    const int64_t n_tok = mctx_cur->get_n_tape_tok();
    const int64_t head  = mctx_cur->get_head();
    const int32_t rs_z  = mctx_cur->get_rs_z();

    ggml_tensor * tape_all = mctx_cur->get_t_l(il);
    const int64_t n_tape   = tape_all->ne[0];
    GGML_ASSERT(n_tape == S_k*H_k + S_v*H_v + G*H_v + H_v);
    GGML_ASSERT(ssm_states_all->ne[0] == D);

    const size_t s_row  = ssm_states_all->nb[1];
    const size_t t_row  = tape_all->nb[1];
    const size_t t_cell = tape_all->nb[2];

    // clear the state that new sequences start from (see build_rs)
    ggml_tensor * state_zero = ggml_view_1d(ctx0, ssm_states_all, D*(rs_z >= 0), rs_z*s_row*(rs_z >= 0));
    ggml_build_forward_expand(gf, ggml_scale_inplace(ctx0, state_zero, 0));

    // the states and tapes of all the cells in the range, by their source rows
    ggml_tensor * s_all = ggml_get_rows(ctx0, ssm_states_all, inp->s_copy_base);
    ggml_tensor * t_all = ggml_get_rows(ctx0,
            ggml_view_2d(ctx0, tape_all, n_tape*n_tok, tape_all->ne[2], t_cell, 0), inp->s_copy_base);

    const size_t f = ggml_element_size(t_all);
    ggml_tensor * tk = ggml_view_4d(ctx0, t_all, S_k, H_k, n_tok, n_rs, S_k*f, n_tape*f, t_all->nb[1], 0);
    ggml_tensor * tv = ggml_view_4d(ctx0, t_all, S_v, H_v, n_tok, n_rs, S_v*f, n_tape*f, t_all->nb[1], (S_k*H_k)*f);
    ggml_tensor * tg = ggml_view_4d(ctx0, t_all, G,   H_v, n_tok, n_rs, G*f,   n_tape*f, t_all->nb[1], (S_k*H_k + S_v*H_v)*f);
    ggml_tensor * tb = ggml_view_4d(ctx0, t_all, 1,   H_v, n_tok, n_rs, f,     n_tape*f, t_all->nb[1], (S_k*H_k + S_v*H_v + G*H_v)*f);

    tg = ggml_mul(ctx0, tg, inp->tape_mask);
    tb = ggml_mul(ctx0, tb, inp->tape_mask);

    ggml_tensor * replay = ggml_gated_delta_net(ctx0, tk, tk, tv, tg, tb,
            ggml_reshape_4d(ctx0, s_all, S_v, S_v, H_v, n_rs), /*K=*/1);
    cb(replay, "tape_replay", il);

    // the replayed states replace the stored ones (one cpy right after the op, which CUDA fuses into it)
    ggml_tensor * replayed = ggml_view_2d(ctx0, replay, D, n_rs, ggml_row_size(replay->type, D),
            ggml_row_size(replay->type, S_v*H_v*n_tok*n_rs));
    ggml_tensor * stored = ggml_cpy(ctx0, replayed, ggml_view_2d(ctx0, ssm_states_all, D, n_rs, s_row, head*s_row));
    ggml_build_forward_expand(gf, stored);

    ggml_tensor * state_src = ggml_is_contiguous(stored) ? stored : replayed;
    ggml_tensor * state = ggml_view_4d(ctx0, state_src, S_v, S_v, H_v, n_seqs,
            S_v*ggml_element_size(state_src), S_v*S_v*ggml_element_size(state_src), state_src->nb[1], 0);

    ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, state, /*K=*/1);

    ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
        S_v, H_v, n_seq_tokens, n_seqs,
        ggml_row_size(gdn_out->type, S_v),
        ggml_row_size(gdn_out->type, S_v * H_v),
        ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
        0);
    cb(output, "attn_output", il);

    if (n_seq_tokens > n_tok) {
        ggml_tensor * new_state = ggml_view_2d(ctx0, gdn_out, D, n_seqs, ggml_row_size(gdn_out->type, D),
                ggml_row_size(gdn_out->type, S_v*H_v*n_seq_tokens*n_seqs));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, ggml_view_2d(ctx0, ssm_states_all, D, n_seqs, s_row, head*s_row)));

        return output;
    }

    // the tokens of the ubatch go on the tapes of its cells: row cell*n_tok + token
    const auto tape_dst = [&](int64_t ne0, int64_t ne1, int64_t offs) {
        return ggml_view_4d(ctx0, tape_all, ne0, ne1, n_seq_tokens, n_seqs, ne0*f, t_row, t_cell, head*t_cell + offs*f);
    };
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, k, tape_dst(S_k, H_k, 0)));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, v, tape_dst(S_v, H_v, S_k*H_k)));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, g, tape_dst(G,   H_v, S_k*H_k + S_v*H_v)));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, b, tape_dst(1,   H_v, S_k*H_k + S_v*H_v + G*H_v)));

    return output;
}
