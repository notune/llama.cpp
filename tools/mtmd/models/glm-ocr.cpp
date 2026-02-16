#include "models.h"

ggml_cgraph * clip_graph_glm_ocr::build() {
    GGML_ASSERT(model.position_embeddings == nullptr);
    GGML_ASSERT(model.class_embedding == nullptr);

    const int batch_size = 1;

    norm_type norm_t = NORM_TYPE_RMS;

    ggml_tensor * inp_raw = build_inp_raw();
    ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);

    int mrope_sections[4] = {d_head/4, d_head/4, d_head/4, d_head/4};
    ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches * 4);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    GGML_ASSERT(img.nx % (patch_size * 2) == 0);
    GGML_ASSERT(img.ny % (patch_size * 2) == 0);

    // second conv dimension (decomposed from Conv3D temporal_patch_size=2)
    {
        auto inp_1 = ggml_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
        inp = ggml_add(ctx0, inp, inp_1);

        // add patch embedding bias (shared across temporal slices)
        if (model.patch_bias) {
            inp = ggml_add(ctx0, inp, ggml_reshape_3d(ctx0, model.patch_bias, 1, 1, n_embd));
        }

        inp = ggml_permute(ctx0, inp, 1, 2, 0, 3);  // [w, h, c, b] -> [c, w, h, b]
        inp = ggml_cont_4d(
            ctx0, inp,
            n_embd * 2, n_patches_x / 2, n_patches_y, batch_size);
        inp = ggml_reshape_4d(
            ctx0, inp,
            n_embd * 2, n_patches_x / 2, 2, batch_size * (n_patches_y / 2));
        inp = ggml_permute(ctx0, inp, 0, 2, 1, 3);
        inp = ggml_cont_3d(
            ctx0, inp,
            n_embd, n_patches_x * n_patches_y, batch_size);
    }

    // ViT transformer loop (inlined to apply per-head q/k norm correctly)
    ggml_tensor * inpL = inp;

    for (int il = 0; il < n_layer; il++) {
        auto & layer = model.layers[il];
        ggml_tensor * cur = inpL;

        // layernorm1
        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, norm_t, eps, il);
        cb(cur, "layer_inp_normed", il);

        // self-attention
        {
            ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.q_w, cur);
            if (layer.q_b) {
                Qcur = ggml_add(ctx0, Qcur, layer.q_b);
            }

            ggml_tensor * Kcur = ggml_mul_mat(ctx0, layer.k_w, cur);
            if (layer.k_b) {
                Kcur = ggml_add(ctx0, Kcur, layer.k_b);
            }

            ggml_tensor * Vcur = ggml_mul_mat(ctx0, layer.v_w, cur);
            if (layer.v_b) {
                Vcur = ggml_add(ctx0, Vcur, layer.v_b);
            }

            // per-head RMS norm on Q/K (reshape first so norm runs over d_head)
            Qcur = ggml_reshape_3d(ctx0, Qcur, d_head, n_head, n_patches);
            if (layer.q_norm) {
                Qcur = build_norm(Qcur, layer.q_norm, NULL, norm_t, eps, il);
                cb(Qcur, "Qcur_norm", il);
            }

            Kcur = ggml_reshape_3d(ctx0, Kcur, d_head, n_head, n_patches);
            if (layer.k_norm) {
                Kcur = build_norm(Kcur, layer.k_norm, NULL, norm_t, eps, il);
                cb(Kcur, "Kcur_norm", il);
            }

            Vcur = ggml_reshape_3d(ctx0, Vcur, d_head, n_head, n_patches);

            // M-RoPE
            Qcur = ggml_rope_multi(ctx0, Qcur, positions, nullptr,
                        d_head/2, mrope_sections, GGML_ROPE_TYPE_VISION,
                        32768, hparams.rope_theta, 1, 0, 1, 32, 1);
            Kcur = ggml_rope_multi(ctx0, Kcur, positions, nullptr,
                        d_head/2, mrope_sections, GGML_ROPE_TYPE_VISION,
                        32768, hparams.rope_theta, 1, 0, 1, 32, 1);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(layer.o_w, layer.o_b,
                Qcur, Kcur, Vcur, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        // residual
        cur = ggml_add(ctx0, cur, inpL);
        inpL = cur;

        cb(cur, "ffn_inp", il);

        // layernorm2
        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, norm_t, eps, il);
        cb(cur, "ffn_inp_normed", il);

        // ffn
        cur = build_ffn(cur,
            layer.ff_up_w, layer.ff_up_b,
            layer.ff_gate_w, layer.ff_gate_b,
            layer.ff_down_w, layer.ff_down_b,
            hparams.ffn_op, il);
        cb(cur, "ffn_out", il);

        // residual
        cur = ggml_add(ctx0, inpL, cur);
        cb(cur, "layer_out", il);

        inpL = cur;
    }

    // post-layernorm
    ggml_tensor * cur = inpL;
    if (model.post_ln_w) {
        cur = build_norm(cur, model.post_ln_w, model.post_ln_b, norm_t, eps, -1);
        cb(cur, "post_ln", -1);
    }

    cb(cur, "vit_out", -1);

    // GLM-OCR projector
    // Conv2D downsample
    {
        int n_merge = hparams.n_merge;
        GGML_ASSERT(n_merge > 0);

        int n_token_out = n_patches / n_merge / n_merge;
        cur = ggml_reshape_4d(ctx0, cur, n_embd, n_merge, n_merge, n_token_out);
        cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 2, 0, 1, 3));
        cur = ggml_conv_2d(ctx0, model.mm_patch_merger_w, cur, n_merge, n_merge, 0, 0, 1, 1);
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[2], n_token_out);

        if (model.mm_patch_merger_b) {
            cur = ggml_add(ctx0, cur, model.mm_patch_merger_b);
        }
    }

    // FC projection
    {
        cur = ggml_mul_mat(ctx0, model.projection, cur);
        // LayerNorm (post_projection_norm)
        cur = build_norm(cur, model.mm_post_norm_w, model.mm_post_norm_b, NORM_TYPE_NORMAL, 1e-5, -1);
        cur = ggml_gelu_erf(ctx0, cur);
        cb(cur, "after_fc_proj", -1);
    }

    // SwiGLU FFN projection
    {
        cur = build_ffn(cur,
            model.mm_ffn_up_w, model.mm_ffn_up_b,
            model.mm_ffn_gate_w, model.mm_ffn_gate_b,
            model.mm_ffn_down_w, model.mm_ffn_down_b,
            hparams.ffn_op, -1);
        cb(cur, "after_ffn_proj", -1);
    }

    // build the graph
    ggml_build_forward_expand(gf, cur);

    return gf;
}
