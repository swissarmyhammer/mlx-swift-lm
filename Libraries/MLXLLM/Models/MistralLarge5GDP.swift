// Copyright © 2026 Apple Inc.

// Port of the gated DeltaProduct (GDP) recurrence of oMLX 0.8.6
// (`omlx/patches/mistral_large5/gdp.py`: `gdp_recurrence`, `gdp_recurrence_ref`).

import Foundation
import MLX
import MLXLMCommon

/// The gated DeltaProduct recurrence of a Mistral Large 5 linear-attention layer.
///
/// For each token, the state `S` (shape `[B, H, Dv, Dk]`, float32) decays by the scalar gate
/// `g`, then takes `householderSteps` rank-1 delta updates
/// `S += beta_m (v_m - S k_m) k_m^T` with L2-normalized keys `k_m`. The output of the token is
/// `S q` with the L2-normalized query scaled by `Dk^-1/2`.
enum MistralLarge5GDPRecurrence {
    /// The epsilon that the L2 norm of a query or a key adds to the sum of the squares.
    static let normEps: Float = 1e-6

    /// The recurrence over the tokens of `q`.
    ///
    /// - Parameters:
    ///   - q: The queries, `[B, T, H, Dk]`.
    ///   - k: The keys, `[B, T, H, householderSteps, Dk]`.
    ///   - v: The values, `[B, T, H, householderSteps, Dv]`.
    ///   - g: The decay gates, `[B, T, H]`, float32.
    ///   - beta: The update strengths, `[B, T, H, householderSteps]`, float32.
    ///   - state: The state before the first token, `[B, H, Dv, Dk]`, or `nil` for zeros.
    ///   - mask: `[B, T]`, true at real tokens, or `nil` when no token is padding. A padding
    ///     token leaves the state as it is and gives a zero output.
    ///   - keepsAllStates: True to return the state after each token, `[B, T, H, Dv, Dk]`,
    ///     in place of the state after the last token.
    ///   - useKernel: False to take the MLX ops, which have a gradient; the Metal kernel has none.
    /// - Returns: The outputs, `[B, T, H, Dv]` in the dtype of `q`, and the state.
    static func callAsFunction(
        q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray,
        state: MLXArray?, mask: MLXArray?, keepsAllStates: Bool, useKernel: Bool
    ) -> (MLXArray, MLXArray) {
        let state = state ?? zeroState(q: q, v: v)
        if useKernel, canRun(keyDim: q.dim(3), valueDim: v.dim(-1)) {
            return run(
                Variant(hasMask: mask != nil, keepsAllStates: keepsAllStates),
                q: q, k: k, v: v, g: g, beta: beta, state: state,
                extraInputs: mask.map { [$0.asType(.bool)] } ?? [], extraTemplate: [])
        }
        return reference(
            q: q, k: k, v: v, g: g, beta: beta, state: state, mask: mask,
            keepsAllStates: keepsAllStates)
    }

    /// The recurrence with MLX ops, one token at a time: the reference of the kernel.
    static func reference(
        q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray,
        state: MLXArray, mask: MLXArray?, keepsAllStates: Bool
    ) -> (MLXArray, MLXArray) {
        let steps = q.dim(1)
        let householderSteps = k.dim(3)
        let scale = 1 / Float(q.dim(3)).squareRoot()
        var s = state.asType(.float32)
        var qf = q.asType(.float32)
        var kf = k.asType(.float32)
        let vf = v.asType(.float32)
        let gf = g.asType(.float32)
        let betaF = beta.asType(.float32)
        qf = qf * rsqrt((qf * qf).sum(axis: -1, keepDims: true) + normEps) * scale
        kf = kf * rsqrt((kf * kf).sum(axis: -1, keepDims: true) + normEps)

        var outputs: [MLXArray] = []
        var states: [MLXArray] = []
        for t in 0 ..< steps {
            let previous = s
            s = s * gf[0..., t, 0..., .newAxis, .newAxis]
            for m in 0 ..< householderSteps {
                let km = kf[0..., t, 0..., m, 0...]
                let prediction = (s * km[0..., 0..., .newAxis, 0...]).sum(axis: -1)
                let delta =
                    betaF[0..., t, 0..., m][0..., 0..., .newAxis]
                    * (vf[0..., t, 0..., m, 0...] - prediction)
                s = s + delta[0..., 0..., 0..., .newAxis] * km[0..., 0..., .newAxis, 0...]
            }
            var y = (s * qf[0..., t, 0..., .newAxis, 0...]).sum(axis: -1)
            if let mask {
                let real = mask[0..., t].asType(.bool)
                s = MLX.where(real[0..., .newAxis, .newAxis, .newAxis], s, previous)
                y = MLX.where(real[0..., .newAxis, .newAxis], y, MLXArray.zeros(like: y))
            }
            outputs.append(y)
            if keepsAllStates { states.append(s) }
        }
        let output = stacked(outputs, axis: 1).asType(q.dtype)
        return (output, keepsAllStates ? stacked(states, axis: 1) : s)
    }

    // MARK: - Metal kernel

    /// The body of the kernel: 8 lanes per value row, thus 4 rows per simdgroup of 32 lanes.
    /// The 8 lanes read a key in chunks of 32 numbers, 4 side by side for each lane.
    /// One threadgroup takes the value rows of one head: grid `(32 * Dv / 4, 1, B * H)`,
    /// threadgroup `(32 * Dv / 4, 1, 1)`. The state is `[B, H, Dv, Dk]`.
    private static let source = """
            uint lane = thread_index_in_simdgroup;
            uint row_in_sg = lane >> 3;
            uint rlane = lane & 7;
            uint v_row = simdgroup_index_in_threadgroup * 4 + row_in_sg;
            uint bh = threadgroup_position_in_grid.z;

            const uint T = q_shape[1];
            const uint HV = q_shape[2];
            const uint B_HV = q_shape[0] * HV;
            if (bh >= B_HV) return;

            uint b = bh / HV;
            uint h = bh % HV;

            const uint state_row_off = (bh * DV + v_row) * DK;
            float s[K_PER_LANE];
            for (uint c = 0; c < K_CHUNKS; ++c) {
                const uint base = state_row_off + c * 32 + rlane * 4;
                s[c * 4 + 0] = state_in[base + 0];
                s[c * 4 + 1] = state_in[base + 1];
                s[c * 4 + 2] = state_in[base + 2];
                s[c * 4 + 3] = state_in[base + 3];
            }

            const float q_scale = rsqrt(float(DK));
            const float eps = 1e-6f;

            for (uint t = 0; t < T; ++t) {
                const uint bth = (b * T + t) * HV + h;
        __MASK_CHECK__
                float g_val = g[bth];
                for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                    s[ki] *= g_val;
                }

                for (uint m = 0; m < H_STEPS; ++m) {
                    const uint bthm = bth * H_STEPS + m;
                    const uint k_base = bthm * DK;
                    float kv[K_PER_LANE];
                    float k_sq = 0.0f;
                    for (uint c = 0; c < K_CHUNKS; ++c) {
                        const uint off = k_base + c * 32 + rlane * 4;
                        float k0 = float(k[off + 0]);
                        float k1 = float(k[off + 1]);
                        float k2 = float(k[off + 2]);
                        float k3 = float(k[off + 3]);
                        kv[c * 4 + 0] = k0;
                        kv[c * 4 + 1] = k1;
                        kv[c * 4 + 2] = k2;
                        kv[c * 4 + 3] = k3;
                        k_sq = fma(k0, k0, fma(k1, k1, fma(k2, k2, fma(k3, k3, k_sq))));
                    }
                    k_sq += simd_shuffle_xor(k_sq, 4);
                    k_sq += simd_shuffle_xor(k_sq, 2);
                    k_sq += simd_shuffle_xor(k_sq, 1);
                    float k_inv = rsqrt(k_sq + eps);

                    float pred = 0.0f;
                    for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                        kv[ki] *= k_inv;
                        pred = fma(s[ki], kv[ki], pred);
                    }
                    pred += simd_shuffle_xor(pred, 4);
                    pred += simd_shuffle_xor(pred, 2);
                    pred += simd_shuffle_xor(pred, 1);

                    float delta = beta[bthm] * (float(v[bthm * DV + v_row]) - pred);
                    for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                        s[ki] = fma(delta, kv[ki], s[ki]);
                    }
                }

                const uint q_base = bth * DK;
                float qv[K_PER_LANE];
                float q_sq = 0.0f;
                for (uint c = 0; c < K_CHUNKS; ++c) {
                    const uint off = q_base + c * 32 + rlane * 4;
                    float q0 = float(q[off + 0]);
                    float q1 = float(q[off + 1]);
                    float q2 = float(q[off + 2]);
                    float q3 = float(q[off + 3]);
                    qv[c * 4 + 0] = q0;
                    qv[c * 4 + 1] = q1;
                    qv[c * 4 + 2] = q2;
                    qv[c * 4 + 3] = q3;
                    q_sq = fma(q0, q0, fma(q1, q1, fma(q2, q2, fma(q3, q3, q_sq))));
                }
                q_sq += simd_shuffle_xor(q_sq, 4);
                q_sq += simd_shuffle_xor(q_sq, 2);
                q_sq += simd_shuffle_xor(q_sq, 1);
                float q_inv = rsqrt(q_sq + eps) * q_scale;

                float acc = 0.0f;
                for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                    acc = fma(s[ki], qv[ki] * q_inv, acc);
                }
                acc += simd_shuffle_xor(acc, 4);
                acc += simd_shuffle_xor(acc, 2);
                acc += simd_shuffle_xor(acc, 1);
        __OUTPUT__
        __STEP_STORE__
            }
        __FINAL_STORE__
        """

    /// Stores the state after token `t` in its row of `state_out`, `[B, T, H, Dv, Dk]`.
    private static let stepStore = """
                {
                    const uint step_row_off = (bth * DV + v_row) * DK;
                    for (uint c = 0; c < K_CHUNKS; ++c) {
                        const uint sbase = step_row_off + c * 32 + rlane * 4;
                        state_out[sbase + 0] = s[c * 4 + 0];
                        state_out[sbase + 1] = s[c * 4 + 1];
                        state_out[sbase + 2] = s[c * 4 + 2];
                        state_out[sbase + 3] = s[c * 4 + 3];
                    }
                }
        """

    /// Stores the state after the last token in `state_out`, `[B, H, Dv, Dk]`.
    private static let finalStore = """
            for (uint c = 0; c < K_CHUNKS; ++c) {
                const uint base = state_row_off + c * 32 + rlane * 4;
                state_out[base + 0] = s[c * 4 + 0];
                state_out[base + 1] = s[c * 4 + 1];
                state_out[base + 2] = s[c * 4 + 2];
                state_out[base + 3] = s[c * 4 + 3];
            }
        """

    /// Skips a padding token: a zero output, and the state as it was.
    private static let maskCheck = """
                if (!mask[b * T + t]) {
                    if (rlane == 0) {
                        y[bth * DV + v_row] = T_IO(0.0f);
                    }
        __MASK_STEP_STORE__
                    continue;
                }
        """

    /// Writes the output of the token, `[B, T, H, Dv]`.
    private static let plainOutput = """
                if (rlane == 0) {
                    y[bth * DV + v_row] = T_IO(acc);
                }
        """

    /// Writes the normalized output of the token, `[B, T, H, Dv]`: the first SIMD group of the
    /// head gates its values with `silu(gate)` in float32 and divides them by their RMS.
    private static let normalizedOutput = """
                if (rlane == 0) {
                    head_values[v_row] = float(T_IO(acc));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simdgroup_index_in_threadgroup == 0) {
                    const device T_IO* gate =
                        qkv_gate + (b * T + t) * GATE_ROW + GATE_ROW - HV * DV + h * DV;
                    float gated[DV / SIMD_WIDTH];
                    float squares = 0.0f;
                    for (uint n = 0; n < DV / SIMD_WIDTH; n++) {
                        const uint i = lane + SIMD_WIDTH * n;
                        const float x = float(gate[i]);
                        const float e = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                        const float silu = x * (x < 0.0f ? e : 1.0f - e);
                        gated[n] = head_values[i] * silu;
                        squares += gated[n] * gated[n];
                    }
                    squares = simd_sum(squares);
                    const float inv = metal::precise::rsqrt(squares / DV + norm_eps[0]);
                    for (uint n = 0; n < DV / SIMD_WIDTH; n++) {
                        const uint i = lane + SIMD_WIDTH * n;
                        y[bth * DV + i] =
                            T_IO(float(gated[n] * inv) * float(norm_weight[h * DV + i]));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
        """

    /// The kernel variant for a mask, an output norm and a state output.
    private struct Variant: Hashable {
        var hasMask = false
        var normalizes = false
        let keepsAllStates: Bool

        var kernel: MLXFast.MLXFastKernel {
            let step = keepsAllStates ? stepStore : ""
            let mask =
                hasMask ? maskCheck.replacingOccurrences(of: "__MASK_STEP_STORE__", with: step) : ""
            let body =
                (normalizes ? "    threadgroup float head_values[DV];\n" : "")
                + source
                .replacingOccurrences(of: "__MASK_CHECK__", with: mask)
                .replacingOccurrences(
                    of: "__OUTPUT__", with: normalizes ? normalizedOutput : plainOutput
                )
                .replacingOccurrences(of: "__STEP_STORE__", with: step)
                .replacingOccurrences(of: "__FINAL_STORE__", with: keepsAllStates ? "" : finalStore)
            let name =
                "mistral_large5_gdp" + (hasMask ? "_masked" : "") + (normalizes ? "_norm" : "")
                + (keepsAllStates ? "_states" : "")
            return MLXFast.metalKernel(
                name: name,
                inputNames: ["q", "k", "v", "g", "beta", "state_in"] + (hasMask ? ["mask"] : [])
                    + (normalizes ? ["qkv_gate", "norm_weight", "norm_eps"] : []),
                outputNames: ["y", "state_out"], source: body,
                header: metalSimdWidthDeclaration)
        }
    }

    /// The kernel variants, made at first use.
    private static let kernels: [Variant: MLXFast.MLXFastKernel] = {
        let variants = [false, true].flatMap { keeps in
            [
                Variant(keepsAllStates: keeps), Variant(hasMask: true, keepsAllStates: keeps),
                Variant(normalizes: true, keepsAllStates: keeps),
            ]
        }
        return Dictionary(uniqueKeysWithValues: variants.map { ($0, $0.kernel) })
    }()

    /// Tells if the kernels take keys of `keyDim` and values of `valueDim`: whole SIMD widths of
    /// a key, and the value rows of one head in one threadgroup.
    private static func canRun(keyDim: Int, valueDim: Int) -> Bool {
        Device.defaultDevice().deviceType == .gpu && keyDim % 32 == 0 && valueDim % 4 == 0
            && valueDim <= 128
    }

    /// Tells if ``normalized(q:k:v:g:beta:state:qkvGate:normWeight:normEps:keepsAllStates:)``
    /// takes keys of `keyDim` and values of `valueDim`.
    static func canNormalize(keyDim: Int, valueDim: Int) -> Bool {
        canRun(keyDim: keyDim, valueDim: valueDim) && valueDim % metalSimdWidth == 0
    }

    /// The recurrence without a padding mask in evaluation mode, with the gated RMSNorm of its
    /// output in the same pass: `y * silu(gate)` in float32, divided by its RMS over each head,
    /// times `normWeight`.
    ///
    /// - Parameters:
    ///   - q, k, v, g, beta, state, keepsAllStates: See ``callAsFunction(q:k:v:g:beta:state:mask:keepsAllStates:useKernel:)``.
    ///   - qkvGate: The `wqkv_gate` output, `[B, T, width]`; the gate is its last `H * Dv` values.
    ///   - normWeight: The norm weight, `[H * Dv]`.
    ///   - normEps: The epsilon of the norm, float32 `[1]`.
    /// - Returns: The normalized outputs, `[B, T, H, Dv]` in the dtype of `q`, and the state.
    static func normalized(
        q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray?,
        qkvGate: MLXArray, normWeight: MLXArray, normEps: MLXArray, keepsAllStates: Bool
    ) -> (MLXArray, MLXArray) {
        run(
            Variant(normalizes: true, keepsAllStates: keepsAllStates),
            q: q, k: k, v: v, g: g, beta: beta,
            state: state ?? zeroState(q: q, v: v), extraInputs: [qkvGate, normWeight, normEps],
            extraTemplate: [("GATE_ROW", qkvGate.dim(-1))])
    }

    /// The state before the first token, `[B, H, Dv, Dk]`.
    private static func zeroState(q: MLXArray, v: MLXArray) -> MLXArray {
        MLXArray.zeros([q.dim(0), q.dim(2), v.dim(-1), q.dim(3)], dtype: .float32)
    }

    /// One run of the kernel of `variant`.
    private static func run(
        _ variant: Variant, q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray,
        state: MLXArray, extraInputs: [MLXArray], extraTemplate: [(String, any KernelTemplateArg)]
    ) -> (MLXArray, MLXArray) {
        let batch = q.dim(0)
        let steps = q.dim(1)
        let heads = q.dim(2)
        let keyDim = q.dim(3)
        let valueDim = v.dim(-1)
        let threads = metalSimdWidth * valueDim / 4
        // The kernel copies an input that is not row contiguous. `contiguous` would also copy
        // the queries, keys and values of one token, which are contiguous slices of one array.
        let outputs = kernels[variant]!(
            [q, k, v, g.asType(.float32), beta.asType(.float32), state.asType(.float32)]
                + extraInputs,
            template: [
                ("T_IO", q.dtype),
                ("DV", valueDim),
                ("DK", keyDim),
                ("H_STEPS", k.dim(3)),
                ("K_PER_LANE", keyDim / 8),
                ("K_CHUNKS", keyDim / 32),
            ] + extraTemplate,
            grid: (threads, 1, batch * heads),
            threadGroup: (threads, 1, 1),
            outputShapes: [
                [batch, steps, heads, valueDim],
                [batch] + (variant.keepsAllStates ? [steps] : []) + [heads, valueDim, keyDim],
            ],
            outputDTypes: [q.dtype, .float32])
        return (outputs[0], outputs[1])
    }
}
