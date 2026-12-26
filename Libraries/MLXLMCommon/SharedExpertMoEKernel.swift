// Copyright © 2026 Apple Inc.
//
// Metal kernels for a mixture of experts with a shared expert behind a sigmoid gate.
//
// MLX runs the block as eight matmuls and a chain of casts, activations, products, a softmax and
// a reduction, most of which wait for the one before. Here it is four passes:
//
//  1. the router logits, with the logit of the shared gate as one more row;
//  2. the top experts, ``fusedRouterTopK(selection:values:k:normalize:order:)``;
//  3. the activated `silu(gate) * up` of every chosen expert and of the shared one;
//  4. their down projections and the weighted sum.
//
// The shared expert is thus one more slot after the chosen ones. This plan, and the threadgroup
// of the last pass with one SIMD group for each slot, follow the `resident_*` kernels of
// inferrax (github.com/erfanzar/inferrax, MIT; see ACKNOWLEDGMENTS.md).
//
// The kernels compute in float32 and round only the output, where the operations they replace
// round each step to the dtype of the input. The results are thus not the same bits, but nearer
// to the exact ones.

import MLX
import MLXNN

/// A mixture of quantized experts with a shared expert, for the few rows of a decode step or of
/// a speculative verify.
package struct SharedExpertMoEKernel {

    /// The most rows a call takes, the same as for the other kernels of a verify: a token has
    /// the same bits in every call up to this limit.
    package static let maxRows = HyperConnectionMixKernel.maxRows

    /// The most experts a token chooses. Each has a SIMD group in the threadgroup of a down
    /// projection, and so has the shared expert.
    private static let mostChosen = maxFusedRouterExperts / metalSimdWidth - 1

    /// The SIMD groups of a threadgroup of the router and of the activations. Each works on its
    /// own.
    private static let independentGroups = 4

    /// The output rows of a threadgroup of the down projection.
    private static let downRows = 2

    /// `expertRow`: the place of an output row of an expert in the weights of a projection, the
    /// one thing the kernels know of where an expert lies.
    ///
    /// `activatedRow<BITS, GROUP>`: number `row` of `silu(gate(x)) * up(x)`.
    private static let header =
        RowDot.header + """
            inline size_t expertRow(uint expert, uint rows, uint row) {
                return size_t(expert) * rows + row;
            }

            template <int BITS, int GROUP, typename X, typename S>
            inline float activatedRow(
                const device uint32_t* gate_w, const device S* gate_s, const device S* gate_b,
                const device uint32_t* up_w, const device S* up_s, const device S* up_b,
                size_t row, uint columns, const device X* x, uint lane) {
                float gate = rowDot<BITS, GROUP>(
                    gate_w, gate_s, gate_b, row, columns, x, lane);
                float up = rowDot<BITS, GROUP>(up_w, up_s, up_b, row, columns, x, lane);
                return gate / (1 + metal::exp(-gate)) * up;
            }

            """

    /// SIMD group `(row, token)` computes one router logit, or after them the shared logit.
    private static let routerSource = """
        uint row = thread_position_in_grid.x / SIMD_WIDTH;
        uint token = thread_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        const device T* input = x + size_t(token) * WIDTH;
        if (row < EXPERTS) {
            float logit = rowDot<ROUTER_BITS, ROUTER_GROUP>(
                router_w, router_s, router_b, row, WIDTH, input, lane);
            if (lane == 0) { logits[size_t(token) * EXPERTS + row] = logit; }
        } else {
            float logit = rowDot<GATE_BITS, GATE_GROUP>(
                gate_w, gate_s, gate_b, 0, WIDTH, input, lane);
            if (lane == 0) { shared_logit[token] = logit; }
        }
        """

    /// SIMD group `(row, slot, token)` computes one number of the activation of one expert.
    private static let activationSource = """
        uint row = thread_position_in_grid.x / SIMD_WIDTH;
        uint slot = thread_position_in_grid.y;
        uint token = thread_position_in_grid.z;
        uint lane = thread_index_in_simdgroup;
        const device T* input = x + size_t(token) * WIDTH;
        float number = slot < CHOSEN
            ? activatedRow<EXPERT_BITS, EXPERT_GROUP>(
                gate_w, gate_s, gate_b, up_w, up_s, up_b,
                expertRow(experts[token * CHOSEN + slot], HIDDEN, row), WIDTH, input, lane)
            : activatedRow<SHARED_BITS, SHARED_GROUP>(
                shared_gate_w, shared_gate_s, shared_gate_b, shared_up_w, shared_up_s,
                shared_up_b, row, WIDTH, input, lane);
        if (lane == 0) {
            activated[(size_t(token) * (CHOSEN + 1) + slot) * HIDDEN + row] = number;
        }
        """

    /// Threadgroup `(block, token)` computes `ROWS` numbers of the output of one token, with one
    /// SIMD group for each expert.
    private static let downSource = """
        uint first = threadgroup_position_in_grid.x * ROWS;
        uint token = threadgroup_position_in_grid.y;
        uint slot = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        const device float* input =
            activated + (size_t(token) * (CHOSEN + 1) + slot) * HIDDEN;
        threadgroup float parts[CHOSEN + 1][ROWS];

        for (uint r = 0; r < ROWS; r++) {
            float part = slot < CHOSEN
                ? rowDot<EXPERT_BITS, EXPERT_GROUP>(
                    down_w, down_s, down_b,
                    expertRow(experts[token * CHOSEN + slot], WIDTH, first + r), HIDDEN, input,
                    lane)
                : rowDot<SHARED_BITS, SHARED_GROUP>(
                    shared_down_w, shared_down_s, shared_down_b, first + r, HIDDEN, input, lane);
            if (lane == 0) { parts[slot][r] = part; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (slot == 0 && lane < ROWS) {
            float peak = -INFINITY;
            for (uint e = 0; e < CHOSEN; e++) {
                peak = max(peak, float(scores[token * CHOSEN + e]));
            }
            float mass = 0, sum = 0;
            for (uint e = 0; e < CHOSEN; e++) {
                float weight = metal::exp(scores[token * CHOSEN + e] - peak);
                mass += weight;
                sum += weight * parts[e][lane];
            }
            out[size_t(token) * WIDTH + first + lane] = static_cast<T>(
                sum / mass + parts[CHOSEN][lane] / (1 + metal::exp(-shared_logit[token])));
        }
        """

    /// The input names of the packed weights of `projection`.
    private static func names(_ projection: String) -> [String] {
        ["w", "s", "b"].map { "\(projection)_\($0)" }
    }

    private static let routerKernel = MLXFast.metalKernel(
        name: "shared_expert_moe_router", inputNames: ["x"] + names("router") + names("gate"),
        outputNames: ["logits", "shared_logit"], source: routerSource,
        header: RowDot.header)

    private static let activationKernel = MLXFast.metalKernel(
        name: "shared_expert_moe_activation",
        inputNames: ["x", "experts"] + names("gate") + names("up") + names("shared_gate")
            + names("shared_up"),
        outputNames: ["activated"], source: activationSource, header: header)

    private static let downKernel = MLXFast.metalKernel(
        name: "shared_expert_moe_down",
        inputNames: ["activated", "experts", "scores", "shared_logit"] + names("down")
            + names("shared_down"),
        outputNames: ["out"], source: downSource, header: header)

    /// The experts each token chooses.
    private let chosen: Int
    private let router: RowDot.Weights
    private let sharedGate: RowDot.Weights
    private let experts: GatedWeights
    private let shared: GatedWeights

    /// The packed weights of `down(silu(gate(x)) * up(x))`.
    private struct GatedWeights {
        let gate: RowDot.Weights
        let up: RowDot.Weights
        let down: RowDot.Weights

        /// The weights, or `nil` when a projection cannot be read or the three do not have one
        /// format and fitting shapes.
        init?(
            width: Int, hidden: Int, gate: RowDot.Weights?, up: RowDot.Weights?,
            down: RowDot.Weights?
        ) {
            guard let gate, let up, let down, gate.rows == hidden, up.rows == hidden,
                down.rows == width,
                [up, down].allSatisfy({
                    ($0.bits, $0.groupSize) == (gate.bits, gate.groupSize)
                })
            else { return nil }
            (self.gate, self.up, self.down) = (gate, up, down)
        }
    }

    /// The kernels of a block, or `nil` when they cannot read its layers:
    ///
    /// - The default device is not the GPU.
    /// - ``RowDot/Weights`` cannot read a projection: it is not a plain affine one of 4 or 8 bits,
    ///   it has a bias, its scales are not of `dtype` or are too few, or its groups do not fill
    ///   the SIMD lanes. The router and the shared gate may also be dense, as some checkpoints
    ///   keep them.
    /// - The projections of the experts, or those of the shared expert, differ in format.
    /// - The shapes do not fit: a width that does not fill the SIMD groups, a shared expert of
    ///   another inner width than the experts, a shared gate of more than one row, or a router
    ///   that does not score each expert once.
    /// - The experts are a subclass of ``SwitchGLU``, or their activation is not `silu`.
    /// - A token chooses more experts than the kernels take, or the block has more experts than
    ///   a threadgroup has threads.
    ///
    /// The inner width is that of the packed rows, not the one the layers were made with: a
    /// process of a tensor-parallel group holds a slice of it.
    ///
    /// - Parameters:
    ///   - chosen: The experts each token chooses.
    ///   - dtype: The dtype of the input, and of the scales or the dense weight of every projection.
    ///   - router: The projection of the input to the logit of each expert.
    ///   - sharedGate: The projection of the input to the logit of the shared expert.
    ///   - experts: The experts.
    ///   - shared: The projections of the shared expert.
    package init?(
        chosen: Int, dtype: DType, router: Linear, sharedGate: Linear, experts: SwitchGLU,
        shared: (gate: Linear, up: Linear, down: Linear)
    ) {
        let width = experts.inputDims
        guard Device.defaultDevice().deviceType == .gpu, type(of: experts) == SwitchGLU.self,
            experts.isSiluGated,
            (1 ... Self.mostChosen).contains(chosen), width.isMultiple(of: Self.downRows),
            let router = RowDot.Weights(packedOrDense: router, columns: width, dtype: dtype),
            (chosen ... maxFusedRouterExperts).contains(router.rows),
            router.rows == experts.numExperts,
            let sharedGate = RowDot.Weights(
                packedOrDense: sharedGate, columns: width, dtype: dtype),
            sharedGate.rows == 1,
            let gate = RowDot.Weights(experts.gateProj, columns: width, dtype: dtype),
            case let hidden = gate.rows,
            let experts = GatedWeights(
                width: width, hidden: hidden, gate: gate,
                up: .init(experts.upProj, columns: width, dtype: dtype),
                down: .init(experts.downProj, columns: hidden, dtype: dtype)),
            let shared = GatedWeights(
                width: width, hidden: hidden,
                gate: .init(shared.gate, columns: width, dtype: dtype),
                up: .init(shared.up, columns: width, dtype: dtype),
                down: .init(shared.down, columns: hidden, dtype: dtype))
        else { return nil }
        self.chosen = chosen
        self.router = router
        self.sharedGate = sharedGate
        self.experts = experts
        self.shared = shared
    }

    /// The output of the block, or `nil` for an input the kernels do not take: no rows or more
    /// than ``maxRows``, a last dimension other than the width of the block, or a dtype other
    /// than the one the kernels were made for.
    ///
    /// - Parameter x: The input, `[..., width]`, of the dtype of the kernels.
    /// - Returns: The softmax-weighted sum of the chosen experts plus the gated shared expert,
    ///   of the shape and dtype of `x`.
    package func callAsFunction(_ x: MLXArray) -> MLXArray? {
        let (width, hidden) = (experts.down.rows, experts.gate.rows)
        let rows = x.size / width
        guard (1 ... Self.maxRows).contains(rows), x.dim(-1) == width,
            x.dtype == experts.gate.arrays[1].dtype
        else { return nil }

        let independent = (Self.independentGroups * metalSimdWidth, 1, 1)
        let logits = Self.routerKernel(
            [x] + router.arrays + sharedGate.arrays,
            template: router.template("ROUTER_") + sharedGate.template("GATE_") + [
                ("T", x.dtype), ("WIDTH", width), ("EXPERTS", router.rows),
            ],
            grid: ((router.rows + 1) * metalSimdWidth, rows, 1), threadGroup: independent,
            outputShapes: [[rows, router.rows], [rows]], outputDTypes: [.float32, .float32])
        let (indices, scores) = fusedRouterTopK(
            selection: logits[0], values: logits[0], k: chosen, normalize: false,
            order: .ascending)

        let shape: [(String, any KernelTemplateArg)] =
            experts.gate.template("EXPERT_") + shared.gate.template("SHARED_") + [
                ("T", x.dtype), ("WIDTH", width), ("HIDDEN", hidden), ("CHOSEN", chosen),
            ]
        let slots = chosen + 1
        let activated = Self.activationKernel(
            [x, indices] + experts.gate.arrays + experts.up.arrays + shared.gate.arrays
                + shared.up.arrays,
            template: shape, grid: (hidden * metalSimdWidth, slots, rows),
            threadGroup: independent, outputShapes: [[rows, slots, hidden]],
            outputDTypes: [.float32])[0]
        let threads = slots * metalSimdWidth
        return Self.downKernel(
            [activated, indices, scores, logits[1]] + experts.down.arrays + shared.down.arrays,
            template: shape + [("ROWS", Self.downRows)],
            grid: (width / Self.downRows * threads, rows, 1), threadGroup: (threads, 1, 1),
            outputShapes: [x.shape], outputDTypes: [x.dtype])[0]
    }
}
