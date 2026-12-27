// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon
import MLXScriptedLM

/// An MLX error that a test puts into a forward pass.
public enum MLXFault {

    /// A kernel that Metal cannot build.
    private static let brokenKernel = MLXFast.metalKernel(
        name: "mlx_fault", inputNames: ["input"], outputNames: ["output"],
        source: "this is not a kernel;")

    /// `array` after a kernel that cannot be built. The graph is correct, and its evaluation
    /// reports the error.
    ///
    /// - Parameter array: The array that the evaluation fails to give.
    /// - Returns: The array to evaluate, with the shape and the type of `array`.
    public static func failingEvaluation(of array: MLXArray) -> MLXArray {
        brokenKernel(
            [array], grid: (1, 1, 1), threadGroup: (1, 1, 1), outputShapes: [array.shape],
            outputDTypes: [array.dtype])[0]
    }
}

/// A model whose forward pass number ``failingPass`` ends in an MLX error, one time.
public final class FaultyLanguageModel: ForwardingLanguageModel, @unchecked Sendable {

    /// The forward pass that fails, counted from zero over the life of the model.
    private let failingPass: Int

    private var passCount = 0

    /// - Parameters:
    ///   - wrapped: The model that computes every other forward pass.
    ///   - failingPass: The pass that fails, counted from zero.
    public init(wrapping wrapped: any LanguageModel, failingPass: Int) {
        self.failingPass = failingPass
        super.init(wrapping: wrapped)
    }

    /// Whether the pass that starts now is the failing one.
    private func startPass() -> Bool {
        defer { passCount += 1 }
        return passCount == failingPass
    }

    public override func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let output = super.callAsFunction(input, cache: cache, state: state)
        guard startPass() else { return output }
        return LMOutput(logits: MLXFault.failingEvaluation(of: output.logits), state: output.state)
    }

    public override func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let output = super.nextTokenLogits(input, cache: cache, state: state)
        guard startPass() else { return output }
        return LMOutput(logits: MLXFault.failingEvaluation(of: output.logits), state: output.state)
    }
}
