// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
// `_version: 2` gates on the FoundationModels *framework* major version, which
// is 1.4.x on the macOS/iOS 26 SDK and 2.0.x on 27. The third-party-model
// surface this adapter uses (`LanguageModel`, `LanguageModelCapabilities`, the
// generic `LanguageModelSession(model:)` init) only exists on the 27 SDK, so
// this excludes the whole adapter from older SDKs where those symbols are
// absent. A plain `canImport(FoundationModels)` is insufficient — the module
// also ships in 26 — and `@available` cannot help, since it gates runtime
// availability, not the compile-time presence of a symbol in the SDK.
#if canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import MLXLMCommon
import MLX
import MLXGuidedGeneration

// MARK: - Generation paths

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
extension MLXLanguageModel.Executor {
    /// The identifier of one transcript entry of a turn. Each entry kind has
    /// a type of its own, thus a response, a reasoning and a tool-calls entry
    /// identifier cannot be swapped without a compile error.
    protocol EntryID: Sendable {
        /// - Parameter rawValue: The identifier the channel events carry.
        init(rawValue: String)
    }

    /// The transcript entry that the response text, the metadata and the
    /// usage of one turn go to; `rawValue` is the identifier the channel
    /// events carry.
    struct ResponseEntryID: EntryID { let rawValue: String }
    /// The transcript entry that the reasoning text of one turn goes to.
    struct ReasoningEntryID: EntryID { let rawValue: String }
    /// The transcript entry that the tool calls of one turn go to.
    struct ToolCallsEntryID: EntryID { let rawValue: String }

    /// Appends response text to the response entry.
    ///
    /// - Parameters:
    ///   - text: The text to append.
    ///   - entryID: The response entry.
    ///   - channel: The channel to send the event into.
    static func emitResponse(
        _ text: String, entryID: ResponseEntryID,
        into channel: LanguageModelExecutorGenerationChannel
    ) async {
        await emit(text: text, entryID: entryID.rawValue, destination: .response, into: channel)
    }

    /// Appends reasoning text to the reasoning entry.
    ///
    /// - Parameters:
    ///   - text: The text to append.
    ///   - entryID: The reasoning entry.
    ///   - channel: The channel to send the event into.
    static func emitReasoning(
        _ text: String, entryID: ReasoningEntryID,
        into channel: LanguageModelExecutorGenerationChannel
    ) async {
        await emit(text: text, entryID: entryID.rawValue, destination: .reasoning, into: channel)
    }

    /// Marks the response entry as incomplete output: the generation was
    /// cut off, or its output was dropped, before the answer completed.
    ///
    /// - Parameters:
    ///   - entryID: The response entry.
    ///   - channel: The channel to send the metadata into.
    static func emitIncompleteOutput(
        entryID: ResponseEntryID, into channel: LanguageModelExecutorGenerationChannel
    ) async {
        await emitMetadata(["incompleteOutput": true], entryID: entryID.rawValue, into: channel)
    }

    /// Sends the usage of one pass to the response entry.
    ///
    /// - Parameters:
    ///   - input: The input half of the usage.
    ///   - output: The output half of the usage.
    ///   - entryID: The response entry.
    ///   - channel: The channel to send the usage into.
    static func emitUsage(
        input: LanguageModelExecutorGenerationChannel.Usage.Input,
        output: LanguageModelExecutorGenerationChannel.Usage.Output,
        entryID: ResponseEntryID,
        into channel: LanguageModelExecutorGenerationChannel
    ) async {
        await emitUsage(input: input, output: output, entryID: entryID.rawValue, into: channel)
    }

    /// Sends one tool call to the tool-calls entry.
    ///
    /// - Parameters:
    ///   - id: The tool-call identifier.
    ///   - name: The name of the tool.
    ///   - arguments: The arguments JSON of the call.
    ///   - entryID: The tool-calls entry.
    ///   - channel: The channel to send the tool call into.
    static func emitToolCall(
        id: String, name: String, arguments: String, entryID: ToolCallsEntryID,
        into channel: LanguageModelExecutorGenerationChannel
    ) async {
        await emitToolCall(
            id: id, name: name, arguments: arguments, entryID: entryID.rawValue,
            into: channel)
    }

    /// Runs the tool path of one generation turn — fresh turns and
    /// continuations alike.
    ///
    /// Allowed mode uses native generation so the model can answer or
    /// call a tool; required mode constrains generation to a real tool
    /// call.
    ///
    /// A tool body can start a second generation on this same model.
    /// This executor releases the model container BEFORE the SDK runs a
    /// tool body: the caller's `perform` closure sends the tool-call
    /// delta, then it returns, and each continuation round opens its
    /// own `perform`. Thus the container lock covers one generation. It
    /// does not cover a complete turn with the tool rounds of that
    /// turn. `ToolBodyContainerReentryTests` and
    /// `ToolBodyContainerReentryRealModelTests` guard this guarantee.
    ///
    /// - Parameters:
    ///   - request: The generation request for this turn
    ///   - messages: The chat messages the tool-aware prompt renders from
    ///   - enabledToolDefinitions: The tool definitions this turn exposes
    ///   - toolCallingMode: The resolved tool-calling mode
    ///   - schemaJSON: The encoded response schema, when the request carries one
    ///   - schemaInput: Makes the prompt of the schema pass, rendered without tool awareness;
    ///     only the schema fallback calls it
    ///   - resolved: The resolver-patched configuration
    ///   - declaresReasoning: Whether `.reasoning` was declared at init
    ///   - modelID: The model identifier the constraint caches key on
    ///   - requestedMaxTokens: The caller's token budget, when set
    ///   - samplingConfiguration: The translated sampling mode
    ///   - entryID: The transcript entry id for response events
    ///   - toolCallsEntryID: The transcript entry id for tool-call events
    ///   - reasoningEntryID: The transcript entry id for reasoning events
    ///   - promptCache: The session's prompt-cache slot
    ///   - speculation: The MTP drafter the turn speculates with, or nil
    ///   - context: The loaded model context
    ///   - channel: The channel to send response events into
    func runToolGeneration(
        request: LanguageModelExecutorGenerationRequest,
        messages: [Chat.Message],
        enabledToolDefinitions: [Transcript.ToolDefinition],
        toolCallingMode: GenerationOptions.ToolCallingMode,
        schemaJSON: String?,
        schemaInput: () async throws -> GuidedPrompt,
        resolved: ModelConfiguration,
        declaresReasoning: Bool,
        modelID: String,
        requestedMaxTokens: Int?,
        samplingConfiguration: MLXSamplingConfiguration?,
        entryID: ResponseEntryID,
        toolCallsEntryID: ToolCallsEntryID,
        reasoningEntryID: ReasoningEntryID,
        promptCache: ExecutorPromptCacheSlot,
        speculation: MTPSpeculation?,
        context: ModelContext,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        // Re-render using the model's native tool-aware chat
        // template (Qwen/Llama/Phi/Gemma all ship one in their
        // tokenizer_config.json). This is what teaches the model
        // *what* tools exist and how to decide between them; the
        // grammar constraint below only enforces the *shape* of
        // whatever tool call it emits.
        // Think-then-call is gated to the enable_thinking
        // family (Qwen3/QwQ): their template both renders the tool
        // block AND honors `enable_thinking`. R1-style `.alwaysOn`
        // models are tool-blind (template ignores `tools:`), so
        // they fall through to the single-phase path unchanged;
        // thinking-disabled requests stay single-phase too.
        //
        // An unspecified level resolves through the template's own
        // `defaultOn`, exactly as the prompt does below. If the two
        // disagree the phase asks for reasoning the prompt suppressed,
        // burning `maxTokens` without producing a tool call.
        let thinkThenCallConfig: ReasoningConfig? = {
            guard declaresReasoning,
                let reasoningConfig = resolved.reasoningConfig,
                case .templateFlag(_, let defaultOn, _) = reasoningConfig.promptStrategy,
                Self.thinkingEnabled(
                    for: request.contextOptions.reasoningLevel, defaultOn: defaultOn)
            else { return nil }
            return reasoningConfig
        }()
        // Routing keys on the declaration alone, never on the level: a
        // model can open its channel even when the template was told
        // not to think, as Gemma 4 does on the post-tool turns this
        // path serves. Deriving this from `thinkThenCallConfig` would
        // leave those markers in the answer.
        let routedReasoningConfig: ReasoningConfig? =
            declaresReasoning ? resolved.reasoningConfig : nil
        // Thread `enable_thinking` through the tool-aware template
        // so the prompt's thinking state matches how we drive
        // generation. For a toggleable model (`.templateFlag`, e.g.
        // Qwen3 whose `enable_thinking` defaults ON) the effective
        // value is:
        //   - reasoning declared: honor the requested level
        //     (default ON), and the think-then-call phase below
        //     lets the model reason before the grammar constrains it;
        //   - reasoning NOT declared: force thinking OFF, mirroring
        //     the unconstrained path's suppression (see
        //     `ReasoningPlan.suppressedInput`).
        // Forcing OFF here is load-bearing for both modes. Native
        // `.allowed` generation would otherwise surface undeclared
        // reasoning through response/tool parsing. In `.required`,
        // the grammar forces tool-call JSON from the first token, so
        // a thinking-primed model cannot emit its `<think>` block and
        // greedy decoding of unconstrained developer tool string
        // arguments can degenerate (Qwen: "1234567890...").
        // `.alwaysOn` models with reasoning undeclared were already
        // rejected by the capability gate above; `.none`/no-config
        // models take no context. A strategy that renders thinking off
        // as a closed block (Qwen 3.5) keeps the flag on and closes the
        // block after the render (`ThinkingRender`).
        let toolAwareRender: ThinkingRender
        if let config = resolved.reasoningConfig,
            case .templateFlag = config.promptStrategy
        {
            let enabled =
                declaresReasoning
                ? Self.thinkingEnabled(for: request.contextOptions.reasoningLevel)
                : false
            toolAwareRender = try ThinkingRender(
                config: config, thinkingEnabled: enabled,
                effort: Self.reasoningEffort(for: request.contextOptions.reasoningLevel))
        } else {
            toolAwareRender = ThinkingRender()
        }
        if ToolCallingModeResolution.usesAllowedBehavior(toolCallingMode) {
            try await runAllowedToolTurn(
                request: request,
                messages: messages,
                enabledToolDefinitions: enabledToolDefinitions,
                toolAwareRender: toolAwareRender,
                routedReasoningConfig: routedReasoningConfig,
                schemaJSON: schemaJSON,
                schemaInput: schemaInput,
                modelID: modelID,
                requestedMaxTokens: requestedMaxTokens,
                samplingConfiguration: samplingConfiguration,
                entryID: entryID,
                toolCallsEntryID: toolCallsEntryID,
                reasoningEntryID: reasoningEntryID,
                promptCache: promptCache,
                speculation: speculation,
                context: context,
                channel: channel)
            return
        }
        // A framed token protocol writes tool calls only in its own frames: the
        // required turn constrains the call to the frame of the model, or
        // refuses the protocol before it generates.
        let frame: RequiredToolCallFrame
        do {
            frame = try RequiredToolCallFrame(format: resolved.toolCallFormat)
        } catch let unsupported as RequiredToolCallFrame.UnsupportedFormat {
            throw Self.unsupportedCapability(.toolCalling, unsupported.description)
        }
        // A frame that opens the thinking for the model thinks before every
        // call, at the rendered effort, even when the caller declared no
        // reasoning; its thinking frames stream as reasoning, as the frame
        // decoder streams them on the allowed path.
        let requiredThinkThenCallConfig =
            thinkThenCallConfig
            ?? (frame.reasoningOpenerMarkers.isEmpty ? nil : resolved.reasoningConfig)
        try await runRequiredToolTurn(
            request: request,
            messages: messages,
            enabledToolDefinitions: enabledToolDefinitions,
            frame: frame,
            toolAwareRender: toolAwareRender,
            thinkThenCallConfig: requiredThinkThenCallConfig,
            modelID: modelID,
            requestedMaxTokens: requestedMaxTokens,
            samplingConfiguration: samplingConfiguration,
            entryID: entryID,
            toolCallsEntryID: toolCallsEntryID,
            reasoningEntryID: reasoningEntryID,
            promptCache: promptCache,
            speculation: speculation,
            context: context,
            channel: channel)
    }

    /// The end of a pass that the executor ends before its generation ends: a framed protocol
    /// decoder that reads the end of its frame, or a tool-call reasoning phase whose reasoning
    /// closes.
    ///
    /// The pass stops the generation, then reads the stream to its end and drops the tokens
    /// after the stop: the last event of the stream is the completion of the pass, which carries
    /// its usage and its MTP counts.
    ///
    /// The output usage of the pass counts every token the generation produced, the dropped
    /// tail included: the generation fed those tokens to the caches before the stop reached
    /// it, so the prompt-cache ledger holds them, and the usage follows the ledger.
    struct ProtocolPassStop {
        /// Whether the pass has ended.
        private(set) var hasStopped = false

        /// Ends the pass and stops its generation.
        ///
        /// - Parameter task: The generation task of the pass.
        mutating func end<Success>(_ task: Task<Success, Never>) {
            hasStopped = true
            task.cancel()
        }
    }

    /// Runs allowed tool mode: native generation over the tool-aware
    /// prompt, so the model can answer in text or call a tool.
    ///
    /// The answer goes out while the model writes it, and the calls after the generation. What
    /// the model wrote beside its calls is part of its answer: the response entry of the turn
    /// stands before its tool-calls entry in the transcript. A typed answer has no place for it:
    /// the framework decodes each response text of a request with a schema, and throws on prose.
    ///
    /// The prompt goes through the model's UserInputProcessor (like the
    /// unconstrained and guided paths) instead of hand-building an
    /// LMInput from raw applyChatTemplate output: processors produce
    /// the token rank their model family requires (LLM processors emit
    /// [N]; VLM processors emit [1, N], and VLM `prepare` fatally
    /// aborts on 1-D input), and they carry image/video content through
    /// to the model.
    ///
    /// - Parameters:
    ///   - request: The generation request for this turn
    ///   - messages: The chat messages the tool-aware prompt renders from
    ///   - enabledToolDefinitions: The tool definitions this turn exposes
    ///   - toolAwareRender: The thinking state the tool-aware render carries
    ///   - routedReasoningConfig: The reasoning config whose thinking the turn routes apart from
    ///     the answer, when the caller declares reasoning
    ///   - schemaJSON: The encoded response schema, when the request carries one
    ///   - schemaInput: Makes the prompt of the schema pass, rendered without tool awareness;
    ///     only the schema fallback calls it
    ///   - modelID: The model identifier the schema fallback keys on
    ///   - requestedMaxTokens: The caller's token budget, when set
    ///   - samplingConfiguration: The translated sampling mode
    ///   - entryID: The transcript entry id for response events
    ///   - toolCallsEntryID: The transcript entry id for tool-call events
    ///   - reasoningEntryID: The transcript entry id for reasoning events
    ///   - promptCache: The session's prompt-cache slot
    ///   - speculation: The MTP drafter the turn speculates with, or nil
    ///   - context: The loaded model context
    ///   - channel: The channel to send response events into
    func runAllowedToolTurn(
        request: LanguageModelExecutorGenerationRequest,
        messages: [Chat.Message],
        enabledToolDefinitions: [Transcript.ToolDefinition],
        toolAwareRender: ThinkingRender,
        routedReasoningConfig: ReasoningConfig?,
        schemaJSON: String?,
        schemaInput: () async throws -> GuidedPrompt,
        modelID: String,
        requestedMaxTokens: Int?,
        samplingConfiguration: MLXSamplingConfiguration?,
        entryID: ResponseEntryID,
        toolCallsEntryID: ToolCallsEntryID,
        reasoningEntryID: ReasoningEntryID,
        promptCache: ExecutorPromptCacheSlot,
        speculation: MTPSpeculation?,
        context: ModelContext,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        let toolSpecs = try ToolCallingConversions.makeToolSpecs(
            from: enabledToolDefinitions)
        let toolAwareInput = try await toolAwareRender.prepare(
            messages: messages, tools: toolSpecs, context: context)
        let checkpointBoundaries = await toolAwareRender.checkpointBoundaries(
            of: toolAwareInput, messages: messages, tools: toolSpecs, context: context)
        let reasoning = routedReasoningConfig.map {
            (
                config: $0,
                primedInside: Self.reasoningPrimedInside(
                    input: toolAwareInput,
                    config: $0,
                    tokenizer: context.tokenizer)
            )
        }
        let result = try await runAllowedToolGeneration(
            input: toolAwareInput,
            checkpointBoundaries: checkpointBoundaries,
            toolSpecs: toolSpecs,
            reasoning: reasoning,
            requestedMaxTokens: requestedMaxTokens,
            requestedTemperature: request.generationOptions.temperature,
            samplingConfiguration: samplingConfiguration,
            answerRelease: schemaJSON == nil ? .fromFirstWord : .never,
            responseEntryID: entryID,
            reasoningEntryID: reasoningEntryID,
            promptCache: promptCache,
            speculation: speculation,
            components: try toolAwareRender.limitingThinking(tokenizer: context.tokenizer),
            context: context,
            channel: channel)

        if result.endedInsideReasoning {
            await Self.emitIncompleteOutput(entryID: entryID, into: channel)
        } else if !result.toolCalls.isEmpty {
            for call in result.toolCalls {
                let argumentsData = try JSONEncoder().encode(
                    call.function.arguments)
                let arguments = String(
                    decoding: argumentsData, as: UTF8.self)
                await Self.emitToolCall(
                    id: call.id ?? UUID().uuidString,
                    name: call.function.name,
                    arguments: arguments,
                    entryID: toolCallsEntryID,
                    into: channel)
            }
        } else if let schemaJSON {
            try await runSchemaGeneration(
                schemaJSON: schemaJSON,
                prompt: try await schemaInput(),
                modelID: modelID,
                requestedMaxTokens: requestedMaxTokens,
                requestedTemperature: request.generationOptions.temperature,
                samplingConfiguration: samplingConfiguration,
                entryID: entryID,
                reasoningEntryID: reasoningEntryID,
                promptCache: promptCache,
                speculation: speculation,
                context: context,
                channel: channel)
        }
        if schemaJSON == nil || !result.toolCalls.isEmpty
            || result.endedInsideReasoning
        {
            await emitAllowedUsage(
                result, entryID: entryID, promptCache: promptCache,
                channel: channel)
        }
        Stream.gpu.synchronize()
    }

    /// Runs required tool mode: guided generation constrained to a real
    /// tool call.
    ///
    /// Required mode is the only mode that reaches guided tool
    /// generation, and it uses developer definitions only.
    ///
    /// The grammar phase takes the prompt cache of the session for the
    /// prefix its prompt shares with the ledger of that cache, and checks
    /// its own ledger in (see ``runGuidedLoop(input:checkpointBoundaries:grammar:maxTokens:promptCache:speculation:sampling:context:onText:)``).
    /// The think-then-call phase before it plans from the cache of the
    /// session and checks its own ledger in, as a plain pass does (see
    /// ``runReasoningPhase(input:checkpointBoundaries:config:primedInside:maxTokens:requestedTemperature:samplingConfiguration:reasoningEntryID:responseEntryID:promptCache:speculation:components:context:channel:)``).
    /// The prompt of the grammar phase is the prompt of the reasoning phase
    /// and its reasoning -- the tokens the model wrote in the place of the
    /// render when the plan of the reasoning phase spliced past a committed
    /// turn (``grammarPhasePrompt(continuing:opener:reasoning:splicedPrompt:checkpointBoundaries:)``)
    /// -- which that ledger holds whole: the slot takes caches
    /// that rewind back to the last reasoning token
    /// (``ExecutorPromptCacheSlot/continueTurn(rendering:withPrompt:)``), and
    /// the plan of a model whose caches cannot rewind goes back to the
    /// checkpoint the reasoning phase took. The grammar phase checks in the
    /// render of the turn, not its own prompt, thus the next turn finds that
    /// render at the start of its own. The usage of the turn is the usage of
    /// the reasoning phase, whose prompt is the prompt of the turn.
    ///
    /// - Parameters:
    ///   - request: The generation request for this turn
    ///   - messages: The chat messages the tool-aware prompt renders from
    ///   - enabledToolDefinitions: The tool definitions the grammar constrains to
    ///   - frame: The frame the grammar constrains the one tool call to
    ///   - toolAwareRender: The thinking state the tool-aware render carries
    ///   - thinkThenCallConfig: The reasoning config of the think-then-call phase, when active
    ///   - modelID: The model identifier the constraint caches key on
    ///   - requestedMaxTokens: The caller's token budget, when set
    ///   - samplingConfiguration: The translated sampling mode
    ///   - entryID: The transcript entry id for response events
    ///   - toolCallsEntryID: The transcript entry id for tool-call events
    ///   - reasoningEntryID: The transcript entry id for reasoning events
    ///   - promptCache: The session's prompt-cache slot
    ///   - speculation: The MTP drafter of the think-then-call phase and of
    ///     the grammar phase after it, or nil.
    ///   - context: The loaded model context
    ///   - channel: The channel to send response events into
    func runRequiredToolTurn(
        request: LanguageModelExecutorGenerationRequest,
        messages: [Chat.Message],
        enabledToolDefinitions: [Transcript.ToolDefinition],
        frame: RequiredToolCallFrame,
        toolAwareRender: ThinkingRender,
        thinkThenCallConfig: ReasoningConfig?,
        modelID: String,
        requestedMaxTokens: Int?,
        samplingConfiguration: MLXSamplingConfiguration?,
        entryID: ResponseEntryID,
        toolCallsEntryID: ToolCallsEntryID,
        reasoningEntryID: ReasoningEntryID,
        promptCache: ExecutorPromptCacheSlot,
        speculation: MTPSpeculation?,
        context: ModelContext,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        let requiredToolDefinitions = enabledToolDefinitions
        let toolSpecs = try ToolCallingConversions.makeToolSpecs(
            from: requiredToolDefinitions)
        let toolAwareInput = try await toolAwareRender.prepare(
            messages: messages, tools: toolSpecs, context: context)
        let checkpointBoundaries = await toolAwareRender.checkpointBoundaries(
            of: toolAwareInput, messages: messages, tools: toolSpecs, context: context)

        let toolCallingGrammar = try frame.grammar(tools: requiredToolDefinitions)
        // The inner JSON envelope is still needed separately to
        // seed `CompletionReserve` -- the wrapper tokens
        // (`<tool_call>`, two `\n`s, `</tool_call>`) are small
        // and fixed, so padding the reserve with their
        // tokenized size adds noise rather than accuracy.
        let toolCallingEnvelopeJSON =
            try SchemaConverter.encodeToolCallingEnvelopeJSON(
                tools: requiredToolDefinitions
            )

        // Always partition into zones -- the grammar has
        // wiggle room (JSON whitespace before the outer
        // `}`, whitespace before `\n</tool_call>`) that
        // open-source models tend to exploit into infinite
        // loops when not pushed toward structural close.
        // Use the caller's budget when set, otherwise the
        // Executor's default.
        let maxTokens = requestedMaxTokens ?? Self.defaultMaxTokens
        let grammar = try await Self.guidedGrammar(
            kind: .structuralTag,
            source: toolCallingGrammar,
            reserveSchemaJSON: toolCallingEnvelopeJSON,
            maxTokens: maxTokens,
            modelID: modelID,
            context: context)

        // PHASE 1 (think-then-call): reason unconstrained until
        // `</think>`, then continue with the grammar from the exact tokens of
        // the reasoning. A frame that opens the thinking for the model
        // (Inkling 2) appends its opener to the prompt of the phase, so the
        // phase reasons inside that frame. The two phases share the budget
        // (match the unconstrained path).
        let prompt = GuidedPrompt(
            input: toolAwareInput, checkpointBoundaries: checkpointBoundaries,
            reasoning: thinkThenCallConfig.map { config in
                ReasoningBeforeGrammar(
                    config: config,
                    openerTokenIDs: frame.reasoningOpenerMarkers.flatMap {
                        context.tokenizer.encode(text: $0, addSpecialTokens: false)
                    })
            })
        let phase = try await runReasoningBeforeGrammar(
            of: prompt, grammar: grammar, maxTokens: maxTokens, reasoningMaxTokens: maxTokens,
            requestedTemperature: request.generationOptions.temperature,
            samplingConfiguration: samplingConfiguration,
            reasoningEntryID: reasoningEntryID, responseEntryID: entryID,
            promptCache: promptCache, speculation: speculation,
            components: try toolAwareRender.limitingThinking(tokenizer: context.tokenizer),
            context: context, channel: channel)
        guard let phase else {
            // Cut off mid-thought (budget exhausted before `</think>`). Don't
            // prefill a truncated thought into the grammar — signal and
            // finish. Phase 1 already synchronized the GPU on its way out.
            await Self.emitIncompleteOutput(entryID: entryID, into: channel)
            return
        }

        var outputBuffer = ""
        let pass = try await Self.runGuidedLoop(
            input: phase.input, checkpointBoundaries: phase.checkpointBoundaries,
            grammar: grammar,
            maxTokens: phase.maxTokens, promptCache: promptCache, speculation: speculation,
            sampling: Self.guidedSampling(
                maxTokens: phase.maxTokens,
                requestedTemperature: request.generationOptions.temperature,
                samplingConfiguration: samplingConfiguration),
            context: context
        ) { text in
            outputBuffer += text
            MLXLanguageModel.toolCallTextObserver?(text)
        }
        try Task.checkCancellation()

        GuidedGenerationDiagnosticSink.current?.recordBuffer(
            outputBuffer, incompleteOutput: pass.incomplete)

        let emittedToolCall = await emitRequiredToolCallEvent(
            outputBuffer: outputBuffer,
            frame: frame,
            toolCallsEntryID: toolCallsEntryID,
            channel: channel
        )

        if let generatedTokenCount = pass.generatedTokenCount {
            await Self.emitUsage(
                input: phase.promptUsage
                    ?? Self.usageInput(fedTokenCount: pass.fedTokenCount, promptCache: promptCache),
                output: phase.outputUsage(generatedTokenCount: generatedTokenCount),
                entryID: entryID, into: channel)
        }

        if pass.incomplete || !emittedToolCall {
            await Self.emitIncompleteOutput(entryID: entryID, into: channel)
        }
    }

    struct AllowedToolGenerationResult {
        var toolCalls: [MLXLMCommon.ToolCall] = []
        var completionInfo: GenerateCompletionInfo?
        var reasoningTokenCount = 0
        var endedInsideReasoning = false
    }

    /// Drains the active generations of one `respond` at cancellation.
    ///
    /// The framework resumes a cancelled `LanguageModelSession.respond`
    /// before this executor's own teardown completes, so the caller
    /// could otherwise see its `CancellationError` while a forward pass
    /// still runs on the GPU — and a process exit in that window aborts
    /// on signal 6 or 11. The coordinator closes that window from the
    /// cancellation side: each generation registers as one section, and
    /// the cancellation handler cancels every registered generation and
    /// waits until every section left.
    ///
    /// The wait must not depend on the respond task making progress —
    /// a cancellation handler runs BEFORE the runtime resumes that
    /// task's suspended continuations, so a wait on the whole `respond`
    /// deadlocks against its own delivery. The runtime also holds the
    /// status lock of that task while the handler runs, and a task-local
    /// value, a nested cancellation handler and a suspension each take
    /// that lock: a forward pass on the respond task would stop there and
    /// never leave its section. Every section therefore runs on a task of
    /// its own, which polls its own flag, and the direct `cancel()` here
    /// sets that flag.
    ///
    /// An `NSCondition` guards the state; every access takes the lock,
    /// which is the synchronization invariant behind
    /// `@unchecked Sendable`. A condition rather than an actor, because
    /// a cancellation handler is synchronous and cannot await.
    // swiftlint:disable:next no_unchecked_sendable `condition` guards all the mutable state
    final class GenerationDrainCoordinator: @unchecked Sendable {

        /// Longest the canceller waits for quiescence.
        ///
        /// An active section ends within one decode step plus a stream
        /// synchronize. The generation loop checks cancellation before
        /// each step: one forward pass for plain decode, and one whole
        /// round for MTP decode — the drafter passes of the round and one
        /// verify pass, a few forward passes at most. That is under a
        /// second on a 1B model and within seconds on a 30B model. The
        /// bound stands far above both so a pathological hang cannot
        /// block the canceller forever.
        private static let quiescenceTimeout: TimeInterval = 60

        private let condition = NSCondition()
        private var activeSections = 0
        private var cancellationRequested = false
        private var pendingCancels: [() -> Void] = []

        /// Enters one generation section.
        ///
        /// Throws `CancellationError` when the respond task is already
        /// cancelled, so an abandoned `respond` can start no new GPU
        /// work after the canceller was released.
        func enterSection() throws {
            try Task.checkCancellation()
            try condition.withLock {
                guard !cancellationRequested else { throw CancellationError() }
                activeSections += 1
            }
        }

        /// Holds a section of its own for `producer` until it ends.
        ///
        /// Call it inside the section that made `producer`, thus the
        /// canceller never finds zero sections between the two. The watcher
        /// `Task` is deliberately unstructured: it must outlive a `respond`
        /// the framework abandoned, and it ends the moment the producer does.
        func track<Value: Sendable>(_ producer: Task<Value, Never>) {
            condition.withLock { activeSections += 1 }
            attachCancel { producer.cancel() }
            Task {
                _ = await producer.value
                leaveSection()
            }
        }

        /// Registers the closure that cancels the section's generation.
        ///
        /// When the cancellation already ran, the closure runs at once,
        /// so a generation that started inside the cancellation race is
        /// still cancelled and its section still leaves.
        func attachCancel(_ cancel: @escaping @Sendable () -> Void) {
            condition.lock()
            let requested = cancellationRequested
            if !requested {
                pendingCancels.append(cancel)
            }
            condition.unlock()
            if requested {
                cancel()
            }
        }

        /// Leaves one generation section and wakes the canceller.
        func leaveSection() {
            condition.lock()
            activeSections -= 1
            condition.broadcast()
            condition.unlock()
        }

        /// Cancels every registered generation and waits for quiescence.
        ///
        /// Runs on the canceller's thread, inside the `cancel()` call
        /// that cancels the respond task, thus that call does not return
        /// — and the framework does not resume the caller — until every
        /// active section left or ``quiescenceTimeout`` passed.
        func cancelActiveAndAwaitQuiescence() {
            condition.lock()
            cancellationRequested = true
            let cancels = pendingCancels
            pendingCancels.removeAll()
            condition.unlock()
            for cancel in cancels {
                cancel()
            }
            let deadline = Date(timeIntervalSinceNow: Self.quiescenceTimeout)
            condition.lock()
            while activeSections > 0 {
                guard condition.wait(until: deadline) else { break }
            }
            condition.unlock()
        }
    }

    /// Runs `body` inside one section of `coordinator`, on a task of its own.
    ///
    /// The respond task must not run it: see ``GenerationDrainCoordinator``.
    /// The new task takes the task-local values of the respond task, and only
    /// one of the two runs at a time, thus `body` may capture what the respond
    /// task holds.
    ///
    /// - Parameters:
    ///   - coordinator: the coordinator of the current `respond`.
    ///   - body: the generation work.
    /// - Returns: what `body` returned.
    /// - Throws: `CancellationError` when the respond task is already
    ///   cancelled, and whatever `body` throws.
    private static func inSection<Value>(
        of coordinator: GenerationDrainCoordinator, _ body: @escaping () throws -> Value
    ) async throws -> Value {
        try coordinator.enterSection()
        let body = SendableBox(body)
        let work = Task {
            defer { coordinator.leaveSection() }
            return SendableBox(Result(catching: body.consume()))
        }
        coordinator.attachCancel { work.cancel() }
        return try await work.value.consume().get()
    }

    /// Starts a token-producer task inside a drain-coordinator section.
    ///
    /// `make` prepares the prompt, which runs forward passes, thus it has a
    /// section too. The section of the producer starts before that one ends.
    ///
    /// - Parameter make: builds the stream and its producer task.
    /// - Returns: what `make` returned.
    /// - Throws: `CancellationError` when the respond task is already
    ///   cancelled, and whatever `make` throws.
    static func startTrackedGeneration<Element: Sendable, Value: Sendable>(
        _ make: @escaping () throws -> (AsyncStream<Element>, Task<Value, Never>)
    ) async throws -> (AsyncStream<Element>, Task<Value, Never>) {
        guard let coordinator = drainCoordinator else { return try make() }
        return try await inSection(of: coordinator) {
            let (stream, producer) = try make()
            coordinator.track(producer)
            return (stream, producer)
        }
    }

    /// Runs one guided-generation pass inside a drain-coordinator section.
    ///
    /// A guided loop is synchronous and polls `Task.isCancelled` per token.
    /// The GPU stream is synchronized before the section leaves, thus a
    /// canceller that the coordinator releases finds the GPU quiet.
    ///
    /// The MTP rounds and fallbacks of the pass go into the MTP outcome of
    /// the call, when the model speculates.
    ///
    /// - Parameter body: the guided-generation pass.
    /// - Returns: what `body` returned.
    /// - Throws: `CancellationError` when the respond task is already
    ///   cancelled, and whatever `body` throws.
    static func withGuidedGenerationSection<Value>(
        _ body: @escaping () throws -> Value
    ) async throws -> Value {
        guard let coordinator = drainCoordinator else {
            return try runGuidedPass(body)
        }
        return try await inSection(of: coordinator) {
            defer { Stream.gpu.synchronize() }
            return try runGuidedPass(body)
        }
    }

    /// Runs one guided pass, records its MTP outcome, and keeps a failed
    /// cluster forward from cancelling the task of the pass.
    ///
    /// A cancelled pass ends with no error, or with a `CancellationError`.
    /// The forward instead keeps its failure, and the guided loop throws it
    /// at that forward (see `GuidedTarget.checkFailure()`), which ends the
    /// pass at once with the `ClusterModelError` itself.
    ///
    /// - Parameter body: the guided-generation pass.
    /// - Returns: what `body` returned.
    /// - Throws: whatever `body` throws.
    private static func runGuidedPass<Value>(_ body: () throws -> Value) throws -> Value {
        try SpeculativeDecodingOutcome.recordingGuidedPass {
            try ClusterLanguageModel.withoutCancellingOnFailure(body)
        }
    }

    /// Stops the generation task and waits until it stops.
    ///
    /// The task holds the GPU loop. A caller that leaves the token stream
    /// before its end must stop the task and then wait for it. A caller that
    /// does not wait leaves the loop in operation, and the next pass then
    /// shares the GPU with it.
    ///
    /// - Parameter task: the generation task to stop.
    func cancelAndDrain<Success>(_ task: Task<Success, Never>) async {
        task.cancel()
        _ = await task.value
    }

    /// Runs the generation of one pass, reads its stream, and keeps its cache
    /// for the next turn.
    ///
    /// The generation starts inside a drain-coordinator section (see
    /// ``startTrackedGeneration(_:)``). It takes the prefill recorder of the
    /// pass, which reports the end of the prompt to `promptCache`, and the
    /// hand-off that receives the MTP drafter continuation and the caches it
    /// last wrote into when it ends.
    ///
    /// Both exits wait for the generation task, thus the GPU loop never
    /// stays in operation. A good exit gives the prompt cache the tokens
    /// that the task fed into the caches. The ledger of that cache is then
    /// the render plus those tokens, thus the next turn reuses the cache
    /// with no rewind. An error exit stops the task first, sends the error
    /// on, and keeps no cache.
    ///
    /// - Parameters:
    ///   - plan: the plan that the pass runs, or nil when the pass has no
    ///     plan.
    ///   - promptCache: the slot that keeps the cache for the next turn.
    ///   - generate: starts the generation of the pass. It hands the generation
    ///     its `preparedState` callback, which records what the prefill left,
    ///     and its `handOff`, which receives what the generation left. It
    ///     returns the stream and the task of that generation.
    ///   - consume: reads the stream of the same generation. It takes the task
    ///     as well, to stop the generation when the pass needs no more tokens.
    /// - Throws: `CancellationError` when the respond task is already
    ///   cancelled, and the error that `generate` or `consume` throws.
    func withCommittedGeneration<Element: Sendable>(
        plan: ExecutorPromptCachePlan?,
        promptCache: ExecutorPromptCacheSlot,
        generate:
            @escaping (
                _ preparedState: PreparedGenerationState, _ handOff: GenerationHandOff
            ) throws -> (AsyncStream<Element>, Task<[Int], Never>),
        consume: (_ stream: AsyncStream<Element>, _ task: Task<[Int], Never>) async throws -> Void
    ) async throws {
        let prefill = ExecutorPrefillRecorder(promptCache: promptCache)
        let handOff = ExecutorGenerationHandOff()
        let (stream, task) = try await Self.startTrackedGeneration {
            try generate(prefill.record, handOff.generationHandOff)
        }
        do {
            try await consume(stream, task)
        } catch {
            await cancelAndDrain(task)
            throw error
        }
        // The generation hands its drafter state and its caches over before
        // the task returns its tokens, thus the hand-off holds them here.
        let generatedTokens = await task.value
        try MLXFailureScope.check()
        let state: LMOutput.State? =
            switch prefill.outcome {
            // A generation that stopped before its prefill ended left no model state.
            case .pending: nil
            case .ended(let state): state
            }
        handOff.commit(plan, generatedTokens: generatedTokens, state: state, to: promptCache)
    }

    /// Reads the cache of the session back from disk when it went there,
    /// and plans the pass that is about to run.
    ///
    /// - Parameters:
    ///   - promptCache: the slot of the session.
    ///   - input: the prepared input of the pass.
    ///   - parameters: the generation parameters of the pass.
    ///   - checkpointBoundaries: the indexes of the prompt where the pass
    ///     takes its checkpoints.
    ///   - speculation: the MTP drafter of the pass, or nil. The plan
    ///     resumes the drafter state the cache keeps for that drafter.
    ///   - context: the loaded model context.
    /// - Returns: the plan, or nil when the pass carries no cache.
    /// - Throws: the error of the plan.
    static func planPromptCache(
        _ promptCache: ExecutorPromptCacheSlot, input: LMInput,
        parameters: GenerateParameters, checkpointBoundaries: ExecutorCheckpointBoundaries,
        speculation: MTPSpeculation?, context: ModelContext
    ) throws -> ExecutorPromptCachePlan? {
        promptCache.restoreIfPending(
            model: context.model, parameters: parameters, speculation: speculation)
        return try promptCache.plan(
            input: input, model: context.model, parameters: parameters,
            protocolRules: promptCacheReuseRules(of: context),
            checkpointBoundaries: checkpointBoundaries, speculation: speculation,
            decodeTokens: context.tokenizer.decode(tokenIds:))
    }

    /// Plans the prompt cache of the session for one raw-token pass, runs the
    /// generation of the pass from that plan, reads its stream, and keeps its
    /// cache for the next turn
    /// (``withCommittedGeneration(plan:promptCache:generate:consume:)``).
    ///
    /// The pass feeds only the prompt past the prefix the cache serves, takes
    /// the checkpoints of `checkpointBoundaries`, and resumes the MTP drafter
    /// state the cache keeps for `speculation`.
    ///
    /// - Parameters:
    ///   - input: the prepared input of the pass.
    ///   - parameters: the generation parameters of the pass.
    ///   - handler: turns the raw tokens of the generation into the events of
    ///     its stream, and can end the generation at a token.
    ///   - withholdsLastToken: whether the cache the pass leaves ends before
    ///     its last token, for a pass that continues it.
    ///   - checkpointBoundaries: the indexes of the prompt where the pass
    ///     takes its checkpoints.
    ///   - promptCache: the slot of the session.
    ///   - speculation: the MTP drafter of the pass, or nil.
    ///   - components: the logit processors of the pass beside those of
    ///     `parameters`.
    ///   - context: the loaded model context.
    ///   - consume: reads the token stream of the generation. It takes the
    ///     task as well, to stop the generation when the pass needs no more
    ///     tokens.
    /// - Returns: the plan the pass ran, or nil when the pass carried no cache.
    /// - Throws: the error of the plan, of the generation, or of `consume`.
    @discardableResult
    func runProtocolPass<Handler: TokenLoopHandler>(
        input: LMInput, parameters: GenerateParameters, handler: Handler,
        withholdsLastToken: Bool = false, checkpointBoundaries: ExecutorCheckpointBoundaries,
        promptCache: ExecutorPromptCacheSlot, speculation: MTPSpeculation?,
        components: GenerationComponents = .init(), context: ModelContext,
        consume: (
            _ stream: AsyncStream<Handler.Output>, _ task: Task<[Int], Never>
        ) async throws -> Void
    ) async throws -> ExecutorPromptCachePlan? {
        let plan = try Self.planPromptCache(
            promptCache, input: input, parameters: parameters,
            checkpointBoundaries: checkpointBoundaries, speculation: speculation,
            context: context)
        try await withCommittedGeneration(plan: plan, promptCache: promptCache) {
            preparedState, handOff in
            try generateProtocolTokensTask(
                input: plan?.input ?? input,
                cache: plan?.caches,
                state: plan?.state,
                parameters: parameters,
                context: context,
                handler: handler,
                withholdsLastToken: withholdsLastToken,
                speculation: speculation,
                mtpContinuation: plan?.drafterState,
                components: components,
                preparedState: preparedState,
                handOff: handOff)
        } consume: { stream, task in
            try await consume(stream, task)
        }
        return plan
    }

    /// Runs the generation of an allowed tool turn, and sends its reasoning and its answer while
    /// the model writes them.
    ///
    /// Only the piece of text that can still be the start of a call waits
    /// (``AllowedToolOutputRouter``, or the decoder of a framed protocol). A rejected call ends
    /// the generation: what follows can be the rest of that call.
    ///
    /// - Returns: The calls of the turn, and what its usage needs.
    /// - Throws: ``RejectedToolCallError`` for a call that cannot run, or the error of the pass.
    func runAllowedToolGeneration(
        input: LMInput,
        checkpointBoundaries: ExecutorCheckpointBoundaries,
        toolSpecs: [[String: any Sendable]],
        reasoning: (config: ReasoningConfig, primedInside: Bool)?,
        requestedMaxTokens: Int?,
        requestedTemperature: Double?,
        samplingConfiguration: MLXSamplingConfiguration?,
        answerRelease: DecodedEvents.AnswerRelease,
        responseEntryID: ResponseEntryID,
        reasoningEntryID: ReasoningEntryID,
        promptCache: ExecutorPromptCacheSlot,
        speculation: MTPSpeculation?,
        components: GenerationComponents,
        context: ModelContext,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws -> AllowedToolGenerationResult {
        let parameters = Self.makeParameters(
            maxTokens: requestedMaxTokens ?? Self.defaultMaxTokens,
            requestedTemperature: requestedTemperature,
            samplingConfiguration: samplingConfiguration)
        let format = context.configuration.toolCallFormat ?? .json
        var router = AllowedToolOutputRouter(
            format: format,
            tools: toolSpecs,
            reasoning: reasoning)
        var protocolDecoder = format.makeProtocolTokenStreamDecoder(
            tokenizer: context.tokenizer,
            tools: toolSpecs,
            stopStrings: context.configuration.effectiveStopStrings)
        var detokenizer = context.tokenizer.makeStreamingDetokenizer()
        var events = DecodedEvents(answerRelease: answerRelease)
        var toolCallText = ToolCallTextRelay(tokenizer: context.tokenizer)
        var result = AllowedToolGenerationResult()
        try await runProtocolPass(
            input: input, parameters: parameters,
            handler: RawTokenLoopHandler(decoder: protocolDecoder),
            checkpointBoundaries: checkpointBoundaries, promptCache: promptCache,
            speculation: speculation, components: components, context: context
        ) { stream, task in
            var passStop = ProtocolPassStop()
            for await generation in stream {
                try Task.checkCancellation()
                switch generation {
                case .token where passStop.hasStopped:
                    continue
                case .token(let token):
                    if var decoder = protocolDecoder {
                        if decoder.isInsideReasoning {
                            result.reasoningTokenCount += 1
                        }
                        let decoderContinues = decoder.push(token) { events.consume($0) }
                        protocolDecoder = decoder
                        toolCallText?.read(token, endsInsideCall: decoder.isInsideToolCall)
                        if !decoderContinues {
                            passStop.end(task)
                        }
                    } else {
                        if router.isInsideReasoning {
                            result.reasoningTokenCount += 1
                        }
                        detokenizer.append(token: token)
                        if let chunk = detokenizer.next(),
                            !router.process(chunk).allSatisfy({ events.consume($0) })
                        {
                            passStop.end(task)
                        }
                        toolCallText?.read(token, endsInsideCall: router.isInsideToolCall)
                    }
                    await Self.sendSegments(
                        of: &events, responseEntryID: responseEntryID,
                        reasoningEntryID: reasoningEntryID, channel: channel)
                case .info(let info):
                    Self.observeCompletion(info)
                    result.completionInfo = info
                }
            }
        }

        toolCallText?.finish()
        if var decoder = protocolDecoder {
            result.endedInsideReasoning = decoder.isInsideReasoning
            _ = decoder.finish { events.consume($0) }
        } else {
            let pending = detokenizer.finish().map { router.process($0) } ?? []
            for event in pending + router.finish() { events.consume(event) }
            result.endedInsideReasoning = router.isInsideReasoning
        }
        if events.toolCalls.isEmpty, !result.endedInsideReasoning {
            events.releaseBlankAnswer()
        }
        await Self.sendSegments(
            of: &events, responseEntryID: responseEntryID, reasoningEntryID: reasoningEntryID,
            channel: channel)
        if let rejection = events.rejectedToolCall {
            throw RejectedToolCallError(rejection)
        }
        result.toolCalls = events.toolCalls
        return result
    }

    func emitAllowedUsage(
        _ result: AllowedToolGenerationResult,
        entryID: ResponseEntryID,
        promptCache: ExecutorPromptCacheSlot,
        channel: LanguageModelExecutorGenerationChannel
    ) async {
        guard let info = result.completionInfo else { return }
        await Self.emitUsage(
            input: Self.usageInput(
                fedTokenCount: info.promptTokenCount, promptCache: promptCache),
            output: .init(
                totalTokenCount: Self.generatedTokenCount(of: info),
                reasoningTokenCount: min(
                    result.reasoningTokenCount,
                    info.generationTokenCount)),
            entryID: entryID,
            into: channel)
    }

    /// The grammar, the biases and the zone reserves of one guided pass.
    struct GuidedGrammar {
        /// The grammar tokenizer of the model.
        let grammarTokenizer: GrammarTokenizer
        /// The constraint the pass generates under.
        let constraint: GrammarConstraint
        /// The closing and whitespace biases of the model.
        let bias: TokenizerBias
        /// The tokens of the shortest valid output (``CompletionReserve``).
        let structuralReserve: Int
        /// The reserve the closing zone of the pass starts at.
        let completionReserve: Int
        /// The reserve the hard closing zone of the pass starts at.
        let hardReserve: Int

        /// Creates the grammar of a pass, with the closing reserves of its budget.
        ///
        /// - Parameters:
        ///   - grammarTokenizer: The grammar tokenizer of the model
        ///   - constraint: The constraint the pass generates under
        ///   - bias: The closing and whitespace biases of the model
        ///   - structuralReserve: The tokens of the shortest valid output
        ///   - maxTokens: The token budget of the pass
        init(
            grammarTokenizer: GrammarTokenizer, constraint: GrammarConstraint,
            bias: TokenizerBias, structuralReserve: Int, maxTokens: Int
        ) {
            let reserves = closingReserves(
                structuralReserve: structuralReserve, maxTokens: maxTokens)
            self.grammarTokenizer = grammarTokenizer
            self.constraint = constraint
            self.bias = bias
            self.structuralReserve = structuralReserve
            completionReserve = reserves.completion
            hardReserve = reserves.hard
        }

        /// This grammar with the closing reserves of another budget.
        ///
        /// - Parameter maxTokens: The token budget of the pass
        /// - Returns: The grammar for a pass of that budget.
        func sized(for maxTokens: Int) -> GuidedGrammar {
            GuidedGrammar(
                grammarTokenizer: grammarTokenizer, constraint: constraint, bias: bias,
                structuralReserve: structuralReserve, maxTokens: maxTokens)
        }
    }

    /// The closing reserves of one guided pass, in tokens before the end of its budget.
    ///
    /// ``closingReserves(structuralReserve:maxTokens:)`` sizes them. `completion` is never
    /// less than `hard`, thus the soft zone starts before the hard zone or with it.
    struct ClosingReserves: Equatable {
        /// The tokens before the budget at which the soft zone starts: the closing tokens
        /// (`"`, `}`, `]` and digits) are favored from there.
        let completion: Int
        /// The tokens before the budget at which the hard zone starts: only the closing tokens
        /// are allowed from there.
        let hard: Int
    }

    /// Builds the grammar of one guided pass and sizes its reserves.
    ///
    /// Schema output and required tool calls build the same setup; they
    /// differ only in the constraint kind, its source, and the JSON the
    /// structural reserve is estimated from. The time of the setup goes into
    /// the step times of the call (``RespondStepTimes``).
    ///
    /// - Parameters:
    ///   - kind: The kind of the constraint
    ///   - source: The grammar source of the constraint
    ///   - reserveSchemaJSON: The JSON schema the structural reserve is estimated from
    ///   - maxTokens: The token budget of the pass
    ///   - modelID: The model identifier the caches key on
    ///   - context: The loaded model context
    /// - Returns: The grammar and reserves of the pass.
    /// - Throws: The error of the grammar tokenizer or of the constraint.
    static func guidedGrammar(
        kind: ConstraintKind,
        source: String,
        reserveSchemaJSON: String,
        maxTokens: Int,
        modelID: String,
        context: ModelContext
    ) async throws -> GuidedGrammar {
        let setupStart = ContinuousClock.now
        defer { RespondStepTimes.current?.recordGrammarSetup(since: setupStart) }
        let grammarTokenizer = try await MLXLanguageModel.makeGrammarTokenizer(
            modelID: modelID,
            tokenizer: context.tokenizer,
            configuration: context.configuration)
        let constraint = try await MLXLanguageModel.makeConstraint(
            modelID: modelID,
            kind: kind,
            source: source,
            tokenizer: grammarTokenizer,
            hostTokenizer: context.tokenizer,
            fastForward: true)
        let bias = await MLXLanguageModel.makeTokenizerBias(
            modelID: modelID,
            tokenizer: context.tokenizer,
            configuration: context.configuration)
        return GuidedGrammar(
            grammarTokenizer: grammarTokenizer,
            constraint: constraint,
            bias: bias,
            structuralReserve: CompletionReserve.estimate(
                schemaJSON: reserveSchemaJSON,
                tokenizer: context.tokenizer),
            maxTokens: maxTokens)
    }

    /// The closing reserves of a guided pass: the soft zone, which favors the closing tokens
    /// (`"`, `}`, `]` and digits), and the hard zone, which allows nothing else.
    ///
    /// Each reserve scales with the shortest valid output, and is capped by the budget, thus the
    /// start of the output always decodes free of the closing bias. Without the caps, a schema
    /// whose shortest output takes 32 tokens put the hard zone over the whole budget of 256
    /// (32 × 8): every string closed at once or filled with `}` and `]`. A cap never cuts the
    /// hard zone below ``hardReserveStructuralFloorMultiplier`` times the shortest valid output,
    /// the room the pass needs to close from wherever the hard zone finds it. A budget of that
    /// floor or less (three times the shortest valid output) thus runs wholly in the hard zone:
    /// its strings come out short or empty. That is the accepted trade against
    /// ``GuidedGenerationError/incompleteOutput``, which a smaller hard zone ends in.
    ///
    /// - Parameters:
    ///   - structuralReserve: The tokens of the shortest valid output (``CompletionReserve``)
    ///   - maxTokens: The token budget of the pass
    /// - Returns: The tokens before the budget at which the soft and the hard zone start.
    static func closingReserves(structuralReserve: Int, maxTokens: Int) -> ClosingReserves {
        let hard = Swift.min(
            structuralReserve * hardReserveStructuralMultiplier,
            Swift.max(
                structuralReserve * hardReserveStructuralFloorMultiplier,
                maxTokens / hardReserveBudgetCeilingDivisor))
        let completion = Swift.min(
            Swift.max(
                structuralReserve * completionReserveStructuralMultiplier,
                maxTokens / completionReserveBudgetFloorDivisor),
            maxTokens / completionReserveBudgetCeilingDivisor)
        return ClosingReserves(completion: Swift.max(completion, hard), hard: hard)
    }

    /// What one guided pass gave.
    struct GuidedPassOutcome {
        /// The tokens the pass generated, or nil when its output is incomplete.
        let generatedTokenCount: Int?

        /// Whether the pass ran out of budget before the grammar closed.
        let incomplete: Bool

        /// The prompt tokens the generation of the pass fed: the prompt after the prefix the
        /// prompt cache served, and after the tokens the pass fed before its generation to take
        /// a checkpoint (``ExecutorPromptCacheSlot/prefilledTokenCount``).
        let fedTokenCount: Int
    }

    /// The parameters a guided pass plans its prompt cache with: the KV-cache configuration of
    /// the served model (``kvCache``), under which the guided loop builds its caches, and the
    /// prefill step of that model (``prefillStepSize``), with which it feeds a checkpoint.
    static var guidedCacheParameters: GenerateParameters {
        var parameters = GenerateParameters(kvCache: kvCache)
        parameters.prefill.stepSize = prefillStepSize
        return parameters
    }

    /// Runs one guided pass inside the guided-generation section, on the prompt cache of its
    /// session.
    ///
    /// The pass plans its cache as a plain pass does
    /// (``planPromptCache(_:input:parameters:checkpointBoundaries:speculation:context:)``): it
    /// takes the cache of the session for the prefix `input` shares with the ledger of that
    /// cache, under the same reuse rules and checkpoints, and the guided loop feeds the rest of
    /// the prompt only. A grammar mask changes how a token is chosen, never what the caches
    /// hold for a token, thus the caches serve a guided pass and a plain pass alike. After the
    /// pass, the slot checks in the ledger of the caches: the prompt and the tokens the loop fed.
    /// A pass that ran out of budget checks its ledger in too.
    ///
    /// A pass that throws checks nothing in, and nor does a pass that the respond task
    /// cancelled, as a plain pass keeps no cache on either exit. The plan gave the cache of the
    /// session to the pass, thus the session then starts cold.
    ///
    /// The plan runs inside the section, because a checkpoint before the end of the prompt feeds
    /// the model, and a forward of a `ClusterLanguageModel` that fails there must keep its
    /// failure as the forwards of the loop do (see ``runGuidedPass(_:)``).
    ///
    /// The pass prefills with the step of the model the current `respond`
    /// serves (``prefillStepSize``), and builds its caches under the KV-cache
    /// configuration of that model (``kvCache``).
    ///
    /// - Parameters:
    ///   - input: The prompt of the pass
    ///   - checkpointBoundaries: The indexes of the prompt where the pass takes its checkpoints
    ///   - grammar: The grammar and reserves of the pass
    ///   - maxTokens: The token budget of the pass
    ///   - promptCache: The session's prompt-cache slot
    ///   - speculation: The MTP drafter the pass speculates with, or nil
    ///   - context: The loaded model context
    ///   - onText: Receives each piece of text the pass emits
    /// - Returns: The generated token count, nil when the output is incomplete, whether it is,
    ///   and the prompt tokens the generation fed.
    /// - Throws: The errors of the plan, and of the loop other than incomplete output.
    static func runGuidedLoop(
        input: LMInput,
        checkpointBoundaries: ExecutorCheckpointBoundaries,
        grammar: GuidedGrammar,
        maxTokens: Int,
        promptCache: ExecutorPromptCacheSlot,
        speculation: MTPSpeculation?,
        sampling: GuidedSampling? = nil,
        context: ModelContext,
        onText: @escaping (String) -> Void
    ) async throws -> GuidedPassOutcome {
        let handOff = ExecutorGuidedHandOff(promptCache: promptCache)
        var plan: ExecutorPromptCachePlan?
        let generatedTokenCount: Int?
        do {
            generatedTokenCount = try await withGuidedGenerationSection {
                plan = try planPromptCache(
                    promptCache, input: input, parameters: guidedCacheParameters,
                    checkpointBoundaries: checkpointBoundaries, speculation: speculation,
                    context: context)
                return try runGuidedGeneration(
                    input: plan?.input ?? input, carried: plan?.guidedCarriedCache,
                    grammar: grammar, maxTokens: maxTokens, speculation: speculation,
                    sampling: sampling, handOff: handOff.makeCacheHandOff(), context: context,
                    onText: onText)
            }
        } catch GuidedGenerationError.incompleteOutput {
            generatedTokenCount = nil
        }
        if !Task.isCancelled {
            handOff.commit(plan)
        }
        let fedTokenCount = (plan?.input ?? input).text.tokens.size
        GuidedGenerationDiagnosticSink.current?.recordFedPromptTokens(
            fedTokenCount + promptCache.prefilledTokenCount)
        return GuidedPassOutcome(
            generatedTokenCount: generatedTokenCount, incomplete: generatedTokenCount == nil,
            fedTokenCount: fedTokenCount)
    }

    /// Runs the guided loop of one pass over `input`, from the cache `carried` when the pass
    /// carries one.
    ///
    /// - Parameters:
    ///   - input: The prompt the loop feeds: the part of it the carried cache does not hold
    ///   - carried: The cache the plan of the pass gave, or nil for a new cache
    ///   - grammar: The grammar and reserves of the pass
    ///   - maxTokens: The token budget of the pass
    ///   - speculation: The MTP drafter the pass speculates with, or nil
    ///   - sampling: The processor and sampler of the request, or nil to decode greedily
    ///   - handOff: Receives what the loop leaves for the prompt cache
    ///   - context: The loaded model context
    ///   - onText: Receives each piece of text the pass emits
    /// - Returns: The generated token count.
    /// - Throws: The errors of the loop.
    private static func runGuidedGeneration(
        input: LMInput, carried: GuidedCarriedCache?, grammar: GuidedGrammar, maxTokens: Int,
        speculation: MTPSpeculation?, sampling: GuidedSampling?, handOff: GuidedCacheHandOff,
        context: ModelContext, onText: (String) -> Void
    ) throws -> Int {
        try GuidedGenerationLoop.run(
            input: input,
            context: context,
            constraint: grammar.constraint,
            maxTokens: maxTokens,
            vocabSize: Int(grammar.grammarTokenizer.vocabSize),
            kvCache: Self.kvCache,
            completionReserve: grammar.completionReserve,
            hardReserve: grammar.hardReserve,
            closingBias: grammar.bias.closing,
            whitespaceBias: grammar.bias.whitespace,
            whitespaceTokenIDs: grammar.bias.whitespaceTokenIDs,
            stringTokens: grammar.bias.stringTokens,
            logitProcessor: sampling?.processor,
            logitSampler: sampling?.sampler,
            prefill: .init(stepSize: Self.prefillStepSize),
            speculation: speculation,
            carried: carried,
            handOff: handOff
        ) { text in
            onText(text)
            GuidedGenerationDiagnosticSink.current?.recordEmit()
            return !Task.isCancelled
        }
    }

    /// The processor and sampler a guided pass decodes with.
    struct GuidedSampling {
        /// The logit processor of the request, such as a repetition penalty, or nil.
        let processor: (any LogitProcessor)?
        /// The sampler of the request, or nil to take the argmax.
        let sampler: (any LogitSampler)?
    }

    /// The processor and sampler of a guided pass, from the sampling options of the request.
    ///
    /// A request that sets neither a temperature nor a sampling mode decodes greedily, as a
    /// guided pass always has. A greedy mode or a zero temperature takes the argmax too. MTP
    /// speculation runs with any of them.
    ///
    /// - Parameters:
    ///   - maxTokens: The token budget of the pass
    ///   - requestedTemperature: The caller's temperature, when set
    ///   - samplingConfiguration: The translated sampling mode
    /// - Returns: The processor and sampler, or nil to decode greedily.
    static func guidedSampling(
        maxTokens: Int, requestedTemperature: Double?,
        samplingConfiguration: MLXSamplingConfiguration?
    ) -> GuidedSampling? {
        guard requestedTemperature != nil || samplingConfiguration?.mode != nil else {
            return nil
        }
        let parameters = makeParameters(
            maxTokens: maxTokens, requestedTemperature: requestedTemperature,
            samplingConfiguration: samplingConfiguration)
        let processor = parameters.makeProcessor()
        let sampler = parameters.temperature == 0 ? nil : parameters.makeSampler()
        guard processor != nil || sampler != nil else { return nil }
        return GuidedSampling(processor: processor, sampler: sampler)
    }

    /// The description of the error for a model that declares where its answer opens but
    /// cannot turn thinking off, which the schema pass needs.
    static let answerOpeningNeedsThinkingOffMessage =
        "This model always reasons; a guided answer after its answer opening needs thinking off."

    /// Throws the error ``schemaInput(messages:input:resolved:reasoningLevel:context:)`` throws
    /// when thinking cannot go off, without rendering the prompt, thus a call fails before any
    /// generation.
    ///
    /// - Parameters:
    ///   - resolved: The resolver-patched configuration of the call
    ///   - reasoningLevel: The reasoning level of the request
    /// - Throws: `unsupportedCapability(.reasoning)` when the reasoning protocol declares an
    ///   ``ReasoningConfig/answerOpening`` but cannot turn thinking off.
    static func checkSchemaInput(
        resolved: ModelConfiguration, reasoningLevel: ContextOptions.ReasoningLevel?
    ) throws {
        _ = try schemaRender(resolved: resolved, reasoningLevel: reasoningLevel)
    }

    /// The render of a schema pass, and the reasoning protocol it renders, or nil
    /// for a model that keeps the prompt of its template: one with no reasoning protocol, or
    /// whose protocol neither declares an ``ReasoningConfig/answerOpening`` nor toggles thinking
    /// through its template.
    ///
    /// A protocol that declares a ``ReasoningConfig/reasoningBeforeAnswer`` thinks first, unless
    /// the reasoning level of the request turns thinking off. Every other render turns thinking
    /// off, unless the template has no thinking control. Such a model thinks in a frame that it
    /// opens itself (Muse Glimmer), and the header of the answer frame takes the place of that
    /// frame, or its template opens a think block (DeepSeek-R1), which the opening closes.
    ///
    /// - Parameters:
    ///   - resolved: The resolver-patched configuration of the call
    ///   - reasoningLevel: The reasoning level of the request
    /// - Returns: The render, its protocol, and how the model thinks before its answer, which is
    ///   nil when the answer comes first. Nil for a model that keeps the prompt of its template.
    /// - Throws: `unsupportedCapability(.reasoning)` when thinking cannot go off.
    private static func schemaRender(
        resolved: ModelConfiguration, reasoningLevel: ContextOptions.ReasoningLevel?
    ) throws -> (
        render: ThinkingRender, config: ReasoningConfig, reasoning: ReasoningBeforeAnswer?
    )? {
        guard
            let config = resolved.reasoningConfig ?? resolved.toolCallFormat?.framedReasoning,
            rendersSchemaPrompt(config)
        else {
            return nil
        }
        let reasoning =
            thinkingEnabled(for: reasoningLevel) == false ? nil : config.reasoningBeforeAnswer
        let keepsDefault =
            reasoning != nil || config.promptStrategy == .none
            || config.answerOpeningClosesReasoning
        let render = try thinkingRender(
            config: config, thinkingEnabled: keepsDefault ? nil : false,
            cannotDisableMessage: answerOpeningNeedsThinkingOffMessage)
        return (render, config, reasoning)
    }

    /// Whether a schema pass of a model under `config` renders a prompt of its own.
    ///
    /// A template flag (Qwen) opens a think block at the end of the generation prompt when
    /// thinking is on, and the grammar would start inside it. An answer opening (Inkling 2, Muse
    /// Glimmer) goes after the prompt of the template. A model that always reasons, or has no
    /// thinking control, keeps the prompt of its template, unless it declares an answer opening.
    ///
    /// - Parameter config: The reasoning protocol of the model
    /// - Returns: Whether the schema pass renders a prompt of its own.
    private static func rendersSchemaPrompt(_ config: ReasoningConfig) -> Bool {
        guard config.answerOpening == nil else { return true }
        guard case .templateFlag = config.promptStrategy else { return false }
        return true
    }

    /// The render of `config` with thinking on, off, or unspecified, with the package-internal
    /// `cannotDisableReasoning` mapped to the framework's `unsupportedCapability(.reasoning)`.
    ///
    /// - Parameters:
    ///   - config: The reasoning protocol of the model
    ///   - thinkingEnabled: `true` / `false` to force thinking on / off, `nil` for the default
    ///   - effort: The named reasoning effort level, or `nil` for the default of the template
    ///   - cannotDisableMessage: The description of the error for a model that always reasons
    /// - Returns: The render.
    /// - Throws: `unsupportedCapability(.reasoning)` when thinking cannot go off.
    static func thinkingRender(
        config: ReasoningConfig, thinkingEnabled: Bool?, effort: String? = nil,
        cannotDisableMessage: String
    ) throws -> ThinkingRender {
        do {
            return try ThinkingRender(
                config: config, thinkingEnabled: thinkingEnabled, effort: effort)
        } catch ReasoningError.cannotDisableReasoning {
            throw unsupportedCapability(.reasoning, cannotDisableMessage)
        }
    }

    /// The prompt of a guided pass, and the indexes of it where the pass takes its checkpoints.
    struct GuidedPrompt {
        /// The prompt the pass feeds.
        let input: LMInput

        /// The indexes of ``input`` where the pass takes its checkpoints: the end of the
        /// instructions, and where a next render of the same messages plus one new message parts
        /// from it (see ``ThinkingRender/checkpointBoundaries(of:messages:tools:context:)``).
        let checkpointBoundaries: ExecutorCheckpointBoundaries

        /// The reasoning phase that comes before the grammar, or nil when the grammar starts at
        /// the end of ``input``.
        var reasoning: ReasoningBeforeGrammar?
    }

    /// The prompt of a schema pass, and the indexes of it where the pass takes its checkpoints.
    ///
    /// The grammar starts at the end of the prompt, thus the prompt must end where the answer
    /// starts. A model whose reasoning protocol declares an ``ReasoningConfig/answerOpening``
    /// (Inkling 2) renders no generation prompt: the model writes the header of its answer after
    /// the prompt. The pass renders `messages` with thinking off, as no thinking frame comes
    /// before that header then, and appends the header. Muse Glimmer and GPT-OSS write the end of
    /// the header themselves, and their templates have no switch that turns thinking off, thus the
    /// pass appends that end to the prompt of the template. The template of a model that always
    /// thinks (DeepSeek-R1) opens a think block, and the pass appends the text that closes it. A
    /// model whose template toggles thinking with a flag (Qwen) opens a think block after its
    /// generation prompt when thinking is on.
    /// The pass renders `messages` with thinking off, as the tool path does when the caller
    /// declares no reasoning, thus the prompt ends after a closed, empty think block. Every other
    /// model keeps `input`.
    ///
    /// A model whose protocol declares a ``ReasoningConfig/reasoningBeforeAnswer`` (Muse Glimmer)
    /// thinks first. The prompt then ends where the template ends it, and names the reasoning
    /// phase that comes before the grammar. A reasoning that the budget cuts is closed with the
    /// ``ReasoningConfig/budgetTransition`` of the model, thus the pass still gives its answer.
    /// The reasoning level of the request turns the reasoning off.
    ///
    /// The checkpoints go at the end of the instructions and at the end of the last message of
    /// the render the pass feeds, before the header or the generation prompt, as the checkpoints
    /// of a plain pass do.
    ///
    /// - Parameters:
    ///   - messages: The chat messages of the schema prompt, the schema included
    ///   - input: The prompt rendered with no thinking state
    ///   - resolved: The resolver-patched configuration of the call
    ///   - reasoningLevel: The reasoning level of the request
    ///   - context: The loaded model context
    /// - Returns: The prompt the schema pass feeds, its checkpoint indexes, and its reasoning
    ///   phase.
    /// - Throws: `unsupportedCapability` when thinking cannot go off, or the error of the
    ///   processor.
    static func schemaInput(
        messages: [Chat.Message], input: LMInput, resolved: ModelConfiguration,
        reasoningLevel: ContextOptions.ReasoningLevel?, context: ModelContext
    ) async throws -> GuidedPrompt {
        guard
            let schema = try schemaRender(resolved: resolved, reasoningLevel: reasoningLevel)
        else {
            return GuidedPrompt(
                input: input,
                checkpointBoundaries: await ThinkingRender().checkpointBoundaries(
                    of: input, messages: messages, tools: nil, context: context))
        }
        let prompt = try await schema.render.prepare(
            messages: messages, tools: nil, context: context)
        let boundaries = await schema.render.checkpointBoundaries(
            of: prompt, messages: messages, tools: nil, context: context)
        guard let reasoning = schema.reasoning else {
            return GuidedPrompt(
                input: ThinkingRender.openingAnswer(
                    of: prompt, config: schema.config, tokenizer: context.tokenizer),
                checkpointBoundaries: boundaries)
        }
        return GuidedPrompt(
            input: prompt, checkpointBoundaries: boundaries,
            reasoning: ReasoningBeforeGrammar(
                reasoning, config: schema.config, tokenizer: context.tokenizer))
    }

    /// Runs schema output: guided generation constrained to the JSON schema of the request, after
    /// a reasoning phase when the prompt names one.
    ///
    /// The reasoning streams as reasoning, and takes at most what the completion reserve of the
    /// grammar leaves of the budget.
    ///
    /// The pass takes the prompt cache of the session for the prefix its prompt shares with the
    /// ledger of that cache, and checks its own ledger in (see
    /// ``runGuidedLoop(input:checkpointBoundaries:grammar:maxTokens:promptCache:speculation:sampling:context:onText:)``).
    ///
    /// - Parameters:
    ///   - schemaJSON: The JSON schema the grammar constrains to
    ///   - prompt: The rendered prompt, the indexes of it where the pass takes its checkpoints,
    ///     and its reasoning phase
    ///   - modelID: The model identifier the constraint caches key on
    ///   - requestedMaxTokens: The caller's token budget, when set
    ///   - requestedTemperature: The caller's temperature, when set
    ///   - samplingConfiguration: The translated sampling mode
    ///   - entryID: The transcript entry id for response events
    ///   - reasoningEntryID: The transcript entry id for reasoning events
    ///   - promptCache: The session's prompt-cache slot
    ///   - speculation: The MTP drafter the pass speculates with, or nil
    ///   - context: The loaded model context
    ///   - channel: The channel to send response events into
    func runSchemaGeneration(
        schemaJSON: String,
        prompt: GuidedPrompt,
        modelID: String,
        requestedMaxTokens: Int?,
        requestedTemperature: Double?,
        samplingConfiguration: MLXSamplingConfiguration?,
        entryID: ResponseEntryID,
        reasoningEntryID: ReasoningEntryID,
        promptCache: ExecutorPromptCacheSlot,
        speculation: MTPSpeculation?,
        context: ModelContext,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        let maxTokens = requestedMaxTokens ?? Self.defaultMaxTokens
        let grammar = try await Self.guidedGrammar(
            kind: .json,
            source: schemaJSON,
            reserveSchemaJSON: schemaJSON,
            maxTokens: maxTokens,
            modelID: modelID,
            context: context)

        let phase = try await runReasoningBeforeGrammar(
            of: prompt, grammar: grammar, maxTokens: maxTokens,
            reasoningMaxTokens: Swift.max(maxTokens - grammar.completionReserve, 1),
            requestedTemperature: requestedTemperature,
            samplingConfiguration: samplingConfiguration, reasoningEntryID: reasoningEntryID,
            responseEntryID: entryID, promptCache: promptCache, speculation: speculation,
            components: GenerationComponents(), context: context, channel: channel)
        guard let phase else {
            await Self.emitIncompleteOutput(entryID: entryID, into: channel)
            return
        }

        let (textStream, textContinuation) = AsyncStream<String>.makeStream()
        async let forwarder: Void = {
            for await text in textStream {
                await Self.emitResponse(
                    text, entryID: entryID, into: channel)
            }
        }()

        let pass = try await Self.runGuidedLoop(
            input: phase.input, checkpointBoundaries: phase.checkpointBoundaries,
            grammar: grammar.sized(for: phase.maxTokens),
            maxTokens: phase.maxTokens, promptCache: promptCache, speculation: speculation,
            sampling: Self.guidedSampling(
                maxTokens: phase.maxTokens, requestedTemperature: requestedTemperature,
                samplingConfiguration: samplingConfiguration),
            context: context
        ) { textContinuation.yield($0) }

        let cancellationError: Error?
        do {
            try Task.checkCancellation()
            cancellationError = nil
        } catch {
            cancellationError = error
        }
        textContinuation.finish()
        await forwarder
        if let cancellationError {
            throw cancellationError
        }

        if let generatedTokenCount = pass.generatedTokenCount {
            await Self.emitUsage(
                input: phase.promptUsage
                    ?? Self.usageInput(fedTokenCount: pass.fedTokenCount, promptCache: promptCache),
                output: phase.outputUsage(generatedTokenCount: generatedTokenCount),
                entryID: entryID,
                into: channel)
        }
        if pass.incomplete {
            await Self.emitIncompleteOutput(entryID: entryID, into: channel)
        }
    }

    /// Unconstrained text generation. Used on the no-tools/no-schema
    /// path when the model has no reasoning config to route through.
    func runUnconstrained(
        input: LMInput,
        checkpointBoundaries: ExecutorCheckpointBoundaries,
        requestedMaxTokens: Int?,
        requestedTemperature: Double?,
        samplingConfiguration: MLXSamplingConfiguration?,
        entryID: ResponseEntryID,
        promptCache: ExecutorPromptCacheSlot,
        speculation: MTPSpeculation?,
        context: ModelContext,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        // Use a finite default when the framework doesn't specify a
        // token limit; there's no grammar to stop the model naturally.
        let parameters = Self.makeParameters(
            maxTokens: requestedMaxTokens ?? Self.defaultMaxTokens,
            requestedTemperature: requestedTemperature,
            samplingConfiguration: samplingConfiguration
        )
        let plan = try Self.planPromptCache(
            promptCache, input: input, parameters: parameters,
            checkpointBoundaries: checkpointBoundaries, speculation: speculation,
            context: context)

        // The token-recording form is what lets this pass leave a prompt
        // cache behind: the ledger of that cache names the render plus the
        // tokens generation fed into it, and the text stream alone does not
        // carry those token identifiers.
        try await withCommittedGeneration(plan: plan, promptCache: promptCache) {
            preparedState, handOff in
            try generateTaskRecordingTokens(
                input: plan?.input ?? input,
                cache: plan?.caches,
                state: plan?.state,
                parameters: parameters,
                context: context,
                speculation: speculation,
                mtpContinuation: plan?.drafterState,
                preparedState: preparedState,
                handOff: handOff)
        } consume: { stream, _ in
            for await generation in stream {
                try Task.checkCancellation()
                switch generation {
                case .chunk(let text):
                    await Self.emitResponse(text, entryID: entryID, into: channel)
                case .info(let info):
                    // MLX-LM emits one .info event at end-of-generation with
                    // authoritative scalar token counts (`promptTokenCount`
                    // is the prompt; `generationTokenCount` is the
                    // model-generated completion -- see GenerationResults.swift's
                    // `GenerateCompletionInfo` definition).
                    Self.observeCompletion(info)
                    await Self.emitUsage(
                        input: Self.usageInput(
                            fedTokenCount: info.promptTokenCount, promptCache: promptCache),
                        output: .init(
                            totalTokenCount: Self.generatedTokenCount(of: info),
                            reasoningTokenCount: 0),
                        entryID: entryID, into: channel)
                case .reasoning:
                    // Dropped on purpose. Anything with a resolved config goes to
                    // `runReasoning`, so reaching here means the caller did not declare
                    // `.reasoning` and forwarding it would defeat the capability gate.
                    break
                case .toolCall(_):
                    break
                case .rejectedToolCall(let rejection):
                    throw RejectedToolCallError(rejection)
                case .steering:
                    break
                }
            }
        }
    }

    /// Dispatches the no-tools/no-schema path: reasoning routing when a
    /// config resolved, otherwise plain unconstrained text.
    ///
    /// `checkpointBoundaries` are the checkpoint positions of the input this
    /// method feeds: the reasoning input when `reasoningSetup` is set,
    /// and `fallbackInput` otherwise.
    func runTextGeneration(
        reasoningSetup: (input: LMInput, config: ReasoningConfig, primedInside: Bool)?,
        fallbackInput: LMInput,
        checkpointBoundaries: ExecutorCheckpointBoundaries,
        requestedMaxTokens: Int?,
        requestedTemperature: Double?,
        samplingConfiguration: MLXSamplingConfiguration?,
        responseEntryID: ResponseEntryID,
        reasoningEntryID: ReasoningEntryID,
        promptCache: ExecutorPromptCacheSlot,
        speculation: MTPSpeculation?,
        context: ModelContext,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        if let reasoning = reasoningSetup {
            try await runReasoning(
                input: reasoning.input,
                checkpointBoundaries: checkpointBoundaries,
                reasoningConfig: reasoning.config,
                primedInside: reasoning.primedInside,
                requestedMaxTokens: requestedMaxTokens,
                requestedTemperature: requestedTemperature,
                samplingConfiguration: samplingConfiguration,
                responseEntryID: responseEntryID,
                reasoningEntryID: reasoningEntryID,
                promptCache: promptCache,
                speculation: speculation,
                context: context,
                channel: channel)
        } else {
            try await runUnconstrained(
                input: fallbackInput,
                checkpointBoundaries: checkpointBoundaries,
                requestedMaxTokens: requestedMaxTokens,
                requestedTemperature: requestedTemperature,
                samplingConfiguration: samplingConfiguration,
                entryID: responseEntryID,
                promptCache: promptCache,
                speculation: speculation,
                context: context,
                channel: channel)
        }
    }

    /// Reasoning-aware unconstrained generation.
    ///
    /// Routes thinking delimited by the model's reasoning markers to
    /// `.reasoning` events and the rest to `.response`, using a raw
    /// protocol-neutral token decoder when the format owns framing, or a
    /// self-owned `StreamingDetokenizer` for ordinary formats. The loop
    /// sees real token IDs for an accurate reasoning token count.
    func runReasoning(
        input: LMInput,
        checkpointBoundaries: ExecutorCheckpointBoundaries,
        reasoningConfig: ReasoningConfig,
        primedInside: Bool,
        requestedMaxTokens: Int?,
        requestedTemperature: Double?,
        samplingConfiguration: MLXSamplingConfiguration?,
        responseEntryID: ResponseEntryID,
        reasoningEntryID: ReasoningEntryID,
        promptCache: ExecutorPromptCacheSlot,
        speculation: MTPSpeculation?,
        context: ModelContext,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        let parameters = Self.makeParameters(
            maxTokens: requestedMaxTokens ?? Self.defaultMaxTokens,
            requestedTemperature: requestedTemperature,
            samplingConfiguration: samplingConfiguration
        )

        // The collector matches the delimiters by token id when the tokenizer
        // has them as single tokens, and scans the decoded text otherwise.
        var collector = ReasoningTokenCollector(
            config: reasoningConfig, primedInside: primedInside,
            tokenizer: context.tokenizer)
        let format = context.configuration.toolCallFormat ?? .json
        var protocolDecoder = format.makeProtocolTokenStreamDecoder(
            tokenizer: context.tokenizer,
            tools: nil,
            stopStrings: context.configuration.effectiveStopStrings)
        var reasoningTokenCount = 0
        var completionInfo: GenerateCompletionInfo?
        // Surfaced as a thrown error, as on the schema and allowed-tool
        // paths: this path passes no tools, so a tool-call-shaped output is
        // never executable.
        var events = DecodedEvents(answerRelease: .atOnce)
        try await runProtocolPass(
            input: input, parameters: parameters,
            handler: RawTokenLoopHandler(decoder: protocolDecoder),
            checkpointBoundaries: checkpointBoundaries, promptCache: promptCache,
            speculation: speculation, context: context
        ) { stream, task in
            var passStop = ProtocolPassStop()
            for await generation in stream {
                try Task.checkCancellation()
                switch generation {
                case .token where passStop.hasStopped:
                    continue
                case .token(let token):
                    if var decoder = protocolDecoder {
                        if decoder.isInsideReasoning {
                            reasoningTokenCount += 1
                        }
                        let decoderContinues = decoder.push(token) { events.consume($0) }
                        protocolDecoder = decoder
                        await Self.sendSegments(
                            of: &events, responseEntryID: responseEntryID,
                            reasoningEntryID: reasoningEntryID, channel: channel)
                        if let rejection = events.rejectedToolCall {
                            throw RejectedToolCallError(rejection)
                        }
                        if !decoderContinues {
                            passStop.end(task)
                        }
                    } else {
                        // One `.token` == one real token, so this is a true
                        // token count. Closing delimiters are deliberately
                        // attributed to reasoning until the emitter consumes
                        // them, then the final usage count is clamped.
                        if collector.isInsideReasoning {
                            reasoningTokenCount += 1
                        }
                        for segment in collector.ingest(token) {
                            await Self.send(
                                segment, responseEntryID: responseEntryID,
                                reasoningEntryID: reasoningEntryID, channel: channel)
                        }
                    }
                case .info(let info):
                    Self.observeCompletion(info)
                    completionInfo = info
                }
            }
        }

        let endedInsideReasoning: Bool
        if var decoder = protocolDecoder {
            endedInsideReasoning = decoder.isInsideReasoning
            _ = decoder.finish { events.consume($0) }
            await Self.sendSegments(
                of: &events, responseEntryID: responseEntryID,
                reasoningEntryID: reasoningEntryID, channel: channel)
            protocolDecoder = decoder
            if let rejection = events.rejectedToolCall {
                throw RejectedToolCallError(rejection)
            }
            // This path declares no tools: a protocol decoder then accepts a tool frame the model
            // wrote, and the frame has nowhere to go. Model output reaches this, so it is logged
            // rather than asserted.
            for call in events.toolCalls {
                Self.protocolLogger.error(
                    "Dropping a tool call to \(call.function.name) on a turn with no tools")
            }
        } else {
            for segment in collector.finalize() {
                await Self.send(
                    segment, responseEntryID: responseEntryID,
                    reasoningEntryID: reasoningEntryID, channel: channel)
            }
            endedInsideReasoning = collector.isInsideReasoning
        }

        // If generation ended while still inside a thinking block, the model
        // was cut off mid-thought (e.g. it exhausted the token budget before
        // emitting `</think>`). Signal it so a consumer doesn't mistake an
        // empty or partial answer for the model's chosen response — mirrors
        // the guided path's `incompleteOutput` convention.
        if endedInsideReasoning {
            await Self.emitIncompleteOutput(entryID: responseEntryID, into: channel)
        }

        if let info = completionInfo {
            // Single source of truth for usage: one authoritative
            // `.updateUsage` (the framework's aggregator replaces wholesale,
            // so we must not also rely on per-delta auto-summing). The
            // reasoning count is clamped to never exceed the total.
            await Self.emitUsage(
                input: Self.usageInput(
                    fedTokenCount: info.promptTokenCount, promptCache: promptCache),
                output: .init(
                    totalTokenCount: Self.generatedTokenCount(of: info),
                    reasoningTokenCount: min(reasoningTokenCount, info.generationTokenCount)),
                entryID: responseEntryID, into: channel)
        }
    }

    /// Routes one scanned segment to the appropriate channel entry.
    static func send(
        _ segment: ReasoningEventEmitter.Segment,
        responseEntryID: ResponseEntryID,
        reasoningEntryID: ReasoningEntryID,
        channel: LanguageModelExecutorGenerationChannel
    ) async {
        switch segment {
        case .reasoning(let text):
            await Self.emitReasoning(text, entryID: reasoningEntryID, into: channel)
        case .response(let text):
            await Self.emitResponse(text, entryID: responseEntryID, into: channel)
        }
    }

    /// Sends the text that waits in `events`, in the order the model wrote it.
    static func sendSegments(
        of events: inout DecodedEvents, responseEntryID: ResponseEntryID,
        reasoningEntryID: ReasoningEntryID, channel: LanguageModelExecutorGenerationChannel
    ) async {
        for segment in events.takeSegments() {
            await send(
                segment, responseEntryID: responseEntryID, reasoningEntryID: reasoningEntryID,
                channel: channel)
        }
    }

    /// Prepares an `LMInput` for the unconstrained reasoning path with
    /// thinking explicitly on, off, or unspecified. Maps the package-
    /// internal `cannotDisableReasoning` to the framework's
    /// `unsupportedCapability` so always-on models surface a typed error
    /// before generation rather than leaking `<think>` into `.response`.
    ///
    /// - Parameters:
    ///   - messages: The chat messages the prompt renders from
    ///   - config: The reasoning protocol of the model
    ///   - thinkingEnabled: `true` / `false` to force thinking on / off, `nil` for the default
    ///   - effort: The named reasoning effort level, or `nil` for the default of the template
    ///   - context: The loaded model context whose processor renders the prompt
    ///   - cannotDisableMessage: The description of the error for a model that always reasons
    /// - Returns: The render that made the prompt, and the prepared prompt
    /// - Throws: `unsupportedCapability` when thinking cannot go off, or the error of the processor
    static func preparedInput(
        messages: [Chat.Message],
        config: ReasoningConfig,
        thinkingEnabled: Bool?,
        effort: String? = nil,
        context: ModelContext,
        cannotDisableMessage: String
    ) async throws -> (render: ThinkingRender, input: LMInput) {
        let render = try thinkingRender(
            config: config, thinkingEnabled: thinkingEnabled, effort: effort,
            cannotDisableMessage: cannotDisableMessage)
        return (
            render, try await render.prepare(messages: messages, tools: nil, context: context)
        )
    }

    /// The prompt of a no-tools text pass, with the ``ReasoningConfig/answerOpening`` of
    /// `config` after it when thinking is off.
    ///
    /// A model whose protocol declares an answer opening (Inkling 2) writes the header of its
    /// next frame itself, and its template reads thinking off only as a hint: with
    /// `reasoning_effort: none` the model still opens a thinking frame, which can spend the
    /// whole token budget and leave the answer empty. The header after the prompt starts the
    /// answer frame, thus thinking off is a hard off. The prompt of a tool turn ends before
    /// that header, also when the template wrote it, as the header would leave the model no
    /// tool frame (``ThinkingRender/prepare(_:processor:tokenizer:)``).
    ///
    /// - Parameters:
    ///   - prepared: The render and the prompt it made
    ///   - config: The reasoning protocol of the model
    ///   - thinkingEnabled: The thinking state the prompt was rendered with
    ///   - tokenizer: The tokenizer of the model
    /// - Returns: `prepared`, with the answer opening after its prompt when thinking is off.
    static func answering(
        _ prepared: (render: ThinkingRender, input: LMInput), config: ReasoningConfig,
        thinkingEnabled: Bool?, tokenizer: any Tokenizer
    ) -> (render: ThinkingRender, input: LMInput) {
        guard thinkingEnabled == false else { return prepared }
        return (
            prepared.render,
            ThinkingRender.openingAnswer(of: prepared.input, config: config, tokenizer: tokenizer)
        )
    }

    /// What a pass decoded from its tokens: its calls, and the text that waits to go to the
    /// channel.
    struct DecodedEvents {
        /// When the answer text of a pass goes out.
        enum AnswerRelease {
            /// Each piece at once.
            case atOnce
            /// From the first word on. White space alone before a call makes no response entry.
            case fromFirstWord
            /// Never: the pass is no place for the answer.
            case never
        }

        /// When the next piece of the answer goes out.
        private var answerRelease: AnswerRelease

        /// The white space that waits for the first word of the answer.
        private var blankStart = ""

        /// The text segments that wait to go to the channel.
        private var segments: [ReasoningEventEmitter.Segment] = []

        /// The calls of the model, in its order.
        private(set) var toolCalls: [MLXLMCommon.ToolCall] = []

        /// The first tool-call-shaped output that cannot run.
        private(set) var rejectedToolCall: RejectedToolCall?

        /// Creates the record of a pass that decoded nothing yet.
        ///
        /// - Parameter answerRelease: When the answer text goes out.
        init(answerRelease: AnswerRelease) {
            self.answerRelease = answerRelease
        }

        /// Records one event of a decoder. After a rejected call it records nothing more.
        ///
        /// - Parameter event: The event.
        /// - Returns: Whether the generation goes on.
        @discardableResult
        mutating func consume(_ event: TokenStreamEvent) -> Bool {
            guard rejectedToolCall == nil else { return false }
            switch event {
            case .reasoning(let text): segments.append(.reasoning(text))
            case .response(let text): append(answer: text)
            case .toolCall(let call): toolCalls.append(call)
            case .rejectedToolCall(let rejection):
                rejectedToolCall = rejection
                return false
            case .protocolError(let message): protocolLogger.error("\(message)")
            case .stop: return false
            }
            return true
        }

        /// Queues a piece of the answer as ``answerRelease`` tells.
        private mutating func append(answer text: String) {
            switch answerRelease {
            case .never: break
            case .atOnce: segments.append(.response(text))
            case .fromFirstWord:
                blankStart += text
                guard text.contains(where: { !$0.isWhitespace }) else { return }
                releaseBlankAnswer()
            }
        }

        /// Queues the start of the answer that still waits. A pass that wrote no word and no call
        /// answered with that white space, or with nothing. A rejected call is no answer.
        mutating func releaseBlankAnswer() {
            guard answerRelease == .fromFirstWord, rejectedToolCall == nil else { return }
            segments.append(.response(blankStart))
            answerRelease = .atOnce
        }

        /// Gives the queued segments, and empties the queue.
        ///
        /// - Returns: The segments, in the order the decoder gave them.
        mutating func takeSegments() -> [ReasoningEventEmitter.Segment] {
            defer { segments.removeAll() }
            return segments
        }
    }

    /// Maps a requested reasoning level to a thinking on/off/unspecified
    /// flag. `nil` (no opinion) defers to the strategy's default; any
    /// concrete level means "think" (v1 does not modulate depth); only the
    /// package convention `.custom("no_think")` means "off".
    static func thinkingEnabled(for level: ContextOptions.ReasoningLevel?) -> Bool? {
        guard let level else { return nil }
        switch level {
        case .light, .moderate, .deep:
            return true
        case .custom(let value):
            let normalized = value.trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
            return normalized == "no_think" ? false : true
        @unknown default:
            // A future level we don't recognize → default to thinking on.
            assertionFailure("Unrecognized reasoning level: \(level)")
            logger.error("Unrecognized reasoning level \(level); thinking stays on")
            return true
        }
    }

    /// The named reasoning effort level that a requested level sends to the template, or
    /// `nil` to keep the default level of the template.
    ///
    /// Only a `.custom` level has a name: `.custom("low")` gives `low`. The package convention
    /// `.custom("no_think")` turns thinking off and names no level. An empty name, the levels
    /// `.light`, `.moderate` and `.deep`, and no level give `nil`, thus their renders do not
    /// change. A model whose protocol has no ``ReasoningConfig/effortKey`` ignores the name.
    static func reasoningEffort(for level: ContextOptions.ReasoningLevel?) -> String? {
        guard case .custom(let value) = level else { return nil }
        let normalized = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty, normalized != "no_think" else { return nil }
        return normalized
    }

    /// The effective thinking state for a `.templateFlag` model: an
    /// unspecified level defers to the template's own `defaultOn`.
    ///
    /// Resolve through this rather than collapsing the optional at the call site.
    /// Reading `nil` as "on" holds only for a `defaultOn: true` family and
    /// disagrees with the rendered prompt for Gemma 4, which defaults off.
    static func thinkingEnabled(
        for level: ContextOptions.ReasoningLevel?, defaultOn: Bool
    ) -> Bool {
        thinkingEnabled(for: level) ?? defaultOn
    }

    /// Decodes the rendered prompt's tail and asks whether it ends inside an
    /// open reasoning block (some model families prefill the opening
    /// delimiter).
    /// Build the Phase-2 continuation input: the tool-aware prompt with the
    /// completed reasoning token IDs appended along the sequence axis.
    ///
    /// The prompt tokens keep whatever rank the model's processor produced
    /// ([N] from LLM processors, [1, N] from VLM processors — VLM `prepare`
    /// requires the batched form), and processed image/video content is
    /// carried through so a VLM's Phase-2 prefill still sees its pixels.
    static func continuationInput(
        from input: LMInput, appending tokenIDs: [Int]
    ) -> LMInput {
        let promptTokens = input.text.tokens
        let appended = tokenArray(tokenIDs, shapedLike: promptTokens)
        return LMInput(
            text: .init(tokens: concatenated([promptTokens, appended], axis: -1)),
            image: input.image,
            video: input.video)
    }

    /// `tokenIDs` as a token array in the dtype and the rank of `promptTokens`: one row of a
    /// batch for a prompt a VLM processor batched, and a plain vector otherwise.
    ///
    /// - Parameters:
    ///   - tokenIDs: The token IDs.
    ///   - promptTokens: The prompt tokens whose dtype and rank the array takes.
    /// - Returns: The token array.
    static func tokenArray(_ tokenIDs: [Int], shapedLike promptTokens: MLXArray) -> MLXArray {
        let tokens = MLXArray(tokenIDs.map { Int32($0) }).asType(promptTokens.dtype)
        return promptTokens.ndim == LMInput.Text.batchedTokenRank ? tokens[.newAxis, 0...] : tokens
    }

    /// A reasoning phase that comes before the grammar phase of a pass.
    struct ReasoningBeforeGrammar {
        /// The reasoning protocol whose close ends the phase.
        let config: ReasoningConfig

        /// The tokens the phase appends to the prompt to open the reasoning; empty when the
        /// template or the model opens it.
        let openerTokenIDs: [Int]

        /// The tokens between the end of the reasoning and the start of the grammar; empty when
        /// the output starts at the end of the reasoning.
        var answerOpeningTokenIDs: [Int] = []

        /// The tokens that close a reasoning that ended before its close, or nil when the pass
        /// must not go on from a cut thought.
        var cutTransitionTokenIDs: [Int]?

        /// Creates the reasoning phase before a tool call, which ends the turn when its reasoning
        /// is cut.
        ///
        /// - Parameters:
        ///   - config: The reasoning protocol
        ///   - openerTokenIDs: The tokens that open the reasoning
        init(config: ReasoningConfig, openerTokenIDs: [Int]) {
            self.config = config
            self.openerTokenIDs = openerTokenIDs
        }

        /// Creates the reasoning phase before a constrained answer, which goes on to the answer
        /// when its reasoning is cut.
        ///
        /// - Parameters:
        ///   - reasoning: How the model thinks before the answer
        ///   - config: The reasoning protocol that declares it
        ///   - tokenizer: The tokenizer of the model
        init(_ reasoning: ReasoningBeforeAnswer, config: ReasoningConfig, tokenizer: any Tokenizer)
        {
            let transition = config.budgetTransition ?? .immediate
            func tokens(_ text: String) -> [Int] {
                tokenizer.encode(text: text, addSpecialTokens: false)
            }
            self.init(config: config, openerTokenIDs: tokens(reasoning.opening))
            answerOpeningTokenIDs = tokens(reasoning.answerOpening)
            cutTransitionTokenIDs = tokens(
                transition.beforeEndDelimiter + config.endDelimiter
                    + transition.afterEndDelimiter)
        }
    }

    /// Where the grammar phase of a pass starts, after its reasoning phase or without one.
    struct GrammarPhase {
        /// The prompt the grammar goes on from.
        let input: LMInput

        /// The indexes of ``input`` where the phase takes its checkpoints.
        let checkpointBoundaries: ExecutorCheckpointBoundaries

        /// The token budget of the phase.
        let maxTokens: Int

        /// The tokens of the reasoning, none without a reasoning phase.
        var reasoningTokenCount = 0

        /// The prompt usage of the pass, or nil when the grammar phase is the whole pass. The
        /// opener and the reasoning the grammar phase reads are no prompt tokens, thus the
        /// prompt is the one the reasoning phase read.
        var promptUsage: LanguageModelExecutorGenerationChannel.Usage.Input?

        /// The output usage of the pass: the reasoning and the output of the grammar phase.
        ///
        /// - Parameter generatedTokenCount: The tokens the grammar phase generated.
        /// - Returns: The output usage.
        func outputUsage(
            generatedTokenCount: Int
        ) -> LanguageModelExecutorGenerationChannel.Usage.Output {
            .init(
                totalTokenCount: generatedTokenCount + reasoningTokenCount,
                reasoningTokenCount: reasoningTokenCount)
        }
    }

    /// Runs the reasoning phase of `prompt`, when it names one, and gives where the grammar phase
    /// starts.
    ///
    /// The grammar phase continues from the raw tokens of the reasoning (no decode and
    /// re-encode), thus the grammar starts from the exact state after the close. It gets what the
    /// reasoning left of `maxTokens`, and at least the completion reserve of `grammar`, thus it
    /// always has room to close its output.
    ///
    /// - Parameters:
    ///   - prompt: The prompt of the turn, and its reasoning phase
    ///   - grammar: The grammar and reserves of the grammar phase
    ///   - maxTokens: The token budget of the two phases together
    ///   - reasoningMaxTokens: The most of `maxTokens` the reasoning takes
    ///   - requestedTemperature: The caller's temperature, when set
    ///   - samplingConfiguration: The translated sampling mode
    ///   - reasoningEntryID: The transcript entry id for reasoning events
    ///   - responseEntryID: The transcript entry id for response events
    ///   - promptCache: The session's prompt-cache slot
    ///   - speculation: The MTP drafter the phase speculates with, or nil
    ///   - components: The logit processors that limit the reasoning
    ///   - context: The loaded model context
    ///   - channel: The channel to send reasoning events into
    /// - Returns: The start of the grammar phase, or nil when the reasoning ended before its close
    ///   and ``ReasoningBeforeGrammar/cutTransitionTokenIDs`` names no tokens to close it.
    /// - Throws: The errors of ``runReasoningPhase(input:checkpointBoundaries:config:primedInside:maxTokens:requestedTemperature:samplingConfiguration:reasoningEntryID:responseEntryID:promptCache:speculation:components:context:channel:)``.
    func runReasoningBeforeGrammar(
        of prompt: GuidedPrompt,
        grammar: GuidedGrammar,
        maxTokens: Int,
        reasoningMaxTokens: Int,
        requestedTemperature: Double?,
        samplingConfiguration: MLXSamplingConfiguration?,
        reasoningEntryID: ReasoningEntryID,
        responseEntryID: ResponseEntryID,
        promptCache: ExecutorPromptCacheSlot,
        speculation: MTPSpeculation?,
        components: GenerationComponents,
        context: ModelContext,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws -> GrammarPhase? {
        guard let reasoning = prompt.reasoning else {
            return GrammarPhase(
                input: prompt.input, checkpointBoundaries: prompt.checkpointBoundaries,
                maxTokens: maxTokens)
        }
        let opener = reasoning.openerTokenIDs
        let reasoningInput =
            opener.isEmpty
            ? prompt.input : Self.continuationInput(from: prompt.input, appending: opener)
        let outcome = try await runReasoningPhase(
            input: reasoningInput, checkpointBoundaries: prompt.checkpointBoundaries,
            config: reasoning.config,
            primedInside: Self.reasoningPrimedInside(
                input: reasoningInput, config: reasoning.config, tokenizer: context.tokenizer),
            maxTokens: reasoningMaxTokens, requestedTemperature: requestedTemperature,
            samplingConfiguration: samplingConfiguration, reasoningEntryID: reasoningEntryID,
            responseEntryID: responseEntryID, promptCache: promptCache, speculation: speculation,
            components: components, context: context, channel: channel)
        guard let closing = outcome.hasClosed ? [] : reasoning.cutTransitionTokenIDs else {
            return nil
        }
        // The slot still names the plan of the reasoning phase. The prompt of that phase is the
        // prompt of the turn and the opener, which is no prompt token.
        let promptUsage = Self.usageInput(
            fedTokenCount: outcome.fedTokenCount, appendedTokenCount: opener.count,
            promptCache: promptCache)
        let grammarPrompt = Self.grammarPhasePrompt(
            continuing: prompt.input, opener: opener,
            reasoning: outcome.tokenIDs + closing + reasoning.answerOpeningTokenIDs,
            splicedPrompt: outcome.splicedPrompt,
            checkpointBoundaries: prompt.checkpointBoundaries)
        promptCache.continueTurn(
            rendering: prompt.input.text.tokens.asArray(Int.self),
            withPrompt: grammarPrompt.input.text.tokens.asArray(Int.self))
        return GrammarPhase(
            input: grammarPrompt.input, checkpointBoundaries: grammarPrompt.checkpointBoundaries,
            maxTokens: Swift.max(maxTokens - outcome.tokenIDs.count, grammar.completionReserve),
            reasoningTokenCount: outcome.tokenIDs.count, promptUsage: promptUsage)
    }

    /// The prompt of the grammar phase of a pass after its reasoning phase, and
    /// the checkpoint boundaries of that prompt.
    ///
    /// The grammar phase continues the caches the reasoning phase left: its prompt is the
    /// prompt of the reasoning phase and the reasoning. A reasoning phase whose plan spliced
    /// past a committed turn left caches that hold the tokens the model wrote, not the render,
    /// thus the prompt then holds those tokens, and the grammar phase reads what the reasoning
    /// phase read. Its boundaries move onto those tokens
    /// (``ExecutorSplicedPrompt/representing(_:)``). A splice comes from a plan, which a prompt
    /// with media never has, thus such a prompt keeps the render.
    ///
    /// - Parameters:
    ///   - input: The prompt of the turn.
    ///   - openerTokenIDs: The opener of the reasoning, which the prompt of the reasoning phase
    ///     appends to `input`. The tokens a splice represents hold it already.
    ///   - reasoningTokenIDs: The reasoning the reasoning phase wrote, and the tokens between it
    ///     and the start of the grammar.
    ///   - splicedPrompt: The splice of the plan of the reasoning phase, or nil.
    ///   - checkpointBoundaries: The checkpoint boundaries of `input`.
    /// - Returns: The prompt of the grammar phase, and its checkpoint boundaries.
    static func grammarPhasePrompt(
        continuing input: LMInput, opener openerTokenIDs: [Int], reasoning reasoningTokenIDs: [Int],
        splicedPrompt: ExecutorSplicedPrompt?, checkpointBoundaries: ExecutorCheckpointBoundaries
    ) -> (input: LMInput, checkpointBoundaries: ExecutorCheckpointBoundaries) {
        guard let splicedPrompt else {
            return (
                continuationInput(from: input, appending: openerTokenIDs + reasoningTokenIDs),
                checkpointBoundaries
            )
        }
        let tokens = tokenArray(
            splicedPrompt.representedTokens + reasoningTokenIDs, shapedLike: input.text.tokens)
        return (
            LMInput(text: .init(tokens: tokens)),
            splicedPrompt.representing(checkpointBoundaries)
        )
    }

    static func reasoningPrimedInside(
        input: LMInput, config: ReasoningConfig, tokenizer: any Tokenizer
    ) -> Bool {
        ReasoningEventEmitter.promptEndsInsideReasoning(
            promptTokens: input.text.tokens.asArray(Int.self), config: config,
            tokenizer: tokenizer)
    }

    /// What the reasoning phase before a grammar phase gave.
    struct ReasoningPhaseOutcome {
        /// The tokens the phase generated, up to the token that closed the reasoning.
        let tokenIDs: [Int]

        /// Whether the reasoning closed. It did not when the phase ran out of budget, or the
        /// model stopped, inside of it.
        let hasClosed: Bool

        /// The prompt tokens the generation of the phase fed: the prompt after the prefix the
        /// prompt cache served, and after the tokens the phase fed before its generation to take
        /// a checkpoint (``ExecutorPromptCacheSlot/prefilledTokenCount``).
        let fedTokenCount: Int

        /// The splice of the plan of the phase, or nil when its caches represent its prompt
        /// as rendered or the phase carried no cache (a prompt with media).
        let splicedPrompt: ExecutorSplicedPrompt?
    }

    /// The phase before a grammar: generate reasoning unconstrained until
    /// the model closes its thinking block, routing reasoning text to
    /// `.reasoning` events and retaining the raw token IDs to prefill into the
    /// constrained Phase 2.
    ///
    /// The phase plans the prompt cache of the session and commits its own
    /// cache as a plain pass does
    /// (``withCommittedGeneration(plan:promptCache:generate:consume:)``): it
    /// feeds only the prompt past the prefix the cache serves, takes the
    /// checkpoints of `checkpointBoundaries`, resumes the MTP drafter state
    /// the cache keeps, and checks its ledger in: the prompt and the reasoning
    /// up to the token before the one that closed it. Phase 2 plans from that
    /// ledger, thus it feeds the closing token and nothing again. Caches that
    /// cannot step back over that token keep it, and Phase 2 then feeds what
    /// ``ExecutorPromptCacheSlot/continueTurn(rendering:withPrompt:)`` finds.
    ///
    /// The generation task is drained before the phase returns, and the GPU
    /// stream is synchronized, thus Phase 2's prefill never overlaps Phase 1's
    /// in-flight forward pass on the shared `Stream`, which would trip a Metal
    /// command-buffer assertion. An error exit drains the task but does NOT
    /// synchronize: respond's outer `catch` is the single GPU-sync point for
    /// that path, and cascading syncs across nested catches can race the
    /// Metal command-buffer state during teardown.
    ///
    /// If the reasoning did not close (budget exhausted mid-thought), the
    /// caller must close it or skip Phase 2 rather than start the grammar
    /// inside the thought.
    ///
    /// - Parameters:
    ///   - input: The prompt of the phase: the prompt of the turn and the opener of the reasoning
    ///   - checkpointBoundaries: The indexes of the prompt where the phase takes its checkpoints
    ///   - config: The reasoning protocol whose close ends the phase
    ///   - primedInside: Whether the prompt ends inside the reasoning
    ///   - maxTokens: The token budget of the phase
    ///   - requestedTemperature: The caller's temperature, when set
    ///   - samplingConfiguration: The translated sampling mode
    ///   - reasoningEntryID: The transcript entry id for reasoning events
    ///   - responseEntryID: The transcript entry id for response events
    ///   - promptCache: The session's prompt-cache slot
    ///   - speculation: The MTP drafter the phase speculates with, or nil
    ///   - components: The logit processors that limit the reasoning
    ///   - context: The loaded model context
    ///   - channel: The channel to send reasoning events into
    /// - Returns: The reasoning tokens, whether the reasoning closed, and the prompt tokens the
    ///   generation fed.
    /// - Throws: The errors of the plan and of the generation, and `CancellationError`.
    func runReasoningPhase(
        input: LMInput,
        checkpointBoundaries: ExecutorCheckpointBoundaries,
        config: ReasoningConfig,
        primedInside: Bool,
        maxTokens: Int,
        requestedTemperature: Double?,
        samplingConfiguration: MLXSamplingConfiguration?,
        reasoningEntryID: ReasoningEntryID,
        responseEntryID: ResponseEntryID,
        promptCache: ExecutorPromptCacheSlot,
        speculation: MTPSpeculation?,
        components: GenerationComponents,
        context: ModelContext,
        channel: LanguageModelExecutorGenerationChannel
    ) async throws -> ReasoningPhaseOutcome {
        let parameters = Self.makeParameters(
            maxTokens: maxTokens,
            requestedTemperature: requestedTemperature,
            samplingConfiguration: samplingConfiguration
        )
        let handler = ReasoningTokenLoopHandler(
            collector: ReasoningTokenCollector(
                config: config, primedInside: primedInside, tokenizer: context.tokenizer))
        var tokenIDs: [Int] = []
        var hasClosed = false
        var completionInfo: GenerateCompletionInfo?
        let plan = try await runProtocolPass(
            input: input, parameters: parameters, handler: handler, withholdsLastToken: true,
            checkpointBoundaries: checkpointBoundaries, promptCache: promptCache,
            speculation: speculation, components: components, context: context
        ) { stream, _ in
            for await generation in stream {
                try Task.checkCancellation()
                switch generation {
                case .segment(let segment):
                    await Self.send(
                        segment, responseEntryID: responseEntryID,
                        reasoningEntryID: reasoningEntryID, channel: channel)
                case .closed(let closedTokenIDs):
                    tokenIDs = closedTokenIDs
                    hasClosed = true
                    GuidedGenerationDiagnosticSink.current?.recordToolReasoningClose()
                case .cut(let cutTokenIDs):
                    tokenIDs = cutTokenIDs
                case .info(let info):
                    Self.observeCompletion(info)
                    completionInfo = info
                }
            }
        }
        // The commit awaited the generation task; Phase 2 reuses the Stream.
        Stream.gpu.synchronize()

        return ReasoningPhaseOutcome(
            tokenIDs: tokenIDs,
            hasClosed: hasClosed,
            fedTokenCount: completionInfo?.promptTokenCount
                ?? (plan?.input ?? input).text.tokens.size,
            splicedPrompt: plan?.splicedPrompt)
    }

    /// Parses a required-mode tool call in the frame of the turn and emits
    /// its developer tool call.
    ///
    /// For the `<tool_call>` envelope frame the output buffer is expected to
    /// be a JSON object matching the shape `{"name": <tool-name>,
    /// "arguments": <args>}`. Grammars from
    /// `SchemaConverter.encodeToolCallingGrammar` guarantee either that
    /// shape directly (bare JSON) or that shape wrapped in Qwen's
    /// `<tool_call>\n...\n</tool_call>` special-token delimiters --
    /// `unwrapToolCallMarkers` below strips the wrapper if present. Other
    /// frames parse their own shape (see ``RequiredToolCallFrame/call(in:)``).
    /// The guided path emits a single `.toolCallDelta` with the arguments
    /// JSON and a freshly minted toolCallID.
    ///
    /// Required mode never degrades malformed or partial output into a
    /// response event.
    ///
    /// - Parameters:
    ///   - outputBuffer: The output of the guided generation.
    ///   - frame: The frame the grammar constrained the call to.
    ///   - toolCallsEntryID: The entry of the tool call.
    ///   - channel: The channel that receives the tool call.
    /// - Returns: `true` when the tool call was emitted, and `false` when the output was
    ///   dropped, so the caller can mark the entry as incomplete output.
    func emitRequiredToolCallEvent(
        outputBuffer: String,
        frame: RequiredToolCallFrame = .toolCallEnvelope,
        toolCallsEntryID: ToolCallsEntryID,
        channel: LanguageModelExecutorGenerationChannel
    ) async -> Bool {
        guard let (name, arguments) = frame.call(in: outputBuffer) else {
            GuidedGenerationDiagnosticSink.current?.recordParse(
                parsedAsToolCall: false, parsedName: nil)
            Self.logger.error(
                "Dropping a required tool call: \(outputBuffer.utf8.count) bytes of output are no tool-call envelope"
            )
            return false
        }

        GuidedGenerationDiagnosticSink.current?.recordParse(
            parsedAsToolCall: true, parsedName: name)

        // The arguments of a tool whose schema is a scalar -- a string, a
        // number, a Boolean -- are not an object. Without
        // `.fragmentsAllowed`, `JSONSerialization` raises an Objective-C
        // exception for such a value, which `try?` cannot catch, and the
        // process stops.
        guard
            let arguments,
            let argumentsData = try? JSONSerialization.data(
                withJSONObject: arguments, options: [.fragmentsAllowed]),
            let argumentsJSON = String(data: argumentsData, encoding: .utf8)
        else {
            assertionFailure("tool-call envelope for \(name) has no usable arguments")
            Self.logger.error("Dropping a tool call to \(name): no usable arguments")
            return false
        }
        await Self.emitToolCall(
            id: UUID().uuidString,
            name: name,
            arguments: argumentsJSON,
            entryID: toolCallsEntryID,
            into: channel)
        return true
    }

    /// Strips Qwen-style `<tool_call>\n...\n</tool_call>` wrapper markers
    /// if present, returning the inner JSON text. Untouched if the buffer
    /// doesn't start with a wrapper -- the `bare_call` grammar alternative
    /// is valid output and parses directly.
    ///
    /// The inner newlines around the JSON come from the Qwen training
    /// format; we're tolerant of whitespace on either side of the markers
    /// so that tokenizer decoding quirks (extra spaces, missing newlines)
    /// don't cause the JSON parse to fail.
    static func unwrapToolCallMarkers(_ buffer: String) -> String {
        let trimmed = buffer.trimmingCharacters(in: .whitespacesAndNewlines)
        let openMarker = "<tool_call>"
        let closeMarker = "</tool_call>"
        guard trimmed.hasPrefix(openMarker) else { return buffer }
        let afterOpen = trimmed.dropFirst(openMarker.count)
        let inner: Substring
        if let closeRange = afterOpen.range(of: closeMarker, options: .backwards) {
            inner = afterOpen[afterOpen.startIndex ..< closeRange.lowerBound]
        } else {
            inner = afterOpen
        }
        return inner.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

#endif  // canImport(FoundationModels)
#endif  // FoundationModelsIntegration

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
extension MLXLanguageModel.Executor.EntryID {
    /// An identifier for a new entry: a fresh UUID.
    init() { self.init(rawValue: UUID().uuidString) }
}
