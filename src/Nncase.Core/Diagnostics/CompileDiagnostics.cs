// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System.Diagnostics;
using System.Reflection;
using System.Text;
using System.Text.Json;

namespace Nncase.Diagnostics;

/// <summary>
/// Formats compiler failures as a stable code, a readable message and one machine readable line.
/// </summary>
public static class CompileDiagnostic
{
    /// <summary>
    /// Prefix of the machine readable JSON line.
    /// </summary>
    public const string Marker = "NNCASE_DIAGNOSTIC";

    /// <summary>
    /// Diagnostic schema version.
    /// </summary>
    public const int SchemaVersion = 1;

    /// <summary>Prebuilt fallback for a primary allocation failure.</summary>
    public const string OutOfMemoryFallback = "nncase OUT_OF_MEMORY: The compiler could not allocate memory.\nNNCASE_DIAGNOSTIC {\"schema\":1,\"component\":\"compiler\",\"code\":\"OUT_OF_MEMORY\",\"category\":\"resource\",\"message\":\"The compiler could not allocate memory.\",\"suggestion\":\"Reduce peak memory demand or provide more available memory.\",\"diagnostic_truncated\":true}";

    /// <summary>Formatting failure must not invent a cause for the primary error.</summary>
    public const string FormattingFallback = "nncase INTERNAL_ERROR: Compiler failure; diagnostic details could not be formatted.\nNNCASE_DIAGNOSTIC {\"schema\":1,\"component\":\"compiler\",\"code\":\"INTERNAL_ERROR\",\"category\":\"internal\",\"message\":\"Compiler failure; diagnostic details could not be formatted.\",\"suggestion\":\"Preserve the model and process logs for investigation.\",\"diagnostic_truncated\":true}";

    private const int _maxStackFrames = 8;
    private const int _maxDetailChars = 2048;
    private const int _maxCauses = 4;

    /// <summary>
    /// Unwrap task and reflection wrappers to the exception that describes the failure.
    /// </summary>
    /// <param name="exception">Caught exception.</param>
    /// <returns>Root exception.</returns>
    public static Exception Unwrap(Exception exception)
    {
        while (true)
        {
            switch (exception)
            {
                case AggregateException { InnerExceptions.Count: 1 } aggregate:
                    exception = aggregate.InnerExceptions[0];
                    break;
                case TargetInvocationException invocation when invocation.InnerException is not null:
                    exception = invocation.InnerException!;
                    break;
                default:
                    return exception;
            }
        }
    }

    /// <summary>
    /// Classify a failure. Unsupported input and invalid input are kept apart from internal errors.
    /// </summary>
    /// <param name="exception">Root exception.</param>
    /// <param name="context">Diagnostic context, may be null.</param>
    /// <returns>Stable code.</returns>
    public static string Classify(Exception exception, CompileDiagnosticContext? context)
    {
        // Resource failures take precedence over importer state left by a previous node.
        if (exception is OutOfMemoryException)
        {
            return "OUT_OF_MEMORY";
        }

        if (exception is OverflowException)
        {
            return "SIZE_OVERFLOW";
        }

        if (exception is OperationCanceledException)
        {
            return "CANCELLED";
        }

        var typeName = exception.GetType().Name;
        if (typeName == "InvalidProtocolBufferException")
        {
            return "INVALID_MODEL";
        }

        if ((exception is IOException && exception is not InvalidDataException)
            || exception is UnauthorizedAccessException)
        {
            return "IO_ERROR";
        }

        var message = exception.Message;
        if (context?.UnsupportedOps is { Count: > 0 } && context.Stage == "import")
        {
            return "UNSUPPORTED_OP";
        }

        if (message.Contains("InferShape Failed", StringComparison.OrdinalIgnoreCase)
            || message.Contains("infer type failed", StringComparison.OrdinalIgnoreCase))
        {
            return "INFER_FAIL";
        }

        if (exception is NotSupportedException
            || (exception is InvalidDataException && message.Contains("not supported", StringComparison.OrdinalIgnoreCase)))
        {
            return "UNSUPPORTED_FEATURE";
        }

        if (exception is InvalidDataException && context?.Stage == "import")
        {
            return "INVALID_MODEL";
        }

        return "INTERNAL_ERROR";
    }

    /// <summary>
    /// Format a failure for the C API boundary.
    /// </summary>
    /// <param name="exception">Caught exception.</param>
    /// <param name="session">Compile session, null when the failure happened before one existed.</param>
    /// <returns>Readable message followed by one <see cref="Marker"/> JSON line.</returns>
    public static string Format(Exception exception, CompileSession? session)
    {
        var root = Unwrap(exception);
        var context = session?.Diagnostics;
        var code = Classify(root, context);
        var target = session?.Target.Kind;
        var quantMode = session?.CompileOptions.QuantizeOptions.ModelQuantMode.ToString();
        var suggestion = Suggest(code, context);
        var message = Summary(code);
        var rawDetail = Limit(root.Message);
        var category = code switch
        {
            "UNSUPPORTED_OP" or "UNSUPPORTED_FEATURE" => "unsupported",
            "INVALID_MODEL" or "INFER_FAIL" => "invalid_input",
            "OUT_OF_MEMORY" or "SIZE_OVERFLOW" => "resource",
            "IO_ERROR" => "io",
            "CANCELLED" => "cancelled",
            _ => "internal",
        };

        var text = new StringBuilder();
        text.Append($"nncase {code}: {root.GetType().Name}: {message}");
        if (rawDetail.All(c => c <= 127))
        {
            text.Append("\n  detail: ").Append(rawDetail.Replace('\r', ' ').Replace('\n', ' '));
        }

        var where = new List<string>();
        AddPart(where, "stage", context?.Stage is null ? null : context.StageName is null ? context.Stage : $"{context.Stage} ({context.StageName})");
        AddPart(where, "pass", context?.Pass);
        AddPart(where, "function", context?.Function);
        AddPart(where, "node", context?.NodeOp is null ? null : $"{Limit(context.NodeOp)} '{Limit(context.NodeName ?? string.Empty)}'");
        AddPart(where, "target", target);
        AddPart(where, "quant_mode", quantMode);
        if (where.Count != 0)
        {
            text.Append("\n  ").AppendJoin(' ', where);
        }

        text.Append("\n  suggestion: ").Append(suggestion);

        using var buffer = new MemoryStream();
        using (var writer = new Utf8JsonWriter(buffer))
        {
            writer.WriteStartObject();
            writer.WriteNumber("schema", SchemaVersion);
            writer.WriteString("component", "compiler");
            writer.WriteString("code", code);
            writer.WriteString("category", category);
            WriteOptional(writer, "stage", context?.Stage);
            WriteOptional(writer, "stage_name", context?.StageName);
            WriteOptional(writer, "pass", context?.Pass);
            WriteOptional(writer, "function", context?.Function);
            WriteOptional(writer, "node_op", context?.NodeOp);
            WriteOptional(writer, "node_name", context?.NodeName);
            if (context?.UnsupportedOps is { Count: > 0 } ops)
            {
                writer.WriteStartArray("unsupported_ops");
                foreach (var op in ops.Take(16))
                {
                    writer.WriteStringValue(op);
                }

                writer.WriteEndArray();
                writer.WriteNumber("unsupported_op_count", ops.Count);
            }

            WriteOptional(writer, "target", target);
            WriteOptional(writer, "quant_mode", quantMode);
            writer.WriteString("exception_type", root.GetType().FullName);
            writer.WriteString("message", message);
            writer.WriteString("raw_detail", rawDetail);
            var truncated = root.Message.Length > _maxDetailChars
                || context?.UnsupportedOps?.Count > 16
                || (context?.NodeName?.Length ?? 0) > _maxDetailChars
                || (context?.NodeOp?.Length ?? 0) > _maxDetailChars
                || (context?.Pass?.Length ?? 0) > _maxDetailChars
                || (context?.Function?.Length ?? 0) > _maxDetailChars
                || (context?.StageName?.Length ?? 0) > _maxDetailChars
                || (root is AggregateException aggregate && aggregate.InnerExceptions.Count > _maxCauses);
            writer.WriteBoolean("diagnostic_truncated", truncated);
            writer.WriteString("suggestion", suggestion);
            if (root is AggregateException multiple)
            {
                writer.WriteNumber("cause_count", multiple.InnerExceptions.Count);
                writer.WriteStartArray("causes");
                foreach (var cause in multiple.InnerExceptions.Take(_maxCauses))
                {
                    var inner = Unwrap(cause);
                    writer.WriteStartObject();
                    writer.WriteString("code", Classify(inner, null));
                    writer.WriteString("exception_type", inner.GetType().FullName);
                    writer.WriteString("raw_detail", Limit(inner.Message));
                    writer.WriteEndObject();
                }

                writer.WriteEndArray();
            }

            if (code == "INTERNAL_ERROR")
            {
                // Only the innermost frames: enough to locate the fault without flooding the output.
                writer.WriteStartArray("stack");
                foreach (var frame in new StackTrace(root, false).GetFrames().Take(_maxStackFrames))
                {
                    var method = frame.GetMethod();
                    writer.WriteStringValue(method is null ? "?" : $"{method.DeclaringType?.FullName}.{method.Name}");
                }

                writer.WriteEndArray();
            }

            writer.WriteEndObject();
        }

        text.Append('\n').Append(Marker).Append(' ').Append(Encoding.UTF8.GetString(buffer.ToArray()));
        return text.ToString();
    }

    private static string Suggest(string code, CompileDiagnosticContext? context) => code switch
    {
        "UNSUPPORTED_OP" => "replace or decompose the unsupported operators listed in unsupported_ops, or check the supported operator list of this nncase version",
        "UNSUPPORTED_FEATURE" => "the model uses a data type, attribute or feature this nncase version or target does not support; see the message for the exact item",
        "INVALID_MODEL" => "check that the model is complete and that its attributes and shapes are valid for the declared format",
        "INFER_FAIL" => "shape/type inference failed; check input shapes and operator attributes (onnx.checker or onnxsim can help locate the node)",
        "OUT_OF_MEMORY" => "reduce peak memory demand or provide more available memory; preserve the failing stage and model",
        "SIZE_OVERFLOW" => "check dimensions and numeric attributes against the supported range; this does not prove that physical memory is exhausted",
        "IO_ERROR" => "check the input/output stream, path, permissions and available storage",
        "CANCELLED" => "the operation was cancelled; check the caller's cancellation request",
        _ => "compiler internal error; report it with this diagnostic, the model and a dump directory (dump_ir=True)",
    };

    private static string Summary(string code) => code switch
    {
        "UNSUPPORTED_OP" => "The model contains unsupported operators.",
        "UNSUPPORTED_FEATURE" => "The model uses an unsupported data type, attribute or feature.",
        "INVALID_MODEL" => "The model format, attributes or declared constraints are invalid.",
        "INFER_FAIL" => "Shape or type inference failed.",
        "OUT_OF_MEMORY" => "The compiler could not allocate memory.",
        "SIZE_OVERFLOW" => "A checked numeric or size calculation exceeded its supported range.",
        "IO_ERROR" => "An input/output operation failed.",
        "CANCELLED" => "The compiler operation was cancelled.",
        _ => "An internal compiler operation failed.",
    };

    private static string Limit(string value) => value.Length <= _maxDetailChars ? value : value[.._maxDetailChars];

    private static void AddPart(List<string> parts, string name, string? value)
    {
        if (!string.IsNullOrEmpty(value))
        {
            parts.Add($"{name}={Limit(value).Replace('\r', ' ').Replace('\n', ' ')}");
        }
    }

    private static void WriteOptional(Utf8JsonWriter writer, string name, string? value)
    {
        if (value is not null)
        {
            writer.WriteString(name, Limit(value));
        }
    }
}

/// <summary>
/// Where the compiler currently is, kept per session so a failure can be reported with context.
/// Updated by plain assignments on the compile path; never read unless a failure is formatted.
/// </summary>
public sealed class CompileDiagnosticContext
{
    /// <summary>
    /// Gets or sets the coarse stage: import, initialize, compile or gencode.
    /// </summary>
    public string? Stage { get; set; }

    /// <summary>
    /// Gets or sets the stage instance, e.g. <c>ImportOnnx</c> or <c>5_TargetDependentPass</c>.
    /// </summary>
    public string? StageName { get; set; }

    /// <summary>
    /// Gets or sets the running pass, e.g. <c>4_to_fake</c>.
    /// </summary>
    public string? Pass { get; set; }

    /// <summary>
    /// Gets or sets the function the pass runs on.
    /// </summary>
    public string? Function { get; set; }

    /// <summary>
    /// Gets or sets the source operator type being imported.
    /// </summary>
    public string? NodeOp { get; set; }

    /// <summary>
    /// Gets or sets the source node name being imported.
    /// </summary>
    public string? NodeName { get; set; }

    /// <summary>
    /// Gets or sets unsupported source operator types found by the importer.
    /// </summary>
    public IReadOnlyList<string>? UnsupportedOps { get; set; }

    /// <summary>
    /// Enter a stage and clear finer grained context.
    /// </summary>
    /// <param name="stage">Coarse stage.</param>
    /// <param name="stageName">Stage instance name.</param>
    public void EnterStage(string stage, string? stageName)
    {
        Stage = stage;
        StageName = stageName;
        Pass = null;
        Function = null;
        NodeOp = null;
        NodeName = null;
        UnsupportedOps = null;
    }
}
