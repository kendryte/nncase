// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System.Diagnostics;
using System.Reactive;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using Nncase.IR;
using Nncase.Passes;

namespace Nncase.Diagnostics;

/// <summary>
/// Session-local compile profiler writing versioned JSON Lines events.
/// Enabled only when <see cref="PathEnvName"/> is set; otherwise every call is a no-op.
/// Profiling only observes IR and never mutates it.
/// </summary>
public sealed class CompileProfiler : IDisposable
{
    /// <summary>
    /// Environment variable holding the output file (or existing directory) of the profile.
    /// </summary>
    public const string PathEnvName = "NNCASE_COMPILE_PROFILE";

    /// <summary>
    /// Environment variable holding an optional model tag written to every event.
    /// </summary>
    public const string TagEnvName = "NNCASE_COMPILE_PROFILE_TAG";

    /// <summary>
    /// Environment variable disabling graph size statistics when set to <c>0</c>.
    /// </summary>
    public const string GraphEnvName = "NNCASE_COMPILE_PROFILE_GRAPH";

    /// <summary>
    /// Event schema version.
    /// </summary>
    public const int SchemaVersion = 1;

    private static readonly CompileProfiler _disabled = new();
    private static int _sessionCounter;

    private readonly object _writeLock = new();
    private readonly string? _tag;
    private readonly string _sessionId = string.Empty;
    private FileStream? _stream;
    private long _seq;
    private long _overheadTicks;

    private CompileProfiler()
    {
    }

    private CompileProfiler(FileStream stream, string? tag, bool graphStats)
    {
        _stream = stream;
        _tag = tag;
        IsEnabled = true;
        IsGraphStatsEnabled = graphStats;
        _sessionId = $"{Environment.ProcessId}-{Interlocked.Increment(ref _sessionCounter)}";
    }

    /// <summary>
    /// Gets the profiler of the current compile session, or null when profiling is disabled.
    /// </summary>
    public static CompileProfiler? Current => CompileSessionScope.Current?.Profiler is { IsEnabled: true } p ? p : null;

    /// <summary>
    /// Gets a value indicating whether profiling is enabled.
    /// </summary>
    public bool IsEnabled { get; private set; }

    /// <summary>
    /// Gets a value indicating whether graph size statistics are collected.
    /// </summary>
    public bool IsGraphStatsEnabled { get; }

    /// <summary>
    /// Gets the innermost entered scope, or null.
    /// </summary>
    public ProfileScope? CurrentScope { get; internal set; }

    internal long OverheadTicks => Interlocked.Read(ref _overheadTicks);

    /// <summary>
    /// Create the profiler of a compile session from the environment.
    /// </summary>
    /// <param name="session">Compile session.</param>
    /// <returns>Profiler, disabled when the environment variable is not set or the file can't be opened.</returns>
    public static CompileProfiler Create(CompileSession session)
    {
        var path = Environment.GetEnvironmentVariable(PathEnvName);
        if (string.IsNullOrWhiteSpace(path))
        {
            return _disabled;
        }

        try
        {
            if (Directory.Exists(path) || path.EndsWith(Path.DirectorySeparatorChar) || path.EndsWith(Path.AltDirectorySeparatorChar))
            {
                path = Path.Combine(path, $"compile-profile-{Environment.ProcessId}.jsonl");
            }

            var directory = Path.GetDirectoryName(Path.GetFullPath(path));
            if (!string.IsNullOrEmpty(directory))
            {
                Directory.CreateDirectory(directory);
            }

            var stream = new FileStream(path, FileMode.Append, FileAccess.Write, FileShare.ReadWrite);
            var tag = Environment.GetEnvironmentVariable(TagEnvName);
            var graphStats = Environment.GetEnvironmentVariable(GraphEnvName) != "0";
            var profiler = new CompileProfiler(stream, string.IsNullOrWhiteSpace(tag) ? null : tag, graphStats);
            profiler.WriteSessionEvent(session);
            return profiler;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            Console.Error.WriteLine($"warning: nncase compile profile disabled, can't open '{path}': {ex.Message}");
            return _disabled;
        }
    }

    /// <summary>
    /// Begin and enter a scope; dispose it to exit and write the event.
    /// </summary>
    /// <param name="kind">Event kind.</param>
    /// <param name="name">Event name.</param>
    /// <returns>Entered scope.</returns>
    public ProfileScope BeginScope(string kind, string name)
    {
        if (!IsEnabled)
        {
            return ProfileScope.Disabled;
        }

        var scope = new ProfileScope(this, kind, name, CurrentScope, true);
        scope.Enter();
        return scope;
    }

    /// <summary>
    /// Create a scope which can be entered and exited many times and is written once by <see cref="ProfileScope.Dispose"/>.
    /// </summary>
    /// <param name="kind">Event kind.</param>
    /// <param name="name">Event name.</param>
    /// <returns>Created scope, not entered.</returns>
    public ProfileScope CreateAccumulatedScope(string kind, string name)
    {
        if (!IsEnabled)
        {
            return ProfileScope.Disabled;
        }

        return new ProfileScope(this, kind, name, CurrentScope, false);
    }

    /// <summary>
    /// Measure graph statistics, charging the time to profiler overhead.
    /// </summary>
    /// <param name="function">Function.</param>
    /// <returns>Statistics or null when disabled.</returns>
    public GraphStats? MeasureGraph(BaseFunction? function)
    {
        if (!IsEnabled || !IsGraphStatsEnabled || function is null)
        {
            return null;
        }

        var start = Stopwatch.GetTimestamp();
        var stats = GraphStats.FromFunction(function);
        AddOverhead(Stopwatch.GetTimestamp() - start);
        return stats;
    }

    /// <summary>
    /// Measure graph statistics of all module functions, charging the time to profiler overhead.
    /// </summary>
    /// <param name="module">Module.</param>
    /// <returns>Statistics or null when disabled.</returns>
    public GraphStats? MeasureGraph(IRModule? module)
    {
        if (!IsEnabled || !IsGraphStatsEnabled || module is null)
        {
            return null;
        }

        var start = Stopwatch.GetTimestamp();
        var stats = GraphStats.FromModule(module);
        AddOverhead(Stopwatch.GetTimestamp() - start);
        return stats;
    }

    /// <summary>
    /// Measure egraph statistics, charging the time to profiler overhead.
    /// </summary>
    /// <param name="eGraph">EGraph.</param>
    /// <returns>Statistics or null when disabled.</returns>
    public GraphStats? MeasureGraph(IEGraph? eGraph)
    {
        if (!IsEnabled || !IsGraphStatsEnabled || eGraph is null)
        {
            return null;
        }

        var start = Stopwatch.GetTimestamp();
        var stats = GraphStats.FromEGraph(eGraph);
        AddOverhead(Stopwatch.GetTimestamp() - start);
        return stats;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_writeLock)
        {
            IsEnabled = false;
            _stream?.Dispose();
            _stream = null;
        }
    }

    internal void AddOverhead(long ticks) => Interlocked.Add(ref _overheadTicks, ticks);

    internal void Write(ProfileScope scope, bool flush)
    {
        var start = Stopwatch.GetTimestamp();
        lock (_writeLock)
        {
            if (_stream is null)
            {
                return;
            }

            try
            {
                using var buffer = new MemoryStream();
                using (var writer = new Utf8JsonWriter(buffer))
                {
                    writer.WriteStartObject();
                    WriteHeader(writer, scope.Kind);
                    scope.WriteBody(writer);
                    writer.WriteEndObject();
                }

                buffer.WriteByte((byte)'\n');
                buffer.Position = 0;
                buffer.CopyTo(_stream);
                if (flush)
                {
                    _stream.Flush();
                }
            }
            catch (IOException ex)
            {
                Console.Error.WriteLine($"warning: nncase compile profile disabled after write failure: {ex.Message}");
                IsEnabled = false;
                _stream.Dispose();
                _stream = null;
            }
        }

        AddOverhead(Stopwatch.GetTimestamp() - start);
    }

    private void WriteHeader(Utf8JsonWriter writer, string kind)
    {
        writer.WriteNumber("schema", SchemaVersion);
        writer.WriteNumber("seq", _seq++);
        writer.WriteString("session", _sessionId);
        if (_tag is not null)
        {
            writer.WriteString("model", _tag);
        }

        writer.WriteString("kind", kind);
    }

    private void WriteSessionEvent(CompileSession session)
    {
        lock (_writeLock)
        {
            using var buffer = new MemoryStream();
            using (var writer = new Utf8JsonWriter(buffer))
            {
                var options = session.CompileOptions;
                writer.WriteStartObject();
                WriteHeader(writer, "session");
                writer.WriteString("created_at", DateTime.UtcNow.ToString("O"));
                writer.WriteString("core_assembly_version", typeof(CompileProfiler).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "unknown");
                writer.WriteString("target", session.Target.Kind);
                writer.WriteString("quant_mode", options.QuantizeOptions.ModelQuantMode.ToString());
                writer.WriteBoolean("shape_bucket", options.ShapeBucketOptions.Enable);
                writer.WriteBoolean("dump_ir", options.DumpFlags != DumpFlags.None);
                writer.WriteBoolean("graph_stats", IsGraphStatsEnabled);
                writer.WriteNumber("pid", Environment.ProcessId);
                writer.WriteNumber("processor_count", Environment.ProcessorCount);
                writer.WriteString("os", RuntimeInformation.OSDescription);
                writer.WriteString("framework", RuntimeInformation.FrameworkDescription);
                writer.WriteBoolean("server_gc", System.Runtime.GCSettings.IsServerGC);
                writer.WriteEndObject();
            }

            buffer.WriteByte((byte)'\n');
            buffer.Position = 0;
            buffer.CopyTo(_stream!);
            _stream!.Flush();
        }
    }
}

/// <summary>
/// Graph size statistics.
/// </summary>
/// <param name="Functions">Function count.</param>
/// <param name="PrimFunctions">PrimFunction count.</param>
/// <param name="Exprs">Expression count.</param>
/// <param name="Calls">Call count.</param>
/// <param name="Consts">Const count.</param>
/// <param name="ConstBytes">Tensor const bytes.</param>
/// <param name="EClasses">EClass count.</param>
/// <param name="ENodes">ENode count.</param>
public sealed record GraphStats(long Functions, long PrimFunctions, long Exprs, long Calls, long Consts, long ConstBytes, long EClasses, long ENodes)
{
    /// <summary>
    /// Add statistics.
    /// </summary>
    /// <param name="a">Left statistics.</param>
    /// <param name="b">Right statistics.</param>
    /// <returns>Sum.</returns>
    public static GraphStats operator +(GraphStats a, GraphStats b)
        => new(a.Functions + b.Functions, a.PrimFunctions + b.PrimFunctions, a.Exprs + b.Exprs, a.Calls + b.Calls, a.Consts + b.Consts, a.ConstBytes + b.ConstBytes, a.EClasses + b.EClasses, a.ENodes + b.ENodes);

    /// <summary>
    /// Statistics of one function body, other functions are not visited.
    /// </summary>
    /// <param name="function">Function.</param>
    /// <returns>Statistics.</returns>
    public static GraphStats FromFunction(BaseFunction function)
    {
        var counter = new GraphCounter();
        counter.Visit(function);
        return new(1, function is TIR.PrimFunction ? 1 : 0, counter.Exprs, counter.Calls, counter.Consts, counter.ConstBytes, 0, 0);
    }

    /// <summary>
    /// Statistics of all module functions.
    /// </summary>
    /// <param name="module">Module.</param>
    /// <returns>Statistics.</returns>
    public static GraphStats FromModule(IRModule module)
    {
        var total = new GraphStats(0, 0, 0, 0, 0, 0, 0, 0);
        foreach (var function in module.Functions)
        {
            total += FromFunction(function);
        }

        return total;
    }

    /// <summary>
    /// Statistics of an egraph.
    /// </summary>
    /// <param name="eGraph">EGraph.</param>
    /// <returns>Statistics.</returns>
    public static GraphStats FromEGraph(IEGraph eGraph)
        => new(0, 0, 0, 0, 0, 0, eGraph.Classes.LongCount(), eGraph.Nodes.LongCount());

    internal void Write(Utf8JsonWriter writer, string name)
    {
        writer.WriteStartObject(name);
        if (EClasses != 0 || ENodes != 0)
        {
            writer.WriteNumber("eclass", EClasses);
            writer.WriteNumber("enode", ENodes);
        }
        else
        {
            writer.WriteNumber("functions", Functions);
            writer.WriteNumber("primfuncs", PrimFunctions);
            writer.WriteNumber("expr", Exprs);
            writer.WriteNumber("call", Calls);
            writer.WriteNumber("const", Consts);
            writer.WriteNumber("const_bytes", ConstBytes);
        }

        writer.WriteEndObject();
    }

    private sealed class GraphCounter : ExprWalker
    {
        public long Exprs { get; private set; }

        public long Calls { get; private set; }

        public long Consts { get; private set; }

        public long ConstBytes { get; private set; }

        protected override Unit DefaultVisitLeaf(Expr expr)
        {
            Exprs++;
            switch (expr)
            {
                case Call:
                    Calls++;
                    break;
                case TensorConst tc:
                    Consts++;
                    ConstBytes += (long)tc.Value.Length * tc.Value.ElementType.SizeInBytes;
                    break;
                case Const:
                    Consts++;
                    break;
            }

            return default;
        }
    }
}

/// <summary>
/// Per rewrite rule statistics.
/// </summary>
public sealed class RuleStats
{
    /// <summary>
    /// Gets or sets match attempts (dataflow traversals or egraph match rounds).
    /// </summary>
    public long Attempts { get; set; }

    /// <summary>
    /// Gets or sets pattern matches.
    /// </summary>
    public long Matches { get; set; }

    /// <summary>
    /// Gets or sets applied rewrites.
    /// </summary>
    public long Changes { get; set; }

    /// <summary>
    /// Gets or sets inclusive elapsed stopwatch ticks.
    /// </summary>
    public long Ticks { get; set; }
}

/// <summary>
/// Profile scope; aggregates one or more enter/exit intervals into one event.
/// </summary>
public sealed class ProfileScope : IDisposable
{
    /// <summary>
    /// Disabled no-op scope.
    /// </summary>
    public static readonly ProfileScope Disabled = new();

    private readonly CompileProfiler? _profiler;
    private readonly ProfileScope? _parent;
    private readonly bool _autoEntered;
    private readonly int _depth;

    // Counters, attributes and rule stats may be recorded from worker threads (parallel evaluation or rewriting
    // reached from inside a pass); unsynchronized SortedDictionary writes can corrupt the tree and spin forever.
    private readonly object _statsLock = new();
    private SortedDictionary<string, long>? _counters;
    private SortedDictionary<string, string>? _attributes;
    private SortedDictionary<string, RuleStats>? _rules;
    private ProcSnapshot _enterSnapshot;
    private long _enterOverheadTicks;
    private bool _hasFirst;
    private ProcSnapshot _first;
    private ProcSnapshot _last;
    private long _wallTicks;
    private long _cpuNs;
    private long _overheadTicks;
    private long _allocBytes;
    private long _gen0;
    private long _gen1;
    private long _gen2;
    private long _pauseTicks;
    private long _invocations;
    private long _maxInvocationTicks;
    private string? _slowestFunction;
    private string? _currentFunction;
    private long _changedInvocations;
    private bool _changedKnown;
    private GraphStats? _graphBefore;
    private GraphStats? _graphAfter;
    private bool _disposed;
    private bool _entered;
    private bool _incomplete;

    internal ProfileScope(CompileProfiler profiler, string kind, string name, ProfileScope? parent, bool autoEntered)
    {
        _profiler = profiler;
        Kind = kind;
        Name = name;
        _parent = parent;
        _autoEntered = autoEntered;
        _depth = parent is null ? 0 : parent._depth + 1;
        Path = parent is null ? name : $"{parent.Path}/{name}";
    }

    private ProfileScope()
    {
        Kind = string.Empty;
        Name = string.Empty;
        Path = string.Empty;
    }

    /// <summary>
    /// Gets a value indicating whether this scope records data.
    /// </summary>
    public bool IsEnabled => _profiler is not null;

    /// <summary>
    /// Gets kind.
    /// </summary>
    public string Kind { get; }

    /// <summary>
    /// Gets name.
    /// </summary>
    public string Name { get; }

    /// <summary>
    /// Gets path of nested scope names.
    /// </summary>
    public string Path { get; }

    /// <summary>
    /// Gets applied rewrites recorded by <see cref="RecordRule"/> so far.
    /// </summary>
    public long RuleChanges => _rules?.Values.Sum(r => r.Changes) ?? 0;

    /// <summary>
    /// Enter the scope.
    /// </summary>
    /// <param name="function">Optional function name of this invocation.</param>
    /// <param name="graphBefore">Optional graph statistics before this invocation.</param>
    public void Enter(string? function = null, GraphStats? graphBefore = null)
    {
        if (_profiler is null)
        {
            return;
        }

        _currentFunction = function;
        if (graphBefore is not null)
        {
            _graphBefore = _graphBefore is null ? graphBefore : _graphBefore + graphBefore;
        }

        var start = Stopwatch.GetTimestamp();
        var snapshot = ProcSnapshot.Take();
        if (!_hasFirst)
        {
            _first = snapshot;
            _hasFirst = true;
        }

        _profiler.CurrentScope = this;
        _entered = true;
        _profiler.AddOverhead(Stopwatch.GetTimestamp() - start);
        _enterOverheadTicks = _profiler.OverheadTicks;
        _enterSnapshot = snapshot;
        _enterSnapshot.Timestamp = Stopwatch.GetTimestamp();
    }

    /// <summary>
    /// Exit the scope.
    /// </summary>
    /// <param name="changed">Whether this invocation changed IR, when known.</param>
    /// <param name="graphAfter">Optional graph statistics after this invocation.</param>
    public void Exit(bool? changed = null, GraphStats? graphAfter = null)
    {
        if (_profiler is null || !_entered)
        {
            return;
        }

        var end = Stopwatch.GetTimestamp();
        var overhead = _profiler.OverheadTicks - _enterOverheadTicks;
        var snapshot = ProcSnapshot.Take();
        var wall = Math.Max(0, end - _enterSnapshot.Timestamp - overhead);
        _wallTicks += wall;
        _overheadTicks += overhead;
        _cpuNs += Math.Max(0, snapshot.CpuNs - _enterSnapshot.CpuNs - TicksToNs(overhead));
        _allocBytes += snapshot.AllocatedBytes - _enterSnapshot.AllocatedBytes;
        _gen0 += snapshot.Gen0 - _enterSnapshot.Gen0;
        _gen1 += snapshot.Gen1 - _enterSnapshot.Gen1;
        _gen2 += snapshot.Gen2 - _enterSnapshot.Gen2;
        _pauseTicks += snapshot.PauseTicks - _enterSnapshot.PauseTicks;
        _invocations++;
        if (wall > _maxInvocationTicks)
        {
            _maxInvocationTicks = wall;
            _slowestFunction = _currentFunction;
        }

        if (changed == true)
        {
            _changedInvocations++;
        }

        _changedKnown |= changed is not null;

        if (graphAfter is not null)
        {
            _graphAfter = _graphAfter is null ? graphAfter : _graphAfter + graphAfter;
        }

        _last = snapshot;
        _entered = false;
        _profiler.CurrentScope = _parent;
        _profiler.AddOverhead(Stopwatch.GetTimestamp() - end);
    }

    /// <summary>
    /// Add to a named counter.
    /// </summary>
    /// <param name="name">Counter name.</param>
    /// <param name="value">Value to add.</param>
    public void AddCounter(string name, long value)
    {
        if (_profiler is null)
        {
            return;
        }

        lock (_statsLock)
        {
            _counters ??= new(StringComparer.Ordinal);
            _counters[name] = _counters.TryGetValue(name, out var old) ? old + value : value;
        }
    }

    /// <summary>
    /// Add elapsed stopwatch ticks to a microsecond counter.
    /// </summary>
    /// <param name="name">Counter name.</param>
    /// <param name="ticks">Stopwatch ticks.</param>
    public void AddTicksCounter(string name, long ticks) => AddCounter(name, TicksToUs(ticks));

    /// <summary>
    /// Set a string attribute.
    /// </summary>
    /// <param name="name">Attribute name.</param>
    /// <param name="value">Attribute value.</param>
    public void AddAttribute(string name, string value)
    {
        if (_profiler is null)
        {
            return;
        }

        lock (_statsLock)
        {
            _attributes ??= new(StringComparer.Ordinal);
            _attributes[name] = value;
        }
    }

    /// <summary>
    /// Record one rewrite rule attempt.
    /// </summary>
    /// <param name="rule">Rule name.</param>
    /// <param name="ticks">Elapsed stopwatch ticks.</param>
    /// <param name="matches">Pattern matches.</param>
    /// <param name="changes">Applied rewrites.</param>
    public void RecordRule(string rule, long ticks, long matches, long changes)
    {
        if (_profiler is null)
        {
            return;
        }

        lock (_statsLock)
        {
            _rules ??= new(StringComparer.Ordinal);
            if (!_rules.TryGetValue(rule, out var stats))
            {
                stats = new RuleStats();
                _rules.Add(rule, stats);
            }

            stats.Attempts++;
            stats.Matches += matches;
            stats.Changes += changes;
            stats.Ticks += ticks;
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_profiler is null || _disposed)
        {
            return;
        }

        _disposed = true;
        if (_entered)
        {
            // Accumulated scopes are exited explicitly, still entered means an exception escaped.
            _incomplete = !_autoEntered;
            Exit();
        }

        if (_invocations != 0)
        {
            _profiler.Write(this, _parent is null);
        }
    }

    internal void WriteBody(Utf8JsonWriter writer)
    {
        writer.WriteString("name", Name);
        writer.WriteString("path", Path);
        writer.WriteNumber("depth", _depth);
        if (_attributes is not null)
        {
            foreach (var (key, value) in _attributes)
            {
                writer.WriteString(key, value);
            }
        }

        if (_incomplete)
        {
            writer.WriteBoolean("incomplete", true);
        }

        writer.WriteNumber("invocations", _invocations);
        if (_invocations == 1 && _slowestFunction is not null)
        {
            writer.WriteString("function", _slowestFunction);
        }

        writer.WriteNumber("wall_us", TicksToUs(_wallTicks));
        writer.WriteNumber("cpu_us", _cpuNs / 1000);
        writer.WriteNumber("overhead_us", TicksToUs(_overheadTicks));
        writer.WriteNumber("rss_before", _first.Rss);
        writer.WriteNumber("rss_after", _last.Rss);
        writer.WriteNumber("peak_rss", _last.PeakRss);
        writer.WriteNumber("managed_before", _first.ManagedBytes);
        writer.WriteNumber("managed_after", _last.ManagedBytes);
        writer.WriteNumber("alloc_bytes", _allocBytes);
        writer.WriteStartObject("gc");
        writer.WriteNumber("gen0", _gen0);
        writer.WriteNumber("gen1", _gen1);
        writer.WriteNumber("gen2", _gen2);
        writer.WriteNumber("pause_us", TicksToUs(_pauseTicks));
        writer.WriteEndObject();
        _graphBefore?.Write(writer, "graph_before");
        _graphAfter?.Write(writer, "graph_after");
        if (_changedKnown)
        {
            writer.WriteBoolean("changed", _changedInvocations != 0);
            writer.WriteNumber("changed_invocations", _changedInvocations);
        }

        if (_invocations > 1)
        {
            writer.WriteStartObject("slowest");
            if (_slowestFunction is not null)
            {
                writer.WriteString("function", _slowestFunction);
            }

            writer.WriteNumber("wall_us", TicksToUs(_maxInvocationTicks));
            writer.WriteEndObject();
        }

        if (_counters is not null)
        {
            writer.WriteStartObject("counters");
            foreach (var (key, value) in _counters)
            {
                writer.WriteNumber(key, value);
            }

            writer.WriteEndObject();
        }

        if (_rules is not null)
        {
            long attempts = 0, matches = 0, changes = 0;
            writer.WriteStartArray("rules");
            foreach (var (key, stats) in _rules)
            {
                attempts += stats.Attempts;
                matches += stats.Matches;
                changes += stats.Changes;
                writer.WriteStartObject();
                writer.WriteString("name", key);
                writer.WriteNumber("attempts", stats.Attempts);
                writer.WriteNumber("matches", stats.Matches);
                writer.WriteNumber("changes", stats.Changes);
                writer.WriteNumber("us", TicksToUs(stats.Ticks));
                writer.WriteEndObject();
            }

            writer.WriteEndArray();
            writer.WriteNumber("attempts", attempts);
            writer.WriteNumber("matches", matches);
            writer.WriteNumber("changes", changes);
        }
    }

    private static long TicksToUs(long ticks) => ticks * 1_000_000 / Stopwatch.Frequency;

    private static long TicksToNs(long ticks) => (long)(ticks * (1_000_000_000.0 / Stopwatch.Frequency));
}
