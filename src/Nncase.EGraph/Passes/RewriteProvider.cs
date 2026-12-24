// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

#define PARALLEL_MATCH

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using Nncase.Diagnostics;
using Nncase.IR;
using Nncase.PatternMatch;
using Nncase.Utilities;

namespace Nncase.Passes;

internal class EGraphRewriteProvider : IEGraphRewriteProvider
{
    private readonly ILogger _logger;

    public EGraphRewriteProvider(ILogger<EGraphRewriteProvider> logger)
    {
        _logger = logger;
    }

    public Expr ERewrite(Expr expr, IEnumerable<IRewriteRule> rules, RunPassContext options)
    {
        if (expr.CheckedType is null)
        {
            CompilerServices.InferenceType(expr);
        }

        var graph = new EGraph(expr);
        ERewrite(graph, rules, options);
        var post = graph.Extract(graph.Root!, null, Array.Empty<EGraphExtractConstrains>());
        return post;
    }

    public IEGraph ERewrite(IEGraph eGraph, IEnumerable<IRewriteRule> rules, RunPassContext context)
    {
        var last_version = eGraph.Version;
        var profile = CompileProfiler.Current?.CurrentScope;
        while (true)
        {
            profile?.AddCounter("rewrite_iterations", 1);
            var matchStart = profile is null ? 0 : Stopwatch.GetTimestamp();
            var matches = rules.
#if PARALLEL_MATCH
              AsParallel().
#endif
              Select(rule =>
            {
                var ruleMatchStart = Stopwatch.GetTimestamp();
                EGraphMatcher.TryMatchRoot(eGraph.Nodes, rule.Pattern, out var results);
                profile?.AddTicksCounter("match_us." + rule.GetType().Name, Stopwatch.GetTimestamp() - ruleMatchStart);
                return (rule, results!);
            }).Where(p => p.Item2 is not null).ToArray();
            profile?.AddTicksCounter("match_us", Stopwatch.GetTimestamp() - matchStart);

            if (DumpScope.Current.IsEnabled(DumpFlags.Rewrite))
            {
                using var fs = DumpScope.Current.OpenFile(Path.Combine("Matches", $"V{eGraph.Version}.txt"));
                using var writer = new StreamWriter(fs);
                writer.WriteLine("rule, results");
                foreach (var (rule, results) in matches)
                {
                    writer.WriteLine($"{rule.GetType().Name}, {results.Count}");
                }
            }

            foreach (var (rule, results) in matches)
            {
                var ruleStart = profile is null ? 0 : Stopwatch.GetTimestamp();
                var replacedExprs = (from result in results
                                     let oldExpr = ((ENode)result.Root).Expr
                                     let newExpr = rule.GetReplace(result, context)?.InheritMetaData(oldExpr)
                                     where newExpr != null
                                     select (oldExpr, eGraph.Find((ENode)result.Root), newExpr)).ToList();

                var skipped = 0;
                foreach (var (oldExpr, oldEClass, newExpr) in replacedExprs)
                {
                    // An ill-typed candidate must not enter the e-graph; the original expression stays valid,
                    // so drop the candidate instead of failing the whole compilation (it used to FailFast).
                    if (!CompilerServices.InferenceType(newExpr))
                    {
                        skipped++;
                        _logger.LogWarning("Rule {Rule} produced an expression that fails type inference; the rewrite is skipped.", rule.GetType().Name);
                        continue;
                    }

                    var newEClass = eGraph.Add(newExpr);
                    if (_logger.IsEnabled(LogLevel.Trace))
                    {
                        _logger.LogTrace("Version {Version} : Merge {OldClass} to {NewClass}", eGraph.Version, oldEClass, newEClass);
                    }

                    eGraph.Union(newEClass, oldEClass);
                }

                profile?.RecordRule(rule.GetType().Name, Stopwatch.GetTimestamp() - ruleStart, results.Count, replacedExprs.Count - skipped);
                if (skipped > 0)
                {
                    profile?.AddCounter("rewrite_type_infer_failed", skipped);
                }
            }

            if (last_version == eGraph.Version)
            {
                break;
            }
            else
            {
                last_version = eGraph.Version;
            }

            var rebuildStart = profile is null ? 0 : Stopwatch.GetTimestamp();
            eGraph.Rebuild();
            profile?.AddTicksCounter("rebuild_us", Stopwatch.GetTimestamp() - rebuildStart);
            if (DumpScope.Current.IsEnabled(DumpFlags.Rewrite))
            {
                using var fs = DumpScope.Current.OpenFile(Path.Combine("Rebuild", $"V{eGraph.Version}.dot"));
                EGraphPrinter.DumpEgraphAsDot(eGraph, fs);
            }
        }

        return eGraph;
    }
}
