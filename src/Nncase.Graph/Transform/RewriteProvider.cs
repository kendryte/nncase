// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Nncase.Diagnostics;
using Nncase.IR;

namespace Nncase.Passes;

internal class RewriteProvider : IRewriteProvider
{
    public Expr Rewrite(Expr expr, IEnumerable<IRewriteRule> rules, RunPassContext context)
    {
        CompilerServices.InferenceType(expr);
        IRewriteRule? lastRule = null;
        var post = expr;
        int count = 0;
        var profile = CompileProfiler.Current?.CurrentScope;
        OnRewriteStart(expr, context, count);
        do
        {
            bool isMutated = false;
            bool isSwitchRule = false;
            profile?.AddCounter("rewrite_iterations", 1);
            foreach (var rule in rules)
            {
                var visitor = new DataFlowRewriter(rule, context);
                var last = post;
                var ruleStart = profile is null ? 0 : Stopwatch.GetTimestamp();
                post = visitor.Rewrite(last);
                profile?.RecordRule(rule.GetType().Name, Stopwatch.GetTimestamp() - ruleStart, visitor.Matches, visitor.Changes);
                if (visitor.IsMutated)
                {
                    isMutated = true;
                    if (!ReferenceEquals(lastRule, rule))
                    {
                        lastRule = rule;
                        isSwitchRule = true;
                    }

                    break;
                }
            }

            if (isSwitchRule)
            {
                var inferStart = profile is null ? 0 : Stopwatch.GetTimestamp();
                var inferSuccess = CompilerServices.InferenceType(post);
                profile?.AddTicksCounter("infer_type_us", Stopwatch.GetTimestamp() - inferStart);
                OnRewriteEnd(post, context, count++, lastRule);
                if (!inferSuccess && DumpScope.Current.IsEnabled(DumpFlags.Rewrite))
                {
                    DumpScope.Current.DumpIR(post, $"{count}_End_InferFailed", "Rewrite");
                }

                if (!inferSuccess)
                {
                    // Report the first ill-typed node (operands are visited first) instead of failing fast,
                    // so the failure surfaces as a structured INFER_FAIL diagnostic naming the rule and op.
                    var origin = ExprCollector.Collect(post).FirstOrDefault(e => e.CheckedType is InvalidType);
                    var op = origin is Call { Target: Op target } ? target.GetType().Name : origin?.GetType().Name;
                    var reason = origin?.CheckedType is InvalidType invalid ? invalid.Reason : "unknown";
                    throw new InvalidOperationException($"InferShape Failed after rule {lastRule?.GetType().Name}: {op}: {reason}");
                }
            }

            if (!isMutated)
            {
                break;
            }
        }
        while (true);
        return post;
    }

    /// <summary>
    /// callback for rewrite start.
    /// </summary>
    private void OnRewriteStart(Expr expr, RunPassContext context, int count)
    {
        if (DumpScope.Current.IsEnabled(DumpFlags.Rewrite))
        {
            DumpScope.Current.DumpIR(expr, $"{count}_Start", "Rewrite");
        }
    }

    /// <summary>
    /// call back for rewrite end.
    /// </summary>
    private void OnRewriteEnd(Expr expr, RunPassContext context, int count, IRewriteRule? rule)
    {
        if (DumpScope.Current.IsEnabled(DumpFlags.Rewrite))
        {
            var ruleName = rule == null ? string.Empty : rule.GetType().Name;
            DumpScope.Current.DumpIR(expr, $"{count}_{ruleName}_End", "Rewrite");
        }
    }
}
