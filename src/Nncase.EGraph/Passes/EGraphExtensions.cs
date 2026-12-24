// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Google.OrTools.Sat;
using Nncase.CostModel;
using Nncase.Diagnostics;
using Nncase.IR;
using Nncase.PatternMatch;
using static Nncase.PatternMatch.F.Math;
using static Nncase.PatternMatch.Utility;

namespace Nncase.Passes;

/// <summary>
/// EGraph extract extensions.
/// </summary>
public static class EGraphExtensions
{
    /// <summary>
    /// Extract egraph.
    /// </summary>
    /// <param name="eGraph">egraph.</param>
    /// <param name="root">Root eclass.</param>
    /// <param name="basefunc_cost_evaluator">base func cost evaluator.</param>
    /// <param name="constrains">the cp model constrains.</param>
    /// <param name="maxDeterministicTime">CP-SAT deterministic time limit in seconds, null for the default.</param>
    public static Expr Extract(this IEGraph eGraph, EClass root, Evaluator.IBaseFuncCostEvaluator? basefunc_cost_evaluator, EGraphExtractConstrains[] constrains, int? maxDeterministicTime = null)
    {
        // 1. set enode expr with more accuracy type.
        var typeStart = System.Diagnostics.Stopwatch.GetTimestamp();
        foreach (var eclass in eGraph.Classes)
        {
            foreach (var nodes in eclass.Nodes)
            {
                if (eclass.CheckedType.CompareTo(nodes.Expr.CheckedType) > 0)
                {
                    nodes.Expr.CheckedType = eclass.CheckedType;
                }
            }
        }

        Nncase.Diagnostics.CompileProfiler.Current?.CurrentScope?.AddTicksCounter("extract_type_us", System.Diagnostics.Stopwatch.GetTimestamp() - typeStart);

        // 2. start the cost evaluator
        var costStart = System.Diagnostics.Stopwatch.GetTimestamp();
        var costModel = new CostModel.EGraphCostEvaluator(root.Find(), basefunc_cost_evaluator, false).Evaluate();
        Nncase.Diagnostics.CompileProfiler.Current?.CurrentScope?.AddTicksCounter("extract_cost_us", System.Diagnostics.Stopwatch.GetTimestamp() - costStart);

        return new EGraphExtractor(costModel, maxDeterministicTime).Extract(root.Find(), eGraph, constrains);
    }
}
