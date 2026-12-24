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

namespace Nncase.Passes;

public delegate void EGraphExtractConstrains(CpModel model, IReadOnlyDictionary<ENode, BoolVar> vars);

internal class EGraphExtractor
{
    private readonly EGraphCostModel _costModel;
    private readonly int? _maxDeterministicTime;

    // E-nodes the model forbids (assumptions); the greedy hint must not pick them.
    private readonly HashSet<ENode> _disabled = new(ReferenceEqualityComparer.Instance);

    public EGraphExtractor(EGraphCostModel costModel, int? maxDeterministicTime = null)
    {
        _costModel = costModel;
        _maxDeterministicTime = maxDeterministicTime;
    }

    public Expr Extract(EClass root, IEGraph eGraph, EGraphExtractConstrains[] constrains)
    {
        var buildStart = System.Diagnostics.Stopwatch.GetTimestamp();
        var cpmodel = new CpModel();

        // 0. create bool var for all enode.
        var vars = new Dictionary<ENode, BoolVar>();
        foreach (var item in eGraph.Nodes.Select((e, i) => (e, i)))
        {
            vars.Add(item.e, cpmodel.NewBoolVar(item.i.ToString()));
        }

        // 1. must pick one in root enode.
        cpmodel.AddBoolOr(root.Nodes.Select(n => vars[n]).ToArray());

        // 2. when pick node, must pick one child node.
        foreach (var n in eGraph.Nodes)
        {
            var ns = new[] { vars[n].Not() };
            foreach (var child in n.Children)
            {
                cpmodel.AddBoolOr(ns.Concat(child.Nodes.Select(cn => vars[cn])));
            }
        }

        // 3. no cycle
        {
            // 1. first simplify const folding.
            var visited = new Dictionary<ENode, bool>();
            foreach (var eclass in eGraph.Classes)
            {
                if (eclass.Nodes.Count > 1 && eclass.Nodes.Count(e => e.Expr is Const) == 1)
                {
                    foreach (var enode in eclass.Nodes.Where(e => e.Expr is not Const))
                    {
                        if (!visited.ContainsKey(enode))
                        {
                            cpmodel.AddAssumption(vars[enode].Not());
                            _disabled.Add(enode);
                            visited.Add(enode, true);
                        }
                    }
                }
            }

            var cycleStart = System.Diagnostics.Stopwatch.GetTimestamp();
            EliminateAllCycles(root, new(), new(), visited, cpmodel, vars);
            Nncase.Diagnostics.CompileProfiler.Current?.CurrentScope?.AddTicksCounter("extract_cycles_us", System.Diagnostics.Stopwatch.GetTimestamp() - cycleStart);
        }

        foreach (var constrain in constrains)
        {
            constrain(cpmodel, vars);
        }

        // 3. add pick weights for all enode.
        cpmodel.Minimize(LinearExpr.WeightedSum(eGraph.Nodes.Select(n => vars[n]), eGraph.Nodes.Select(n => checked((long)_costModel[n].Score))));

        // On by default since board latency and board results confirmed the gains; SOLVE_GREEDY_HINT=0 disables.
        if (ReadSolverSetting("SOLVE_GREEDY_HINT", 1) == 1)
        {
            AddGreedyHint(root, eGraph, cpmodel, vars);
        }

        if (cpmodel.Validate().Any())
        {
            throw new InvalidDataException("the sat model invalid: " + cpmodel.Validate());
        }

        Nncase.Diagnostics.CompileProfiler.Current?.CurrentScope?.AddTicksCounter("extract_model_us", System.Diagnostics.Stopwatch.GetTimestamp() - buildStart);
        Nncase.Diagnostics.CompileProfiler.Current?.CurrentScope?.AddCounter("extract_enodes", vars.Count);
        var solver = new CpSolver();

        // A wall-clock limit makes the result depend on machine speed and load: large graphs stop at
        // whichever feasible solution was reached, so the extracted IR and KModel vary between runs.
        // Bound the search by CP-SAT deterministic time instead, which with one worker stops at the same
        // point on every run; the wall-clock limit only remains as a safety net.
        // SOLVE_MAX_DETERMINISTIC_TIME overrides every extraction; otherwise the pass setting, otherwise 30 s.
        var max_deterministic_time = ReadSolverSetting("SOLVE_MAX_DETERMINISTIC_TIME", _maxDeterministicTime ?? 30);
        var max_time = ReadSolverSetting("SOLVE_MAX_TIME", 1200);

        // Multi-worker CP-SAT returns whichever equal-cost optimum a worker finds first, so the
        // extracted IR and KModel vary between runs and machines. Default to one worker for a
        // deterministic result; SOLVE_PROCESSOR_COUNT > 1 restores parallel (nondeterministic) search.
        var processorCount = ReadSolverSetting("SOLVE_PROCESSOR_COUNT", 1);

        solver.StringParameters = $"max_time_in_seconds:{max_time},max_deterministic_time:{max_deterministic_time},num_workers:{processorCount}";

        var enableDump = DumpScope.Current.IsEnabled(DumpFlags.EGraphCost);
        CpSolverStatus status;
        using (var dumpStream = enableDump ? DumpScope.Current.OpenFile("Costs/Solve.txt") : Stream.Null)
        {
            using var writer = new StreamWriter(dumpStream);
            var cb = new PrintCostCallBack(vars, _costModel, writer, enableDump);
            var solveStart = System.Diagnostics.Stopwatch.GetTimestamp();
            status = solver.Solve(cpmodel, cb);
            var profile = CompileProfiler.Current?.CurrentScope;
            profile?.AddTicksCounter("sat_solve_us", System.Diagnostics.Stopwatch.GetTimestamp() - solveStart);
            profile?.AddCounter(status == CpSolverStatus.Optimal ? "sat_optimal" : "sat_not_optimal", 1);
            profile?.AddCounter("sat_deterministic_time_ms", (long)(solver.Response.DeterministicTime * 1000));
            if (status is CpSolverStatus.Optimal or CpSolverStatus.Feasible)
            {
                profile?.AddCounter("sat_objective", (long)solver.ObjectiveValue);
                profile?.AddCounter("sat_bound", (long)solver.BestObjectiveBound);
            }

            writer.WriteLine($"Status : {status}, wall time : {solver.WallTime()}, deterministic time : {solver.Response.DeterministicTime}");
            dumpStream.Flush();
        }

        if (status is not (CpSolverStatus.Optimal or CpSolverStatus.Feasible))
        {
            throw new InvalidProgramException("SatExtract Failed!");
        }

        if (status == CpSolverStatus.Feasible && solver.Response.DeterministicTime < max_deterministic_time)
        {
            // Stopped by the wall-clock safety net, not the deterministic limit: the result depends on machine speed.
            Console.Error.WriteLine($"warning: egraph sat extract stopped at max_time_in_seconds={max_time} before max_deterministic_time={max_deterministic_time} with a feasible but not proven optimal solution; the KModel may be nondeterministic.");
        }

        var picks = eGraph.Nodes.ToDictionary(e => e, e => solver.BooleanValue(vars[e]));

        // Rendering the whole e-graph is expensive; only do it when it is actually dumped (it used to be written to
        // Stream.Null, about 1-3 s per extraction on mid-size models).
        if (enableDump)
        {
            using var dumpStream = DumpScope.Current.OpenFile("Costs/Pick.dot");
            EGraphPrinter.DumpEgraphAsDot(eGraph, _costModel, picks, root.Find(), dumpStream);
        }

        var rebuildStart = System.Diagnostics.Stopwatch.GetTimestamp();
        var extracted = new SatExprBuildVisitor(picks).Visit(root);
        Nncase.Diagnostics.CompileProfiler.Current?.CurrentScope?.AddTicksCounter("extract_rebuild_us", System.Diagnostics.Stopwatch.GetTimestamp() - rebuildStart);
        return extracted;
    }

    private static int ReadSolverSetting(string name, int defaultValue)
    {
        return System.Environment.GetEnvironmentVariable(name) is string text && int.TryParse(text, out var value) ? value : defaultValue;
    }

    /// <summary>
    /// Hint CP-SAT with a greedy extraction: in every e-class the allowed e-node with the smallest tree cost (own cost
    /// plus the best cost of each child class, iterated to a fixed point), followed from the root. A hint only guides
    /// the search; it is skipped when the greedy choice does not form an acyclic extraction.
    /// </summary>
    private void AddGreedyHint(EClass root, IEGraph eGraph, CpModel cpModel, Dictionary<ENode, BoolVar> vars)
    {
        // E-classes as referenced by the children (children first), like the cost evaluator.
        var classes = new List<EClass>();
        var seen = new HashSet<EClass>();
        void Collect(EClass eclass)
        {
            if (seen.Add(eclass))
            {
                foreach (var enode in eclass.Nodes)
                {
                    foreach (var child in enode.Children)
                    {
                        Collect(child);
                    }
                }

                classes.Add(eclass);
            }
        }

        Collect(root);
        var best = new Dictionary<EClass, (double Cost, ENode Node)>();
        var changed = true;
        while (changed)
        {
            changed = false;
            foreach (var eclass in classes)
            {
                foreach (var enode in eclass.Nodes)
                {
                    if (_disabled.Contains(enode))
                    {
                        continue;
                    }

                    // Tree cost in double: scores can be large (soft "forbidden" costs), sums must not overflow.
                    double cost = (double)_costModel[enode].Score;
                    foreach (var child in enode.Children)
                    {
                        cost += best.TryGetValue(child, out var childBest) ? childBest.Cost : double.PositiveInfinity;
                    }

                    if (!double.IsPositiveInfinity(cost) && (!best.TryGetValue(eclass, out var current) || cost < current.Cost))
                    {
                        best[eclass] = (cost, enode);
                        changed = true;
                    }
                }
            }
        }

        var picked = new HashSet<ENode>(ReferenceEqualityComparer.Instance);
        var done = new HashSet<EClass>();
        var onPath = new HashSet<EClass>();
        bool Pick(EClass eclass)
        {
            if (done.Contains(eclass))
            {
                return true;
            }

            if (!onPath.Add(eclass) || !best.TryGetValue(eclass, out var choice))
            {
                return false;
            }

            picked.Add(choice.Node);
            foreach (var child in choice.Node.Children)
            {
                if (!Pick(child))
                {
                    return false;
                }
            }

            onPath.Remove(eclass);
            done.Add(eclass);
            return true;
        }

        var profile = CompileProfiler.Current?.CurrentScope;
        if (!Pick(root))
        {
            profile?.AddCounter("sat_hint_skipped", 1);
            return;
        }

        foreach (var enode in eGraph.Nodes)
        {
            cpModel.AddHint(vars[enode], picked.Contains(enode) ? 1 : 0);
        }

        var hintObjective = picked.Aggregate(UInt128.Zero, (sum, n) => sum + _costModel[n].Score);
        profile?.AddCounter("sat_hint_objective", hintObjective > long.MaxValue ? long.MaxValue : (long)hintObjective);
    }

    private void EliminateAllCycles(EClass root, LinkedList<(EClass Class, ENode Node)> path, Dictionary<EClass, LinkedListNode<(EClass Class, ENode Node)>> pathMemo, Dictionary<ENode, bool> visited, CpModel cpModel, Dictionary<ENode, BoolVar> vars)
    {
        // note how to avoid duplicate visit same cycle ?
        // simulate the extract, disable the all cycle path.
        // when detect the cycle, do not pick the cycle path
        if (pathMemo.TryGetValue(root, out _))
        {
            var (_, node) = path.Last!.Value;
            cpModel.AddAssumption(vars[node].Not());
            _disabled.Add(node);

            // var cycle = new List<BoolVar>();
            // do
            // {
            //     cycle.Add(vars[oldNode!.Value.Node]);
            //     oldNode = oldNode.Next;
            // } while (oldNode is not null);

            // if (cycle.Count == 1)
            // {
            //     // eg. eclass: [marker(x) , x], don't pick marker.
            //     cpModel.AddAssumption(cycle[0].Not());
            // }
            // else
            // {
            //     // note maybe we just do not pick backward node?
            //     cpModel.Add(cpModel.NewConstant(cycle.Count) != LinearExpr.Sum(cycle));
            // }
            return;
        }

        foreach (var enode in root.Nodes)
        {
            if (!visited.ContainsKey(enode))
            {
                foreach (var ch in enode.Children)
                {
                    var linkNode = path.AddLast((root, enode));
                    pathMemo.Add(root, linkNode);
                    EliminateAllCycles(ch, path, pathMemo, visited, cpModel, vars);
                    path.Remove(linkNode);
                    pathMemo.Remove(root);
                }

                visited.Add(enode, true);
            }
        }
    }
}

internal sealed class PrintCostCallBack : CpSolverSolutionCallback
{
    private readonly IReadOnlyDictionary<ENode, BoolVar> _vars;
    private readonly EGraphCostModel _costModel;
    private readonly StreamWriter _dumpWriter;
    private readonly bool _enableDump;
    private int _count;

    public PrintCostCallBack(IReadOnlyDictionary<ENode, BoolVar> vars, EGraphCostModel costModel, StreamWriter writer, bool enableDump)
    {
        _vars = vars;
        _costModel = costModel;
        _dumpWriter = writer;
        _enableDump = enableDump;
    }

    public override void OnSolutionCallback()
    {
        if (_enableDump)
        {
            var cost = Cost.Zero;
            foreach (var (n, v) in _vars)
            {
                if (_costModel[n] != Cost.Zero && BooleanValue(v))
                {
                    cost += _costModel[n];
                }
            }

            _dumpWriter.WriteLine($"Solution {_count++} @ {WallTime()}:");
            _dumpWriter.WriteLine(cost.ToString());
            _dumpWriter.Flush();
        }
    }
}

internal sealed class SatExprBuildVisitor
{
    private readonly IReadOnlyDictionary<ENode, bool> _pick;
    private readonly Dictionary<EClass, Expr> _memo;

    public SatExprBuildVisitor(IReadOnlyDictionary<ENode, bool> pick)
    {
        _pick = pick;
        _memo = new();
    }

    public Expr Visit(EClass root)
    {
        Expr? expr;
        if (_memo.TryGetValue(root, out expr))
        {
            return expr;
        }

        var enodes = root.Nodes.Where(n => _pick[n]).ToArray();
        if (enodes.Length != 1)
        {
            throw new InvalidProgramException("the one eclass only can pick one enode!");
        }

        var enode = enodes[0];
        var children = enode.Children.Select(e => Visit(e)).ToArray();

        switch (enode.Expr)
        {
            case Var or TensorConst or TupleConst or Op or Fusion or None:
                expr = enode.Expr;
                break;
            case Function func:
                expr = func.With(body: children[0], parameters: children[1..].OfType<Var>().ToArray());
                break;
            case Call call:
                expr = call.With(target: children[0], arguments: children[1..], call.Metadata);
                break;
            case IR.Tuple tp:
                expr = tp.With(fields: children);
                break;
            case Marker mk:
                expr = mk.With(target: children[0], attribute: children[1]);
                break;
            case IR.If @if:
                expr = @if.With(condition: children[^3], then: children[^2], @else: children[^1], paramList: children[..^3].ToArray());
                break;
            default:
                throw new NotSupportedException(enode.Expr.GetType().Name);
        }

        _memo.Add(root, expr);

        return expr;
    }
}
