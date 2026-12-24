// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System;
using System.Numerics;
using System.Runtime.Intrinsics.X86;
using Nncase.CostModel;
using Nncase.IR;
using Nncase.IR.Math;
using OrtKISharp;

namespace Nncase.Evaluator.Math;

/// <summary>
/// Evaluator for <see cref="RangeOf"/>.
/// </summary>
public class RangeOfEvaluator : IEvaluator<RangeOf>, ITypeInferencer<RangeOf>, ICostEvaluator<RangeOf>, IShapeEvaluator<RangeOf>, IMetricEvaluator<RangeOf>
{
    /// <inheritdoc/>
    public IValue Visit(IEvaluateContext context, RangeOf target)
    {
        var input = context.GetArgumentValueAsTensor<float>(target, RangeOf.Input);
        var (min, max) = GetFiniteRange(input.Buffer);
        return Value.FromTensor(new[] { min, max });
    }

    /// <inheritdoc/>
    public IRType Visit(ITypeInferenceContext context, RangeOf target)
    {
        var input = context.CheckArgumentType<TensorType>(target, RangeOf.Input);
        return input with { Shape = new Shape(2) };
    }

    /// <inheritdoc/>
    public Cost Visit(ICostEvaluateContext context, RangeOf target)
    {
        var inputType = context.GetArgumentType<TensorType>(target, RangeOf.Input);
        var outputType = context.GetReturnType<TensorType>();

        return new()
        {
            [CostFactorNames.MemoryLoad] = CostUtility.GetMemoryAccess(inputType),
            [CostFactorNames.MemoryStore] = CostUtility.GetMemoryAccess(outputType),
            [CostFactorNames.CPUCycles] = CostUtility.GetCPUCycles(inputType, 2),
        };
    }

    public Metric Visit(IMetricEvaluateContext context, RangeOf target)
    {
        var inputType = context.GetArgumentType<TensorType>(target, RangeOf.Input);
        _ = context.GetReturnType<TensorType>();
        return new()
        {
            [MetricFactorNames.OffChipMemoryTraffic] = CostUtility.GetMemoryAccess(inputType),
            [MetricFactorNames.FLOPs] = MetricUtility.GetFLOPs(inputType, 2),
        };
    }

    public Expr Visit(IShapeEvaluateContext context, RangeOf target) => context.GetArgumentShape(target, RangeOf.Input);

    /// <summary>
    /// Min and max of the finite elements, equal to folding <see cref="System.Math.Min(float, float)"/> and
    /// <see cref="System.Math.Max(float, float)"/> over them (so -0 &lt; +0); (MaxValue, MinValue) if none is finite.
    /// Floats are compared as order-preserving integers, so the result does not depend on vector width or on how
    /// large inputs are split across threads.
    /// </summary>
    internal static (float Min, float Max) GetFiniteRange(Memory<float> buffer)
    {
        const int chunk = 1 << 18;
        var data = buffer;
        if (data.Length <= chunk)
        {
            return ToFloats(GetOrderedRange(data.Span));
        }

        var count = (data.Length + chunk - 1) / chunk;
        var parts = new (int Min, int Max)[count];
        System.Threading.Tasks.Parallel.For(0, count, i =>
        {
            var start = i * chunk;
            parts[i] = GetOrderedRange(data.Span.Slice(start, System.Math.Min(chunk, data.Length - start)));
        });
        var result = (Min: int.MaxValue, Max: int.MinValue);
        foreach (var part in parts)
        {
            result = (System.Math.Min(result.Min, part.Min), System.Math.Max(result.Max, part.Max));
        }

        return ToFloats(result);
    }

    // Order-preserving map of IEEE floats onto ints: negative floats have their magnitude bits flipped.
    private static int ToOrdered(int bits) => bits ^ ((bits >> 31) & 0x7FFFFFFF);

    private static (float Min, float Max) ToFloats((int Min, int Max) range) =>
        range.Min > range.Max
            ? (float.MaxValue, float.MinValue)
            : (BitConverter.Int32BitsToSingle(ToOrdered(range.Min)), BitConverter.Int32BitsToSingle(ToOrdered(range.Max)));

    private static (int Min, int Max) GetOrderedRange(ReadOnlySpan<float> span)
    {
        var bits = System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(span);
        var vmin = new Vector<int>(int.MaxValue);
        var vmax = new Vector<int>(int.MinValue);
        var exponent = new Vector<int>(0x7F800000);
        var magnitude = new Vector<int>(0x7FFFFFFF);
        int i = 0;
        for (; i <= bits.Length - Vector<int>.Count; i += Vector<int>.Count)
        {
            var v = new Vector<int>(bits.Slice(i));
            var finite = ~Vector.Equals(v & exponent, exponent);
            var ordered = v ^ (Vector.ShiftRightArithmetic(v, 31) & magnitude);
            vmin = Vector.Min(vmin, Vector.ConditionalSelect(finite, ordered, new Vector<int>(int.MaxValue)));
            vmax = Vector.Max(vmax, Vector.ConditionalSelect(finite, ordered, new Vector<int>(int.MinValue)));
        }

        int min = int.MaxValue, max = int.MinValue;
        for (int k = 0; k < Vector<int>.Count; k++)
        {
            min = System.Math.Min(min, vmin[k]);
            max = System.Math.Max(max, vmax[k]);
        }

        for (; i < bits.Length; i++)
        {
            if ((bits[i] & 0x7F800000) != 0x7F800000)
            {
                var ordered = ToOrdered(bits[i]);
                min = System.Math.Min(min, ordered);
                max = System.Math.Max(max, ordered);
            }
        }

        return (min, max);
    }
}
