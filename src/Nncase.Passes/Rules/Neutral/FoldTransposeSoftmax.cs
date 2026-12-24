// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System.Linq;
using Nncase.IR;
using Nncase.PatternMatch;
using static Nncase.IR.F.NN;
using static Nncase.PatternMatch.F.NN;
using static Nncase.PatternMatch.F.Tensors;
using static Nncase.PatternMatch.Utility;

namespace Nncase.Passes.Rules.Neutral;

/// <summary>
/// Transpose(Softmax(Transpose(x, perm), axis), inverse perm) => Softmax(x, perm[axis]).
/// Exporters for older opsets move the class axis last around a softmax (pphumanseg: NCHW -> NHWC softmax over 2
/// classes -> NCHW); on K230 that became two KPU transposes and a CPU softmax over 36864 rows of 2 elements.
/// </summary>
[RuleGenerator]
public sealed partial class FoldTransposeSoftmaxTranspose : IRewriteRule
{
    /// <inheritdoc/>
    public IPattern Pattern { get; } = IsTranspose(
        IsSoftmax(
            "softmax",
            "softmaxCall",
            _ => true,
            IsTranspose(IsWildcard("input"), IsTensorConst("perm1")),
            IsTensorConst("axis")),
        IsTensorConst("perm2"));

    private Expr? GetReplace(Expr input, int[] perm1, int[] perm2, int axis)
    {
        int rank = perm1.Length;
        if (perm2.Length != rank || Enumerable.Range(0, rank).Any(i => perm1[perm2[i]] != i))
        {
            return null;
        }

        int positiveAxis = axis < 0 ? axis + rank : axis;
        return Softmax(input, perm1[positiveAxis]);
    }
}

/// <summary>
/// Reshape(Softmax(Reshape(x, [n, c]), 1), x.shape) => Softmax(x, rank - 1) when c is the last dimension of x: the
/// opset &lt; 13 importer flattens to 2D around a softmax, which hides it from <see cref="FoldTransposeSoftmaxTranspose"/>.
/// </summary>
[RuleGenerator]
public sealed partial class FoldReshapeSoftmaxReshape : IRewriteRule
{
    /// <inheritdoc/>
    public IPattern Pattern { get; } = IsReshape(
        "reshape",
        "reshapeCall",
        _ => true,
        IsSoftmax(
            "softmax",
            "softmaxCall",
            _ => true,
            IsReshape(IsWildcard("input") with { TypePattern = TypePatternUtility.HasFixedShape() }, IsTensorConst("shape2")),
            IsTensorConst("axis")),
        IsTensorConst("shape1"));

    private Expr? GetReplace(Expr input, Call reshapeCall, Call softmaxCall, int axis)
    {
        var inShape = input.CheckedShape.ToValueArray();
        var midShape = softmaxCall.CheckedShape.ToValueArray();
        int rank = midShape.Length;
        if ((axis == rank - 1 || axis == -1)
            && reshapeCall.CheckedShape.IsFixed && reshapeCall.CheckedShape.ToValueArray().SequenceEqual(inShape)
            && inShape.Length > 0 && midShape[^1] == inShape[^1])
        {
            return Softmax(input, inShape.Length - 1);
        }

        return null;
    }
}
