// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System.Collections.Generic;
using Nncase.IR;
using Nncase.IR.F;
using Nncase.Passes.Rules.Neutral;
using Nncase.Tests.TestFixture;
using Xunit;
using Random = Nncase.IR.F.Random;

namespace Nncase.Tests.Rules.NeutralTest;

[AutoSetupTestMethod(InitSession = true)]
public class UnitTestFoldTransposeSoftmax : TransformTestBase
{
    public static TheoryData<int[], int[], int, int[]> FoldTransposeSoftmaxTransposePositiveData => new()
    {
        // NCHW -> NHWC softmax over the class axis -> NCHW
        { new[] { 1, 2, 8, 8 }, new[] { 0, 2, 3, 1 }, 3, new[] { 0, 3, 1, 2 } },
        { new[] { 1, 2, 8, 8 }, new[] { 0, 2, 3, 1 }, -1, new[] { 0, 3, 1, 2 } },
        { new[] { 2, 3, 4 }, new[] { 2, 0, 1 }, 1, new[] { 1, 2, 0 } },
    };

    public static TheoryData<int[], int[], int, int[]> FoldTransposeSoftmaxTransposeNegativeData => new()
    {
        // the second transpose is not the inverse of the first one
        { new[] { 1, 2, 8, 8 }, new[] { 0, 2, 3, 1 }, 3, new[] { 0, 2, 1, 3 } },
        { new[] { 2, 3, 4 }, new[] { 2, 0, 1 }, 1, new[] { 2, 0, 1 } },
    };

    public static TheoryData<int[], long[], int> FoldReshapeSoftmaxReshapePositiveData => new()
    {
        { new[] { 1, 4, 6, 2 }, new[] { 24L, 2L }, 1 },
        { new[] { 1, 4, 6, 2 }, new[] { 24L, 2L }, -1 },
        { new[] { 3, 5 }, new[] { 3L, 5L }, 1 },
    };

    public static TheoryData<int[], long[], int> FoldReshapeSoftmaxReshapeNegativeData => new()
    {
        // softmax over the flattened outer axis
        { new[] { 1, 4, 6, 2 }, new[] { 24L, 2L }, 0 },

        // the last dimension is merged into the softmax axis
        { new[] { 1, 4, 6, 2 }, new[] { 4L, 12L }, 1 },
    };

    [Theory]
    [MemberData(nameof(FoldTransposeSoftmaxTransposePositiveData))]
    public void TestFoldTransposeSoftmaxTransposePositive(int[] shape, int[] perm1, int axis, int[] perm2)
    {
        var (input, feeds) = MakeInput(shape);
        var body = Tensors.Transpose(NN.Softmax(Tensors.Transpose(input, perm1), axis), perm2);
        var post = TestMatched<FoldTransposeSoftmaxTranspose>(new Function(body, input), feeds);
        Assert.False(ContainsTranspose(((Function)post).Body));
    }

    [Theory]
    [MemberData(nameof(FoldTransposeSoftmaxTransposeNegativeData))]
    public void TestFoldTransposeSoftmaxTransposeNegative(int[] shape, int[] perm1, int axis, int[] perm2)
    {
        var (input, _) = MakeInput(shape);
        var body = Tensors.Transpose(NN.Softmax(Tensors.Transpose(input, perm1), axis), perm2);
        TestNotMatch<FoldTransposeSoftmaxTranspose>(new Function(body, input));
    }

    [Theory]
    [MemberData(nameof(FoldReshapeSoftmaxReshapePositiveData))]
    public void TestFoldReshapeSoftmaxReshapePositive(int[] shape, long[] flatShape, int axis)
    {
        var (input, feeds) = MakeInput(shape);
        var body = Tensors.Reshape(NN.Softmax(Tensors.Reshape(input, flatShape), axis), shape);
        TestMatched<FoldReshapeSoftmaxReshape>(new Function(body, input), feeds);
    }

    [Theory]
    [MemberData(nameof(FoldReshapeSoftmaxReshapeNegativeData))]
    public void TestFoldReshapeSoftmaxReshapeNegative(int[] shape, long[] flatShape, int axis)
    {
        var (input, _) = MakeInput(shape);
        var body = Tensors.Reshape(NN.Softmax(Tensors.Reshape(input, flatShape), axis), shape);
        TestNotMatch<FoldReshapeSoftmaxReshape>(new Function(body, input));
    }

    private static (Var Input, Dictionary<Var, IValue> Feeds) MakeInput(int[] shape)
    {
        var input = new Var("input", new TensorType(DataTypes.Float32, shape));
        var feeds = new Dictionary<Var, IValue> { { input, Random.Normal(DataTypes.Float32, 0, 1, 1, shape).Evaluate() } };
        return (input, feeds);
    }

    private static bool ContainsTranspose(Expr expr) => expr switch
    {
        Call { Target: IR.Tensors.Transpose } => true,
        Call call => System.Linq.Enumerable.Any(call.Arguments.ToArray(), ContainsTranspose),
        _ => false,
    };
}
