// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading.Tasks;
using Nncase.IR.F;
using Nncase.Passes;
using Nncase.Passes.Rules.Neutral;
using Nncase.Tests.TestFixture;
using Xunit;
using Math = Nncase.IR.F.Math;
using Random = Nncase.IR.F.Random;

namespace Nncase.Tests.Rules.NeutralTest;

[AutoSetupTestMethod(InitSession = true)]
public class UnitTestFoldPad : TransformTestBase
{
    public static IEnumerable<object[]> TestFoldNopPadPositiveData =>
        new[]
        {
            new object[] { new[] { 1 }, new[,] { { 0, 0 } } },
            new object[]
            {
                new[] { 1, 1 }, new[,]
            {
                { 0, 0 },
                { 0, 0 },
            },
            },
        }.Select((o, i) => o.Concat(new object[] { i }).ToArray());

    public static IEnumerable<object[]> TestFoldNopPadNegativeData =>
        new[]
        {
            new object[] { new[] { 1 }, new[,] { { 1, 0 } } },
            new object[]
            {
                new[] { 1, 1 }, new[,]
            {
                { 0, 1 },
                { 2, 0 },
            },
            },
        }.Select((o, i) => o.Concat(new object[] { i }).ToArray());

    public static IEnumerable<object[]> TestFoldTwoPadsPositiveData =>
        new[]
        {
            new object[] { new[] { 1 }, new[,] { { 0, 1 } }, new[,] { { 2, 0 } } },
            new object[]
            {
                new[] { 1, 1 }, new[,]
            {
                { 0, 1 },
                { 1, 0 },
            }, new[,]
            {
                { 1, 3 },
                { 1, 2 },
            },
            },
        }.Select((o, i) => o.Concat(new object[] { i }).ToArray());

    public static IEnumerable<object[]> TestFoldTwoPadsNegativeData =>
       new[]
       {
            new object[] { new[] { 1 }, new[,] { { 0, 1 } }, 1.0f, new[,] { { 2, 0 } }, 2.0f },
            new object[]
            {
                new[] { 1, 1 }, new[,]
            {
                { 0, 1 },
                { 1, 0 },
            }, 1.0f, new[,]
            {
                { 1, 3 },
                { 1, 2 },
            }, 0.0f,
            },
       }.Select((o, i) => o.Concat(new object[] { i }).ToArray());

    [Theory]
    [MemberData(nameof(TestFoldNopPadPositiveData))]
    public void TestFoldNopPadPositive(int[] shape, int[,] pads, int index)
    {
        var a = Random.Normal(DataTypes.Float32, 0, 1, 0, shape);
        var rootPre = NN.Pad(a, pads, PadMode.Constant, 0.0f);
        TestMatched<FoldNopPad>(rootPre);
    }

    [Theory]
    [MemberData(nameof(TestFoldNopPadNegativeData))]
    public void TestFoldNopPadNegative(int[] shape, int[,] pads, int index)
    {
        var a = Random.Normal(DataTypes.Float32, 0, 1, 0, shape);
        var rootPre = NN.Pad(a, pads, PadMode.Constant, 0.0f);
        TestNotMatch<FoldNopPad>(rootPre);
    }

    [Theory]
    [MemberData(nameof(TestFoldTwoPadsPositiveData))]
    public void TestFoldTwoPadsPositive(int[] shape, int[,] pads1, int[,] pads2, int index)
    {
        var a = Random.Normal(DataTypes.Float32, 0, 1, 0, shape);
        var rootPre = NN.Pad(NN.Pad(a, pads1, PadMode.Constant, 0.0f), pads2, PadMode.Constant, 0.0f);
        TestMatched<FoldTwoPads>(rootPre);
    }

    [Theory]
    [MemberData(nameof(TestFoldTwoPadsNegativeData))]
    public void TestFoldTwoPadsNegative(int[] shape, int[,] pads1, float padValue1, int[,] pads2, float padValue2, int index)
    {
        var a = Random.Normal(DataTypes.Float32, 0, 1, 0, shape);
        var rootPre = NN.Pad(NN.Pad(a, pads1, PadMode.Constant, padValue1), pads2, PadMode.Constant, padValue2);
        TestNotMatch<FoldTwoPads>(rootPre);
    }

    [Theory]
    [InlineData(ReduceOp.Max, float.MinValue, false)]
    [InlineData(ReduceOp.Mean, 0.0f, true)]
    public void TestFoldReduceWindow2DPadsPositive(ReduceOp reduceOp, float padValue, bool countIncludePad)
    {
        var a = Random.Normal(DataTypes.Float32, 0, 1, 0, new[] { 1, 4, 8, 8 });
        var rootPre = MakeReduceWindow2DPads(a, reduceOp, padValue, countIncludePad);
        TestMatched<FoldReduceWindow2DPads>(rootPre);
    }

    [Theory]
    [InlineData(ReduceOp.Max, 0.0f, false)] // a padded 0 is the max of a window of negative values
    [InlineData(ReduceOp.Mean, 0.0f, false)] // the padded 0 counts in the mean, the window padding does not
    [InlineData(ReduceOp.Mean, 1.0f, true)]
    public void TestFoldReduceWindow2DPadsNegative(ReduceOp reduceOp, float padValue, bool countIncludePad)
    {
        var a = Random.Normal(DataTypes.Float32, 0, 1, 0, new[] { 1, 4, 8, 8 });
        var rootPre = MakeReduceWindow2DPads(a, reduceOp, padValue, countIncludePad);
        TestNotMatch<FoldReduceWindow2DPads>(rootPre);
    }

    private static IR.Expr MakeReduceWindow2DPads(IR.Expr input, ReduceOp reduceOp, float padValue, bool countIncludePad)
    {
        var pad = NN.Pad(input, new[,] { { 0, 0 }, { 0, 0 }, { 1, 1 }, { 1, 1 } }, PadMode.Constant, padValue);
        return NN.ReduceWindow2D(reduceOp, pad, 0.0f, new[] { 3, 3 }, new[] { 1, 1 }, new[,] { { 0, 0 }, { 0, 0 } }, new[] { 1, 1 }, false, countIncludePad);
    }
}
