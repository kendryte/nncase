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
public class UnitTestSplitConv2DOutput : TransformTestBase
{
    private static readonly int[] InputShape = { 1, 4, 8, 8 };

    [Fact]
    public void TestSplitConv2DOutputChannelsPositive()
    {
        // qkv convolution split into q, k and v by output channel
        var (input, feeds) = MakeInput();
        var split = Tensors.Split(MakeConv(input, 12, 1), 1, new[] { 4L, 4L, 4L });
        var body = new IR.Tuple(Tensors.GetItem(split, 0), Tensors.GetItem(split, 1), Tensors.GetItem(split, 2));
        TestMatched<SplitConv2DOutputChannels>(new Function(body, input), feeds);
    }

    [Fact]
    public void TestSplitConv2DOutputChannelsUnevenPositive()
    {
        var (input, feeds) = MakeInput();
        var split = Tensors.Split(MakeConv(input, 10, 1), -3, new[] { 2L, 8L });
        var body = new IR.Tuple(Tensors.GetItem(split, 0), Tensors.GetItem(split, 1));
        TestMatched<SplitConv2DOutputChannels>(new Function(body, input), feeds);
    }

    [Fact]
    public void TestSplitConv2DOutputChannelsGroupedNegative()
    {
        var (input, _) = MakeInput();
        var split = Tensors.Split(MakeConv(input, 8, 2), 1, new[] { 4L, 4L });
        var body = new IR.Tuple(Tensors.GetItem(split, 0), Tensors.GetItem(split, 1));
        TestNotMatch<SplitConv2DOutputChannels>(new Function(body, input));
    }

    [Fact]
    public void TestSplitConv2DOutputChannelsSpatialAxisNegative()
    {
        var (input, _) = MakeInput();
        var split = Tensors.Split(MakeConv(input, 8, 1), 2, new[] { 4L, 4L });
        var body = new IR.Tuple(Tensors.GetItem(split, 0), Tensors.GetItem(split, 1));
        TestNotMatch<SplitConv2DOutputChannels>(new Function(body, input));
    }

    [Fact]
    public void TestSplitConv2DOutputChannelsSharedConvNegative()
    {
        // the convolution output is also used outside the split
        var (input, _) = MakeInput();
        var conv = MakeConv(input, 8, 1);
        var split = Tensors.Split(conv, 1, new[] { 4L, 4L });
        var body = new IR.Tuple(Tensors.GetItem(split, 0), Tensors.GetItem(split, 1), conv);
        TestNotMatch<SplitConv2DOutputChannels>(new Function(body, input));
    }

    [Fact]
    public void TestSplitSwishConv2DOutputChannelsPositive()
    {
        // C2f: the SiLU output of a 1x1 convolution split into two halves
        var (input, feeds) = MakeInput();
        var split = Tensors.Split(NN.Swish(MakeConv(input, 8, 1)), 1, new[] { 4L, 4L });
        var body = new IR.Tuple(Tensors.GetItem(split, 0), Tensors.GetItem(split, 1));
        TestMatched<SplitSwishConv2DOutputChannels>(new Function(body, input), feeds);
    }

    [Fact]
    public void TestSplitSwishConv2DOutputChannelsNotSwishNegative()
    {
        var (input, _) = MakeInput();
        var split = Tensors.Split(NN.Relu(MakeConv(input, 8, 1)), 1, new[] { 4L, 4L });
        var body = new IR.Tuple(Tensors.GetItem(split, 0), Tensors.GetItem(split, 1));
        TestNotMatch<SplitSwishConv2DOutputChannels>(new Function(body, input));
    }

    [Fact]
    public void TestSliceSwishConv2DOutputChannelsPositive()
    {
        // C2f exported as two channel slices of the SiLU output
        var (input, feeds) = MakeInput();
        var act = NN.Swish(MakeConv(input, 8, 1));
        var body = new IR.Tuple(ChannelSlice(act, 0, 4), ChannelSlice(act, 4, long.MaxValue));
        TestMatched<SliceSwishConv2DOutputChannels>(new Function(body, input), feeds);
    }

    [Fact]
    public void TestSliceSwishConv2DOutputChannelsOtherUserNegative()
    {
        // the activation is also used as a whole
        var (input, _) = MakeInput();
        var act = NN.Swish(MakeConv(input, 8, 1));
        var body = new IR.Tuple(ChannelSlice(act, 0, 4), ChannelSlice(act, 4, 8), act);
        TestNotMatch<SliceSwishConv2DOutputChannels>(new Function(body, input));
    }

    private static (Var Input, Dictionary<Var, IValue> Feeds) MakeInput()
    {
        var input = new Var("input", new TensorType(DataTypes.Float32, InputShape));
        var feeds = new Dictionary<Var, IValue> { { input, Random.Normal(DataTypes.Float32, 0, 1, 1, InputShape).Evaluate() } };
        return (input, feeds);
    }

    private static Call MakeConv(Expr input, int outChannels, int groups)
    {
        var weights = Random.Normal(DataTypes.Float32, 0, 1, 2, new[] { outChannels, InputShape[1] / groups, 1, 1 }).Evaluate().AsTensor();
        var bias = Random.Normal(DataTypes.Float32, 0, 1, 3, new[] { outChannels }).Evaluate().AsTensor();
        return NN.Conv2D(input, weights, bias, new[] { 1, 1 }, new[,] { { 0, 0 }, { 0, 0 } }, new[] { 1, 1 }, PadMode.Constant, groups);
    }

    private static Call ChannelSlice(Expr input, long begin, long end) =>
        Tensors.Slice(input, new[] { begin }, new[] { end }, new[] { 1L }, new[] { 1L });
}
