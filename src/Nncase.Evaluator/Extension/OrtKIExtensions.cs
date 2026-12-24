// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Nncase.IR;
using OrtKISharp;

namespace Nncase.Evaluator;

/// <summary>
/// OrtKI extensions.
/// </summary>
public static class OrtKIExtensions
{
    /// <summary>
    /// Alignment of ORT CPU allocations; buffers passed to OrtKI kernels are normalized to it.
    /// </summary>
    private const int OrtBufferAlignment = 64;

    private static readonly Dictionary<DataType, OrtDataType> _dataTypesToOrtType = new()
    {
        { DataTypes.Boolean, OrtDataType.Bool },
        { DataTypes.Int8, OrtDataType.Int8 },
        { DataTypes.Int16, OrtDataType.Int16 },
        { DataTypes.Int32, OrtDataType.Int32 },
        { DataTypes.Int64, OrtDataType.Int64 },
        { DataTypes.UInt8, OrtDataType.UInt8 },
        { DataTypes.UInt16, OrtDataType.UInt16 },
        { DataTypes.UInt32, OrtDataType.UInt32 },
        { DataTypes.UInt64, OrtDataType.UInt64 },
        { DataTypes.BFloat16, OrtDataType.BFloat16 },
        { DataTypes.Float16, OrtDataType.Float16 },
        { DataTypes.Float32, OrtDataType.Float },
        { DataTypes.Float64, OrtDataType.Double },
    };

    private static readonly Dictionary<OrtDataType, DataType> _ortTypeTodataTypes = new()
    {
        { OrtDataType.Bool, DataTypes.Boolean },
        { OrtDataType.Int8, DataTypes.Int8 },
        { OrtDataType.Int16, DataTypes.Int16 },
        { OrtDataType.Int32, DataTypes.Int32 },
        { OrtDataType.Int64, DataTypes.Int64 },
        { OrtDataType.UInt8, DataTypes.UInt8 },
        { OrtDataType.UInt16, DataTypes.UInt16 },
        { OrtDataType.UInt32, DataTypes.UInt32 },
        { OrtDataType.UInt64, DataTypes.UInt64 },
        { OrtDataType.BFloat16, DataTypes.BFloat16 },
        { OrtDataType.Float16, DataTypes.Float16 },
        { OrtDataType.Float, DataTypes.Float32 },
        { OrtDataType.Double, DataTypes.Float64 },
    };

    /// <summary>
    /// Copy an OrtKI tensor into an nncase tensor. The copy goes to a pinned (POH) array at a 64-byte aligned offset,
    /// so passing the result to the next OrtKI kernel needs no further copy (see <see cref="ToOrtTensor(Tensor, int[])"/>,
    /// which also aligns its input). Managed memory keeps spans rooting their buffer (see <see cref="ReadArray{T}"/>).
    /// </summary>
    public static unsafe Tensor ToTensor(this OrtKISharp.Tensor tensor)
    {
        var source = tensor.BytesBuffer;
        var array = GC.AllocateUninitializedArray<byte>(source.Length + OrtBufferAlignment - 1, pinned: true);
        int offset;
        fixed (byte* data = array)
        {
            offset = (int)((OrtBufferAlignment - ((nuint)data % OrtBufferAlignment)) % OrtBufferAlignment);
        }

        var memory = array.AsMemory(offset, source.Length);
        source.CopyTo(memory.Span);
        GC.KeepAlive(tensor);
        return Tensor.FromBytes(tensor.DataType.ToDataType(), memory, tensor.Shape.ToInts());
    }

    /// <summary>
    /// Copy the elements of an OrtKI tensor into a managed array.
    /// </summary>
    /// <remarks>
    /// OrtKISharp's ToArray reads the native buffer through a span without keeping the tensor alive, so a GC
    /// during the copy can finalize a temporary tensor and free the buffer being read (garbage Conv pads
    /// made ORT fail with an integer overflow and ortki crashed). The tensor is kept alive until the copy ends.
    /// </remarks>
    public static T[] ReadArray<T>(this OrtKISharp.Tensor tensor)
        where T : unmanaged
    {
        var array = MemoryMarshal.Cast<byte, T>(tensor.BytesBuffer).ToArray();
        GC.KeepAlive(tensor);
        return array;
    }

    public static TensorValue ToValue(this OrtKISharp.Tensor tensor)
    {
        return tensor.ToTensor();
    }

    public static OrtKISharp.Tensor ToOrtTensor(this Tensor tensor)
    {
        var shape = tensor.Dimensions.ToArray();
        return tensor.ToOrtTensor(shape);
    }

    public static OrtKISharp.Tensor ScalarToOrtTensor(this Tensor tensor)
    {
        if (!tensor.Shape.IsScalar)
        {
            throw new InvalidOperationException("Tensor is not a scala in ScalarToOrtTensor");
        }

        return tensor.ToOrtTensor(new[] { 1 });
    }

    public static OrtDataType ToOrtType(this DataType dt)
    {
        if (_dataTypesToOrtType.TryGetValue(dt, out var type))
        {
            return type;
        }

        throw new ArgumentOutOfRangeException("Unsupported DataType: " + dt);
    }

    public static DataType ToDataType(this OrtDataType dt)
    {
        if (_ortTypeTodataTypes.TryGetValue(dt, out var type))
        {
            return type;
        }

        throw new ArgumentOutOfRangeException("Unsupported OrtDataType: " + dt);
    }

    public static OrtKISharp.Tensor BroadcastTo(this OrtKISharp.Tensor tensor, long[] shape, OrtDataType dtype = OrtDataType.Float) => tensor + OrtKISharp.Tensor.Empty(shape, dtype);

    private static unsafe OrtKISharp.Tensor ToOrtTensor(this Tensor tensor, int[] shape)
    {
        var handle = tensor.PinBuffer();
        if ((nuint)handle.Pointer % OrtBufferAlignment == 0)
        {
            return OrtKISharp.Tensor.MakeTensor(handle, tensor.ElementType.ToOrtType(), shape.ToLongs());
        }

        // ORT kernels (Eigen reductions, MLAS) choose vector head/tail loops by buffer address, so the
        // run-dependent alignment of a managed buffer changes float summation order and makes PTQ
        // calibration ranges, and hence KModels, nondeterministic. Copy into an ORT-allocated buffer.
        handle.Dispose();
        var aligned = OrtKISharp.Tensor.Empty(shape.ToLongs(), tensor.ElementType.ToOrtType());
        tensor.BytesBuffer.CopyTo(aligned.BytesBuffer);
        return aligned;
    }
}
