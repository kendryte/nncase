// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;

namespace Nncase.Quantization;

internal partial class Quantizer
{
    private static ValueRange<float> GetMinMax(Tensor<float> tensor)
    {
        var buffer = tensor.Buffer.Span;
        var min = float.MaxValue;
        var max = float.MinValue;

        foreach (var value in buffer)
        {
            if (float.IsFinite(value))
            {
                min = Math.Min(min, value);
                max = Math.Max(max, value);
            }
        }

        return new ValueRange<float>(min, max);
    }

    private static List<float> Zeros(int count) => Enumerable.Repeat(0f, count).ToList();

    private static List<float> Smooth(List<float> p, int boxPts = 512)
    {
        // Histogram counts are exact nonnegative integers. If their total is at most 2^24,
        // every addition in the scalar float window is exact. An integer rolling sum then
        // produces the same float numerator and division, without reassociating general floats.
        const long maxExactCount = 1L << 24;
        long total = 0;
        bool exactIntegerHistogram = boxPts > 0;
        foreach (var count in p)
        {
            if (!float.IsFinite(count) || count < 0 || count > maxExactCount || count != MathF.Truncate(count))
            {
                exactIntegerHistogram = false;
                break;
            }

            total += (long)count;
            if (total > maxExactCount)
            {
                exactIntegerHistogram = false;
                break;
            }
        }

        if (exactIntegerHistogram)
        {
            var result = new List<float>(p.Count);
            int right = boxPts / 2;
            int left = boxPts - 1 - right;
            long sum = 0;
            for (int i = 0; i < p.Count && i <= right; i++)
            {
                sum += (long)p[i];
            }

            for (int i = 0; i < p.Count; i++)
            {
                result.Add((float)sum / boxPts);
                long leaving = (long)i - left;
                long entering = (long)i + right + 1;
                if (leaving >= 0 && leaving < p.Count)
                {
                    sum -= (long)p[(int)leaving];
                }

                if (entering < p.Count)
                {
                    sum += (long)p[(int)entering];
                }
            }

            Nncase.Diagnostics.CompileProfiler.Current?.CurrentScope?.AddCounter("smooth_exact_integer", 1);
            return result;
        }

        Nncase.Diagnostics.CompileProfiler.Current?.CurrentScope?.AddCounter("smooth_scalar_fallback", 1);
        var ret = new List<float>(new float[p.Count]);
        var pExpand = new List<float>(new float[boxPts - 1]);
        var pExpand2 = new List<float>(new float[boxPts - 1]);
        pExpand.AddRange(p);
        pExpand.AddRange(pExpand2);

        for (int i = boxPts / 2; i < ret.Count + (boxPts / 2); i++)
        {
            var sum = 0f;
            for (int j = i; j < i + boxPts; j++)
            {
                sum += pExpand[j];
            }

            ret[i - (boxPts / 2)] = sum / boxPts;
        }

        return ret;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static List<float> SmoothDistribution(List<float> p, float eps = 0.0001f)
    {
        var nZeros = 0;
        var nNonZeros = 0;
        for (int i = 0; i < p.Count; i++)
        {
            if (p[i] == 0)
            {
                nZeros++;
            }
            else
            {
                nNonZeros++;
            }
        }

        if (nNonZeros == 0)
        {
            // The discrete probability distribution is malformed. All entries are 0.
            return new List<float>();
        }

        float eps1 = eps * (float)nZeros / (float)nNonZeros;
        if (eps1 >= 1.0f)
        {
            return new List<float>();
        }

        // Same arithmetic as adding (eps * isZero) - (eps1 * isNonZero) with 0/1 flags, without the flag lists.
        var ret = p;
        for (int i = 0; i < p.Count; i++)
        {
            ret[i] += p[i] == 0 ? (eps * 1f) - (eps1 * 0f) : (eps * 0f) - (eps1 * 1f);
        }

        return ret;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float ComputeKld(List<float> p, List<float> q)
    {
        if (p.Count == 0 || q.Count == 0 || p.Count != q.Count)
        {
            return float.MaxValue;
        }

        var pSum = p.Sum();
        var qSum = q.Sum();

        for (int i = 0; i < p.Count; i++)
        {
            p[i] /= pSum;
        }

        for (int i = 0; i < q.Count; i++)
        {
            q[i] /= qSum;
        }

        var d = 0f;
        for (int i = 0; i < p.Count; i++)
        {
            if (p[i] != 0)
            {
                d += q[i] == 0f ? 1f : p[i] * (float)Math.Log((float)(p[i] / q[i]));
            }
        }

        return d;
    }

    // This loop-heavy search runs during short-lived compiler processes. Optimize it on first use
    // rather than measuring a varying mixture of Tier0/OSR/Tier1 code during parallel marker searches.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GetKldOptRanges(int lowerThreshold, int upperThreshold, int dstBinSize, ref List<float> srcBin, ref float minKld, ref Tuple<int, int> betterThreshold, KldWorkspace? workspace = null)
    {
        var srcRange = upperThreshold - lowerThreshold;
        var srcPerBin = srcRange / dstBinSize;

        var rangeDist = workspace?.ResetRange(srcRange) ?? Zeros(srcRange);
        for (int i = 0; i < upperThreshold - lowerThreshold; i++)
        {
            rangeDist[i] = srcBin[i + lowerThreshold];
        }

        // ref dist
        List<float> refDist = rangeDist;
        for (int i = 0; i < lowerThreshold; i++)
        {
            refDist[0] += srcBin[i];
        }

        for (int i = upperThreshold; i < srcBin.Count; i++)
        {
            refDist[refDist.Count - 1] += srcBin[i];
        }

        // quant dist
        var qDist = workspace?.ResetQuantized(dstBinSize) ?? Zeros(dstBinSize);
        for (int i = 0; i < dstBinSize; i++)
        {
            var start = i * srcPerBin;
            var end = start + srcPerBin;
            var value1 = 0f;

            for (int j = start; j < end; j++)
            {
                value1 += refDist[j];
            }

            qDist[i] = value1;
        }

        // upsample quant dist
        var upsQDist = workspace?.ResetUpsampled(srcRange) ?? Zeros(srcRange);
        for (int i = 0; i < dstBinSize; i++)
        {
            var start = i * srcPerBin;
            var end = start + srcPerBin;
            var count1 = 0;
            for (int j = start; j < end; j++)
            {
                if (refDist[j] != 0)
                {
                    count1++;
                }
            }

            if (count1 == 0)
            {
                continue;
            }

            var upsampleValue = qDist[i] / count1;
            for (int j = start; j < end; j++)
            {
                if (refDist[j] != 0)
                {
                    upsQDist[j] += upsampleValue;
                }
            }
        }

        var ups2QDist = workspace?.ResetFull(srcBin.Count) ?? Zeros(srcBin.Count);

        // left outliers
        var count2 = 0;
        for (int i = 0; i < lowerThreshold + srcPerBin; i++)
        {
            if (srcBin[i] != 0)
            {
                count2++;
            }
        }

        var value2 = 0f;
        for (int i = 0; i < lowerThreshold + srcPerBin; i++)
        {
            value2 += srcBin[i];
        }

        value2 /= count2;
        for (int i = 0; i < lowerThreshold + srcPerBin; i++)
        {
            if (srcBin[i] != 0)
            {
                ups2QDist[i] += value2;
            }
        }

        // median
        for (int i = srcPerBin; i < upsQDist.Count - srcPerBin; i++)
        {
            ups2QDist[lowerThreshold + i] = upsQDist[i];
        }

        // right outliers
        count2 = 0;
        for (int i = upperThreshold - srcPerBin; i < srcBin.Count; i++)
        {
            if (srcBin[i] != 0)
            {
                count2++;
            }
        }

        for (int i = upperThreshold - srcPerBin; i < srcBin.Count; i++)
        {
            value2 += srcBin[i];
        }

        value2 /= count2;
        for (int i = upperThreshold - srcPerBin; i < srcBin.Count; i++)
        {
            if (srcBin[i] != 0)
            {
                ups2QDist[i] += value2;
            }
        }

        srcBin = SmoothDistribution(srcBin);
        ups2QDist = SmoothDistribution(ups2QDist);

        float kld = ComputeKld(srcBin, ups2QDist);
        if (kld < minKld)
        {
            minKld = kld;
            betterThreshold = Tuple.Create(lowerThreshold, upperThreshold);
        }

        // return Tuple.Create(betterThreshold, minKld, srcBin);
    }

    // One workspace belongs to one marker search, never to parallel markers or compilations.
    // Reset both logical lengths and every element: later searches may grow after shrinking.
    private sealed class KldWorkspace
    {
        private readonly List<float> _range = new();
        private readonly List<float> _quantized = new();
        private readonly List<float> _upsampled = new();
        private readonly List<float> _full = new();

        public List<float> ResetRange(int count) => Reset(_range, count);

        public List<float> ResetQuantized(int count) => Reset(_quantized, count);

        public List<float> ResetUpsampled(int count) => Reset(_upsampled, count);

        public List<float> ResetFull(int count) => Reset(_full, count);

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static List<float> Reset(List<float> buffer, int count)
        {
            if (buffer.Count > count)
            {
                buffer.RemoveRange(count, buffer.Count - count);
            }
            else
            {
                buffer.EnsureCapacity(count);
                while (buffer.Count < count)
                {
                    buffer.Add(0f);
                }
            }

            CollectionsMarshal.AsSpan(buffer).Clear();
            return buffer;
        }
    }
}
