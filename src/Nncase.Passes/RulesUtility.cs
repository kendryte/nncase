// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System.Linq;

namespace Nncase.Passes;

public static class RulesUtility
{
    /// <summary>
    /// find sequeezed axis index.
    /// </summary>
    /// <param name="oldShape">old shape.</param>
    /// <param name="newShape">new shape.</param>
    /// <returns>axis, if not found return -1.</returns>
    public static int FindSqueezeAxis(int[] oldShape, int[] newShape)
    {
        if (oldShape.Length != newShape.Length + 1)
        {
            return -1;
        }

        // A squeeze removes exactly one size-1 axis and keeps the other dimensions in order. Matching dimension
        // values regardless of position took merges such as [1,16,16,64] -> [1,16,1024] for a squeeze of axis 3.
        // Ambiguous cases (several removable size-1 axes) stay unmatched, as before.
        var axis = -1;
        for (int i = 0; i < oldShape.Length; i++)
        {
            if (oldShape[i] == 1 && oldShape.Take(i).Concat(oldShape.Skip(i + 1)).SequenceEqual(newShape))
            {
                if (axis != -1)
                {
                    return -1;
                }

                axis = i;
            }
        }

        return axis;
    }
}
