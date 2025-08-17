using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Ravera.Core;

public sealed class LinearPredictor(double[,] w, double[] b) : IExpertPredictor
{
    private readonly double[,] _w = w;
    private readonly double[] _b = b;

    public int InputDim => _w.GetLength(1);
    public int OutputDim => _w.GetLength(0);

    public void Predict(scoped ReadOnlySpan<double> input, Span<double> output)
    {
        int m = OutputDim, n = InputDim;
        for (int i = 0; i < m; i++)
        {
            double acc = _b[i];
            for (int j = 0; j < n; j++) acc += _w[i, j] * input[j];
            output[i] = acc;
        }
        // Optional: apply softmax here if you need probabilities.
    }
}
