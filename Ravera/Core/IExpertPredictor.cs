using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Ravera.Core;

public interface IExpertPredictor
{
    int InputDim { get; }
    int OutputDim { get; }

    // Zero-allocation path for hot loops.
    void Predict(scoped ReadOnlySpan<double> input, Span<double> output);
}



