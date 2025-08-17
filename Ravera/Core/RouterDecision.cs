using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Ravera.Core;

public readonly record struct RouterDecision(
    int[] SelectedIndices,
    double[] SelectionWeights,    // soft weights for the selected set (sum≈1)
    double Temperature
);