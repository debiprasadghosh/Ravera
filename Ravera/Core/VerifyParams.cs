using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Ravera.Core;



public readonly record struct VerifyParams(
    double Sigma = 0.25,       // for smoothing
    int MonteCarlo = 8192,     // for smoothing
    double Eps = 0.0           // for geometric proofs
);
