using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Ravera.Core;



public abstract record CertificateBase(string Type, string Label);

public sealed record SmoothCertificate(
    string Label,
    double Radius,
    double Confidence,
    string Norm,          // e.g. "l2"
    double Sigma,
    int Samples,
    string Method = "RS-CP"
) : CertificateBase("smooth", Label);

public sealed record GeomCertificate(
    string Label,
    bool RobustAtEps,
    double Eps,
    double BoundMargin,
    string Verifier
) : CertificateBase("geom", Label);

public sealed record LogicCertificate(
    string Label,
    double Satisfiability,
    string KnowledgeBaseId,
    IReadOnlyList<(string RuleId, double Truth)> Trace,
    string Engine
) : CertificateBase("logic", Label);
