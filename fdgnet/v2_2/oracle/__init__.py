"""V2.2 Oracle modules: GARCH stationary posterior, finite-sample MC pools, moment-matched bimodal, identifiability."""

from fdgnet.v2_2.oracle.garch_posterior import (
    GARCHPosteriorAuditResult,
    StationaryGARCHOracle,
    audit_garch_posterior_consistency,
)

__all__ = [
    "GARCHPosteriorAuditResult",
    "StationaryGARCHOracle",
    "audit_garch_posterior_consistency",
]
