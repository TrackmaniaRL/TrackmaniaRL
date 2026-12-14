"""Keep the original TruncatedQuantileCritic component path usable in saved configurations."""

from trackmaniarl.algorithms.sac.tqc import TruncatedQuantileCritic, quantile_huber_loss

__all__ = ["TruncatedQuantileCritic", "quantile_huber_loss"]
