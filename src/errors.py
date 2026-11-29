class TumorAnalysisError(Exception):
    """Base exception for the application."""


class InvalidImageError(TumorAnalysisError):
    """Raised when an uploaded image is invalid or corrupted."""


class ModelLoadError(TumorAnalysisError):
    """Raised when a checkpoint cannot be loaded or is incompatible."""


class PredictionError(TumorAnalysisError):
    """Raised when inference cannot be completed."""


class MetricsError(TumorAnalysisError):
    """Raised when metrics cannot be computed from the supplied data."""
