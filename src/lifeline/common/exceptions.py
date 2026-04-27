"""Domain-specific exceptions."""


class LeakageError(ValueError):
    """Raised when temporal or label leakage is detected."""


class ArtifactNotFound(FileNotFoundError):
    """Raised when a versioned artifact is missing."""


class CohortTooSmall(RuntimeError):
    """Raised when cohort size falls below a safe threshold."""


class LabelReliabilityError(ValueError):
    """Raised when label confidence is below the required threshold."""
