class ServiceUnavailable(Exception):
    """An outside service (maps, weather, ...) failed and there is no safe fallback.
    The API turns this into HTTP 503 with a readable message."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message
