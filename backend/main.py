"""CLI entrypoint to run the Lumen Finance voice agent server."""

import uvicorn
from backend.config import settings


def main() -> None:
    uvicorn.run(
        "backend.app:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
