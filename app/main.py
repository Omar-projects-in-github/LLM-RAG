from app.core.config import Settings
from app.core.logging import configure_logging, get_logger
from app.database.schema import initialize_database


def main(settings: Settings | None = None) -> None:
    active_settings = settings if settings is not None else Settings()

    configure_logging()
    initialize_database(active_settings)

    get_logger(__name__).info("Application startup complete.")


if __name__ == "__main__":
    main()