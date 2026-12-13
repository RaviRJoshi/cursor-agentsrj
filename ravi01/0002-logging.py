"""A compact tour of Python's `logging` module."""
import logging
import logging.handlers
import sys


# --- 1. A custom Filter: attach extra context / drop records -----------------
class RequestIdFilter(logging.Filter):
    """Adds a `request_id` attribute to every record (default '-')."""

    def filter(self, record):
        if not hasattr(record, "request_id"):
            record.request_id = "-"
        return "password" not in record.getMessage()  # drop sensitive messages


def setup_logging():
    # --- 2. Configure the ROOT logger once, at program start -----------------
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # logger level = first gate

    # --- 3. Formatters: control how a record looks ---------------------------
    console_fmt = logging.Formatter("%(levelname)-8s %(name)s: %(message)s")
    file_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | req=%(request_id)s | "
        "%(funcName)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # --- 4. Handlers: where records go (each has its own level + formatter) --
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)  # handler level = second gate
    console.setFormatter(console_fmt)

    file_handler = logging.handlers.RotatingFileHandler(
        "app.log", maxBytes=100_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(file_fmt)
    file_handler.addFilter(RequestIdFilter())  # filters attach to handlers or loggers

    root.addHandler(console)
    root.addHandler(file_handler)

    # Route warnings.warn() through logging, and quiet a noisy library
    logging.captureWarnings(True)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


# --- 5. Per-module loggers: named after the module, form a dotted hierarchy ---
log = logging.getLogger("myapp")             # parent
db_log = logging.getLogger("myapp.database")  # child: propagates to parent/root


def divide(a, b):
    log.debug("divide(%s, %s) called", a, b)  # lazy %-formatting: only built if emitted
    try:
        return a / b
    except ZeroDivisionError:
        log.exception("Cannot divide %s by %s", a, b)  # ERROR + full traceback
        return None


def main():
    setup_logging()

    # The five standard levels
    log.debug("debug: detailed diagnostic info (file only)")
    log.info("info: normal operation")
    log.warning("warning: something unexpected")
    log.error("error: an operation failed")
    log.critical("critical: the program may not continue")

    # Child logger inherits handlers; its name shows where the message came from
    db_log.info("Connected to database")

    # `extra=` adds custom fields to the record (used by file_fmt above)
    log.info("User logged in", extra={"request_id": "abc-123"})

    # LoggerAdapter: stamp the same context on every call
    adapter = logging.LoggerAdapter(log, {"request_id": "req-42"})
    adapter.info("Handled via adapter")

    # Exceptions with tracebacks
    divide(10, 2)
    divide(1, 0)

    # Filter in action: this record is dropped from the file
    log.info("password=hunter2")

    # Warnings captured by logging
    import warnings
    warnings.warn("this API is deprecated")

    # Check before doing expensive work
    if log.isEnabledFor(logging.DEBUG):
        log.debug("expensive dump: %s", {i: i * i for i in range(5)})

    logging.shutdown()  # flush & close handlers (also happens automatically at exit)


if __name__ == "__main__":
    main()