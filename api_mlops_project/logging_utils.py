import datetime


def log_failure(e: Exception) -> None:
    LOG_DUMP_PATH = 'logs/failure.log'

    with open(LOG_DUMP_PATH, 'a') as fLog:
        fLog.write(f'{datetime.datetime.now()} - Failure: {str(e)}\n')
