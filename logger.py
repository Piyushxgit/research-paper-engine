import logging
from config import LOG_LEVEL, LOG_FORMAT

def get_logger(name):
    """
    Returns a centrally configured logger instance to ensure 
    standardized logging formats and levels across the project.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(LOG_LEVEL)
        ch = logging.StreamHandler()
        ch.setLevel(LOG_LEVEL)
        formatter = logging.Formatter(LOG_FORMAT)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger
