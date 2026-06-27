import os
import logging


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

#logging
LOG_DIR = os.path.join(BASE_DIR,'logs')

LOG_FILE = os.path.join(LOG_DIR,'app.log')


def setup_logger():
    #Create logs folder if not exists
    os.makedirs(LOG_DIR,exist_ok=True)

    logger = logging.getLogger("Sentiment Analysis")
    logger.setLevel(logging.INFO)

    #Prevent Duplicate Logs
    if logger.handlers:
        return logger
    
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
            )
    
    #file handler
    file_handler = logging.FileHandler(LOG_FILE)
    file_handler.setFormatter(formatter)

    #console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
logger = setup_logger()