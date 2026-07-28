    
import os
import contextlib
from typing import Callable, Any
from datetime import datetime

TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
def add_day_info_to_timestamp(timestamp, df: str = TIMESTAMP_FORMAT) -> str:
    try:
        dt = timestamp if isinstance(timestamp, datetime) else datetime.strptime(timestamp, df)
        weekday = dt.strftime("%A")
        return f"{timestamp} ({weekday})"
    except Exception as e:
        print(e)
        return timestamp
    
def silent_call(fn: Callable[..., Any], *args, **kwargs) -> Any:
    with open(os.devnull, "w") as fnull:
        with contextlib.redirect_stdout(fnull), contextlib.redirect_stderr(fnull):
            return fn(*args, **kwargs)