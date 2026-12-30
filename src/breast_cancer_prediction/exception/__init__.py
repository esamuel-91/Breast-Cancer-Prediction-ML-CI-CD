"""Custom exception type with file/line context."""

import sys
import traceback
from types import TracebackType


class BreastCancerException(Exception):
    """Exception carrying the original error plus source location."""

    def __init__(self, error: Exception, sys_module=sys) -> None:
        super().__init__(str(error))
        self.error = error
        _, _, tb = sys_module.exc_info()
        if tb is not None:
            last: TracebackType = tb
            while last.tb_next is not None:
                last = last.tb_next
            self.file_name = last.tb_frame.f_code.co_filename
            self.line_number = last.tb_lineno
        else:
            self.file_name = "unknown"
            self.line_number = 0
        self.traceback_text = traceback.format_exc()

    def __str__(self) -> str:
        return (
            f"Error in [{self.file_name}] line [{self.line_number}]: {self.error}"
        )


# Backwards-compatible alias
CustomException = BreastCancerException
