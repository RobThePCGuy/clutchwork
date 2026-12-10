
import os as _os

# the matrices here are small and solved thousands of times: many math threads only get in each other's way
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
