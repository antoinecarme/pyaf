#     #####             ####   ######       PyAF
#     ##  ##  ##   ##  ##  ##  ##           Python Automatic Forecasting
#     #####    ## ##   ######  ####   
#     ##        ##     ##  ##  ##           Version 5.x
#     ##       ##      ##  ##  ##           https://github.com/antoinecarme/pyaf
#             ##
# SPDX-FileCopyrightText: Copyright (c) (2017-) Antoine CARME <Antoine.Carme@outlook.com>
# SPDX-License-Identifier: BSD-3-Clause ( https://spdx.org/licenses/BSD-3-Clause.html )


import os, sys

from datetime import datetime

from functools import partial

def createDirIfNeeded(dirname):
    try:
        os.mkdir(dirname);
    except:
        pass


class cMemoize:
    def __init__(self, f):
        self.mFunction = f
        self.mCache = {}
    def __call__(self, *args):
        # tsutil.print_pyaf_detailed_info("MEMOIZING" , self.mFunction , args)
        if not args in self.mCache:
            self.mCache[args] = self.mFunction(*args)
        return self.mCache[args]
    
    def __get__(self, obj, objtype):
        # Support instance methods.
        return partial(self.__call__, obj)
  
class PyAF_Error(Exception):
    """Exception raised for errors in the forecasting process.

    Attributes:
        mReason : explanation of the error
    """

    def __init__(self, reason):
        self.mReason = reason

class Internal_PyAF_Error(PyAF_Error):
    """Exception raised for errors in the forecasting process.

    Attributes:
        mReason : explanation of the error
    """

    def __init__(self, reason):
        self.mReason = reason



def get_pyaf_logger():
    import logging;
    logger = logging.getLogger('pyaf.std');
    if(logger.handlers == []):
        import logging.config
        logging.basicConfig(level=logging.INFO)        
    return logger;

def print_pyaf_detailed_info(*args, **kwargs):
    import logging;
    logger = logging.getLogger('pyaf.detailed');
    logger.setLevel(logging.DEBUG) # LOG EVERYTHING
    logger.log(logging.DEBUG, "DETAIL_MESSAGE" + str(args))

def get_pyaf_timing_logger():
    import logging;
    logger = logging.getLogger('pyaf.timing');
    if(logger.handlers == []):
        import logging.config
        logging.basicConfig(level=logging.INFO)        
    return logger;

def get_pyaf_hierarchical_logger():
    import logging;
    logger = logging.getLogger('pyaf.hierarchical');
    return logger;

def activate_timer_logging():
    import logging;
    logger = logging.getLogger('pyaf.timing');
    logger.setLevel(logging.DEBUG)

class cTimer:
    def __init__(self, iMess = "PYAF_UNKNOWN_OP", iDebug = False):
        self.mMessage = iMess
        self.mStart = datetime.now();
        self.logger = get_pyaf_timing_logger();
        self.logger.debug(("OPERATION_START", self.mMessage))

    def get_elapsed_time(self):
        lDelta = datetime.now() - self.mStart
        lDelta = round(lDelta.total_seconds(), 3)
        return lDelta

    def __del__(self):
        self.mEnd = datetime.now();
        lDelta = self.get_elapsed_time()
        self.logger.debug(("OPERATION_END_ELAPSED" , lDelta, self.mMessage))

def get_module_version_when_available(module_name):
    try:
        import sys # importlib
        # mod = importlib.import_module(module_name)
        mod = sys.modules[module_name]
        return mod.__version__
    except:
        return "NOT_INSTALLED"

        
def getVersions():
        
    import platform
    lVersionDict = {};
    lVersionDict["system_platform"] = platform.platform();
    lVersionDict["system_uname"] = platform.uname();
    lVersionDict["system_processor"] = platform.processor();
    lVersionDict["python_implementation"] = platform.python_implementation();
    lVersionDict["python_version"] = platform.python_version();

    lModules = ["pyaf", "sklearn", "pandas", "numpy" , "scipy" , "matplotlib", "pydot",
                "xgboost", "pip" , "setuptools", "Cython", "lightgbm",
                "torch", "skorch"]
    import sys
    # Limit this list to the already imported/used modules only.
    lModules = [x for x in lModules if x in sys.modules.keys()]

    for module_name in lModules:
        lVersionDict[module_name + "_version"] = get_module_version_when_available(module_name)
    
    # tsutil.print_pyaf_detailed_info([(k, lVersionDict[k]) for k in sorted(lVersionDict)]);
    return lVersionDict;

def create_process_pool(n_cores):
    import multiprocessing as mp
    if(sys.platform != "win32"):
        mp.set_start_method("fork", force=True)
    pool = mp.Pool(n_cores)
    return pool
