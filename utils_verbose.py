# utils_verbose.py
"""
Centralized verbose debugging utility.
Provides consistent debug logging across all project modules.
"""

import os
import sys
import time
import threading
from datetime import datetime
from functools import wraps
from typing import Optional, Any, Callable

# Global verbose state
_verbose_enabled = False
_verbose_lock = threading.Lock()


def set_verbose(enabled: bool = True) -> None:
    """Set verbose mode globally."""
    global _verbose_enabled
    with _verbose_lock:
        _verbose_enabled = enabled


def is_verbose() -> bool:
    """
    Check if verbose mode is enabled.
    Checks environment variable VERBOSE first, then global state.
    """
    # Check environment variable first (can be set externally)
    env_verbose = os.environ.get('VERBOSE', '').lower()
    if env_verbose in ('1', 'true', 'yes'):
        return True
    with _verbose_lock:
        return _verbose_enabled


def enable_verbose() -> None:
    """Enable verbose mode."""
    set_verbose(True)


def disable_verbose() -> None:
    """Disable verbose mode."""
    set_verbose(False)


def get_timestamp() -> str:
    """Get current timestamp for debug output."""
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def get_thread_id() -> str:
    """Get short thread ID for debug output."""
    return str(threading.current_thread().ident)[-4:]


def getCallerInfo(depth: int = 2) -> tuple:
    """
    Get caller information (filename, line number, function name).
    
    Args:
        depth: Stack depth to look up (2 = direct caller, 3 = caller's caller)
    
    Returns:
        Tuple of (filename, line_number, function_name)
    """
    try:
        frame = sys._getframe(depth)
        filename = frame.f_code.co_filename
        # Get just the filename without path
        basename = os.path.basename(filename)
        lineno = frame.f_lineno
        funcname = frame.f_code.co_name
        return basename, lineno, funcname
    except (AttributeError, ValueError):
        return "unknown", 0, "unknown"


def debug(msg: str, *, depth: int = 2) -> None:
    """
    Print debug message if verbose is enabled.
    
    Args:
        msg: Debug message to print
        depth: Stack depth for caller info (default 2)
    """
    if not is_verbose():
        return
    
    filename, lineno, funcname = getCallerInfo(depth)
    timestamp = get_timestamp()
    thread_id = get_thread_id()
    
    print(f"[{timestamp}] [{thread_id}] {filename}:{lineno} {funcname}() >>> {msg}", 
          flush=True)


def debug_input(value: Any, name: str = "value", *, depth: int = 2) -> None:
    """Debug print input parameter."""
    if not is_verbose():
        return
    
    filename, lineno, funcname = getCallerInfo(depth)
    timestamp = get_timestamp()
    thread_id = get_thread_id()
    
    # Truncate long values for readability
    value_str = str(value)
    if len(value_str) > 200:
        value_str = value_str[:200] + "..."
    
    print(f"[{timestamp}] [{thread_id}] {filename}:{lineno} {funcname}() >>> INPUT {name}: {value_str}", 
          flush=True)


def debug_output(value: Any, name: str = "value", *, depth: int = 2) -> None:
    """Debug print output result."""
    if not is_verbose():
        return
    
    filename, lineno, funcname = getCallerInfo(depth)
    timestamp = get_timestamp()
    thread_id = get_thread_id()
    
    # Truncate long values for readability
    value_str = str(value)
    if len(value_str) > 200:
        value_str = value_str[:200] + "..."
    
    print(f"[{timestamp}] [{thread_id}] {filename}:{lineno} {funcname}() <<< OUTPUT {name}: {value_str}", 
          flush=True)


def debug_timing(label: str, *, depth: int = 2) -> Callable:
    """
    Decorator to time function execution.
    
    Usage:
        @debug_timing("my_function")
        def my_function():
            pass
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not is_verbose():
                return func(*args, **kwargs)
            
            filename, lineno, funcname = getCallerInfo(depth)
            timestamp = get_timestamp()
            thread_id = get_thread_id()
            
            print(f"[{timestamp}] [{thread_id}] {filename}:{lineno} {funcname}() >>> START {label}", 
                  flush=True)
            
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                elapsed = time.time() - start_time
                print(f"[{timestamp}] [{thread_id}] {filename}:{lineno} {funcname}() <<< END {label} ({elapsed:.3f}s)", 
                      flush=True)
                return result
            except Exception as e:
                elapsed = time.time() - start_time
                print(f"[{timestamp}] [{thread_id}] {filename}:{lineno} {funcname}() !!! ERROR {label} ({elapsed:.3f}s): {e}", 
                      flush=True)
                raise
        
        return wrapper
    return decorator


class DebugTimer:
    """
    Context manager for timing code blocks.
    
    Usage:
        with DebugTimer("my_operation"):
            # code to time
            pass
    """
    
    def __init__(self, label: str, verbose: bool = True):
        self.label = label
        self.verbose = verbose and is_verbose()
        self.start_time = None
    
    def __enter__(self):
        if self.verbose:
            filename, lineno, funcname = getCallerInfo(3)
            timestamp = get_timestamp()
            thread_id = get_thread_id()
            print(f"[{timestamp}] [{thread_id}] {filename}:{lineno} {funcname}() >>> START {self.label}", 
                  flush=True)
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start_time
        if self.verbose:
            filename, lineno, funcname = getCallerInfo(3)
            timestamp = get_timestamp()
            thread_id = get_thread_id()
            if exc_type is None:
                print(f"[{timestamp}] [{thread_id}] {filename}:{lineno} {funcname}() <<< END {self.label} ({elapsed:.3f}s)", 
                      flush=True)
            else:
                print(f"[{timestamp}] [{thread_id}] {filename}:{lineno} {funcname}() !!! ERROR {self.label} ({elapsed:.3f}s): {exc_val}", 
                      flush=True)
        return False


class VerboseContext:
    """
    Context manager for temporarily enabling verbose mode.
    
    Usage:
        with VerboseContext():
            # verbose is enabled here
            pass
        # verbose restored to previous state
    """
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.previous_state = None
    
    def __enter__(self):
        self.previous_state = is_verbose()
        set_verbose(self.enabled)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        set_verbose(self.previous_state)
        return False