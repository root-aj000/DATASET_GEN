"""
pipeline/thread_safe_progress.py - Thread-safe progress manager.

Wraps ProgressManager to provide thread-safe async writes.
Uses a dedicated writer thread to serialize all file writes.
"""

import queue
import threading
import time
from typing import Optional

import pandas as pd

from pipeline.progress import ProgressManager


class ThreadSafeProgressManager:
    """
    Thread-safe wrapper around ProgressManager.
    
    Uses a dedicated writer thread to serialize all file writes.
    Prevents corruption from concurrent writes.
    """
    
    def __init__(self, progress_mgr: ProgressManager, task_name: str):
        """
        Initialize thread-safe progress manager.
        
        Args:
            progress_mgr: Underlying ProgressManager
            task_name: Name of the task
        """
        self._progress_mgr = progress_mgr
        self._task_name = task_name
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        
        # Start dedicated writer thread
        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            daemon=True,
            name=f"ProgressWriter-{task_name}",
        )
        self._writer_thread.start()
    
    def save_async(
        self,
        df: Optional[pd.DataFrame],
        completed_batches: int,
        total_batches: int,
        primary_column: str,
        min_length: int,
    ):
        """
        Queue a progress save operation (non-blocking).
        
        Thread-safe: can be called from multiple threads concurrently.
        
        Args:
            df: DataFrame to save (partial results)
            completed_batches: Number of completed batches
            total_batches: Total batches
            primary_column: Primary column name
            min_length: Minimum length for validation
        """
        data = {
            'df': df,
            'completed_batches': completed_batches,
            'total_batches': total_batches,
            'primary_column': primary_column,
            'min_length': min_length,
        }
        self._queue.put(data)
    
    def _writer_loop(self):
        """
        Dedicated writer thread - processes queue sequentially.
        
        This is the ONLY thread that writes to progress files.
        """
        while not self._stop_event.is_set():
            try:
                # Non-blocking get with timeout
                data = self._queue.get(timeout=1.0)
                self._do_save(data)
                self._queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                # Log error but continue processing
                print(f"Progress write error: {e}")
        
        # Drain remaining items on shutdown
        while True:
            try:
                data = self._queue.get_nowait()
                self._do_save(data)
                self._queue.task_done()
            except queue.Empty:
                break
    
    def _do_save(self, data: dict):
        """
        Perform the actual save (serialized).
        
        Called only from writer thread.
        """
        with self._lock:
            df = data.pop('df')
            if df is not None:
                self._progress_mgr.save(
                    df=df,
                    completed_batches=data['completed_batches'],
                    total_batches=data['total_batches'],
                    primary_column=data['primary_column'],
                    min_length=data['min_length'],
                )
    
    def shutdown(self, timeout: float = 5.0):
        """
        Shutdown the writer thread.
        
        Args:
            timeout: Maximum time to wait for queue to drain
        """
        self._stop_event.set()
        self._writer_thread.join(timeout=timeout)
    
    def wait_for_queue(self, timeout: Optional[float] = None):
        """
        Wait for all queued writes to complete.
        
        Args:
            timeout: Maximum time to wait
        """
        if timeout is None:
            self._queue.join()
        else:
            # Poll until queue is empty or timeout
            start = time.time()
            while not self._queue.empty() and (time.time() - start) < timeout:
                time.sleep(0.1)
