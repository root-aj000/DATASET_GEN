"""
pipeline/threading.py - Thread pool executor for parallel batch processing.

This module provides thread-safe batch processing with:
- Isolated agent instances per thread
- Explicit batch indexing to prevent data mixing
- Exception handling and retry logic
- Graceful shutdown support
- Shared deduplication across threads
- Rate limiting for API protection
- Verbose debugging support
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Callable, Set

from agents.task_config import TaskConfig
from agents.base_agent import BaseAgent

# Import verbose utilities
from utils_verbose import debug, debug_input, debug_output, DebugTimer, is_verbose


@dataclass(frozen=True)
class Batch:
    """
    Immutable batch container.
    
    frozen=True ensures immutability - critical for thread safety.
    Each thread receives a copy of data, not a reference.
    """
    batch_idx: int
    start_idx: int
    end_idx: int
    rows: List[Dict]


@dataclass
class BatchResult:
    """Result of processing a single batch."""
    batch_idx: int
    rows: List[Dict]
    error: Optional[Exception] = None
    retry_count: int = 0


class SharedDeduplicationSet:
    """
    Thread-safe set for tracking used values across all agents.
    Ensures deduplication works correctly in parallel execution.
    """
    
    def __init__(self):
        self._used: Set[str] = set()
        self._lock = threading.Lock()
    
    def try_add(self, value: str) -> bool:
        """
        Try to add value. Returns True if new, False if duplicate.
        
        Args:
            value: Value to add to the set
            
        Returns:
            True if value was added (not a duplicate), False otherwise
        """
        # Empty string guard
        if not value:
            return False
        
        with self._lock:
            if value in self._used:
                return False
            self._used.add(value)
            return True
    
    def contains(self, value: str) -> bool:
        """Check if value exists in the set."""
        with self._lock:
            return value in self._used
    
    def size(self) -> int:
        """Return number of tracked values."""
        with self._lock:
            return len(self._used)


class RateLimiter:
    """
    Token bucket rate limiter for API calls.
    Prevents exceeding API rate limits when running concurrent requests.
    
    Fixed: Releases lock BEFORE sleeping to avoid blocking other threads.
    """

    def __init__(self, max_calls: int, time_window: float):
        """
        Args:
            max_calls: Maximum calls allowed in time window
            time_window: Time window in seconds (e.g., 60 for per-minute)
        """
        self.max_calls = max_calls
        self.time_window = time_window
        self.calls: List[float] = []
        self.lock = threading.Lock()

    def wait_if_needed(self):
        """Block if rate limit would be exceeded.
        
        Key fix: We release the lock BEFORE sleeping, so other threads
        can proceed with their rate limit checks while waiting.
        """
        while True:
            got_slot = False
            
            with self.lock:
                now = time.time()
                # Remove old calls outside window
                self.calls = [t for t in self.calls if now - t < self.time_window]

                if len(self.calls) >= self.max_calls:
                    # Calculate sleep time WHILE holding lock
                    sleep_time = self.time_window - (now - self.calls[0]) + 0.1
                    # Don't sleep here - release lock first!
                else:
                    # We have a slot, register our call immediately (while still holding lock)
                    self.calls.append(now)
                    got_slot = True
            
            # Sleep OUTSIDE the lock - this is the key fix!
            if not got_slot:
                time.sleep(sleep_time)
            else:
                break


class ResultCollector:
    """
    Thread-safe collector for batch results.
    
    Uses explicit batch indexing to ensure correct ordering.
    """
    
    def __init__(self):
        self._results: Dict[int, BatchResult] = {}
        self._lock = threading.Lock()
        self._errors: List[Tuple[int, Exception]] = []
    
    def add_result(self, result: BatchResult):
        """
        Add a completed batch result.
        
        If result has no error, it replaces any existing result for that batch.
        If result has an error, it's tracked but doesn't replace success.
        """
        with self._lock:
            if result.batch_idx in self._results:
                # Update if retry succeeded (don't overwrite success with failure)
                if result.error is None:
                    self._results[result.batch_idx] = result
            else:
                self._results[result.batch_idx] = result
            
            # Track errors
            if result.error is not None:
                self._errors.append((result.batch_idx, result.error))
    
    def add_error(self, batch_idx: int, error: Exception):
        """Record an error for a specific batch."""
        with self._lock:
            self._errors.append((batch_idx, error))
    
    def get_result(self, batch_idx: int) -> Optional[BatchResult]:
        """Get specific batch result."""
        with self._lock:
            return self._results.get(batch_idx)
    
    def get_ordered_results(self) -> List[BatchResult]:
        """Get all results sorted by batch index."""
        with self._lock:
            if not self._results:
                return []
            sorted_items = sorted(self._results.items(), key=lambda x: x[0])
            return [item[1] for item in sorted_items]
    
    def get_merged_rows(self) -> List[Dict]:
        """Get all rows merged in correct order."""
        merged = []
        for result in self.get_ordered_results():
            if result.error is None:
                merged.extend(result.rows)
        return merged
    
    def get_failed_batch_indices(self) -> List[int]:
        """Get indices of failed batches."""
        with self._lock:
            return [
                batch_idx for batch_idx, result in self._results.items()
                if result.error is not None
            ]
    
    def has_errors(self) -> bool:
        return len(self._errors) > 0
    
    def get_errors(self) -> List[Tuple[int, Exception]]:
        with self._lock:
            return self._errors.copy()
    
    def get_success_count(self) -> int:
        """Count successful batches."""
        with self._lock:
            return sum(1 for r in self._results.values() if r.error is None)


class ThreadPoolBatchProcessor:
    """
    Thread pool executor for parallel batch processing.
    
    Key design principles:
    1. No shared mutable state between threads
    2. Each batch processed by isolated agent instance
    3. Results tracked by explicit batch index
    4. Graceful error handling with retries
    5. Optional shared deduplication across threads
    6. Optional rate limiting for API protection
    """
    
    def __init__(
        self,
        task: TaskConfig,
        max_workers: int = 8,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        verbose: bool = False,
        shared_dedup: Optional[SharedDeduplicationSet] = None,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        """
        Initialize thread pool processor.
        
        Args:
            task: Task configuration
            max_workers: Maximum concurrent threads
            max_retries: Maximum retry attempts per batch
            retry_delay: Base delay between retries (exponential backoff)
            verbose: Enable verbose logging
            shared_dedup: Shared deduplication set for parallel dedup
            rate_limiter: Rate limiter for API calls
        """
        self.task = task
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.verbose = verbose
        self.shared_dedup = shared_dedup
        self.rate_limiter = rate_limiter
        self._cancel_event = threading.Event()
        self._progress_callback: Optional[Callable] = None
    
    def cancel(self):
        """Request cancellation of all pending work."""
        self._cancel_event.set()
    
    def process_all(
        self,
        all_rows: List[Dict],
        batch_size: int,
        progress_callback: Optional[Callable[[int, List[Dict]], None]] = None,
        start_batch: int = 0,
    ) -> List[Dict]:
        """
        Process all batches in parallel.

        Args:
            all_rows: All input rows
            batch_size: Rows per batch
            progress_callback: Optional callback(batch_idx, result)
            start_batch: Skip batches before this index (for resume)

        Returns:
            All processed rows in correct order
        """
        # Verbose debug: starting batch processing
        if self.verbose or is_verbose():
            debug(f"process_all: starting with {len(all_rows)} rows, batch_size={batch_size}, start_batch={start_batch}")
            debug(f"process_all: max_workers={self.max_workers}, max_retries={self.max_retries}")

        self._progress_callback = progress_callback

        # Create immutable batches
        all_batches = self._create_batches(all_rows, batch_size)
        
        if self.verbose or is_verbose():
            debug(f"process_all: created {len(all_batches)} batches")

        # Skip already-completed batches
        batches_to_process = all_batches[start_batch:] if start_batch > 0 else all_batches

        # Initialize result collector with already-completed batches
        collector = ResultCollector()

        # Add already-completed batches to collector (no-op, just for tracking)
        for i in range(start_batch):
            if i < len(all_batches):
                # Mark as completed with original data (will be overwritten if re-processed)
                batch = all_batches[i]
                collector.add_result(BatchResult(
                    batch_idx=i,
                    rows=all_rows[batch.start_idx:batch.end_idx],
                    error=None,
                    retry_count=0,
                ))

        if self.verbose or is_verbose():
            debug(f"process_all: processing {len(batches_to_process)} batches ({start_batch} already completed)")

        # Process remaining batches in thread pool
        with DebugTimer("batch_processing", verbose=self.verbose):
            self._process_batches(batches_to_process, collector)

        # Report remaining failures and check if too many failed
        errors = []
        if collector.has_errors():
            errors = collector.get_errors()
            self._report_errors(errors)
    
        # Fail if more than 50% of batches failed
        if len(errors) > len(all_batches) * 0.5:
            raise Exception(f"{len(errors)} batches failed after {self.max_retries} retries")

        # Get merged rows in correct order
        result = collector.get_merged_rows()
        
        if self.verbose or is_verbose():
            debug(f"process_all: completed, returning {len(result)} rows")
        
        return result
    
    def _create_batches(self, all_rows: List[Dict], batch_size: int) -> List[Batch]:
        """Create immutable batches with explicit indices."""
        batches = []
        total = len(all_rows)
        n_batches = -(-total // batch_size)  
        
        for i in range(n_batches):
            start = i * batch_size
            end = min(start + batch_size, total)
            batch = Batch(
                batch_idx=i,
                start_idx=start,
                end_idx=end,
                rows=all_rows[start:end],  
            )
            batches.append(batch)
        
        return batches
    
    def _process_batches(self, batches: List[Batch], collector: ResultCollector):
        """Process a list of batches in parallel."""
        
        v = self.verbose or is_verbose()

        total_batches = len(batches)
        completed = 0
        total_rows = sum(batch.end_idx - batch.start_idx for batch in batches)
        processed_rows = 0

        if v:
            debug(f"_process_batches: starting with {total_batches} batches, {total_rows} total rows")

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Check cancellation before submitting
            if self._cancel_event.is_set():
                if v:
                    debug("_process_batches: cancellation requested, exiting early")
                return

            # Submit all batches to thread pool
            future_to_batch = {}
            for batch in batches:
                future = executor.submit(self._process_single_batch, batch)
                future_to_batch[future] = batch
                if v:
                    debug(f"_process_batches: submitted batch {batch.batch_idx} to thread pool")

            for future in as_completed(future_to_batch):
                # Check cancellation during iteration
                if self._cancel_event.is_set():
                    # Cancel remaining futures
                    for f in future_to_batch:
                        f.cancel()
                    if v:
                        debug("_process_batches: cancellation requested, cancelling remaining futures")
                    break

                batch = future_to_batch[future]
                try:
                    # Add timeout to prevent hanging (5 minutes per batch)
                    result = future.result(timeout=300)
                    collector.add_result(result)
                    completed += 1
                    processed_rows += batch.end_idx - batch.start_idx

                    if result.error is None:
                        if v:
                            debug(f"_process_batches: batch {result.batch_idx} completed successfully with {len(result.rows)} rows")
                        if self._progress_callback:
                            self._progress_callback(result.batch_idx, result.rows)
                    else:
                        if v:
                            debug(f"_process_batches: batch {batch.batch_idx} FAILED: {result.error}")

                    # Display progress bar - only update from main thread
                    pct = (processed_rows / total_rows) * 100
                    bar_width = 40
                    filled_width = int(bar_width * processed_rows / total_rows)
                    bar = "█" * filled_width + "░" * (bar_width - filled_width)
                    # Use flush=True and \r to overwrite the same line
                    print(f"\r [{bar}] {pct:5.1f}% | Batch {completed}/{total_batches}", end="", flush=True)

                except TimeoutError:
                    collector.add_error(batch.batch_idx, Exception("Timeout after 300s"))
                    if v:
                        debug(f"_process_batches: batch {batch.batch_idx} timed out after 300s")
                except Exception as e:
                    collector.add_error(batch.batch_idx, e)
                    if v:
                        debug(f"_process_batches: batch {batch.batch_idx} exception: {e}")

        if v:
            debug(f"_process_batches: completed {completed}/{total_batches} batches")

        print() # Newline after progress
    
    def _process_single_batch(self, batch: Batch) -> BatchResult:
        """
        Process a single batch with retries.

        This method runs in a worker thread.
        Each call creates a new agent instance (isolation).
        """
        thread_id = threading.get_ident()
        v = self.verbose or is_verbose()

        if v:
            debug(f"_process_single_batch: starting batch {batch.batch_idx} (rows {batch.start_idx}-{batch.end_idx})")

        # Check cancellation at start
        if self._cancel_event.is_set():
            if v:
                debug(f"_process_single_batch: batch {batch.batch_idx} cancelled before processing")
            return BatchResult(
                batch_idx=batch.batch_idx,
                rows=batch.rows, # Return original (unfilled)
                error=Exception("Cancelled"),
                retry_count=0,
            )

        last_error = None

        for attempt in range(self.max_retries):
            # Check cancellation before each retry
            if self._cancel_event.is_set():
                if v:
                    debug(f"_process_single_batch: batch {batch.batch_idx} cancelled before attempt {attempt}")
                return BatchResult(
                    batch_idx=batch.batch_idx,
                    rows=batch.rows,
                    error=Exception("Cancelled"),
                    retry_count=attempt,
                )

            try:
                # Apply rate limit before API call
                if self.rate_limiter:
                    if v:
                        debug(f"_process_single_batch: batch {batch.batch_idx} waiting for rate limiter (attempt {attempt + 1})")
                    self.rate_limiter.wait_if_needed()

                if v:
                    debug(f"_process_single_batch: batch {batch.batch_idx} creating agent for attempt {attempt + 1}")

                # Create NEW agent for THIS batch (isolation)
                # Verbose is handled inside BaseAgent via global VERBOSE from main.py
                agent = BaseAgent(self.task, verbose=False)

                # Inject shared dedup if available
                if self.shared_dedup:
                    agent.set_shared_dedup(self.shared_dedup)
                
                # Generate results for this batch
                result_rows = agent.generate(
                    rows=batch.rows,
                    batch_label=f"batch{batch.batch_idx:03d}",
                )
                
                # Always log batch completion (but without thread info to keep output clean)
                if self.verbose:
                    debug(f"Completed batch {batch.batch_idx}")
                
                # Success - return immediately
                return BatchResult(
                    batch_idx=batch.batch_idx,
                    rows=result_rows,
                    error=None,
                    retry_count=attempt,
                )
                
            except Exception as e:
                last_error = e
                if self.verbose:
                    import traceback
                    debug(f"ERROR in batch {batch.batch_idx}: {e}\n{traceback.format_exc()}")  # ← ADD format_exc()
                if attempt < self.max_retries - 1:
                    wait_time = self.retry_delay * (2 ** attempt)
                    time.sleep(wait_time)
                    
        # All retries exhausted - return original batch rows to preserve skeleton data
        return BatchResult(
            batch_idx=batch.batch_idx,
            rows=batch.rows,
            error=last_error,
            retry_count=self.max_retries,
        )
    
    def _report_errors(self, errors: List[Tuple[int, Exception]]):
        """Report batch processing errors."""
        for batch_idx, error in errors:
            print(f"ERROR in batch {batch_idx}: {error}")
