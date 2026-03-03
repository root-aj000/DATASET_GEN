#!/usr/bin/env python3
# tests/run_tests.py
"""
Test runner script for DATASET_GEN project.
Run all tests with various options and reporting.

Usage:
    python -m pytest tests/                  # Run all tests
    python -m pytest tests/ -v               # Run with verbose output
    python -m pytest tests/ -x               # Stop on first failure
    python -m pytest tests/ --cov=.          # With coverage
    python tests/run_tests.py                # This script
    python tests/run_tests.py --quick        # Quick run (skip slow tests)
    python tests/run_tests.py --core-only    # Only core module tests
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path


def get_project_root():
    """Get the project root directory."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def run_pytest(args=None):
    """Run pytest with given arguments."""
    cmd = [sys.executable, '-m', 'pytest']
    
    if args:
        cmd.extend(args)
    
    cmd.append('tests/')
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=get_project_root())
    return result.returncode


def run_quick_tests():
    """Run only quick tests (skip slow integration tests)."""
    cmd = [
        sys.executable, '-m', 'pytest',
        'tests/',
        '-v',
        '--ignore=tests/test_integration.py',
        '-m', 'not slow',
    ]
    print(f"Running quick tests...")
    result = subprocess.run(cmd, cwd=get_project_root())
    return result.returncode


def run_core_tests():
    """Run only core module tests."""
    cmd = [
        sys.executable, '-m', 'pytest',
        'tests/test_client.py',
        'tests/test_parser.py',
        'tests/test_skeleton.py',
        'tests/test_validator.py',
        '-v',
    ]
    print(f"Running core tests...")
    result = subprocess.run(cmd, cwd=get_project_root())
    return result.returncode


def run_with_coverage():
    """Run tests with coverage report."""
    cmd = [
        sys.executable, '-m', 'pytest',
        'tests/',
        '--cov=.',
        '--cov-report=html',
        '--cov-report=term-missing',
        '-v',
    ]
    print(f"Running tests with coverage...")
    result = subprocess.run(cmd, cwd=get_project_root())
    return result.returncode


def run_specific_test(test_file):
    """Run a specific test file."""
    cmd = [
        sys.executable, '-m', 'pytest',
        f'tests/{test_file}',
        '-v',
    ]
    print(f"Running {test_file}...")
    result = subprocess.run(cmd, cwd=get_project_root())
    return result.returncode


def show_help():
    """Show help message."""
    print(__doc__)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Run tests for DATASET_GEN project'
    )
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Run only quick tests (skip slow integration tests)'
    )
    parser.add_argument(
        '--core-only',
        action='store_true',
        help='Run only core module tests'
    )
    parser.add_argument(
        '--coverage',
        action='store_true',
        help='Run tests with coverage report'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Verbose output'
    )
    parser.add_argument(
        '--stop-on-first', '-x',
        action='store_true',
        help='Stop on first failure'
    )
    parser.add_argument(
        'test_file',
        nargs='?',
        help='Specific test file to run (e.g., test_skeleton.py)'
    )
    
    args = parser.parse_args()
    
    # Change to project root
    os.chdir(get_project_root())
    
    # Determine which tests to run
    if args.quick:
        return run_quick_tests()
    elif args.core_only:
        return run_core_tests()
    elif args.coverage:
        return run_with_coverage()
    elif args.test_file:
        return run_specific_test(args.test_file)
    else:
        # Default: run all tests
        pytest_args = []
        if args.verbose:
            pytest_args.append('-v')
        if args.stop_on_first:
            pytest_args.append('-x')
        return run_pytest(pytest_args)


if __name__ == '__main__':
    sys.exit(main())
