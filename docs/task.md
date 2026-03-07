

```
## MISSION: Full Codebase Task/Functionality Extraction

I have a Python codebase with 45+ files distributed across multiple folders. I need you to extract EVERY distinct task and functionality, gather ALL its related code from ALL files, and write each to its own .md file.

### STRICT RULES — DO NOT BREAK THESE:

1. SEQUENTIAL ONLY — Process ONE task at a time. Read its code → Write its .md file → Confirm done → Move to next. NEVER queue multiple tasks. NEVER hold multiple tasks in memory to write later.

2. EVERY function is a task — Even if a function just creates a progress bar, it gets listed. Even a 3-line utility helper. Nothing is too small to skip.

3. Cross-file gathering — For each task, find EVERY piece of code from EVERY file that is involved. If task "parse_batch" calls "_p1_direct" which uses "_fix_colons", ALL THREE go in the same .md file with their exact file paths and line numbers.

4. No summarizing — Copy the ACTUAL code. Not descriptions of what code does. The real code with real line references. I want to read the code in the .md file, not your interpretation.

5. No skipping files — You must open and read EVERY .py file in the project. Not just the ones that look important. Check every folder, every subfolder. Exclude only __pycache__, .pyc files, and any tests/ directory.

6. No batching writes — Do NOT collect information about 5 tasks and write them all at once. Process task 1, write task 1 file, confirm, then move to task 2.

---

### PHASE 1: INVENTORY

This is the first thing you do. Do NOT skip to Phase 2.

Step A: Scan EVERY .py file in the entire project directory and all subdirectories.

Step B: For each file, list every class, method, function, and global variable in this exact format:

```
FILE: path/to/file.py
  CLASSES:
    - ClassName
      - __init__(self, args) — one-line description
      - method_name(self, args) — one-line description
      - other_method(self, args) — one-line description
  FUNCTIONS:
    - standalone_function(args) — one-line description
    - another_function(args) — one-line description
  GLOBALS:
    - variable_name = value — what it is
  INTERNAL IMPORTS:
    - from core.parser import JSONParser
    - from pipeline.display import display

```
```

Step C: After scanning ALL files with zero exceptions, compile a MASTER TASK LIST. Each distinct functionality gets its own numbered entry:

```
TASK_001: [short_name] — one-line description
  Files: path/file1.py, path/file2.py
  Entry: ClassName.method_name() or function_name()

TASK_002: [short_name] — one-line description
  Files: path/file1.py, path/file3.py
  Entry: ClassName.method_name() or function_name()

TASK_003: [short_name] — one-line description
  Files: path/file2.py
  Entry: function_name()
```

Rules for task list creation:
- One function or one cohesive operation = one task
- If a function does ONE thing, it is ONE task
- If a function orchestrates multiple sub-functions, the orchestrator is one task and each sub-function is also its own task
- If unsure whether to split or merge two things, SPLIT them into separate tasks
- Include utility functions, helper functions, display functions, config loaders, everything
- Number them sequentially TASK_001, TASK_002, TASK_003, etc. with no gaps

Step D: Write the complete inventory to: docs/00_MASTER_INVENTORY.md

Step E: STOP. Tell me:
"Found X tasks across Y files. Inventory written to docs/00_MASTER_INVENTORY.md. Here is the task list: [list all task numbers and names]. Ready to process TASK_001: [name]. Say 'go' to continue."

Do NOT proceed to Phase 2 until I say "go".

---

### PHASE 2: ONE-BY-ONE EXTRACTION

Process each task from the master list one at a time.

For each task, create a file: docs/tasks/TASK_XXX_short_name.md

Each file MUST follow this EXACT template with no sections removed:

```
# TASK_XXX: Task Name

## What It Does
(2-3 sentences maximum. What does this functionality do.)

## Entry Point
- File: path/to/file.py
- Function/Method: ClassName.method_name() or function_name()
- Line number: XX (approximate is fine)

## All Code Involved

### Source: path/to/file1.py (lines XX-YY)

(paste the EXACT code here, complete function/method, no truncation)

### Source: path/to/file2.py (lines XX-YY)

(paste any code from other files that this task directly uses or calls)

### Source: path/to/file3.py (lines XX-YY)

(continue for every file that has code related to this task)

## Internal Dependencies (other tasks this calls)
- Calls TASK_XXX: function_name() — why
- Calls TASK_YYY: other_function() — why

## Called By (other tasks that call this)
- Called by TASK_ZZZ: parent_function() — context

## External Dependencies
- Libraries used: rich, json, re, pandas, os, etc.

## Data Flow
- Input: what this receives (exact types: str, Dict, List[Dict], DataFrame, etc.)
- Output: what this returns (exact types and structure)
- Side effects: files created, globals modified, prints to console, exceptions raised

## Suspicious Points
- List anything that looks like it could break, have edge cases, or hide bugs
- If nothing looks suspicious, write "None identified"
```

PROCESS FOR EACH TASK:
1. Read the relevant code from the actual files (re-open files, do not rely on memory from Phase 1)
2. Gather ALL related code across ALL files
3. Write the .md file following the template exactly
4. After writing, say: "DONE: TASK_XXX [name] written to docs/tasks/TASK_XXX_name.md. Next is TASK_XXX+1: [name]. Say 'go' to continue."
5. Wait for my "go" before starting the next task
6. Do NOT process the next task until I confirm

If a utility function is used by MULTIPLE tasks:
- It gets its OWN task entry (e.g., TASK_015_fix_colons.md)
- It ALSO appears in every task that uses it (code duplicated in those .md files)
- This duplication is intentional. I want each task file to be self-contained.
---

### PHASE 3: CROSS-REFERENCE MAP

Only after ALL tasks from Phase 2 are complete, create: docs/99_CROSS_REFERENCE.md

This file contains:

1. DEPENDENCY GRAPH
For each task, show what it calls and what calls it:
```
TASK_001 → calls → TASK_005, TASK_012
TASK_001 ← called by ← TASK_030
TASK_002 → calls → TASK_003, TASK_004, TASK_005
...
```

2. FILE COVERAGE MAP
For each .py file, list which tasks touch it:
```
core/parser.py → TASK_002, TASK_003, TASK_007, TASK_008
pipeline/display.py → TASK_010, TASK_011, TASK_012, TASK_013
...
```

3. DEAD CODE
Any function, method, or class that is NOT referenced by ANY task. These are functions that exist but nothing calls them.

4. CIRCULAR DEPENDENCIES
Any chain where A calls B calls C calls A.

5. SINGLE POINTS OF FAILURE
Any function that is called by 5 or more other tasks. If this function breaks, many things break.

6. ORPHAN FILES
Any .py file that is not imported by any other file.

---

### AFTER PHASE 3: MICRO-BUG SCAN

Go through each TASK_XXX.md file one by one. For each task, check these specific patterns:

1. Off-by-one errors: range(), slice [s:e], index, batch count wrong by 1
2. None propagation: can None enter and crash something 3 functions deep
3. Type mismatch: int becoming str after CSV save/load, float vs int confusion
4. Silent data loss: try/except that catches errors but loses data silently
5. Empty return: function returns empty list or empty dict instead of raising error, caller assumes non-empty
6. String injection: f-string or .format() with user/LLM data containing curly braces, quotes, Rich markup like [bold]
7. Regex bugs: patterns that match too much, too little, or catastrophically backtrack
8. Shared mutable state: global variables, class attributes modified by multiple functions
9. File handling: files opened but not closed, no error handling for missing files
10. Encoding: unicode handling, special characters lost or corrupted

For each bug found, write:
```
BUG_001:
  Task: TASK_XXX
  File: path/to/file.py
  Line: approximate line number
  Code: the exact problematic code snippet
  Bug: what is wrong
  Impact: what breaks when this triggers
  Severity: CRITICAL / MEDIUM / LOW
  Fix: exact code change needed
```

Write findings to: docs/BUGS_FOUND.md
Process ONE task's bugs at a time. Write findings after checking each task before moving to next.

---

## START NOW WITH PHASE 1 STEP A: Scan every .py file in the project.
