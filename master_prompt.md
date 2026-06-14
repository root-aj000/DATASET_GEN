I have a Python tool/utility codebase. I need you to analyze this repository **function by function (`def` by `def`), file by file** and create a comprehensive `.agents/` directory that serves as a **complete blueprint**.

The goal: If I hand this `.agents/` directory to ANY other LLM (Claude, GPT, Gemini, etc.) WITHOUT the source code, it should be able to **recreate the entire codebase with the same functionality** from scratch.

---

## PHASE 1: Deep Analysis (Do this FIRST before writing anything)

Go through EVERY single file. For each file:
- Read the entire file top to bottom
- Find EVERY `def` statement — every single function definition
- Find EVERY `class` statement — every single class definition
- Understand every function, every class, every variable
- Understand how it connects to other files
- Note the EXACT function signatures, parameters, return types
- Note all imports (internal and external)
- Understand the control flow and logic
- Count total number of `def` statements across entire codebase
- Report: "Found X files, Y classes, Z functions (def statements)"

---

## PHASE 2: Create the `.agents/` directory

### FILE 1: `.agents/README.md`

```markdown
# Project Blueprint

## What This Tool Does
(Explain the tool's purpose in detail — what problem it solves, who uses it, how it's used)

## Tech Stack
- Python version:
- Key libraries (with exact versions from requirements.txt/pyproject.toml/setup.py):
- Package manager used:
- Entry point(s):

## How to Install & Run
(Exact commands — install, run, test, build, lint — everything)

## Project Structure
(Full directory tree with purpose of each directory)

## Stats
- Total files:
- Total classes:
- Total functions (def count):
- Total lines of code:
```

---

### FILE 2: `.agents/file-descriptions.md`

For EVERY file in the repo, provide:

```markdown
# Complete File Descriptions

## `path/to/file.py`
**Purpose:** What this file does in the system
**Role in Architecture:** How it fits in the bigger picture
**Dependencies:** What it imports (both internal files and external packages)
**Depended by:** What other files import/use this file
**Total `def` count in this file:** X
**Key Contents:**
- `function_name(param1: type, param2: type) -> return_type` — What this function does, its logic flow, edge cases it handles
- `ClassName` — What this class represents
  - `method_name(params) -> return` — What this method does
- Module-level variables/constants and their purpose

**All `def` statements in this file (exact list):**
1. `def function1(...)`
2. `def function2(...)`
3. `def _private_function(...)`
(List every single one — miss NONE)

**Side Effects:** Any file I/O, network calls, state mutations, prints, logging
**Error Handling:** How errors are handled in this file
```

Do this for EVERY SINGLE FILE. No exceptions. Include:
- All `.py` files
- Config files (pyproject.toml, setup.py, setup.cfg, requirements.txt, etc.)
- CI/CD files
- Dockerfiles
- Scripts
- Test files
- Any other files

---

### FILE 3: `.agents/architecture.md`

```markdown
# Architecture Blueprint

## High-Level Overview
(Describe the overall architecture pattern — CLI tool? Library? API? Pipeline?)

## System Diagram
(Mermaid diagram showing all modules and how they connect)

## Data Flow
(Step by step: when a user runs the tool, what happens?)
1. Entry point receives...
2. It calls...
3. Which processes...
4. Output is...

## Module Responsibilities
(Each module/package and its single responsibility)

## Internal API Contracts
(How modules talk to each other — what functions are called across files, with what parameters)

## External Dependencies Map
(Each external library — WHY it's used, WHAT for, and could it be replaced?)
```

---

### FILE 4: `.agents/functions.md` ⭐⭐⭐ (MOST CRITICAL FILE)

**THIS IS THE HEART OF THE BLUEPRINT.**

**RULE: Every `def` keyword in the entire codebase = one entry here. NO EXCEPTIONS.**

Scan every `.py` file. Every time you see `def `, that function gets a full entry below.

This includes:
- Top-level functions (`def func():`)
- Class methods (`def method(self):`)
- Static methods (`@staticmethod def func():`)
- Class methods (`@classmethod def func(cls):`)
- Properties (`@property def name(self):`)
- Dunder methods (`def __init__(self):`, `def __str__(self):`, `def __repr__(self):`, `def __len__(self):`, etc.)
- Private functions (`def _private():`)
- Double-underscore private (`def __mangled():`)
- Nested functions (`def outer(): def inner():`)
- Decorated functions (any decorator)
- Async functions (`async def func():`)
- Generator functions (`def func(): yield`)
- Lambda assignments if named (`func = lambda x: x`)
- Functions in test files (`def test_something():`)
- Setup/teardown functions (`def setUp(self):`, `def tearDown(self):`)
- Fixture functions (`@pytest.fixture def my_fixture():`)

```markdown
# Complete Function Registry

**Total `def` count across codebase: [EXACT NUMBER]**

---

## File: `path/to/file.py` (X defs in this file)

### DEF 1: `function_name(param1: type, param2: type = default, *args, **kwargs) -> return_type`
- **Line number:** L42
- **Type:** standalone function | method | classmethod | staticmethod | property | dunder | nested | async | generator | fixture | test
- **Decorators:** `@decorator1`, `@decorator2` (what each decorator does)
- **Purpose:** One-line description
- **Detailed Logic (step by step — an LLM should recreate this function from this description alone):**
  1. First, it initializes X with value Y
  2. Then iterates over Z
  3. For each item, checks condition A
  4. If A is true: does B, then C
  5. If A is false: does D
  6. Handles exception E by doing F
  7. Finally returns G
- **Parameters:**
  - `param1` (type): What this is. Valid values. Required/optional. Default: X
  - `param2` (type): What this is. Valid values. Required/optional. Default: Y
- **Returns:** Exactly what it returns. Type. Structure. Under what conditions different values are returned.
- **Raises/Exceptions:**
  - `ExceptionType` — when/why this is raised
- **Internal Calls (functions THIS function calls):**
  - `other_function(args)` from `file.py` — why
  - `self.method(args)` — why
  - `library.function(args)` — why
- **Called By (functions that call THIS function):**
  - `caller_function()` in `other_file.py` — context
- **Variables/State:**
  - Key local variables and what they hold
  - Any instance state changes (`self.x = ...`)
  - Any global/module state changes
- **Example Usage:**
  ```python
  # How this function is actually called in the codebase
  result = function_name("input", param2=42)
  # result → expected_output_description
  ```
- **Edge Cases & Guards:**
  - What happens with None input?
  - What happens with empty string/list/dict?
  - What happens with invalid type?
  - Boundary conditions
- **Side Effects:**
  - File read/write: which files, what format
  - Network calls: what endpoint, what method
  - Print/logging: what messages
  - State mutations outside function scope
- **Recreation Notes:** (anything tricky or non-obvious that an LLM needs to know to rewrite this correctly)

---

### DEF 2: `next_function(...)`
(Same full template as above)

---
```

**REPEAT FOR EVERY SINGLE `def` IN THE ENTIRE CODEBASE.**

**SELF-CHECK:** At the end of this file, add:
```markdown
## Verification Checklist
- Total `def` statements found: [NUMBER]
- Files scanned: [LIST EVERY .py FILE]
- Functions per file:
  - `file1.py`: X defs ✓
  - `file2.py`: Y defs ✓
  - ...
- Any `def` missed: NONE (or list them)
```

---

### FILE 5: `.agents/classes.md`

For every class:

```markdown
# Complete Class Registry

**Total classes across codebase: [EXACT NUMBER]**

## File: `path/to/file.py`

### `ClassName(BaseClass1, BaseClass2)`
- **Line number:** L15
- **Purpose:** What this class represents in the system
- **Design Pattern:** (Singleton? Factory? Strategy? Dataclass? NamedTuple? etc.)
- **Metaclass:** (if any)
- **Decorators:** `@dataclass`, `@total_ordering`, etc.
- **Instance Attributes (set in __init__ or elsewhere):**
  - `self.attr1` (type): Purpose. Set where. Default value. Mutable?
  - `self.attr2` (type): Purpose. Set where. Default value. Mutable?
- **Class Variables:**
  - `CLASS_VAR` (type): Purpose. Value. Where used.
- **All Methods (every `def` inside this class):**
  Listed in order they appear:
  1. `__init__(self, ...)` → see functions.md
  2. `method_name(self, ...)` → see functions.md
  3. `_private_method(self, ...)` → see functions.md
  4. `@staticmethod static_method(...)` → see functions.md
  5. `@property prop_name` → see functions.md
  (reference functions.md for full details, but list ALL of them here)
- **Usage Pattern:**
  ```python
  # How this class is instantiated and used in the codebase
  obj = ClassName(param1, param2)
  obj.method1()
  result = obj.method2(arg)
  ```
- **Relationships:**
  - Inherits from: X
  - Inherited by: Y
  - Composed with: Z (has instances of other classes as attributes)
  - Used by: which files/functions create or use instances
- **Invariants:** What must always be true about this object's state
- **Lifecycle:** Created where → used where → destroyed/cleaned up where
```

---

### FILE 6: `.agents/conventions.md`

```markdown
# Coding Conventions & Patterns

## Naming Conventions
- Functions: (snake_case? What patterns? prefixes like get_, set_, is_, has_?)
- Classes: (PascalCase? Prefixes? Suffixes like Manager, Handler, Factory?)
- Variables: (patterns observed)
- Constants: (UPPER_CASE? Where defined?)
- Files: (naming pattern — singular? plural? suffix?)
- Private/Internal: (single underscore? double? dunder?)
- Test functions: (test_ prefix? naming pattern?)

## Code Patterns Used
- Error handling pattern (try/except style, custom exceptions? bare except? specific?)
- Logging pattern (logger setup, levels used, format)
- Configuration pattern (env vars? config files? argparse? click?)
- Input validation pattern (early return? assert? raise?)
- Output formatting pattern (json? table? plain text?)
- Resource management (context managers? finally? atexit?)

## `def` Style Patterns
- Are type hints used? Consistently? Partially?
- Docstring format (Google? NumPy? Sphinx? None? reST?)
- Default parameter patterns
- *args/**kwargs usage patterns
- Return style (early return? single return? multiple?)
- Guard clauses at top of functions?

## File Organization Pattern
- How are imports ordered? (stdlib, third-party, local?)
- `__all__` usage?
- What goes at top of file vs bottom?
- How are functions ordered within a file? (public first? alphabetical? logical grouping?)
- Are there `if __name__ == "__main__":` blocks?

## Common Idioms
(Recurring code patterns specific to this codebase — list actual examples)

## Documentation Style
(Docstring format with actual examples from the code)
```

---

### FILE 7: `.agents/config-and-deps.md`

```markdown
# Configuration & Dependencies

## Dependencies (from requirements.txt / pyproject.toml)
For EACH dependency:
- `package_name==version` — Why it's used, which files use it, which functions use it, what for

## Dev Dependencies
- Same format as above

## Environment Variables
- `VAR_NAME` — Purpose, required/optional, default value, valid values, which file reads it

## Configuration Files
- What config files exist, their format, all possible keys/values with defaults

## CLI Arguments / Entry Points (if applicable)
- Every argument/flag with:
  - Name, short form, long form
  - Type, default, required/optional
  - Help text
  - Which function processes it
  - Valid values/choices
```

---

### FILE 8: `.agents/data-models.md`

```markdown
# Data Models & Structures

## Key Data Structures
For every significant dict structure, dataclass, namedtuple, TypedDict, Pydantic model, or commonly-passed dict shape:
- Field names, types, purposes
- Validation rules
- Example instances with actual sample data
- Where they're created (which function), where they're consumed (which function)

## File Formats
- Any files the tool reads: format, schema, full example
- Any files the tool writes: format, schema, full example
- Any files the tool modifies: what changes, how

## Internal State
- What global/module-level state exists (module-level variables, singletons)
- What stateful objects exist and their lifecycle
- Any caching? Where? What's cached? Eviction?
```

---

### FILE 9: `.agents/testing.md`

```markdown
# Testing Blueprint

## Test Framework & Setup
## Test File Mapping (which test file tests which source file)
## For each test function (`def test_*`):
- Full function name
- What source function/class it tests
- Setup/fixtures needed
- Mock/patch details
- Input data
- Assertions made (exact conditions checked)
- Edge cases covered
## Fixtures:
- Each fixture: what it provides, scope, dependencies
```

---

### FILE 10: `.agents/rebuild-guide.md` ⭐⭐ (SECOND MOST IMPORTANT)

```markdown
# Rebuild Guide — Step by Step

If you're an LLM reading this to recreate this codebase, follow these steps IN ORDER:

## Prerequisites
(Python version, system dependencies, OS requirements)

## Step 1: Project Setup
(Exact commands and config files to create first)
- Create directory structure
- Create pyproject.toml / setup.py / requirements.txt with exact content
- Initialize virtual environment

## Step 2: Create Utility/Helper Modules (No Internal Dependencies)
(Files that don't import from other project files — create these first)
- File: `path/to/utils.py`
  - Create these defs in order: func1, func2, func3
  - Key implementation detail: ...

## Step 3: Create Core Data Models
- File: `path/to/models.py`
  - Depends on: utils.py (must exist first)
  - Create class X with methods: ...
  - Create class Y with methods: ...

## Step 4: Create Core Logic
(In dependency order — what must exist before what)
- File: `path/to/core.py`
  - Depends on: utils.py, models.py
  - Create these defs in order: ...

## Step 5: Create Entry Points
- File: `path/to/main.py` or `path/to/cli.py`
  - Depends on: everything above
  - Wire everything together

## Step 6: Create Tests
- In order of what they test

## Step 7: Create Packaging/CI/Docker
- Config files, CI pipelines, Dockerfile

## File Creation Order (Topological Sort)
1. `file_a.py` (no internal deps)
2. `file_b.py` (depends on file_a)
3. `file_c.py` (depends on file_a, file_b)
...

## Function Implementation Order Within Each File
For each file, list the order to implement functions:
- `file_a.py`:
  1. `helper_func()` — no deps
  2. `main_func()` — calls helper_func
  3. `wrapper_func()` — calls main_func

## Critical Implementation Details (THINGS EASY TO GET WRONG)
- Non-obvious logic in function X: ...
- Tricky edge case in function Y: ...
- Order-dependent operations in function Z: ...
- String formatting details: ...
- Exact error messages that matter: ...

## Exact Reproduction Checklist
- [ ] Every `def` from functions.md is implemented
- [ ] Every class from classes.md is implemented  
- [ ] All function signatures match exactly
- [ ] All CLI arguments match
- [ ] All output formats match
- [ ] All error messages match
- [ ] All edge cases handled
- [ ] All imports present
- [ ] All config files created
- [ ] Total def count matches: [NUMBER]
```

---

### FILE 11: `.agents/call-graph.md`

```markdown
# Function Call Graph

## Entry Points → Leaf Functions
(Trace every execution path from entry point to the deepest function call)

### Path 1: User runs `command X`
```
main() 
  → parse_args()
  → process()
    → validate_input()
    → transform()
      → helper_a()
      → helper_b()
    → format_output()
  → write_result()
```

### Path 2: User runs `command Y`
(same format)

## Reverse Call Graph (Who calls whom)
```
helper_a():
  ← called by transform() in core.py
  ← called by test_transform() in test_core.py

transform():
  ← called by process() in main.py
  ← called by batch_process() in batch.py
```

## Orphan Functions (defined but never called internally)
- `func_name()` in `file.py` — possibly dead code or only used externally
```

---

### FILE 12: `.agents/prompts/recreate.md`

```markdown
# System Prompt for Full Codebase Recreation

You are tasked with recreating a Python tool from its blueprint.

## Instructions:
1. Read ALL files in this `.agents/` directory FIRST — completely — before writing any code
2. Start with `.agents/README.md` to understand what the tool does
3. Read `.agents/architecture.md` to understand the structure
4. Read `.agents/functions.md` CAREFULLY — this contains every function you need to implement
5. Read `.agents/classes.md` for all class definitions
6. Follow `.agents/rebuild-guide.md` STEP BY STEP for implementation order
7. Use `.agents/conventions.md` to match the coding style exactly
8. Use `.agents/config-and-deps.md` for all dependencies and configuration
9. Verify against `.agents/call-graph.md` that all connections are wired correctly
10. Every `def` in `functions.md` must exist in your output. Count them.

## Critical Rules:
- Match every function signature EXACTLY
- Implement the logic as described in the step-by-step in functions.md
- Don't add functions that don't exist in the blueprint
- Don't skip functions — EVERY def must be implemented
- Match the coding conventions (naming, style, patterns)
- Match error handling patterns exactly
- Total def count must equal: [NUMBER FROM FUNCTIONS.MD]
```

---

## ABSOLUTE RULES — DO NOT VIOLATE:

1. **EVERY `def` = ONE ENTRY IN functions.md** — Grep for `def ` in every .py file. Every match gets documented. If the codebase has 73 `def` statements, functions.md has 73 entries. Period.

2. **GO FILE BY FILE** — Do not skip any file. Even `__init__.py` — document what it imports/exports. Even empty ones — note they're empty.

3. **INCLUDE THE COMPLETE LOGIC** — The step-by-step logic inside each function must be detailed enough that someone can rewrite the function WITHOUT seeing the original. Not pseudocode — actual logic description.

4. **COUNT AND VERIFY** — At the end, provide a count: "Total files: X, Total classes: Y, Total defs: Z". This count must match reality.

5. **NO SHORTCUTS** — Don't write "similar to function above" or "handles other cases similarly" or "and other utility functions". EVERY. SINGLE. DEF.

6. **CAPTURE EVERY `def` TYPE** — Regular, method, classmethod, staticmethod, property, dunder, nested, async, generator, decorated, test, fixture. ALL of them.

7. **DOCUMENT THE WHY** — Not just what the code does but WHY it does it that way.

8. **MAP ALL CONNECTIONS** — Every function documents what it calls AND what calls it.

Start now. Begin with Phase 1 — read everything and report your counts. Then create each file one by one. Do NOT skip any `def`.