

```
## MISSION: Full Execution Chain Trace for Entire Codebase

I have a codebase in this repository. I need you to trace 
EVERY execution chain — both top-level (user-triggered) AND 
internal (function-to-function flows that happen inside the 
top-level chains).

I want to understand exactly how data moves through this 
codebase, what every function does, and where bugs could hide.

---

### WHAT IS AN "EXECUTION CHAIN":

An execution chain is the complete sequence of function calls 
from an entry point to a final output.

Example:

```
User triggers action (CLI command, API call, button click, etc.)
  ↓ calls function_a() in file1.py
  ↓ which calls function_b() in file2.py  
  ↓ which calls function_c() in file3.py
  ↓ which returns data back up through the chain
  ↓ function_a() produces final output (saves file, returns 
    response, displays result, etc.)
END
```

Every function in that sequence is one STEP. I want the 
actual code of every step, what data goes in, what data 
comes out, and where it goes next.

### WHY I NEED BOTH TOP-LEVEL AND INTERNAL CHAINS:

Top-level chains are the big picture: "user does X, system 
does Y." But inside each top-level chain there are internal 
sub-flows that are complex enough to trace separately.

Example:

```
TOP-LEVEL: User runs a command
  Inside this, there is an internal chain for "retry logic":
    attempt() → fail → wait → attempt() → succeed
  And another internal chain for "parse response":
    receive raw text → try parser A → fail → try parser B → succeed
  And another for "save state":
    serialize → write to disk → verify written
```

Each of those internal sequences has its own logic, its own 
failure modes, and its own bugs. I need them traced separately.

---

### STRICT RULES — DO NOT BREAK THESE:

1. **ONE chain at a time.** Trace one chain. Write it to its 
   own .md file. Confirm done. Wait for my "go" before starting 
   the next. NEVER process two chains simultaneously. NEVER 
   hold a chain in memory to write later.

2. **Paste ACTUAL CODE.** Every function at every step must 
   have its complete source code pasted from the file. Not 
   summaries. Not "this function processes the data." The real 
   code. Every line. No truncation. If a function is 300 lines, 
   paste all 300 lines. If it is 5 lines, paste all 5 lines.

3. **Follow EVERY function call.** If function A calls B which 
   calls C which calls D, all four are separate steps with full 
   code. Do not skip any step. Do not say "this just passes the 
   value through" or "this is a simple wrapper." Show the code. 
   Let me verify.

4. **Re-read source files at every step.** Open the actual file 
   and read the actual function before writing each step. Do not 
   work from memory. Do not work from the inventory document. 
   Do not assume you remember what a function does.

5. **Show data types at every boundary.** What exact type goes 
   INTO each function (parameters) and what exact type comes OUT 
   (return value). Use precise types: str, int, bool, List[Dict], 
   Dict[str, Any], pd.DataFrame, Optional[str], None, bytes, 
   Tuple[bool, List[str]], etc. Never say "the data" or 
   "the result" without specifying the type.

6. **Self-contained chain files.** If the same function appears 
   in 5 different chains, paste its full code in all 5 files. 
   NEVER write "same as CHAIN_XX Step 3" or "see CHAIN_XX." 
   Every chain file must be fully readable on its own without 
   opening any other document.

7. **Trace ALL branches.** If a function has if/else, 
   try/except, match/case, or any conditional that leads to 
   different code paths, trace EVERY path in the same chain 
   file. Label them clearly as BRANCH A, BRANCH B, etc.

8. **Do not skip simple chains.** A chain with 3 steps gets 
   the same full treatment as a chain with 30 steps. Full code 
   at every step. Full analysis sections. Bugs hide in simple 
   code more often than complex code.

9. **Do not merge chains.** Even if two chains share 90% of 
   their steps, they get separate files with all code 
   duplicated. One file = one complete flow = no jumping 
   between documents.

10. **Trace to project depth.** Follow function calls all the 
    way down to the deepest function owned by this project. 
    Stop only at external library calls (standard library, 
    third-party packages). If this project wraps a library 
    call in a helper function, that helper is a step.

---

### PHASE 1: IDENTIFY ALL EXECUTION CHAINS

Before tracing anything, scan every file in the entire 
repository and identify every execution chain.

**Exclude:** __pycache__/, .pyc files, node_modules/, 
.git/, virtual environments, and test files unless I 
specifically say to include tests.

#### How to find TOP-LEVEL chains:

- Every entry point: main(), cli commands, api endpoints, 
  event handlers, webhook receivers, scheduled tasks, 
  background workers, signal handlers
- Every public function or method designed to be called 
  by users or external systems
- Every script that can be run directly (if __name__ == "__main__")
- Every route/endpoint in web frameworks
- Every command in CLI frameworks (click, argparse, typer, etc.)
- Every task in task runners (celery, dramatiq, etc.)

#### How to find INTERNAL chains:

Look inside each top-level chain for function sequences that:

- Have their own branching logic (if/else, try/except paths)
- Involve 3+ function calls in sequence
- Cross file or module boundaries
- Handle their own retry, error recovery, or fallback logic
- Transform data from one format to another
- Could fail independently of the parent chain
- Involve threading, async, multiprocessing, or queues
- Manage persistent state (save/load/resume)
- Have multiple strategies or phases (try A, fall back to B)

Common internal chain types to look for:
- Request → response handling → parsing → result mapping
- Data loading → transformation → validation → saving
- Retry loops: attempt → fail → backoff → retry → succeed/give up
- State persistence: serialize → save → [crash] → load → resume
- Thread/async dispatch → parallel execution → result collection
- Multi-phase/multi-strategy processing
- Prompt/query building → external call → response parsing
- Authentication → authorization → action → audit
- Input validation → processing → output formatting
- Cache check → miss → compute → store → return
- Each distinct routing path through a router/dispatcher 
  (if a function routes to N handlers based on config or 
  input, each route is its own chain)

#### Write to: docs/CHAINS_INDEX.md

For EACH chain, use this format:

```
CHAIN_XX: Short descriptive name
  Level: TOP-LEVEL or INTERNAL
  Entry point: path/file.py → function_name() or ClassName.method()
  Final output: what is produced (file saved, response returned, 
                display shown, state changed, value returned, etc.)
  Files involved: list every file this chain touches
  Branches: list every point where the flow splits and what 
            determines which path (config, input, state, error)
  Parent chain: (for internal chains) which chain contains this
  Estimated steps: approximate number of function calls
```

#### After listing ALL chains, show the NESTING DIAGRAM:

```
CHAIN_01 (top-level: description)
  └── CHAIN_XX (internal: description)
        ├── CHAIN_YY (internal: description)
        │     └── CHAIN_ZZ (internal: description)
        └── CHAIN_AA (internal: description)

CHAIN_02 (top-level: description)
  └── CHAIN_BB (internal: description)
        └── CHAIN_CC (internal: description)

[show how every internal chain nests inside its parent]
```

#### After writing CHAINS_INDEX.md, STOP and report:

"Found X total execution chains (Y top-level, Z internal) 
across N files.

Top-level chains:
- CHAIN_01: [name]
- CHAIN_02: [name]
...

Internal chains:
- CHAIN_XX: [name] (inside CHAIN_YY)
...

Index and nesting diagram written to docs/CHAINS_INDEX.md.
Ready to trace CHAIN_01. Say 'go' to continue."

Do NOT begin Phase 2 until I say "go."

---

### PHASE 2: TRACE EACH CHAIN ONE BY ONE

For each chain, create: docs/chains/CHAIN_XX_short_name.md

#### TEMPLATE — Every chain file MUST have ALL of these sections:

```markdown
# CHAIN_XX: Descriptive Name

## Overview
- **Level:** TOP-LEVEL or INTERNAL
- **Entry:** path/file.py → function_name()
- **Exit:** what is produced
- **Total steps:** N
- **Files touched:** list every file
- **Parent chain:** CHAIN_YY (or "None — top-level")
- **Child chains:** CHAIN_AA, CHAIN_BB (or "None")
- **Branches:** list every decision point

---

## STEP 1: function_name()

**File:** path/to/file.py (lines XX-YY)
**Called by:** user action / STEP N-1 function_name()

**Data in:**
- parameter_name: exact_type = example value or structure
- parameter_name: exact_type = example value or structure

### Code:

```python
[EXACT complete function code from the source file.
Every line. No truncation. No ellipsis. No "rest omitted."
If 5 lines, show 5. If 500 lines, show 500.]
```

### Line-by-line significant actions:
- Line XX: [what happens — assignment, call, check, etc.]
- Line YY: [next significant action]
- Line ZZ: [if calling another function: "calls function_name() 
  in path/file.py → STEP 2"]
- Line AA: [if decision point: "if [condition] → BRANCH A 
  (STEP 3A), else → BRANCH B (STEP 3B)"]
- Line BB: [if modifying external state: "writes to file X" 
  or "modifies global Y"]

### Data out:
- **Returns:** exact_type = example value or structure
- **Side effects:** [file written / display output / global 
  modified / exception raised / state changed / none]
- **Next → STEP 2:** function_name() in path/to/file.py

---

## STEP 2: function_name()

[identical format to Step 1 — full code, full analysis]

---

[continue for every step until the chain reaches its final output]
```

#### HANDLING BRANCHES:

When a step has conditional logic that creates different paths:

```markdown
## STEP N: function_name() — DECISION POINT

[full code, full format as above]

### Branch condition: [what determines the path — be specific:
config variable value, parameter check, data state, error 
caught, user input, etc.]

---

### ═══ BRANCH A: [human-readable condition, e.g., "when 
streaming is enabled" or "when cache hit" or "on success"] ═══

## STEP N+1 (A): function_name()
[full step format with complete code]

## STEP N+2 (A): function_name()
[continue this branch to its end or merge point]

---

### ═══ BRANCH B: [opposite condition, e.g., "when streaming 
is disabled" or "when cache miss" or "on failure"] ═══

## STEP N+1 (B): function_name()
[full step format with complete code]

## STEP N+2 (B): function_name()
[continue this branch to its end or merge point]

---

### ═══ BRANCHES MERGE at STEP M ═══
[show where paths reconnect, or state "branches do not merge — 
Branch A ends at [output], Branch B ends at [output]"]
```

If there are more than 2 branches (e.g., match/case with 
4 options, or a routing function with N handlers), trace 
ALL of them as BRANCH A, BRANCH B, BRANCH C, etc.

---

#### ANALYSIS SECTIONS — Required after all steps in every chain:

```markdown
## ANALYSIS

### 1. Complete Data Transformation Path

Show the exact type at every step boundary as one continuous 
flow. This is the single most important section — it reveals 
type mismatches, implicit conversions, and data loss:

```
STEP 1 receives: exact_type (example: str "command_name")
STEP 1 produces: exact_type (example: Dict with keys [...])
         ↓
STEP 2 receives: exact_type
STEP 2 produces: exact_type
         ↓
[for every step]
         ↓
FINAL OUTPUT: exact_type (example: file at path/to/output.csv)
```

For branches:
```
STEP N produces: exact_type
    ↓
    BRANCH A: STEP N+1(A) receives exact_type → produces exact_type
    BRANCH B: STEP N+1(B) receives exact_type → produces exact_type
    ↓
STEP M receives: exact_type (from either branch — are they 
the same type? if not, FLAG THIS)
```

### 2. Every User-Visible Output in This Chain

Every place where something appears on screen, gets logged, 
or becomes visible to the user, in execution order:

```
1. path/file.py:XX — function() — "[what user sees]"
2. path/file.py:YY — function() — "[what user sees]"
...
```

If there are periods where the user sees nothing:
"GAP: No visible output between Step X and Step Y. 
User sees nothing during [what is happening: network call, 
computation, file I/O, etc.]. Approximate duration: [if known]"

### 3. Every File/Network/Database I/O in This Chain

```
1. path/file.py:XX — [READ/WRITE/DELETE] — [target: file path, 
   URL, database table] — [format: JSON, CSV, binary, HTTP, SQL]
2. path/file.py:YY — [READ/WRITE/DELETE] — [target] — [format]
...
```

For writes, note:
- Atomic? (write to temp then rename, or direct write?)
- What happens on partial write? (power loss mid-write)
- What is written? (structure/schema)

### 4. Every Error Handling Point

For each try/except in the chain:
```
HANDLED: path/file.py:XX-YY
  Catches: [ExceptionType] (or bare except / Exception)
  On error: [retry N times / skip this item / crash / log and 
  continue / return None / return default / raise different 
  exception / swallow silently]
  Data on error: [lost / preserved / partially preserved]
  Too broad? [yes if catching Exception or bare except when 
  only specific errors expected]
```

For places where errors COULD occur but are NOT handled:
```
UNHANDLED: path/file.py:XX
  Risk: [what could go wrong: KeyError, TypeError, 
  ConnectionError, FileNotFoundError, ValueError, etc.]
  Likelihood: [HIGH: happens with bad input / MEDIUM: happens 
  on network issues / LOW: rare edge case]
  Impact: [crash with traceback / corrupt data / hang forever]
```

### 5. Every Decision Branch Summary

```
1. path/file.py:XX — if [readable condition]
   TRUE → [what happens, which step/branch]
   FALSE → [what happens, which step/branch]
   Determined by: [config / runtime state / user input / 
   data content / error state]
   
2. path/file.py:YY — [next decision]
...
```

### 6. Data Loss and Corruption Risk Points

Places where data could be silently lost, corrupted, 
duplicated, or incorrectly transformed:

```
RISK_1: path/file.py:XX
  Scenario: [specific description of what goes wrong]
  Trigger: [what input/state causes this]
  Result: [data lost / data corrupted / data duplicated / 
  wrong data in wrong place / silent failure]
  Likelihood: [HIGH / MEDIUM / LOW]

RISK_2: path/file.py:YY
  ...
```

If none found: "No data loss risks identified in this chain"

### 7. Type Safety Audit

For every step boundary, verify type compatibility:

```
Step 1 → Step 2: SAFE (both use List[Dict[str, str]])

Step 2 → Step 3: UNSAFE — Step 2 can return None when 
[condition], but Step 3 calls .items() on it without 
None check → AttributeError

Step 5 → Step 6: IMPLICIT CONVERSION — Step 5 returns int, 
Step 6 concatenates it into a string with str(), works but 
after file save/reload the type becomes str permanently

Step 8 → Step 9: MISMATCH — Step 8 returns Dict[str, int] 
but Step 9 expects Dict[str, str] → values work until 
comparison/sorting breaks
```

### 8. Concurrency and Thread Safety (if applicable)

If this chain involves threading, async, multiprocessing, 
or shared state:

```
SHARED_STATE_1: [variable/object name]
  Accessed by: [which threads/steps]
  Protected by: [lock/mutex/queue/nothing]
  Race condition possible? [yes: describe / no]

SHARED_STATE_2: ...
```

If not applicable: "This chain is single-threaded, no 
concurrency concerns"

### 9. Bugs Found in This Chain

For each bug discovered during the trace:

```
BUG: [clear one-line description of what is wrong]
STEP: Step N in this chain
FILE: path/to/file.py
LINE: XX (approximate)
CODE:
  ```python
  [paste the exact 1-10 lines that are buggy]
  ```
TRIGGER: [specific input, condition, or state that causes this]
IMPACT: [crash / wrong output / data loss / silent corruption / 
performance degradation / security issue]
SEVERITY: CRITICAL / MEDIUM / LOW
  CRITICAL = data loss, crash in normal operation, security hole
  MEDIUM = wrong output in edge cases, performance issue, 
           error handling gap
  LOW = cosmetic, unlikely edge case, code smell
FIX:
  BEFORE:
  ```python
  [current code]
  ```
  AFTER:
  ```python
  [corrected code]
  ```
  EXPLANATION: [why this fix works]
```

If no bugs found: "No bugs found in this chain"
```

---

### AFTER WRITING EACH CHAIN FILE, say exactly:

"DONE: CHAIN_XX [name] written to docs/chains/CHAIN_XX_name.md
- Level: [top-level / internal]
- Steps traced: N
- Files touched: [list filenames]
- Branches traced: X decision points
- User-visible outputs: Y calls
- Error handlers: Z found, W missing
- Data loss risks: N identified
- Type safety issues: N found
- Concurrency issues: N found
- Bugs found: X total (A critical, B medium, C low)
Next: CHAIN_XX+1: [name]. Say 'go' to continue."

WAIT for my "go" before starting the next chain.
Do NOT continue without my explicit "go."

---

### PHASE 3: CROSS-CHAIN ANALYSIS

After every single chain has been traced and written, 
create: docs/CHAINS_CROSS_ANALYSIS.md

#### Section 1: Shared Functions Map

Functions that appear in more than one chain:
```
function_name() in path/file.py:
  Appears in: CHAIN_01 (Step 3), CHAIN_05 (Step 7), CHAIN_13 (Step 2)
  Behaves identically in all? YES / NO
  If NO: what differs (different args, different config state, 
  different branch taken) and what are the consequences
```

#### Section 2: Shared Mutable State

Any state that is written by one chain and read or modified 
by another:
```
STATE: [name — global variable, file on disk, database row, 
cache entry, singleton attribute, class variable, etc.]
  Type: [in-memory / file / database / cache / environment]
  Written by: CHAIN_XX at Step N
  Read by: CHAIN_YY at Step M
  Also modified by: CHAIN_ZZ at Step P (if applicable)
  Consistency risk: can CHAIN_XX leave this in a state that 
  breaks CHAIN_YY? [yes: describe scenario / no]
  Concurrency risk: can CHAIN_XX and CHAIN_YY access this 
  simultaneously? [yes: describe / no / not possible]
```

#### Section 3: Chain-to-Chain Data Contracts

When one chain produces output that another chain consumes:
```
CONTRACT: CHAIN_XX output → CHAIN_YY input
  Producer (CHAIN_XX) guarantees: [exact type, structure, 
  constraints, invariants]
  Consumer (CHAIN_YY) assumes: [exact type, structure, 
  constraints it relies on]
  Match? YES / NO / PARTIAL
  If not YES: [what specific assumption can be violated, 
  example scenario, what breaks]
```

#### Section 4: Dead Code

Functions, methods, or classes that exist in the codebase 
but do NOT appear in ANY traced chain:
```
DEAD: function_name() in path/file.py:XX
  Purpose (apparent): [what it looks like it was meant to do]
  Status: [leftover / deprecated / future feature / 
  unreachable code path / test helper accidentally in 
  production code]
```

#### Section 5: Circular Dependencies

Any situation where chain A calls into chain B which 
eventually calls back into chain A:
```
CIRCULAR: CHAIN_XX (Step N) → CHAIN_YY (Step M) → CHAIN_XX (Step P)
  Terminated by: [recursion limit / base case / 
  NOT TERMINATED — infinite loop risk]
```

If none: "No circular dependencies found"

#### Section 6: Single Points of Failure

Functions used by many chains — if they break, the whole 
system breaks:
```
CRITICAL: function_name() in path/file.py
  Used by: X chains [list them]
  If this breaks: [what percentage of the system stops working, 
  what user-visible features fail]
  Has error handling: [yes: describe / no: callers will crash]
  Has tests: [yes / no / unknown]
```

#### Section 7: Redundant Code

Different functions in different files that do the same thing 
(copy-paste code or reimplemented logic):
```
REDUNDANT:
  Function A: path/file1.py → function_name()
  Function B: path/file2.py → other_function()
  What they share: [same logic, same purpose]
  Differences: [any subtle differences that could cause 
  inconsistent behavior]
  Risk: [if someone fixes a bug in A but not B]
```

If none: "No redundant code found"

#### Section 8: All Bugs Consolidated

Every bug from every chain, deduplicated and sorted:

```
═══ CRITICAL ═══

BUG_001: [description]
  Found in: CHAIN_XX (Step N), also affects CHAIN_YY
  File: path/file.py:XX
  Trigger: [condition]
  Impact: [what breaks]
  Fix: [code change]

BUG_002: ...

═══ MEDIUM ═══

BUG_003: ...

═══ LOW ═══

BUG_004: ...

═══ SUMMARY ═══
Total unique bugs: XX
  Critical: X
  Medium: Y
  Low: Z
Chains with bugs: [list]
Chains with no bugs: [list]
Most buggy file: path/file.py (N bugs)
Most buggy chain: CHAIN_XX (N bugs)
```

---

### FINAL OUTPUT STRUCTURE:

```
docs/
├── 00_MASTER_INVENTORY.md            (if already exists, keep it)
├── CHAINS_INDEX.md                   (Phase 1: complete chain list 
│                                      with nesting diagram)
├── chains/
│   ├── CHAIN_01_name.md              (Phase 2: self-contained 
│   ├── CHAIN_02_name.md               chain trace with full code 
│   ├── CHAIN_03_name.md               and all 9 analysis sections)
│   ├── ...
│   └── CHAIN_XX_name.md
├── CHAINS_CROSS_ANALYSIS.md          (Phase 3: cross-chain analysis
│                                      with all 8 sections)
└── BUGS_FOUND.md                     (all bugs consolidated, 
                                       sorted by severity)
```

---

### CONSTRAINTS CHECKLIST — Verify before each chain:

- [ ] Processing ONE chain at a time
- [ ] Writing the .md file IMMEDIATELY after analysis
- [ ] Waiting for my explicit "go" before next chain
- [ ] Pasting ACTUAL complete function code (not summaries)
- [ ] Zero truncation regardless of function length
- [ ] Following every function call to deepest project-owned level
- [ ] Re-reading actual source files (not from memory)
- [ ] Showing exact types at every step boundary
- [ ] Tracing ALL branches at every decision point
- [ ] Each chain file is 100% self-contained
- [ ] Not skipping short or simple chains
- [ ] Not merging similar chains into one file
- [ ] All 9 analysis sections present after every chain
- [ ] Bug reports include file, line, trigger, impact, 
      severity, and before/after fix code
- [ ] Reporting counts after each chain completion

### START NOW WITH PHASE 1.
Scan every file in the repository. Identify ALL execution 
chains at both top-level and internal levels. Show the 
nesting diagram. Write docs/CHAINS_INDEX.md. Report counts.
```