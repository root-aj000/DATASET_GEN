

```
## MISSION: Full Execution Chain Trace for Entire Codebase

I have a Python codebase. I need you to trace the COMPLETE 
execution chain of every distinct operation this codebase 
can perform — from the moment a user triggers it to the 
moment it produces final output.

Do NOT look at functions in isolation. I need the FULL 
connected chain showing how data flows through every 
function it touches, across all files in the project.

---

### WHAT I MEAN BY "EXECUTION CHAIN":

An execution chain is the complete sequence of function calls 
that happens when a user performs one action. It starts at an 
entry point (CLI command, API endpoint, function call) and ends 
at a final output (file saved, response returned, display shown).

Example of what one chain looks like:

```
User runs a command
  ↓ calls function_a() in file1.py
  ↓ which calls function_b() in file2.py
  ↓ which calls function_c() in file3.py
  ↓ which calls function_d() in file2.py
  ↓ which returns data back up through the chain
  ↓ function_a() saves result to file
  ↓ function_a() displays summary on screen
END
```

Every function in that sequence is one STEP. I want to see 
the actual code of every step, what data goes in, what data 
comes out, and where it goes next.

---

### WHAT I WANT YOU TO DO:

#### STRICT RULES — DO NOT BREAK THESE:

1. **ONE chain at a time.** Trace one complete chain. Write it 
   to its own .md file. Tell me you are done. Wait for my "go" 
   before starting the next chain. NEVER process multiple chains 
   at once.

2. **Paste ACTUAL CODE at every step.** Not summaries. Not 
   descriptions like "this function processes the input." I want 
   the real code copied from the real file. If a function is 200 
   lines, paste all 200 lines.

3. **Follow EVERY function call in the chain.** If function A 
   calls B which calls C which calls D, I need ALL FOUR shown 
   as separate steps with full code. Do not skip any step because 
   it seems simple or obvious.

4. **Re-read actual files for each step.** Do not work from 
   memory. Open the file and read the function before writing 
   each step.

5. **Show data transformation at every step.** What exact type 
   and structure goes IN (parameters) and what exact type and 
   structure comes OUT (return value). Not vague descriptions. 
   Exact types like str, List[Dict], pd.DataFrame, None, etc.

6. **Each chain file must be self-contained.** If the same 
   function appears in 3 different chains, paste its code in 
   all 3 chain files. Do NOT say "same as CHAIN_XX Step 3." 
   I want to read one chain file and understand the entire 
   flow without opening any other file.

7. **Do not skip "simple" chains.** A chain that has only 3 
   steps still gets its own file with all 3 steps fully traced. 
   Bugs hide in simple code.

---

### PHASE 1: IDENTIFY ALL EXECUTION CHAINS

Before tracing anything, scan the entire codebase and list 
every distinct execution chain.

**How to find chains:**

- Look at every entry point: main functions, CLI commands, 
  API endpoints, public methods meant to be called externally
- For each entry point, that is one chain (or multiple chains 
  if it branches into completely different flows)
- Also look for internal chains: background processes, 
  scheduled tasks, callback flows, event handlers
- Look for flows that span states: save-to-disk → load-from-disk 
  → resume (this is one chain even though it happens across 
  separate runs)

**Write to: docs/CHAINS_INDEX.md**

For each chain use this format:

```
CHAIN_XX: Short descriptive name
  Entry point: file.py → function_name()
  Final output: what the user gets (file saved, screen output, 
                return value, etc.)
  Files involved: list every file this chain touches
  Branches: does this chain split into different paths at any 
            point? (e.g., streaming vs non-streaming, 
            cached vs fresh, success vs error)
```

After writing the index, STOP and tell me:
"Found X execution chains across Y files. Index written to 
docs/CHAINS_INDEX.md. Here is the list:
- CHAIN_01: [name]
- CHAIN_02: [name]
- ...
Ready to trace CHAIN_01. Say 'go' to continue."

Do NOT start Phase 2 until I say "go."

---

### PHASE 2: TRACE EACH CHAIN

For each chain, create: docs/chains/CHAIN_XX_short_name.md

#### Template for every chain file:

```markdown
# CHAIN_XX: Descriptive Name

## Overview
- **Entry:** file.py → function_name()
- **Exit:** what is produced (file, display, return value)
- **Total steps:** N
- **Files touched:** file1.py, file2.py, file3.py
- **Branches:** list any decision points where flow splits

---

## STEP 1: function_name()

**File:** path/to/file.py (lines XX-YY)
**Called by:** user command / previous step function_name()

**Data in:**
- parameter_name: type = example value or structure
- parameter_name: type = example value or structure

### Code:

```python
[paste the EXACT complete function code from the file]
[every line, no truncation, no "... rest of function"]
```

### What happens at each significant line:
- Line XX: [what this line does to the data]
- Line YY: [next significant action]
- Line ZZ: [decision point — if/else, which branch and why]
- Line AA: [function call — this is what triggers STEP 2]

### Data out:
- **Returns:** type = example value or structure
- **Side effects:** file written / display shown / global 
  modified / exception raised / none
- **Next → STEP 2:** function_name() in path/to/file.py

---

## STEP 2: function_name()

[same format as Step 1, continue for every step in the chain]

---

## STEP N: (last step)

[show final step where output is produced]

---
```

#### After all steps, add these analysis sections:

```markdown
## ANALYSIS

### Complete Data Transformation Path:
Show the data type at every step boundary:
```
STEP 1 output: str ("run text")
  ↓
STEP 2 input:  str ("text")
STEP 2 output: TaskConfig object
  ↓
STEP 3 input:  TaskConfig
STEP 3 output: pd.DataFrame (1000 rows × 12 cols)
  ↓
[continue for every step]
```

### Every Display/Print/Log Call in This Chain:
List every place where output appears on screen, in 
execution order:
```
1. path/file.py:XX — prints/displays: "[what the user sees]"
2. path/file.py:YY — prints/displays: "[what the user sees]"
...
```
If there are long gaps where the user sees nothing, note:
"GAP: No output between Step X and Step Y (user sees blank 
terminal during this period)"

### Every File Read/Write in This Chain:
```
1. path/file.py:XX — READS: filename (format: CSV/JSON/etc)
2. path/file.py:YY — WRITES: filename (format: CSV/JSON/etc)
...
```

### Every Error Handling Point:
```
1. path/file.py:XX — try/except catches [ExceptionType]
   On error: [what happens — retry? skip? crash? log and continue?]
2. path/file.py:YY — try/except catches [ExceptionType]
   On error: [what happens]
...
```
Also list places where errors COULD occur but there is 
NO error handling:
```
MISSING: path/file.py:XX — [what could go wrong] — no 
try/except, will crash with [ExceptionType]
```

### Every Decision Branch:
```
1. path/file.py:XX — if [condition]:
   TRUE path → Step N (does X)
   FALSE path → Step M (does Y)
   For this chain: takes [which] because [why]
```

### Data Loss Risk Points:
Places where data could be silently lost or corrupted:
```
1. path/file.py:XX — [scenario: e.g., "if API returns empty 
   string, it passes through parser silently and row stays 
   unfilled with no error"]
```
If none: "No data loss risks identified"

### Bugs Found:
```
BUG: [clear description of what is wrong]
STEP: Step N in this chain
FILE: path/to/file.py
LINE: XX (approximate)
TRIGGER: [what input or condition causes this bug]
IMPACT: [what breaks — wrong output? crash? data loss? silent error?]
SEVERITY: CRITICAL / MEDIUM / LOW
FIX: [exact code change — show before and after]
```
If no bugs: "No bugs found in this chain"
```

#### Handling branches within a chain:

If a chain splits into different paths at some point (e.g., 
based on a config value, or success vs failure), trace BOTH 
paths in the same file:

```markdown
## STEP 7: function_name() — DECISION POINT

[show the code with the if/else or match/case]

### BRANCH A: [condition is true — e.g., streaming enabled]

## STEP 8A: function_name()
[trace this path to completion]

## STEP 9A: function_name()
[continue branch A]

---

### BRANCH B: [condition is false — e.g., streaming disabled]

## STEP 8B: function_name()
[trace this path to completion]

## STEP 9B: function_name()
[continue branch B]

---

### BRANCHES MERGE at STEP 10: function_name()
[show where both paths come back together]
```

---

### AFTER EACH CHAIN FILE IS WRITTEN:

Say exactly this:
"DONE: CHAIN_XX [name] written to docs/chains/CHAIN_XX_name.md
- Steps traced: N
- Files touched: M
- Branches: X decision points
- Bugs found: Y (list severity counts)
Next: CHAIN_XX+1 [name]. Say 'go' to continue."

WAIT for my "go" before starting the next chain.

---

### PHASE 3: CROSS-CHAIN ANALYSIS

After ALL chains are traced, create: docs/CHAINS_CROSS_ANALYSIS.md

#### 1. Shared Functions
Which functions appear in multiple chains?
```
function_name() in path/file.py:
  - Used in: CHAIN_01 (Step 3), CHAIN_02 (Step 5), CHAIN_05 (Step 8)
  - Behaves identically in all? YES / NO
  - If NO: what differs and why
```

#### 2. Shared State
What state is shared across chains?
- Global variables written by one chain, read by another
- Files written by one chain, read by another
- In-memory singletons or registries
- Database or cache state

For each shared state:
```
STATE: variable/file name
  Written by: CHAIN_XX Step N
  Read by: CHAIN_YY Step M
  Risk: [can CHAIN_XX leave it in a state that breaks CHAIN_YY?]
```

#### 3. Chain Dependencies
If chains run in sequence (one after another):
```
CHAIN_XX output → CHAIN_YY input
  What CHAIN_XX produces: [type, structure, guarantees]
  What CHAIN_YY expects: [type, structure, assumptions]
  Match? YES / NO
  If NO: [what could break]
```

#### 4. Dead Code
Functions that exist in the codebase but do NOT appear in 
ANY chain. These are never executed.
```
DEAD: function_name() in path/file.py — never called by any chain
```

#### 5. All Bugs Consolidated
Collect every bug found across ALL chains into one sorted list:
```
CRITICAL:
  BUG_001: [from CHAIN_XX] description
  BUG_002: [from CHAIN_YY] description

MEDIUM:
  BUG_003: [from CHAIN_XX] description

LOW:
  BUG_004: [from CHAIN_ZZ] description
```

---

### FINAL OUTPUT STRUCTURE:

```
docs/
├── 00_MASTER_INVENTORY.md          (already exists from prior work)
├── CHAINS_INDEX.md                 (Phase 1: list of all chains)
├── chains/
│   ├── CHAIN_01_name.md            (Phase 2: one file per chain)
│   ├── CHAIN_02_name.md
│   ├── CHAIN_03_name.md
│   ├── ...
│   └── CHAIN_XX_name.md
├── CHAINS_CROSS_ANALYSIS.md        (Phase 3: cross-chain analysis)
└── BUGS_FOUND.md                   (all bugs from all chains)
```

---

### CONSTRAINTS SUMMARY:

- ONE chain at a time, write immediately, wait for "go"
- Paste ACTUAL CODE, never summaries
- NO truncation of long functions
- Follow EVERY function call, no skipping
- Each chain file is SELF-CONTAINED (duplicate code across 
  files if needed)
- Re-read actual source files, do not work from memory
- Show exact types for all data flowing between steps
- Trace BOTH branches when flow splits
- List bugs with file, line, trigger, impact, severity, fix
- Do not skip simple or short chains

### START NOW WITH PHASE 1.
Scan the entire codebase. Identify every execution chain. 
Write docs/CHAINS_INDEX.md. Report the count and list.
```