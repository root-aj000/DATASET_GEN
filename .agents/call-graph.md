# Call Graph Documentation

This document maps all function call relationships in the codebase, showing who calls whom and the execution paths.

---

## Table of Contents

1. [Entry Points](#entry-points)
2. [Main Module Call Graph](#main-module-call-graph)
3. [Core Module Call Graph](#core-module-call-graph)
4. [Agents Module Call Graph](#agents-module-call-graph)
5. [Pipeline Module Call Graph](#pipeline-module-call-graph)
6. [Reverse Call Graph](#reverse-call-graph)
7. [Orphan Functions](#orphan-functions)

---

## Entry Points

### main.py Entry Flow

```
main()
├── cmd_run(args)
│   ├── find_csv()
│   ├── DatasetPipeline.__init__()
│   ├── DatasetPipeline.run_tasks()
│   │   ├── TaskRegistry.get()
│   │   ├── DatasetPipeline.run_task()
│   │   │   ├── DatasetPipeline._is_task_complete()
│   │   │   ├── DatasetPipeline._count_filled()
│   │   │   ├── DatasetPipeline._is_row_filled()
│   │   │   ├── DatasetPipeline._fresh_task()
│   │   │   │   ├── build_skeleton() [core/skeleton.py]
│   │   │   │   ├── pd.read_csv()
│   │   │   │   ├── BaseAgent.__init__() [agents/base_agent.py]
│   │   │   │   ├── BaseAgent.generate()
│   │   │   │   │   ├── BaseAgent._phase_full()
│   │   │   │   │   ├── BaseAgent._phase_retry()
│   │   │   │   │   ├── BaseAgent._phase_micro()
│   │   │   │   │   ├── BaseAgent._phase_single()
│   │   │   │   │   └── BaseAgent._phase_fallback()
│   │   │   │   └── DatasetPipeline._run_batched()
│   │   │   │       ├── ThreadPoolBatchProcessor.__init__()
│   │   │   │       ├── ThreadPoolBatchProcessor.process_all()
│   │   │   │       │   ├── ThreadPoolBatchProcessor._create_batches()
│   │   │   │       │   ├── ThreadPoolBatchProcessor._process_batches()
│   │   │   │       │   │   └── ThreadPoolExecutor.submit()
│   │   │   │       │   │       └── ThreadPoolBatchProcessor._process_single_batch()
│   │   │   │       │   │           ├── APIClient.call()
│   │   │   │       │   │           │   ├── APIClient._call_chat_api()
│   │   │   │       │   │           │   │   ├── APIClient._call_chat_sdk()
│   │   │   │       │   │           │   │   └── APIClient._call_chat_raw()
│   │   │   │       │   │           │   └── APIClient._call_responses_api()
│   │   │   │       │   │           │       ├── APIClient._call_responses_sdk()
│   │   │   │       │   │           │       └── APIClient._call_responses_raw()
│   │   │   │       │   │           └── JSONParser.parse_batch()
│   │   │   │       │   │               ├── JSONParser._p1_direct()
│   │   │   │       │   │               ├── JSONParser._p2_clean()
│   │   │   │       │   │               ├── JSONParser._p3_fix()
│   │   │   │       │   │               ├── JSONParser._p4_line()
│   │   │   │       │   │               └── JSONParser._p5_regex()
│   │   │   │       │   └── ResultCollector.get_merged_rows()
│   │   │   │       └── ProgressManager.save()
│   │   │   └── DatasetPipeline._resume_task()
│   │   │       ├── ProgressManager.load()
│   │   │       ├── ProgressManager.load_dataframe()
│   │   │       └── DatasetPipeline._run_batched()
│   │   └── DatasetPipeline._save_final()
│   └── DisplayManager.task_complete()
│
├── cmd_generate(args)
│   └── cmd_run(args)
│
├── cmd_skeleton(args)
│   ├── build_skeleton() [core/skeleton.py]
│   ├── verify_skeleton() [core/skeleton.py]
│   └── print_skeleton_summary() [core/skeleton.py]
│
├── cmd_validate(args)
│   ├── pd.read_csv()
│   ├── validate_dataset() [core/validator.py]
│   └── print_full_report() [core/validator.py]
│
├── cmd_status(args)
│   ├── get_available_csvs()
│   └── DisplayManager.show_status()
│
├── cmd_clean(args)
│   └── ProgressManager.cleanup()
│
├── cmd_tasks(args)
│   ├── TaskRegistry.list_tasks()
│   └── DisplayManager.show_tasks()
│
└── show_help(args)
    └── DisplayManager.show_help()
```

---

## Main Module Call Graph

### main.py Functions

| Function | Calls | Called By |
|----------|-------|-----------|
| `main()` | `cmd_run`, `cmd_generate`, `cmd_skeleton`, `cmd_validate`, `cmd_status`, `cmd_clean`, `cmd_tasks`, `show_help` | CLI entry |
| `find_csv(csv_input)` | None | `cmd_run`, `cmd_generate` |
| `get_available_csvs()` | `os.path.abspath`, `os.path.getsize` | `show_available_csvs`, `cmd_status` |
| `show_available_csvs()` | `get_available_csvs`, `DisplayManager.show_status` | `main` |
| `select_csv_interactive()` | `inquirer.prompt` | `main` |
| `get_latest_dataset()` | `get_available_csvs` | `main` |
| `is_verbose()` | None | `main` |
| `cmd_run(args)` | `find_csv`, `DatasetPipeline`, `TaskRegistry.get` | `main` |
| `cmd_generate(args)` | `cmd_run` | `main` |
| `cmd_skeleton(args)` | `build_skeleton`, `verify_skeleton`, `print_skeleton_summary` | `main` |
| `cmd_validate(args)` | `pd.read_csv`, `validate_dataset`, `print_full_report` | `main` |
| `cmd_status(args)` | `get_available_csvs`, `DisplayManager.show_status` | `main` |
| `cmd_clean(args)` | `ProgressManager.cleanup` | `main` |
| `cmd_tasks(args)` | `TaskRegistry.list_tasks`, `DisplayManager.show_tasks` | `main` |
| `show_help(args)` | `DisplayManager.show_help` | `main` |

---

## Core Module Call Graph

### core/skeleton.py Functions

| Function | Calls | Called By |
|----------|-------|-----------|
| `_build_object_block_template()` | None | `build_skeleton` |
| `_build_all_core_rows()` | None | `build_skeleton` |
| `_build_pool(items)` | None | `build_skeleton` |
| `_build_triple_pool()` | None | `build_skeleton` |
| `_build_audience_pool()` | None | `build_skeleton` |
| `build_skeleton(seed)` | `_build_object_block_template`, `_build_all_core_rows`, `_build_pool`, `_build_triple_pool`, `_build_audience_pool` | `main.cmd_skeleton`, `DatasetPipeline._fresh_task` |
| `verify_skeleton(df)` | `_verify_grouping`, `_chk` | `main.cmd_skeleton` |
| `_verify_grouping(df)` | None | `verify_skeleton` |
| `_chk(df, col, expected, errors)` | None | `verify_skeleton` |
| `print_skeleton_summary(df)` | None | `main.cmd_skeleton` |

### core/validator.py Functions

| Function | Calls | Called By |
|----------|-------|-----------|
| `validate_dataset(df)` | `validate_columns_exist`, `validate_column_filled`, `_chk` | `main.cmd_validate` |
| `_chk(df, col, expected, errors)` | None | `validate_dataset` |
| `print_full_report(df)` | None | `main.cmd_validate` |
| `validate_columns_exist(df, columns)` | None | `validate_dataset` |
| `validate_column_filled(df, column, min_length)` | None | `validate_dataset` |

### core/parser.py Methods

| Method | Calls | Called By |
|--------|-------|-----------|
| `JSONParser.__init__` | None | `BaseAgent.__init__` |
| `parse_batch(raw, primary_key, all_keys)` | `_p1_direct`, `_p2_clean`, `_p3_fix`, `_p4_line`, `_p5_regex` | `ThreadPoolBatchProcessor._process_single_batch` |
| `_p1_direct(raw, primary_key)` | `json.loads` | `parse_batch` |
| `_p2_clean(raw, primary_key)` | `json.loads`, `clean_text` | `parse_batch` |
| `_p3_fix(raw, primary_key, all_keys)` | `json.loads`, `_fix_colons` | `parse_batch` |
| `_p4_line(raw, primary_key, all_keys)` | `json.loads` | `parse_batch` |
| `_p5_regex(raw, primary_key, all_keys)` | `re.findall`, `json.loads` | `parse_batch` |
| `parse_single(raw, primary_key, all_keys, min_length)` | `parse_batch` | `BaseAgent._single_generate` |
| `_fix_colons(s)` | None | `_p3_fix` |
| `clean_text(text)` | None | `_p2_clean` |

### core/client.py Methods

| Method | Calls | Called By |
|--------|-------|-----------|
| `APIClient.__init__` | `requests.Session` | `BaseAgent.__init__` |
| `call(prompt, system_prompt, temperature)` | `_call_chat_api`, `_call_responses_api` | `BaseAgent._call_batch`, `BaseAgent._single_generate` |
| `_call_chat_api(...)` | `_call_chat_sdk`, `_call_chat_raw` | `call` |
| `_call_chat_sdk(...)` | `openai.OpenAI.chat.completions.create` | `_call_chat_api` |
| `_handle_chat_stream_sdk(completion)` | None | `_call_chat_sdk` |
| `_call_chat_raw(...)` | `requests.Session.post` | `_call_chat_api` |
| `_handle_chat_stream_raw(response)` | None | `_call_chat_raw` |
| `_call_responses_api(...)` | `_call_responses_sdk`, `_call_responses_raw` | `call` |
| `_call_responses_sdk(...)` | `openai.OpenAI.responses.create` | `_call_responses_api` |
| `_handle_responses_stream_sdk(response)` | `_extract_responses_content` | `_call_responses_sdk` |
| `_extract_responses_content(response)` | None | `_handle_responses_stream_sdk` |
| `_call_responses_raw(...)` | `requests.Session.post` | `_call_responses_api` |
| `_handle_responses_stream_raw(response)` | None | `_call_responses_raw` |
| `_log_usage(completion)` | `_log_usage_obj`, `_log_usage_dict` | `_call_chat_sdk`, `_call_responses_sdk` |
| `_log_usage_obj(usage)` | None | `_log_usage` |
| `_log_usage_dict(usage)` | None | `_log_usage` |
| `_log_reasoning(reasoning_chunks)` | None | `_call_responses_sdk` |
| `call_chat(prompt, system_prompt, temperature)` | `call` | External |
| `call_responses(prompt, system_prompt, temperature)` | `call` | External |
| `get_stats()` | None | External |

---

## Agents Module Call Graph

### agents/task_config.py

| Class/Method | Calls | Called By |
|--------------|-------|-----------|
| `TaskConfig.__post_init__` | None | `TaskConfig.__init__` |
| `TaskRegistry.register(config)` | None | Task module initialization |
| `TaskRegistry.get(name)` | None | `DatasetPipeline.run_task`, `main.cmd_run` |
| `TaskRegistry.list_tasks()` | None | `main.cmd_tasks` |
| `TaskRegistry.all()` | None | `DisplayManager.show_tasks` |

### agents/base_agent.py Methods

| Method | Calls | Called By |
|--------|-------|-----------|
| `BaseAgent.__init__` | `APIClient.__init__`, `JSONParser.__init__` | `DatasetPipeline._fresh_task` |
| `_log(msg)` | None | Internal |
| `_log_init()` | None | `__init__` |
| `generate(skel)` | `_phase_full`, `_phase_retry`, `_phase_micro`, `_phase_single`, `_phase_fallback` | `DatasetPipeline._fresh_task` |
| `_phase_full(skel, result, label, total)` | `_call_batch`, `_find_gaps`, `_fill` | `generate` |
| `_phase_retry(skel, result, label, total)` | `_find_gaps`, `_call_batch`, `_fill` | `generate` |
| `_phase_micro(skel, result, label, total)` | `_find_gaps`, `_call_batch`, `_fill` | `generate` |
| `_phase_single(skel, result, label, total)` | `_find_gaps`, `_single_generate`, `_fill` | `generate` |
| `_phase_fallback(skel, result, label, total)` | `_find_gaps`, `_fill` | `generate` |
| `_call_batch(rows, label)` | `APIClient.call`, `JSONParser.parse_batch` | `_phase_full`, `_phase_retry`, `_phase_micro` |
| `_single_generate(row, label)` | `APIClient.call`, `JSONParser.parse_single` | `_phase_single` |
| `_fill(result, items, indices)` | `_extract_values`, `_apply_values`, `_check_dedup` | All phase methods |
| `_extract_values(item)` | None | `_fill` |
| `_apply_values(row, values)` | None | `_fill` |
| `_check_dedup(values)` | None | `_fill` |
| `_is_valid(values)` | None | Internal |
| `_is_row_filled(row)` | None | `DatasetPipeline._is_row_filled` |
| `get_stats()` | None | External |
| `load_existing_values(values)` | None | External |

### agents/tasks/*.py Functions

| File | Function | Calls | Called By |
|------|----------|-------|-----------|
| `text_task.py` | `build_batch_prompt(rows)` | None | `TaskConfig.batch_prompt_builder` |
| `text_task.py` | `build_single_prompt(row, variation)` | None | `TaskConfig.single_prompt_builder` |
| `text_task.py` | `build_fallback(row)` | None | `TaskConfig.fallback_builder` |
| `img_desc_task.py` | `build_batch_prompt(rows)` | None | `TaskConfig.batch_prompt_builder` |
| `img_desc_task.py` | `build_single_prompt(row, variation)` | None | `TaskConfig.single_prompt_builder` |
| `cta_task.py` | `build_batch_prompt(rows)` | None | `TaskConfig.batch_prompt_builder` |
| `cta_task.py` | `build_single_prompt(row, variation)` | None | `TaskConfig.single_prompt_builder` |
| `audience_task.py` | `build_batch_prompt(rows)` | None | `TaskConfig.batch_prompt_builder` |
| `audience_task.py` | `build_single_prompt(row)` | None | `TaskConfig.single_prompt_builder` |
| `audience_task.py` | `build_fallback(row)` | None | `TaskConfig.fallback_builder` |
| `prompt_gen.py` | `build_batch_prompt(rows)` | None | `TaskConfig.batch_prompt_builder` |
| `prompt_gen.py` | `build_single_prompt(row, variation)` | None | `TaskConfig.single_prompt_builder` |
| `prompt_gen.py` | `build_fallback(row)` | None | `TaskConfig.fallback_builder` |

---

## Pipeline Module Call Graph

### pipeline/progress.py Methods

| Method | Calls | Called By |
|--------|-------|-----------|
| `ProgressManager.__init__` | None | `DatasetPipeline.__init__` |
| `save(df, filled_count)` | `json.dump`, `df.to_csv` | `DatasetPipeline._run_batched` |
| `load()` | `json.load` | `DatasetPipeline.run_task`, `DatasetPipeline._resume_task` |
| `load_dataframe()` | `pd.read_csv` | `DatasetPipeline._resume_task` |
| `cleanup()` | `os.remove` | `main.cmd_clean` |
| `display_progress(progress)` | None | Internal |

### pipeline/thread_safe_progress.py Methods

| Method | Calls | Called By |
|--------|-------|-----------|
| `ThreadSafeProgressManager.__init__` | `threading.Thread` | `DatasetPipeline._run_batched` |
| `save_async(data)` | `queue.put` | `DatasetPipeline._run_batched` (callback) |
| `_writer_loop()` | `self._do_save` | Internal thread |
| `_do_save(data)` | `ProgressManager.save` | `_writer_loop` |
| `shutdown(timeout)` | `queue.join` | `DatasetPipeline._run_batched` |
| `wait_for_queue(timeout)` | `queue.join` | `shutdown` |

### pipeline/threading.py Classes

| Class | Method | Calls | Called By |
|-------|--------|-------|-----------|
| `Batch` | (dataclass) | None | `_create_batches` |
| `BatchResult` | (dataclass) | None | `_process_single_batch` |
| `SharedDeduplicationSet` | `try_add(value)` | None | `_process_single_batch` |
| `SharedDeduplicationSet` | `contains(value)` | None | Internal |
| `SharedDeduplicationSet` | `size()` | None | External |
| `RateLimiter` | `wait_if_needed()` | `time.sleep` | `_process_single_batch` |
| `ResultCollector` | `add_result(result)` | None | `_process_single_batch` |
| `ResultCollector` | `add_error(batch_idx, error)` | None | `_process_batches` |
| `ResultCollector` | `get_result(batch_idx)` | None | External |
| `ResultCollector` | `get_ordered_results()` | None | `process_all` |
| `ResultCollector` | `get_merged_rows()` | None | `process_all` |
| `ResultCollector` | `get_failed_batch_indices()` | None | External |
| `ResultCollector` | `get_success_count()` | None | External |
| `ThreadPoolBatchProcessor` | `__init__` | None | `DatasetPipeline._run_batched` |
| `ThreadPoolBatchProcessor` | `process_all(all_rows, batch_size, progress_callback)` | `_create_batches`, `_process_batches`, `get_ordered_results`, `get_merged_rows` | `DatasetPipeline._run_batched` |
| `ThreadPoolBatchProcessor` | `_create_batches(all_rows, batch_size)` | None | `process_all` |
| `ThreadPoolBatchProcessor` | `_process_batches(batches, collector)` | `ThreadPoolExecutor`, `_process_single_batch` | `process_all` |
| `ThreadPoolBatchProcessor` | `_process_single_batch(batch)` | `APIClient.call`, `JSONParser.parse_batch`, `SharedDeduplicationSet.try_add`, `RateLimiter.wait_if_needed` | `_process_batches` (via executor) |
| `ThreadPoolBatchProcessor` | `_report_errors(errors)` | None | `_process_batches` |

### pipeline/display.py Classes

| Class | Method | Calls | Called By |
|-------|--------|-------|-----------|
| `SpeedColumn` | `render(task)` | None | `create_progress` |
| `DisplayManager` | `__init__` | `Console` | `DatasetPipeline.__init__` |
| `DisplayManager` | `banner(text)` | `Console.print` | Various |
| `DisplayManager` | `header(text, style)` | `Console.print` | Various |
| `DisplayManager` | `success(message)` | `Console.print` | Various |
| `DisplayManager` | `error(message)` | `Console.print` | Various |
| `DisplayManager` | `warning(message)` | `Console.print` | Various |
| `DisplayManager` | `info(message)` | `Console.print` | Various |
| `DisplayManager` | `log(message, style)` | `Console.print` | Various |
| `DisplayManager` | `create_progress()` | `Progress`, `SpeedColumn` | `DatasetPipeline._run_batched` |
| `DisplayManager` | `create_simple_progress(description)` | `Progress` | Various |
| `DisplayManager` | `table(data, columns)` | `Table` | Various |
| `DisplayManager` | `key_value_table(data)` | `Table` | Various |
| `DisplayManager` | `task_banner(task)` | `banner` | `DatasetPipeline.run_task` |
| `DisplayManager` | `task_complete(task_name, duration)` | `Console.print` | `DatasetPipeline.run_task` |
| `DisplayManager` | `batch_summary(...)` | `Console.print` | `DatasetPipeline._run_batched` |
| `DisplayManager` | `phase_status(...)` | `Console.print` | `BaseAgent.generate` |
| `DisplayManager` | `progress_saved(...)` | `Console.print` | `DatasetPipeline._run_batched` |
| `DisplayManager` | `resume_prompt(progress)` | `inquirer.prompt` | `DatasetPipeline.run_task` |
| `DisplayManager` | `validation_result(is_valid, errors)` | `Console.print` | `main.cmd_validate` |
| `DisplayManager` | `distribution_table(data)` | `Table` | Various |
| `DisplayManager` | `skeleton_summary(df)` | `Console.print` | `main.cmd_skeleton` |
| `DisplayManager` | `file_saved(path, rows, cols, size_kb)` | `Console.print` | `DatasetPipeline._save_final` |
| `DisplayManager` | `file_loaded(path, rows, cols)` | `Console.print` | Various |
| `DisplayManager` | `spinner(message)` | `Spinner` | Various |
| `FakeSpinner` | `__enter__` | None | Context manager |
| `FakeSpinner` | `__exit__` | None | Context manager |
| `DisplayManager` | `show_tasks(tasks)` | `Table` | `main.cmd_tasks` |
| `DisplayManager` | `show_help(args)` | `Console.print` | `main.show_help` |
| `DisplayManager` | `show_status(progress_list)` | `Table` | `main.cmd_status` |
| `DisplayManager` | `final_summary(...)` | `Console.print` | Various |

### pipeline/orchestrator.py Methods

| Method | Calls | Called By |
|--------|-------|-----------|
| `DatasetPipeline.__init__` | `DisplayManager.__init__`, `ProgressManager.__init__` | `cmd_run`, `cmd_generate` |
| `_is_task_complete(df, task)` | `validate_column_filled` | `run_task` |
| `_count_filled(df, task)` | `_is_row_filled` | `run_task` |
| `_is_row_filled(row, column, min_length)` | `BaseAgent._is_row_filled` | `_count_filled` |
| `run_task(task_name, input_csv, force_restart, seed)` | `TaskRegistry.get`, `_is_task_complete`, `_fresh_task`, `_resume_task`, `_save_final`, `DisplayManager.task_banner`, `DisplayManager.task_complete`, `DisplayManager.resume_prompt` | `run_tasks` |
| `run_tasks(task_names, input_csv, force_restart, seed)` | `run_task` | `cmd_run` |
| `_fresh_task(task, input_csv, seed)` | `pd.read_csv`, `build_skeleton`, `BaseAgent.__init__`, `BaseAgent.generate`, `_run_batched`, `DebugTimer` | `run_task` |
| `_resume_task(task, progress)` | `ProgressManager.load`, `ProgressManager.load_dataframe`, `_run_batched`, `_fresh_task` | `run_task` |
| `_run_batched(task, df)` | `ThreadSafeProgressManager.__init__`, `ThreadPoolBatchProcessor.__init__`, `ThreadPoolBatchProcessor.process_all`, `DisplayManager.create_progress`, `ProgressManager.save`, `ThreadSafeProgressManager.shutdown` | `_fresh_task`, `_resume_task` |
| `_build_final_df(results, task)` | None | `_run_batched` |
| `_save_final(df, task_name)` | `df.to_csv`, `DisplayManager.file_saved` | `run_task` |

---

## Reverse Call Graph (Who Calls Whom)

### Functions Called By

| Function | Called By (Modules) |
|----------|---------------------|
| `build_skeleton(seed)` | `main.cmd_skeleton`, `DatasetPipeline._fresh_task` |
| `verify_skeleton(df)` | `main.cmd_skeleton` |
| `print_skeleton_summary(df)` | `main.cmd_skeleton` |
| `validate_dataset(df)` | `main.cmd_validate` |
| `validate_columns_exist(df, columns)` | `validate_dataset` |
| `validate_column_filled(df, column, min_length)` | `validate_dataset`, `DatasetPipeline._is_task_complete` |
| `print_full_report(df)` | `main.cmd_validate` |
| `APIClient.call(prompt, system_prompt, temperature)` | `BaseAgent._call_batch`, `BaseAgent._single_generate` |
| `JSONParser.parse_batch(raw, primary_key, all_keys)` | `ThreadPoolBatchProcessor._process_single_batch` |
| `JSONParser.parse_single(raw, primary_key, all_keys, min_length)` | `BaseAgent._single_generate` |
| `BaseAgent.generate(skel)` | `DatasetPipeline._fresh_task` |
| `TaskRegistry.get(name)` | `DatasetPipeline.run_task`, `main.cmd_run` |
| `TaskRegistry.list_tasks()` | `main.cmd_tasks` |
| `ProgressManager.save(df, filled_count)` | `DatasetPipeline._run_batched` |
| `ProgressManager.load()` | `DatasetPipeline.run_task`, `DatasetPipeline._resume_task` |
| `ProgressManager.load_dataframe()` | `DatasetPipeline._resume_task` |
| `ProgressManager.cleanup()` | `main.cmd_clean` |
| `ThreadPoolBatchProcessor.process_all(all_rows, batch_size, progress_callback)` | `DatasetPipeline._run_batched` |
| `DatasetPipeline.run_task(task_name, input_csv, force_restart, seed)` | `DatasetPipeline.run_tasks` |
| `DatasetPipeline.run_tasks(task_names, input_csv, force_restart, seed)` | `cmd_run` |

---

## Orphan Functions

Functions defined but never called internally (may be for external use or future):

| Function | File | Purpose |
|----------|------|---------|
| `get_retry_session()` | `utils.py` | HTTP session with retry (may be unused) |
| `set_verbose(enabled)` | `utils_verbose.py` | Set global verbose state |
| `is_verbose()` | `utils_verbose.py` | Check verbose state |
| `getCallerInfo(depth)` | `utils_verbose.py` | Get caller info for logging |
| `debug(msg, depth)` | `utils_verbose.py` | Debug logging |
| `debug_input(value, name, depth)` | `utils_verbose.py` | Debug input logging |
| `debug_output(value, name, depth)` | `utils_verbose.py` | Debug output logging |
| `debug_timing(label, depth)` | `utils_verbose.py` | Timing decorator |
| `DebugTimer.__init__` | `utils_verbose.py` | Timer context manager |
| `VerboseContext` | `utils_verbose.py` | Verbose context manager |
| `APIClient.call_chat(...)` | `core/client.py` | Convenience method |
| `APIClient.call_responses(...)` | `core/client.py` | Convenience method |
| `APIClient.get_stats()` | `core/client.py` | Get API statistics |
| `SharedDeduplicationSet.contains(value)` | `pipeline/threading.py` | Check if value exists |
| `SharedDeduplicationSet.size()` | `pipeline/threading.py` | Get set size |
| `ResultCollector.get_result(batch_idx)` | `pipeline/threading.py` | Get single batch result |
| `ResultCollector.get_failed_batch_indices()` | `pipeline/threading.py` | Get failed batches |
| `ResultCollector.get_success_count()` | `pipeline/threading.py` | Get success count |
| `ThreadSafeProgressManager.wait_for_queue(timeout)` | `pipeline/thread_safe_progress.py` | Wait for queue |
| `DisplayManager.spinner(message)` | `pipeline/display.py` | Create spinner |
| `DisplayManager.show_help(args)` | `pipeline/display.py` | Show help |
| `DisplayManager.show_status(progress_list)` | `pipeline/display.py` | Show status |
| `DisplayManager.final_summary(...)` | `pipeline/display.py` | Final summary |
| `get_available_csvs()` | `main.py` | List available CSVs |
| `show_available_csvs()` | `main.py` | Display available CSVs |
| `select_csv_interactive()` | `main.py` | Interactive CSV selection |
| `get_latest_dataset()` | `main.py` | Get most recent dataset |

---

## Execution Paths

### Path 1: Fresh Task Start

```
main() → cmd_run() → DatasetPipeline.run_tasks() → DatasetPipeline.run_task()
    → DatasetPipeline._fresh_task()
        → build_skeleton() OR pd.read_csv()
        → BaseAgent.__init__()
        → BaseAgent.generate()
            → _phase_full() → _call_batch() → APIClient.call() → JSONParser.parse_batch()
            → _phase_retry() → _call_batch() → APIClient.call() → JSONParser.parse_batch()
            → _phase_micro() → _call_batch() → APIClient.call() → JSONParser.parse_batch()
            → _phase_single() → _single_generate() → APIClient.call() → JSONParser.parse_single()
            → _phase_fallback()
        → DatasetPipeline._run_batched()
            → ThreadPoolBatchProcessor.process_all()
                → ThreadPoolExecutor._process_single_batch() (parallel)
                    → APIClient.call()
                    → JSONParser.parse_batch()
                → ResultCollector.get_merged_rows()
            → ProgressManager.save()
        → DatasetPipeline._save_final()
            → df.to_csv()
```

### Path 2: Resume Task

```
main() → cmd_run() → DatasetPipeline.run_tasks() → DatasetPipeline.run_task()
    → DatasetPipeline._resume_task()
        → ProgressManager.load()
        → ProgressManager.load_dataframe()
        → DatasetPipeline._run_batched()
            → ... (same as fresh task from this point)
```

### Path 3: Skeleton Generation

```
main() → cmd_skeleton()
    → build_skeleton()
        → _build_object_block_template()
        → _build_all_core_rows()
        → _build_triple_pool()
        → _build_audience_pool()
    → verify_skeleton()
        → _verify_grouping()
        → _chk()
    → print_skeleton_summary()
```

### Path 4: Validation

```
main() → cmd_validate()
    → pd.read_csv()
    → validate_dataset()
        → validate_columns_exist()
        → validate_column_filled()
        → _chk()
    → print_full_report()
```

### Path 5: Batch Processing (Thread Pool)

```
ThreadPoolBatchProcessor.process_all()
    → _create_batches()
        → Batch(idx, rows, size, primary_column)
    → _process_batches()
        → ThreadPoolExecutor(max_workers=N)
            → executor.submit(_process_single_batch, batch)
                → RateLimiter.wait_if_needed()
                → APIClient.call()
                    → _call_chat_api() OR _call_responses_api()
                → JSONParser.parse_batch()
                    → _p1_direct() → try json.loads
                    → _p2_clean() → strip markdown
                    → _p3_fix() → fix JSON errors
                    → _p4_line() → line by line
                    → _p5_regex() → regex extraction
                → SharedDeduplicationSet.try_add()
    → ResultCollector.get_merged_rows()