### 32.5a Technical failure during scoring (user's decision, 2026-12-24; written before any e1 test access, access log 245)

1. **Scope.** The scoring job (`STAGE=score`) crashes for a technical reason after it has written at least one e1
   access-log line. Technical reasons are out of memory, node failure, a kill by the system, or a filesystem error. No
   result, metric or prediction is ever a reason.
2. **Finished methods are final.** A method counts as finished when its summary file exists. Its outputs are kept
   unchanged and it is not scored again.
3. **The crashed method.** Its partial output folder is kept under a new name that carries the job id. Its file list and
   sha256 are recorded. Nothing in it is read or reported.
4. **The resubmitted job.** The crashed method and any unscored methods are scored once each, all five seeds, in one
   resubmitted job. Four conditions come first:
   1. A logged amendment of the code adds a resume mode to src/plus/e1.py. The mode accepts only the recorded finished
      methods and access-log count. The amendment is tested on CPU.
   2. A re-freeze writes a new final file. Every checkpoint, config, test cache and seal hash in it must equal
      docs/final_config_e1.md; only the code hashes change. The UNSEAL line is the same.
   3. A scoring rehearsal with the amended code passes.
   4. The user confirms.
5. **Reporting.** The crash is reported in docs/e1_results.md and in the manuscript's statement on test-set access:
   - the job, time and error;
   - the method that crashed and which of its seeds had finished;
   - the extra access-log line(s). The final count is 248 plus the number of crashed methods.
6. **A further crash** of the resubmitted job stops the run. Any further attempt needs a new decision by the user.
