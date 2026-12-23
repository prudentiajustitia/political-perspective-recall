# Anonymous publication

This repository is the standalone publication tree. Its Git history starts
with an anonymous initial commit; no earlier working history is included.
The companion ZIP contains the publication files without `.git`, caches,
credentials, private audit reports or source archives.

1. Use this folder or its supplied ZIP as the upload source. Keep manuscript
   working directories and preservation archives separate.
2. Use an anonymous review hosting route. A public repository owned by a
   personal account can reveal authorship even when file contents are anonymous.
3. Inspect the final review URL while signed out, including the downloadable
   files. Confirm it serves this snapshot rather than an earlier version.
4. Link that exact anonymous snapshot from the paper. Keep the documented
   manuscript differences visible until reconciled.

Local verification does not create or update a remote repository. The local
repository has no configured remote. Do not copy an old `.git` directory into it.
When making later commits, retain an anonymous local author identity during
review. Author-identifying citation metadata can be added after review.

GitHub software/data CI runs tests and offline analysis checks. Its separate
alignment report lists known manuscript differences; `make paper-check` remains
the strict completeness gate. Report output is written using GitHub's documented
[job summary interface](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-commands#adding-a-job-summary).
