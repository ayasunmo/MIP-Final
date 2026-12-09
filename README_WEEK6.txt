WEEK 6 CONTRIBUTION — EVALUATION INTEGRITY & PAIRED ERROR AUDIT

WHAT THIS ADDS
This is an independent audit layer for the team's saved Week 6 evidence.
It does not retrain or replace SVM/CNN models, alter checkpoints, or modify
team-owned model scripts. It checks all 27 metric rows against saved
per-image predictions, verifies the three evaluation views and image order,
recalculates confusion-matrix metrics, and performs paired bootstrap analysis
of the already-saved Test predictions.

FILES IN THIS PACKAGE
  scripts/fetch_week6_reference.py
  src/week6_evaluation_audit.py
  tests/test_week6_evaluation_audit.py
  reports/week6_evaluation_integrity_audit.md

INSTALL INTO YOUR EXISTING MIP-Final-Git REPOSITORY
1. Extract the contents of this ZIP directly into the ROOT of your existing
   MIP-Final-Git folder. The ZIP contains src/, tests/, reports/ and scripts/
   at its top level. Allow folders to merge; the filenames in this package
   are new and are not intended to replace existing team files.
2. In PowerShell, go to the repository root and confirm the branch:
       git branch --show-current
   It must show: preprocess
3. Add the downloaded reference folder to .gitignore so the 861 KB source
   prediction file is not duplicated in your branch:
       Add-Content .\.gitignore "`n# Downloaded Week 6 source snapshots`noutputs/team_week6_reference/"
4. Download the immutable Week 6 source files from the pinned svm commit:
       python .\scripts\fetch_week6_reference.py
   This step requires an internet connection.
5. Run the complete audit:
       python -m src.week6_evaluation_audit
   Default bootstrap uses 4,000 paired resamples. The script prints a status
   and writes three outputs under outputs/malika_week6_evaluation_audit/.
6. Run the tests:
       python -m pytest -q .\tests\test_week6_evaluation_audit.py
7. Review the generated JSON/CSV outputs and the report before committing.

EXPECTED OUTPUT FILES
  outputs/malika_week6_evaluation_audit/audit_report.json
  outputs/malika_week6_evaluation_audit/test_model_metrics_bootstrap.csv
  outputs/malika_week6_evaluation_audit/paired_model_comparisons.csv

WHAT THE AUDIT CAN AND CANNOT CLAIM
- It checks arithmetic, split sizes, per-image confusion matrices, identical
  index/label sequences, the source reproduction flags, checkpoint identity,
  and post-hoc paired error differences.
- Bootstrap intervals describe resampling variability on the existing fixed
  Test sample. They are not an untouched prospective generalization estimate.
- The audit does not establish patient-level independence or clinical validity.
- Because the saved CLAHE CNN used a different training recipe (more epochs,
  class weights and augmentation), the difference cannot be attributed to
  preprocessing alone.
- No model is retrained and no model checkpoint is changed.

GIT SAFETY
Only stage the new Week 6 contribution files and generated
outputs/malika_week6_evaluation_audit/ outputs. Do not stage
outputs/team_week6_reference/; it is intentionally ignored. Do not modify or
force-push svm or cnn. Commit and push only the preprocess branch.
