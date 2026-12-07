Files:
  data_preprocessing.py  - preprocessing utilities + Preprocessor (with toggles)
  models.py              - survival models, tuning, ensemble, risk scaling
  main.py                - pipeline entrypoint

Run:
  python main.py

Examples:
  python main.py --outlier_method iqr
  python main.py --power_transform_method yeo-johnson
  python main.py --kbest_k 2000
