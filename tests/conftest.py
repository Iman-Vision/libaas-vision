import os

# Tests must not depend on a developer's configs/local.yaml (paths, trained weights).
os.environ["LIBAAS_IGNORE_LOCAL_CONFIG"] = "1"
