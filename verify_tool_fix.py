
import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path

# Set project root
TOOL_ROOT = Path(r"c:\RNAseq_TissueAware_Normalization\RNAseq_TissueAware_Tool")
os.chdir(TOOL_ROOT)
sys.path.insert(0, str(TOOL_ROOT))

# Create dummy input data
# The models expect 999 genes. We can get the names from the LR model.
import joblib
lr_model = joblib.load(TOOL_ROOT / "models" / "lr_tissue_model.joblib")
genes = lr_model.feature_names_in_

# Create a dummy expression matrix
dummy_expr = pd.DataFrame(
    np.random.randn(3, 999),
    columns=genes,
    index=["S1", "S2", "S3"]
)
dummy_path = TOOL_ROOT / "test_dummy.csv"
dummy_expr.to_csv(dummy_path)

print(f"Created dummy data with {len(genes)} genes.")

from inference import TissueAwareInference

try:
    print("Initializing engine...")
    engine = TissueAwareInference(skip_qsmooth=True) # Skip QSmooth to avoid R dependency
    
    print("Running' inference...")
    # This will trigger rough_tissue_predict which I fixed
    result = engine.run(str(dummy_path))
    
    print("\n✅ Tool Inference Successful!")
    print("Predictions:")
    print(result["predictions"])
    
except Exception as e:
    print(f"\n❌ Tool Inference Failed: {e}")
    import traceback
    traceback.print_exc()
finally:
    if dummy_path.exists():
        os.remove(dummy_path)
