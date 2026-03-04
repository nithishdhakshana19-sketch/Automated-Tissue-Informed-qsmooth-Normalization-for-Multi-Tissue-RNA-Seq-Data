from utils.pipeline import full_pipeline

print("🚀 Running full pipeline test...")

result = full_pipeline("test_expr.csv")

print("✅ Normalized shape:", result["normalized"].shape)
print("✅ Predictions:")
print(result["predictions"].head())
print("✅ QC:", result["qc"])

print("🎉 PIPELINE PASSED")
