from utils.pipeline import full_pipeline

result = full_pipeline("test_expr.csv")

print("Normalized shape:", result["normalized"].shape)
print("Prediction preview:")
print(result["predictions"].head())

print("QC metrics:")
print(result["qc"])
