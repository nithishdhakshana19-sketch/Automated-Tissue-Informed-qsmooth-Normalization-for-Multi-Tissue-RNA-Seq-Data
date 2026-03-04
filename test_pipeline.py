from utils.pipeline_qsmooth import qsmooth_pipeline

df = qsmooth_pipeline(
    expr_csv="test_expr.csv",
    group_csv="test_groups.csv",
    out_dir="test_output"
)

print(df.shape)
print(df.iloc[:3, :5])
