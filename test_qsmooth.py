from utils.qsmooth_runner import run_qsmooth

run_qsmooth(
    expr_csv="test_expr.csv",
    group_csv="test_groups.csv",
    out_csv="test_out.csv"
)

print("QSmooth completed")
