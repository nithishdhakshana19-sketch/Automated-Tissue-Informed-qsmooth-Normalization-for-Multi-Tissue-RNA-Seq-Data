import shap
import pandas as pd
import numpy as np
from utils.markers import load_tier_markers

def explain_prediction(model, sample_expr, tissue):
    """Explain prediction using SHAP values with proper error handling"""
    try:
        explainer = shap.TreeExplainer(model)
        
        # Convert sample_expr to numpy array for SHAP
        sample_array = np.asarray(sample_expr.values).reshape(1, -1)
        
        # Get model's expected number of features
        if hasattr(model, 'n_features_in_'):
            n_expected = model.n_features_in_
        elif hasattr(model, 'feature_importances_'):
            n_expected = len(model.feature_importances_)
        else:
            n_expected = sample_array.shape[1]
        
        # Try to align features if model has feature names
        if hasattr(model, 'feature_names_in_'):
            expected_features = model.feature_names_in_
            # Create aligned expression series
            aligned_expr = pd.Series(0.0, index=expected_features)
            # Find common genes
            common = sample_expr.index.intersection(expected_features)
            if len(common) > 0:
                aligned_expr.loc[common] = sample_expr.loc[common]
            sample_array = aligned_expr.values.reshape(1, -1)
            sample_expr = aligned_expr
        else:
            # Ensure input matches expected number of features
            if sample_array.shape[1] != n_expected:
                if sample_array.shape[1] > n_expected:
                    # Truncate if too many features
                    sample_array = sample_array[:, :n_expected]
                    sample_expr = sample_expr.iloc[:n_expected]
                else:
                    # Pad with zeros if too few features
                    padding = np.zeros((1, n_expected - sample_array.shape[1]))
                    sample_array = np.hstack([sample_array, padding])
                    # Add padding to sample_expr index
                    padding_index = pd.Index([f"feature_{i}" for i in range(len(sample_expr), n_expected)])
                    sample_expr = pd.concat([sample_expr, pd.Series(0.0, index=padding_index)])
        
        # Compute SHAP values
        shap_result = explainer(sample_array)
    
        # Extract values from SHAP Explanation object
        if isinstance(shap_result, shap.Explanation):
            shap_values = shap_result.values
            if shap_values.ndim > 1:
                shap_values = shap_values[0]  # Get first sample
        else:
            shap_values = shap_result
            if isinstance(shap_values, (list, tuple)):
                shap_values = shap_values[0]
        
        # Convert to numpy array and flatten
        shap_values = np.asarray(shap_values)
        if shap_values.ndim > 1:
            shap_values = shap_values.flatten()
        
        # Ensure shap_values matches the length of sample_expr
        n_features = len(sample_expr)
        if len(shap_values) != n_features:
            if len(shap_values) > n_features:
                shap_values = shap_values[:n_features]
            else:
                shap_values = np.pad(shap_values, (0, n_features - len(shap_values)), 'constant', constant_values=0)

        # Create DataFrame
        df = pd.DataFrame({
            "gene": sample_expr.index,
            "expression": sample_expr.values,
            "shap_value": shap_values
        }).sort_values("shap_value", ascending=False)

        # marker overlay
        try:
            df["tier_A"] = df["gene"].isin(load_tier_markers(tissue, "tier_A"))
            df["tier_B"] = df["gene"].isin(load_tier_markers(tissue, "tier_B"))
            df["tier_C"] = df["gene"].isin(load_tier_markers(tissue, "tier_C"))
        except Exception:
            # If marker loading fails, set all to False
            df["tier_A"] = False
            df["tier_B"] = False
            df["tier_C"] = False

        summary = {
            "top_gene": df.iloc[0]["gene"],
            "tier_A_hits": int(df["tier_A"].sum()),
            "tier_B_hits": int(df["tier_B"].sum()),
            "tier_C_hits": int(df["tier_C"].sum()),
        }

        return df.head(30), summary
    
    except Exception as e:
        # Return error information
        error_df = pd.DataFrame({
            "gene": sample_expr.index[:10],
            "expression": sample_expr.values[:10],
            "shap_value": [0.0] * min(10, len(sample_expr))
        })
        error_summary = {
            "error": str(e),
            "message": "Failed to generate SHAP explanation"
        }
        return error_df, error_summary
