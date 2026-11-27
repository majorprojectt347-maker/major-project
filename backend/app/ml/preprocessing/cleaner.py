import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from typing import Dict, Any, Tuple, Optional

class DataCleaner:
    @staticmethod
    def inspect(df: pd.DataFrame) -> Dict[str, Any]:
        """Inspects dataframe and returns comprehensive quality report."""
        record_count = len(df)
        duplicate_count = int(df.duplicated().sum())
        
        columns_info = {}
        for col in df.columns:
            dtype = str(df[col].dtype)
            missing = int(df[col].isnull().sum())
            unique_count = int(df[col].nunique())
            col_type = "categorical"
            
            if pd.api.types.is_numeric_dtype(df[col]):
                col_type = "numerical"
                stats = {
                    "min": float(df[col].min()) if not df[col].empty and not pd.isna(df[col].min()) else None,
                    "max": float(df[col].max()) if not df[col].empty and not pd.isna(df[col].max()) else None,
                    "mean": float(df[col].mean()) if not df[col].empty and not pd.isna(df[col].mean()) else None,
                    "std": float(df[col].std()) if not df[col].empty and not pd.isna(df[col].std()) else None,
                }
            elif pd.api.types.is_datetime64_any_dtype(df[col]) or "time" in col.lower() or "date" in col.lower():
                col_type = "timestamp"
                stats = {}
            else:
                stats = {"unique_values": int(unique_count)}
                
            columns_info[col] = {
                "dtype": dtype,
                "type": col_type,
                "missing_count": missing,
                "missing_percentage": round((missing / max(record_count, 1)) * 100, 2),
                "unique_count": unique_count,
                "stats": stats
            }
            
        return {
            "record_count": record_count,
            "duplicate_count": duplicate_count,
            "columns": columns_info
        }

    @staticmethod
    def preprocess(
        df: pd.DataFrame,
        strategy: str = "mean",
        remove_duplicates: bool = True,
        normalize: bool = False,
        selected_features: Optional[list] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Preprocesses a copy of dataframe, never altering original."""
        clean_df = df.copy()
        ops_performed = []

        # 1. Duplicates
        initial_len = len(clean_df)
        if remove_duplicates:
            clean_df = clean_df.drop_duplicates()
            dropped_dups = initial_len - len(clean_df)
            if dropped_dups > 0:
                ops_performed.append(f"Removed {dropped_dups} duplicate records")

        # 2. Missing values
        for col in clean_df.columns:
            if clean_df[col].isnull().sum() > 0:
                if pd.api.types.is_numeric_dtype(clean_df[col]):
                    if strategy == "mean":
                        clean_df[col] = clean_df[col].fillna(clean_df[col].mean())
                        ops_performed.append(f"Filled missing in '{col}' using mean")
                    elif strategy == "median":
                        clean_df[col] = clean_df[col].fillna(clean_df[col].median())
                        ops_performed.append(f"Filled missing in '{col}' using median")
                    elif strategy == "interpolate":
                        clean_df[col] = clean_df[col].interpolate(method="linear")
                        ops_performed.append(f"Interpolated missing values in '{col}'")
                    elif strategy == "ffill":
                        clean_df[col] = clean_df[col].ffill().bfill()
                        ops_performed.append(f"Forward-filled missing values in '{col}'")
                    elif strategy == "drop":
                        clean_df = clean_df.dropna(subset=[col])
                        ops_performed.append(f"Dropped records with missing '{col}'")
                else:
                    clean_df[col] = clean_df[col].fillna("Unknown")
                    ops_performed.append(f"Imputed categorical missing in '{col}' with 'Unknown'")

        # 3. Timestamp parsing
        for col in clean_df.columns:
            if "time" in col.lower() or "date" in col.lower():
                try:
                    clean_df[col] = pd.to_datetime(clean_df[col])
                    ops_performed.append(f"Parsed datetime column '{col}'")
                except Exception:
                    pass

        # 4. Normalization
        if normalize:
            num_cols = clean_df.select_dtypes(include=[np.number]).columns.tolist()
            if num_cols:
                scaler = StandardScaler()
                clean_df[num_cols] = scaler.fit_transform(clean_df[num_cols])
                ops_performed.append(f"Standard-scaled numerical columns: {', '.join(num_cols)}")

        # 5. Feature selection
        if selected_features:
            keep_cols = [c for c in selected_features if c in clean_df.columns]
            clean_df = clean_df[keep_cols]
            ops_performed.append(f"Retained {len(keep_cols)} selected features")

        summary = {
            "initial_rows": initial_len,
            "final_rows": len(clean_df),
            "operations": ops_performed
        }
        return clean_df, summary
