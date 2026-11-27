import pandas as pd
import numpy as np

class FeatureEngineer:
    @staticmethod
    def generate_temperature_features(df: pd.DataFrame, temp_col: str = "temperature_c", ambient_col: str = "ambient_temperature_c", load_col: str = "load_percentage", time_col: str = "timestamp") -> pd.DataFrame:
        """Generates domain-specific features for temperature-based sensor monitoring."""
        data = df.copy()
        
        # Sort chronologically if timestamp exists to prevent data leakage
        if time_col in data.columns:
            data[time_col] = pd.to_datetime(data[time_col])
            data = data.sort_values(by=[time_col]).reset_index(drop=True)
            
        if temp_col in data.columns:
            # Rolling window features
            data["temp_rolling_mean_4"] = data[temp_col].rolling(window=4, min_periods=1).mean()
            data["temp_rolling_std_4"] = data[temp_col].rolling(window=4, min_periods=1).std().fillna(0)
            data["temp_rolling_min_4"] = data[temp_col].rolling(window=4, min_periods=1).min()
            data["temp_rolling_max_4"] = data[temp_col].rolling(window=4, min_periods=1).max()

            # Rate of change & lag features
            data["temp_change_rate"] = data[temp_col].diff().fillna(0)
            data["temp_lag_1"] = data[temp_col].shift(1).fillna(data[temp_col].iloc[0] if len(data) > 0 else 0)
            data["temp_lag_2"] = data[temp_col].shift(2).fillna(data[temp_col].iloc[0] if len(data) > 0 else 0)

        # Environmental difference & load interaction
        if temp_col in data.columns and ambient_col in data.columns:
            data["temp_ambient_diff"] = data[temp_col] - data[ambient_col]

        if temp_col in data.columns and load_col in data.columns:
            data["temp_load_ratio"] = data[temp_col] / (data[load_col] + 1.0)
            data["thermal_stress_index"] = (data[temp_col] * data[load_col]) / 100.0

        return data

    @staticmethod
    def generate_operating_hours_features(df: pd.DataFrame) -> pd.DataFrame:
        """Generates domain-specific features for equipment operating-hours monitoring."""
        data = df.copy()

        cont_col = "continuous_operating_hours"
        tot_col = "total_operating_hours"
        maint_col = "hours_since_last_maintenance"
        load_col = "average_load_percentage"

        if cont_col in data.columns and tot_col in data.columns:
            data["continuous_to_total_ratio"] = data[cont_col] / (data[tot_col] + 1.0)

        if maint_col in data.columns and tot_col in data.columns:
            data["maintenance_interval_ratio"] = data[maint_col] / (data[tot_col] + 1.0)

        if cont_col in data.columns and load_col in data.columns:
            # Combined operating-load exposure
            data["operating_load_exposure"] = (data[cont_col] * data[load_col]) / 100.0

        if maint_col in data.columns and load_col in data.columns:
            # Maintenance wear indicator
            data["maintenance_wear_indicator"] = (data[maint_col] * data[load_col]) / 100.0

        return data
