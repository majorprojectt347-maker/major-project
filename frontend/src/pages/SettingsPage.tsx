import React, { useState, useEffect } from 'react';
import { platformService } from '../services/api';
import {
  Settings,
  Save,
  CheckCircle2,
  Thermometer,
  Clock,
  RotateCcw,
  RefreshCw,
  Cpu,
  Database,
  Info
} from 'lucide-react';

export const SettingsPage: React.FC = () => {
  const [temperature, setTemperature] = useState({
    normal_max: 30.0,
    warning_max: 40.0,
    high_risk_min: 40.0
  });

  const [operatingHours, setOperatingHours] = useState({
    continuous_hours_warning: 12.0,
    continuous_hours_high_risk: 20.0,
    total_hours_warning: 5000.0,
    total_hours_high_risk: 8000.0,
    maintenance_interval_warning: 1000.0,
    maintenance_interval_high_risk: 2000.0
  });

  const [saving, setSaving] = useState(false);
  const [syncing, setSyncing] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [syncDetails, setSyncDetails] = useState<{ datasets: string[]; models: string[] } | null>(null);

  useEffect(() => {
    loadSettings();
  }, []);

  const loadSettings = async () => {
    try {
      const data = await platformService.getSettings();
      if (data.temperature) setTemperature(data.temperature);
      if (data.operating_hours) setOperatingHours(data.operating_hours);
    } catch (err) {
      console.error(err);
    }
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      setSaving(true);
      setMessage(null);
      setSyncDetails(null);
      const res = await platformService.updateSettings({
        temperature,
        operating_hours: operatingHours
      });
      setMessage(res.message || 'Threshold configurations updated successfully and applied across all modules.');
      if (res.recalibrated_datasets || res.retrained_models) {
        setSyncDetails({
          datasets: res.recalibrated_datasets || [],
          models: res.retrained_models || []
        });
      }
    } catch (err) {
      console.error(err);
    } finally {
      setSaving(false);
    }
  };

  const handleSyncModels = async () => {
    try {
      setSyncing(true);
      setMessage(null);
      setSyncDetails(null);
      const res = await platformService.syncModels();
      setMessage(res.message || 'Models and datasets synchronized successfully with active safety thresholds.');
      if (res.recalibrated_datasets || res.retrained_models) {
        setSyncDetails({
          datasets: res.recalibrated_datasets || [],
          models: res.retrained_models || []
        });
      }
    } catch (err) {
      console.error(err);
    } finally {
      setSyncing(false);
    }
  };

  const handleResetDefaults = () => {
    setTemperature({
      normal_max: 30.0,
      warning_max: 40.0,
      high_risk_min: 40.0
    });
    setOperatingHours({
      continuous_hours_warning: 12.0,
      continuous_hours_high_risk: 20.0,
      total_hours_warning: 5000.0,
      total_hours_high_risk: 8000.0,
      maintenance_interval_warning: 1000.0,
      maintenance_interval_high_risk: 2000.0
    });
  };

  return (
    <div className="space-y-6 max-w-4xl">
      {/* Header */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <h2 className="text-2xl font-bold text-slate-900 tracking-tight">System & Monitoring Settings</h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Customize rule-based safety thresholds, operating time limits, and automatically synchronize ML models
          </p>
        </div>

        <button
          type="button"
          onClick={handleSyncModels}
          disabled={syncing || saving}
          className="px-4 py-2 bg-indigo-50 hover:bg-indigo-100 text-indigo-700 border border-indigo-200 rounded-lg text-xs font-semibold shadow-sm transition inline-flex items-center space-x-1.5"
        >
          <RefreshCw className={`w-4 h-4 ${syncing ? 'animate-spin' : ''}`} />
          <span>{syncing ? 'Synchronizing Models...' : 'Sync & Retrain Models'}</span>
        </button>
      </div>

      {message && (
        <div className="p-4 bg-emerald-50 border border-emerald-200 text-emerald-900 rounded-xl text-xs space-y-2">
          <div className="flex items-center space-x-2 font-semibold">
            <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
            <span>{message}</span>
          </div>
          {syncDetails && (syncDetails.datasets.length > 0 || syncDetails.models.length > 0) && (
            <div className="text-[11px] text-emerald-800 pl-6 space-y-1">
              {syncDetails.datasets.length > 0 && (
                <div>• Recalibrated Datasets: {syncDetails.datasets.join(', ')}</div>
              )}
              {syncDetails.models.length > 0 && (
                <div>• Retrained ML Models: {syncDetails.models.join(', ')}</div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Info notice about automatic model synchronization */}
      <div className="p-3.5 bg-blue-50/70 border border-blue-200 text-blue-900 rounded-xl text-xs flex items-start space-x-2.5">
        <Info className="w-4 h-4 text-blue-600 mt-0.5 shrink-0" />
        <div>
          <span className="font-semibold">Automatic Model Re-alignment:</span> Whenever you modify temperature or operating hours thresholds, the platform automatically re-labels all historical sensor observations and retrains existing classification models (Random Forest, XGBoost) and LSTM forecast boundaries so that your models always reflect your updated safety limits.
        </div>
      </div>

      <form onSubmit={handleSave} className="space-y-6">
        {/* Temperature Thresholds Card */}
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-4">
          <div className="flex items-center space-x-2.5 border-b border-slate-100 pb-3">
            <Thermometer className="w-5 h-5 text-blue-600" />
            <div>
              <h3 className="text-sm font-semibold text-slate-900">Temperature Safety Boundaries (°C)</h3>
              <p className="text-xs text-slate-500">Configurable thermal limit bands for machine overheating warnings and high-risk flags</p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            <div>
              <label htmlFor="normalMaxInput" className="font-semibold text-slate-700 block mb-1">
                Normal Condition Upper Ceiling (°C)
              </label>
              <input
                id="normalMaxInput"
                name="normalMaxInput"
                type="number"
                step="0.5"
                value={temperature.normal_max}
                onChange={(e) => setTemperature({ ...temperature, normal_max: parseFloat(e.target.value) || 0 })}
                className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              />
              <span className="text-[11px] text-slate-500 mt-1 block">Default: Below 30.0°C (Normal: &lt;30°C, Warning: 30–40°C)</span>
            </div>

            <div>
              <label htmlFor="warningMaxInput" className="font-semibold text-slate-700 block mb-1">
                High Risk Condition Threshold (°C)
              </label>
              <input
                id="warningMaxInput"
                name="warningMaxInput"
                type="number"
                step="0.5"
                value={temperature.warning_max}
                onChange={(e) => {
                  const val = parseFloat(e.target.value) || 0;
                  setTemperature({ ...temperature, warning_max: val, high_risk_min: val });
                }}
                className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              />
              <span className="text-[11px] text-slate-500 mt-1 block">Default: Above 40.0°C (Risk)</span>
            </div>
          </div>
        </div>

        {/* Operating Hours Thresholds Card */}
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-4">
          <div className="flex items-center space-x-2.5 border-b border-slate-100 pb-3">
            <Clock className="w-5 h-5 text-indigo-600" />
            <div>
              <h3 className="text-sm font-semibold text-slate-900">Operating Hours & Duty Cycle Limits</h3>
              <p className="text-xs text-slate-500">Continuous runtime duration caps and preventive maintenance service intervals</p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            <div>
              <label htmlFor="contHoursWarnInput" className="font-semibold text-slate-700 block mb-1">Continuous Hours Warning Threshold (h)</label>
              <input
                id="contHoursWarnInput"
                name="contHoursWarnInput"
                type="number"
                value={operatingHours.continuous_hours_warning}
                onChange={(e) => setOperatingHours({ ...operatingHours, continuous_hours_warning: parseFloat(e.target.value) || 0 })}
                className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              />
              <span className="text-[11px] text-slate-500 mt-1 block">Default: 12.0 hours continuous run</span>
            </div>

            <div>
              <label htmlFor="contHoursRiskInput" className="font-semibold text-slate-700 block mb-1">Continuous Hours High Risk Threshold (h)</label>
              <input
                id="contHoursRiskInput"
                name="contHoursRiskInput"
                type="number"
                value={operatingHours.continuous_hours_high_risk}
                onChange={(e) => setOperatingHours({ ...operatingHours, continuous_hours_high_risk: parseFloat(e.target.value) || 0 })}
                className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              />
              <span className="text-[11px] text-slate-500 mt-1 block">Default: 20.0 hours continuous run</span>
            </div>

            <div>
              <label htmlFor="totalHoursWarnInput" className="font-semibold text-slate-700 block mb-1">Total Lifetime Hours Warning (h)</label>
              <input
                id="totalHoursWarnInput"
                name="totalHoursWarnInput"
                type="number"
                value={operatingHours.total_hours_warning}
                onChange={(e) => setOperatingHours({ ...operatingHours, total_hours_warning: parseFloat(e.target.value) || 0 })}
                className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              />
              <span className="text-[11px] text-slate-500 mt-1 block">Default: 5000.0 hours</span>
            </div>

            <div>
              <label htmlFor="totalHoursRiskInput" className="font-semibold text-slate-700 block mb-1">Total Lifetime Hours High Risk (h)</label>
              <input
                id="totalHoursRiskInput"
                name="totalHoursRiskInput"
                type="number"
                value={operatingHours.total_hours_high_risk}
                onChange={(e) => setOperatingHours({ ...operatingHours, total_hours_high_risk: parseFloat(e.target.value) || 0 })}
                className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              />
              <span className="text-[11px] text-slate-500 mt-1 block">Default: 8000.0 hours</span>
            </div>

            <div>
              <label htmlFor="maintWarnInput" className="font-semibold text-slate-700 block mb-1">Maintenance Interval Warning (h)</label>
              <input
                id="maintWarnInput"
                name="maintWarnInput"
                type="number"
                value={operatingHours.maintenance_interval_warning}
                onChange={(e) => setOperatingHours({ ...operatingHours, maintenance_interval_warning: parseFloat(e.target.value) || 0 })}
                className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              />
              <span className="text-[11px] text-slate-500 mt-1 block">Default: 1000.0 hours since last service</span>
            </div>

            <div>
              <label htmlFor="maintRiskInput" className="font-semibold text-slate-700 block mb-1">Maintenance Interval High Risk (h)</label>
              <input
                id="maintRiskInput"
                name="maintRiskInput"
                type="number"
                value={operatingHours.maintenance_interval_high_risk}
                onChange={(e) => setOperatingHours({ ...operatingHours, maintenance_interval_high_risk: parseFloat(e.target.value) || 0 })}
                className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              />
              <span className="text-[11px] text-slate-500 mt-1 block">Default: 2000.0 hours since last service</span>
            </div>
          </div>
        </div>

        {/* Action Buttons */}
        <div className="flex justify-between items-center pt-2">
          <button
            type="button"
            onClick={handleResetDefaults}
            className="px-4 py-2 border border-slate-200 text-slate-600 hover:bg-slate-50 rounded-lg text-xs font-semibold transition flex items-center space-x-1.5"
          >
            <RotateCcw className="w-4 h-4" />
            <span>Reset to Safe Defaults</span>
          </button>

          <button
            type="submit"
            disabled={saving || syncing}
            className="px-5 py-2.5 bg-blue-600 hover:bg-blue-700 text-white rounded-lg text-xs font-semibold shadow transition flex items-center space-x-2"
          >
            <Save className="w-4 h-4" />
            <span>{saving ? 'Updating & Synchronizing...' : 'Save Settings & Update Models'}</span>
          </button>
        </div>
      </form>
    </div>
  );
};
