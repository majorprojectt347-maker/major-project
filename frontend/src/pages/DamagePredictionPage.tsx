import React, { useState, useEffect, useCallback } from 'react';
import { platformService } from '../services/api';
import {
  Play,
  Activity,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Wrench,
  RefreshCw,
  ArrowRight,
  Cpu,
  Thermometer,
  ShieldAlert
} from 'lucide-react';

interface DamagePredictionPageProps {
  onNavigateToModelPerformance?: () => void;
  modelsRefreshKey?: number;
}

type WorkflowMode = 'classification' | 'forecasting';

const KNOWN_FEATURE_META: Record<
  string,
  { label: string; step: string; hint?: string; defaultValue: string; min?: number; max?: number }
> = {
  temperature_c: {
    label: 'Temperature (°C)',
    step: '0.1',
    hint: 'Equipment sensor temperature in °C',
    defaultValue: '34.5'
  },
  temperature: {
    label: 'Temperature (°C)',
    step: '0.1',
    hint: 'Equipment sensor temperature in °C',
    defaultValue: '34.5'
  },
  ambient_temperature_c: {
    label: 'Ambient Temperature (°C)',
    step: '0.5',
    hint: 'Surrounding ambient temperature in °C',
    defaultValue: '24.0'
  },
  continuous_operating_hours: {
    label: 'Continuous Operating Hours (h)',
    step: '0.5',
    hint: 'Must be ≥ 0 hours',
    defaultValue: '8.0',
    min: 0
  },
  total_operating_hours: {
    label: 'Total Operating Hours (h)',
    step: '1',
    hint: 'Cumulative operating hours (≥ 0)',
    defaultValue: '1200',
    min: 0
  },
  hours_since_last_maintenance: {
    label: 'Hours Since Last Maintenance (h)',
    step: '1',
    hint: 'Elapsed hours since last service (≥ 0)',
    defaultValue: '250',
    min: 0
  },
  average_load_percentage: {
    label: 'Average Load Percentage (%)',
    step: '1',
    hint: 'Valid range: 0% to 100%',
    defaultValue: '65',
    min: 0,
    max: 100
  },
  load_percentage: {
    label: 'Load Percentage (%)',
    step: '1',
    hint: 'Valid range: 0% to 100%',
    defaultValue: '65',
    min: 0,
    max: 100
  },
  it_load_percent: {
    label: 'IT Load Percentage (%)',
    step: '1',
    hint: 'Valid range: 0% to 100%',
    defaultValue: '65',
    min: 0,
    max: 100
  }
};

const formatFeatureLabel = (featureName: string): string => {
  if (KNOWN_FEATURE_META[featureName]) {
    return KNOWN_FEATURE_META[featureName].label;
  }
  return featureName
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
};

const formatTrainingDate = (isoString?: string): string => {
  if (!isoString) return 'Unknown date';
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) return 'Unknown date';
  return parsed.toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric'
  });
};

const formatModelOptionLabel = (model: any): string => {
  const algo = (model.algorithm || 'unknown').toUpperCase().replace('_', ' ');
  const dataset = model.dataset_name || 'Unknown Dataset';
  const trainedAt = formatTrainingDate(model.created_at);
  const target = model.target_column || model.task_type || 'N/A';
  const targetType = model.task_type === 'regression' ? 'Forecasting' : 'Classification';
  return `${model.name} | ${algo} | ${dataset} | ${trainedAt} | ${targetType}: ${target}`;
};

export const DamagePredictionPage: React.FC<DamagePredictionPageProps> = ({
  onNavigateToModelPerformance,
  modelsRefreshKey = 0
}) => {
  const [workflow, setWorkflow] = useState<WorkflowMode>('classification');
  const [allModels, setAllModels] = useState<any[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);
  const [loadingModels, setLoadingModels] = useState(true);

  const [selectedModelId, setSelectedModelId] = useState<number | null>(null);
  const [machineId, setMachineId] = useState('M001');
  const [featureInputs, setFeatureInputs] = useState<Record<string, string>>({});
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});

  // Forecasting (LSTM) state
  const [forecastDatasetId, setForecastDatasetId] = useState<number | null>(null);
  const [horizonMinutes, setHorizonMinutes] = useState<number>(60);
  const [sequenceLength, setSequenceLength] = useState<number>(10);
  const [timeAnchor, setTimeAnchor] = useState<'live' | 'dataset'>('live');
  const [forecastResult, setForecastResult] = useState<any>(null);

  const [predicting, setPredicting] = useState(false);
  const [prediction, setPrediction] = useState<any>(null);
  const [recentPredictions, setRecentPredictions] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);

  const classificationModels = allModels.filter(
    (m) =>
      m.task_type === 'classification' &&
      ['random_forest', 'xgboost'].includes(m.algorithm) &&
      Array.isArray(m.feature_columns) &&
      m.feature_columns.length > 0
  );

  const forecastingModels = allModels.filter(
    (m) => m.task_type === 'regression' && m.algorithm === 'lstm'
  );

  const activeModels = workflow === 'classification' ? classificationModels : forecastingModels;
  const selectedModel = activeModels.find((m) => m.id === selectedModelId) || null;

  const loadData = useCallback(async () => {
    try {
      setLoadingModels(true);
      const [modelList, datasetList, recents] = await Promise.all([
        platformService.getModels(),
        platformService.getDatasets(),
        platformService.getRecentPredictions()
      ]);
      setAllModels(Array.isArray(modelList) ? modelList : []);
      setDatasets(Array.isArray(datasetList) ? datasetList : []);
      setRecentPredictions(Array.isArray(recents) ? recents : []);
    } catch (err: any) {
      console.error(err);
      setError(err?.response?.data?.detail || 'Failed to load trained models from backend.');
    } finally {
      setLoadingModels(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData, modelsRefreshKey]);

  // Refresh model list when returning to browser tab
  useEffect(() => {
    const handleFocus = () => {
      loadData();
    };
    window.addEventListener('focus', handleFocus);
    return () => window.removeEventListener('focus', handleFocus);
  }, [loadData]);

  // Keep selectedModelId valid for the active workflow
  useEffect(() => {
    if (activeModels.length === 0) {
      setSelectedModelId(null);
      return;
    }
    const stillValid = activeModels.some((m) => m.id === selectedModelId);
    if (!stillValid) {
      setSelectedModelId(activeModels[0].id);
    }
  }, [workflow, allModels, selectedModelId]);

  // Sync dynamic telemetry inputs when selected classification model changes
  useEffect(() => {
    if (workflow !== 'classification' || !selectedModel) {
      return;
    }
    const cols: string[] = selectedModel.feature_columns || [];
    setFeatureInputs((prev) => {
      const next: Record<string, string> = {};
      cols.forEach((col) => {
        if (prev[col] !== undefined && prev[col] !== '') {
          next[col] = prev[col];
        } else {
          next[col] = KNOWN_FEATURE_META[col]?.defaultValue ?? '';
        }
      });
      return next;
    });
    setFieldErrors({});
  }, [workflow, selectedModel]);

  // Sync LSTM forecasting defaults when selected forecasting model changes
  useEffect(() => {
    if (workflow !== 'forecasting' || !selectedModel) {
      return;
    }
    if (selectedModel.dataset_id) {
      setForecastDatasetId(selectedModel.dataset_id);
    } else if (datasets.length > 0 && !forecastDatasetId) {
      setForecastDatasetId(datasets[0].id);
    }
    const modelSeqLen =
      selectedModel.hyperparameters?.sequence_length ??
      selectedModel.metrics?.sequence_length;
    if (typeof modelSeqLen === 'number' && modelSeqLen >= 4) {
      setSequenceLength(modelSeqLen);
    }
    setFieldErrors({});
  }, [workflow, selectedModel, datasets, forecastDatasetId]);

  const handleWorkflowChange = (nextWorkflow: WorkflowMode) => {
    setWorkflow(nextWorkflow);
    setError(null);
    setFieldErrors({});
  };

  const applyPreset = (temp: number, hours: number, load: number) => {
    if (!selectedModel || workflow !== 'classification') return;
    const cols: string[] = selectedModel.feature_columns || [];
    const updated = { ...featureInputs };
    cols.forEach((col) => {
      const lower = col.toLowerCase();
      if (lower.includes('ambient')) {
        updated[col] = updated[col] || '24.0';
      } else if (lower.includes('temp')) {
        updated[col] = String(temp);
      } else if (lower.includes('continuous') || lower.includes('operating_hour')) {
        updated[col] = String(hours);
      } else if (lower.includes('load')) {
        updated[col] = String(load);
      }
    });
    setFeatureInputs(updated);
    setFieldErrors({});
  };

  const validateClassificationInputs = (): Record<string, number> | null => {
    if (!selectedModel) {
      setError('No compatible trained classification model is selected.');
      return null;
    }

    const errors: Record<string, string> = {};
    if (!machineId.trim()) {
      errors.machineId = 'Machine Asset ID is required.';
    }

    const cols: string[] = selectedModel.feature_columns || [];
    if (cols.length === 0) {
      setError('Selected model has no configured training features.');
      return null;
    }

    const numericFeatures: Record<string, number> = {};
    cols.forEach((col) => {
      const raw = (featureInputs[col] ?? '').trim();
      if (raw === '') {
        errors[col] = `${formatFeatureLabel(col)} is required.`;
        return;
      }
      const val = Number(raw);
      if (Number.isNaN(val) || !Number.isFinite(val)) {
        errors[col] = `${formatFeatureLabel(col)} must be a valid number.`;
        return;
      }
      const meta = KNOWN_FEATURE_META[col];
      if (meta?.min !== undefined && val < meta.min) {
        errors[col] = `${formatFeatureLabel(col)} must be at least ${meta.min}.`;
        return;
      }
      if (meta?.max !== undefined && val > meta.max) {
        errors[col] = `${formatFeatureLabel(col)} must be at most ${meta.max}.`;
        return;
      }
      numericFeatures[col] = val;
    });

    setFieldErrors(errors);
    if (Object.keys(errors).length > 0) {
      setError('Please fix the highlighted telemetry fields before running prediction.');
      return null;
    }
    return numericFeatures;
  };

  const handlePredictClassification = async () => {
    const validatedFeatures = validateClassificationInputs();
    if (!validatedFeatures || !selectedModel) return;

    try {
      setPredicting(true);
      setError(null);
      const res = await platformService.createPrediction({
        model_id: selectedModel.id,
        dataset_id: selectedModel.dataset_id,
        machine_id: machineId.trim(),
        features: validatedFeatures
      });
      setPrediction(res);
      const recents = await platformService.getRecentPredictions();
      setRecentPredictions(Array.isArray(recents) ? recents : []);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Prediction failed.');
    } finally {
      setPredicting(false);
    }
  };

  const handleRunForecast = async () => {
    if (!selectedModel) {
      setError('No compatible trained LSTM model is selected.');
      return;
    }
    const errors: Record<string, string> = {};
    if (!forecastDatasetId) {
      errors.forecastDatasetId = 'Please select a dataset for forecasting.';
    }
    if (!Number.isFinite(sequenceLength) || sequenceLength < 4 || sequenceLength > 100) {
      errors.sequenceLength = 'Sequence length must be between 4 and 100.';
    }
    setFieldErrors(errors);
    if (Object.keys(errors).length > 0) {
      setError('Please fix the highlighted forecasting parameters.');
      return;
    }

    try {
      setPredicting(true);
      setError(null);
      const res = await platformService.getTemperatureForecast({
        dataset_id: forecastDatasetId as number,
        machine_id: machineId.trim() || undefined,
        model_id: selectedModel.id,
        horizon_minutes: horizonMinutes,
        sequence_length: sequenceLength,
        time_anchor: timeAnchor
      });
      setForecastResult(res);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Temperature forecasting failed.');
    } finally {
      setPredicting(false);
    }
  };

  const isClassification = workflow === 'classification';

  return (
    <div className="space-y-6 w-full max-w-full min-w-0">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 min-w-0">
        <div className="min-w-0">
          <h2 className="text-2xl font-bold text-slate-900 tracking-tight break-words">
            Equipment Damage & Risk Prediction
          </h2>
          <p className="text-sm text-slate-500 mt-0.5 break-words">
            Run equipment condition classification (Random Forest / XGBoost) or temperature forecasting (LSTM) using trained models
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={loadData}
            disabled={loadingModels}
            className="px-3 py-2 bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 rounded-lg text-xs font-semibold shadow-sm transition inline-flex items-center space-x-1.5"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loadingModels ? 'animate-spin' : ''}`} />
            <span>Refresh Models</span>
          </button>
          {onNavigateToModelPerformance && (
            <button
              type="button"
              onClick={onNavigateToModelPerformance}
              className="px-3.5 py-2 bg-slate-900 hover:bg-slate-800 text-white rounded-lg text-xs font-semibold shadow-sm transition inline-flex items-center space-x-1.5"
            >
              <Cpu className="w-3.5 h-3.5" />
              <span>Model Performance</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Workflow Selector */}
      <div className="bg-white p-2 rounded-xl border border-slate-200 shadow-sm grid grid-cols-1 sm:grid-cols-2 gap-2">
        <button
          type="button"
          onClick={() => handleWorkflowChange('classification')}
          className={`flex items-center justify-center space-x-2 px-4 py-2.5 rounded-lg text-xs font-semibold transition ${
            isClassification
              ? 'bg-blue-600 text-white shadow-sm'
              : 'bg-slate-50 text-slate-600 hover:bg-slate-100'
          }`}
        >
          <ShieldAlert className="w-4 h-4 shrink-0" />
          <span>Equipment Condition Classification (RF / XGBoost)</span>
        </button>
        <button
          type="button"
          onClick={() => handleWorkflowChange('forecasting')}
          className={`flex items-center justify-center space-x-2 px-4 py-2.5 rounded-lg text-xs font-semibold transition ${
            !isClassification
              ? 'bg-blue-600 text-white shadow-sm'
              : 'bg-slate-50 text-slate-600 hover:bg-slate-100'
          }`}
        >
          <Thermometer className="w-4 h-4 shrink-0" />
          <span>Temperature Forecasting & Warnings (LSTM)</span>
        </button>
      </div>

      {/* Model Selection & Empty State */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4 min-w-0">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 min-w-0">
          <div className="min-w-0">
            <label
              htmlFor="damageModelSelect"
              className="text-sm font-semibold text-slate-800 block"
            >
              {isClassification
                ? 'Select Trained Classification Model'
                : 'Select Trained LSTM Forecasting Model'}
            </label>
            <p className="text-xs text-slate-500">
              {isClassification
                ? 'Only successfully trained Random Forest and XGBoost classifiers are listed'
                : 'Only successfully trained LSTM temperature forecasting models are listed'}
            </p>
          </div>
        </div>

        {loadingModels ? (
          <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-500 flex items-center space-x-2">
            <RefreshCw className="w-4 h-4 animate-spin text-blue-600" />
            <span>Loading trained models from backend...</span>
          </div>
        ) : activeModels.length === 0 ? (
          <div className="p-4 bg-amber-50 border border-amber-200 text-amber-900 rounded-xl text-xs flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
            <div className="flex items-start space-x-2.5 min-w-0">
              <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
              <div className="min-w-0">
                <p className="font-semibold">
                  {isClassification
                    ? 'No compatible classification models found.'
                    : 'No compatible LSTM temperature forecasting models found.'}
                </p>
                <p className="text-amber-800 mt-0.5">
                  {isClassification
                    ? 'Train a Random Forest or XGBoost classifier on labelled data in Model Performance before running equipment risk predictions.'
                    : 'Train an LSTM model on time-series temperature data in Model Performance before running temperature forecasts.'}
                </p>
              </div>
            </div>
            {onNavigateToModelPerformance && (
              <button
                type="button"
                onClick={onNavigateToModelPerformance}
                className="px-3.5 py-2 bg-amber-600 hover:bg-amber-700 text-white rounded-lg text-xs font-semibold shadow-sm transition inline-flex items-center space-x-1.5 shrink-0"
              >
                <span>Train Model in Model Performance</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        ) : (
          <div className="min-w-0">
            <select
              id="damageModelSelect"
              name="damageModelSelect"
              value={selectedModelId ?? ''}
              onChange={(e) => setSelectedModelId(e.target.value ? Number(e.target.value) : null)}
              className="w-full min-w-0 p-2.5 border border-slate-200 rounded-lg bg-slate-50 text-xs font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              {activeModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {formatModelOptionLabel(m)}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {/* Telemetry / Forecast Input Form */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4 min-w-0">
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2 min-w-0">
          <h3 className="text-sm font-semibold text-slate-800">
            {isClassification ? 'Operational Telemetry Input' : 'Forecast Configuration'}
          </h3>

          {isClassification && selectedModel && (
            <div className="flex flex-wrap items-center gap-2 text-[11px]">
              <span className="text-slate-400 font-medium">Quick Presets:</span>
              <button
                type="button"
                onClick={() => applyPreset(26.5, 4.0, 40)}
                className="px-2.5 py-1 bg-emerald-50 text-emerald-700 hover:bg-emerald-100 border border-emerald-200 rounded font-medium transition"
              >
                Nominal (&lt;30°C)
              </button>
              <button
                type="button"
                onClick={() => applyPreset(34.5, 14.0, 70)}
                className="px-2.5 py-1 bg-amber-50 text-amber-700 hover:bg-amber-100 border border-amber-200 rounded font-medium transition"
              >
                Warning (35°C)
              </button>
              <button
                type="button"
                onClick={() => applyPreset(43.5, 22.0, 90)}
                className="px-2.5 py-1 bg-rose-50 text-rose-700 hover:bg-rose-100 border border-rose-200 rounded font-medium transition"
              >
                Risk (&gt;40°C)
              </button>
            </div>
          )}
        </div>

        {isClassification ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs min-w-0">
            <div className="min-w-0">
              <label htmlFor="damageMachineInput" className="font-medium text-slate-700 block mb-1">
                Machine Asset ID <span className="text-rose-500">*</span>
              </label>
              <input
                id="damageMachineInput"
                name="damageMachineInput"
                type="text"
                value={machineId}
                onChange={(e) => {
                  setMachineId(e.target.value);
                  if (fieldErrors.machineId) {
                    setFieldErrors((prev) => ({ ...prev, machineId: '' }));
                  }
                }}
                className={`w-full min-w-0 p-2.5 border rounded-lg bg-slate-50 font-medium ${
                  fieldErrors.machineId ? 'border-rose-400 bg-rose-50/40' : 'border-slate-200'
                }`}
                placeholder="e.g. M001"
              />
              {fieldErrors.machineId && (
                <span className="text-[11px] text-rose-600 mt-1 block">{fieldErrors.machineId}</span>
              )}
            </div>

            {selectedModel ? (
              (selectedModel.feature_columns || []).map((feat: string) => {
                const meta = KNOWN_FEATURE_META[feat];
                const inputId = `telemetry-${feat}`;
                const errText = fieldErrors[feat];
                return (
                  <div key={feat} className="min-w-0">
                    <label htmlFor={inputId} className="font-medium text-slate-700 block mb-1">
                      {formatFeatureLabel(feat)} <span className="text-rose-500">*</span>
                    </label>
                    <input
                      id={inputId}
                      name={feat}
                      type="number"
                      step={meta?.step ?? 'any'}
                      min={meta?.min}
                      max={meta?.max}
                      value={featureInputs[feat] ?? ''}
                      onChange={(e) => {
                        const val = e.target.value;
                        setFeatureInputs((prev) => ({ ...prev, [feat]: val }));
                        if (fieldErrors[feat]) {
                          setFieldErrors((prev) => ({ ...prev, [feat]: '' }));
                        }
                      }}
                      className={`w-full min-w-0 p-2.5 border rounded-lg bg-slate-50 font-medium ${
                        errText ? 'border-rose-400 bg-rose-50/40' : 'border-slate-200'
                      }`}
                      placeholder={`Enter ${formatFeatureLabel(feat)}`}
                    />
                    {errText ? (
                      <span className="text-[11px] text-rose-600 mt-1 block">{errText}</span>
                    ) : meta?.hint ? (
                      <span className="text-[10px] text-slate-400 mt-1 block">{meta.hint}</span>
                    ) : (
                      <span className="text-[10px] text-slate-400 mt-1 block">
                        Training feature: <code className="font-mono">{feat}</code>
                      </span>
                    )}
                  </div>
                );
              })
            ) : (
              <div className="md:col-span-1 flex items-center text-slate-400 text-xs p-2.5 bg-slate-50 border border-dashed border-slate-200 rounded-lg">
                Select or train a classification model to load its required telemetry features.
              </div>
            )}
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs min-w-0">
            <div className="min-w-0">
              <label htmlFor="forecastDatasetSelect" className="font-medium text-slate-700 block mb-1">
                Dataset <span className="text-rose-500">*</span>
              </label>
              <select
                id="forecastDatasetSelect"
                value={forecastDatasetId ?? ''}
                onChange={(e) => {
                  setForecastDatasetId(e.target.value ? Number(e.target.value) : null);
                  if (fieldErrors.forecastDatasetId) {
                    setFieldErrors((prev) => ({ ...prev, forecastDatasetId: '' }));
                  }
                }}
                className="w-full min-w-0 p-2.5 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              >
                <option value="">Select dataset...</option>
                {datasets.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    {ds.original_name} ({ds.record_count} rows)
                  </option>
                ))}
              </select>
              {fieldErrors.forecastDatasetId && (
                <span className="text-[11px] text-rose-600 mt-1 block">{fieldErrors.forecastDatasetId}</span>
              )}
            </div>

            <div className="min-w-0">
              <label htmlFor="forecastMachineInput" className="font-medium text-slate-700 block mb-1">
                Machine Asset ID (Optional)
              </label>
              <input
                id="forecastMachineInput"
                type="text"
                value={machineId}
                onChange={(e) => setMachineId(e.target.value)}
                className="w-full min-w-0 p-2.5 border border-slate-200 rounded-lg bg-slate-50 font-medium"
                placeholder="e.g. M001 (leave blank for first machine)"
              />
            </div>

            <div className="min-w-0">
              <label htmlFor="forecastHorizonSelect" className="font-medium text-slate-700 block mb-1">
                Forecast Horizon
              </label>
              <select
                id="forecastHorizonSelect"
                value={horizonMinutes}
                onChange={(e) => setHorizonMinutes(Number(e.target.value))}
                className="w-full min-w-0 p-2.5 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              >
                <option value={15}>15 Minutes Ahead</option>
                <option value={30}>30 Minutes Ahead</option>
                <option value={45}>45 Minutes Ahead</option>
                <option value={60}>60 Minutes Ahead</option>
              </select>
            </div>

            <div className="min-w-0">
              <label htmlFor="forecastSeqInput" className="font-medium text-slate-700 block mb-1">
                Sequence Length (Steps)
              </label>
              <input
                id="forecastSeqInput"
                type="number"
                min={4}
                max={100}
                value={sequenceLength}
                onChange={(e) => setSequenceLength(Number(e.target.value) || 10)}
                className="w-full min-w-0 p-2.5 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              />
              {fieldErrors.sequenceLength && (
                <span className="text-[11px] text-rose-600 mt-1 block">{fieldErrors.sequenceLength}</span>
              )}
            </div>

            <div className="min-w-0">
              <label htmlFor="forecastAnchorSelect" className="font-medium text-slate-700 block mb-1">
                Timestamp Anchor
              </label>
              <select
                id="forecastAnchorSelect"
                value={timeAnchor}
                onChange={(e) => setTimeAnchor(e.target.value as 'live' | 'dataset')}
                className="w-full min-w-0 p-2.5 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              >
                <option value="live">Live Current Time</option>
                <option value="dataset">Dataset Last Timestamp</option>
              </select>
            </div>
          </div>
        )}

        <div className="pt-2 flex flex-col sm:flex-row sm:justify-end gap-2">
          {isClassification ? (
            <button
              type="button"
              onClick={handlePredictClassification}
              disabled={predicting || !selectedModel}
              className="w-full sm:w-auto px-5 py-2.5 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 disabled:cursor-not-allowed text-white text-xs font-semibold rounded-lg shadow transition inline-flex items-center justify-center space-x-2"
            >
              {predicting ? <Activity className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 fill-white" />}
              <span>{predicting ? 'Evaluating Model Inference...' : 'Evaluate Equipment Risk'}</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={handleRunForecast}
              disabled={predicting || !selectedModel || !forecastDatasetId}
              className="w-full sm:w-auto px-5 py-2.5 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 disabled:cursor-not-allowed text-white text-xs font-semibold rounded-lg shadow transition inline-flex items-center justify-center space-x-2"
            >
              {predicting ? <Activity className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 fill-white" />}
              <span>{predicting ? 'Running LSTM Forecast...' : 'Run Temperature Forecast'}</span>
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="p-3.5 bg-rose-50 border border-rose-200 text-rose-800 rounded-lg text-xs break-words">
          {error}
        </div>
      )}

      {/* Classification Prediction Output Card */}
      {isClassification && prediction && (
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-5 min-w-0">
          <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2 border-b border-slate-100 pb-4">
            <div className="min-w-0">
              <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
                Asset Prediction Result {prediction.model_name ? `• ${prediction.model_name}` : ''}
              </span>
              <h3 className="text-lg font-bold text-slate-900 mt-0.5">Machine: {prediction.machine_id}</h3>
              {(prediction.damage_category || prediction.risk_level) && (
                <p className="text-xs text-slate-600 mt-1">
                  {prediction.damage_category && (
                    <span>Damage Category: <strong className="text-slate-800">{prediction.damage_category}</strong></span>
                  )}
                  {prediction.damage_category && prediction.risk_level && <span className="mx-1.5">•</span>}
                  {prediction.risk_level && (
                    <span>Risk Level: <strong className="text-slate-800">{prediction.risk_level}</strong></span>
                  )}
                </p>
              )}
            </div>
            <div className="shrink-0">
              {prediction.predicted_condition?.toLowerCase().includes('high') ? (
                <span className="px-3 py-1.5 rounded-lg text-xs font-bold bg-rose-100 text-rose-700 border border-rose-300 inline-flex items-center space-x-1.5">
                  <XCircle className="w-4 h-4" />
                  <span>{prediction.predicted_condition}</span>
                </span>
              ) : prediction.predicted_condition?.toLowerCase().includes('warn') ? (
                <span className="px-3 py-1.5 rounded-lg text-xs font-bold bg-amber-100 text-amber-700 border border-amber-300 inline-flex items-center space-x-1.5">
                  <AlertTriangle className="w-4 h-4" />
                  <span>{prediction.predicted_condition}</span>
                </span>
              ) : (
                <span className="px-3 py-1.5 rounded-lg text-xs font-bold bg-emerald-100 text-emerald-700 border border-emerald-300 inline-flex items-center space-x-1.5">
                  <CheckCircle2 className="w-4 h-4" />
                  <span>{prediction.predicted_condition}</span>
                </span>
              )}
            </div>
          </div>

          {/* Probabilities Breakdown */}
          {prediction.probabilities && Object.keys(prediction.probabilities).length > 0 && (
            <div>
              <span className="text-xs font-semibold text-slate-700 block mb-2">Class Prediction Confidence</span>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                {Object.entries(prediction.probabilities).map(([cond, prob]: [string, any]) => {
                  const pNum = typeof prob === 'number' ? prob : parseFloat(prob) || 0;
                  const isHigh = cond.toLowerCase().includes('high');
                  const isWarn = cond.toLowerCase().includes('warn');
                  return (
                    <div key={cond} className="p-3 bg-slate-50 border border-slate-200/80 rounded-lg">
                      <div className="flex justify-between text-slate-600 mb-1">
                        <span className="font-medium">{cond}</span>
                        <span className="font-mono font-bold">{(pNum * 100).toFixed(1)}%</span>
                      </div>
                      <div className="w-full bg-slate-200 h-1.5 rounded-full overflow-hidden">
                        <div
                          className={`h-full ${isHigh ? 'bg-rose-500' : isWarn ? 'bg-amber-400' : 'bg-emerald-500'}`}
                          style={{ width: `${Math.min(100, Math.max(0, pNum * 100))}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Contributing Features */}
          {prediction.contributing_features?.length > 0 && (
            <div>
              <span className="text-xs font-semibold text-slate-700 block mb-2">Top Influential Telemetry Factors</span>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                {prediction.contributing_features.map((item: any, idx: number) => (
                  <div key={idx} className="p-3 bg-slate-50 rounded-lg border border-slate-200/60 min-w-0">
                    <span className="text-slate-500 block text-[11px] uppercase tracking-wider truncate">
                      {formatFeatureLabel(item.feature)}
                    </span>
                    <div className="mt-1 flex items-baseline justify-between gap-2">
                      <span className="text-base font-bold text-slate-800 font-mono">{String(item.value)}</span>
                      <span className="text-[11px] text-blue-600 font-semibold shrink-0">
                        Importance: {(item.importance * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Actionable Engineering Recommendation */}
          <div className="p-4 bg-slate-50/80 rounded-xl border border-slate-200 space-y-1.5">
            <div className="flex items-center space-x-2 text-xs font-bold text-slate-800">
              <Wrench className="w-4 h-4 text-blue-600 shrink-0" />
              <span>Recommended Engineering Protocol</span>
            </div>
            <p className="text-xs text-slate-600 leading-relaxed pl-6">
              {prediction.maintenance_recommendation}
            </p>
          </div>
        </div>
      )}

      {/* LSTM Temperature Forecasting Output Card */}
      {!isClassification && forecastResult && (
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-5 min-w-0">
          <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2 border-b border-slate-100 pb-4">
            <div className="min-w-0">
              <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
                LSTM Temperature Forecast • {forecastResult.model_name || 'LSTM'}
              </span>
              <h3 className="text-lg font-bold text-slate-900 mt-0.5">
                Machine: {forecastResult.machine_id} (Current: {forecastResult.current_temperature}°C)
              </h3>
            </div>
            <div className="text-xs text-slate-500 shrink-0">
              Thresholds: Normal &lt;{forecastResult.thresholds?.normal_max}°C | Warning &lt;{forecastResult.thresholds?.warning_max}°C
            </div>
          </div>

          {Array.isArray(forecastResult.forecast_steps) && forecastResult.forecast_steps.length > 0 && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
              {forecastResult.forecast_steps.map((step: any) => {
                const isHigh = step.predicted_condition === 'High Risk';
                const isWarn = step.predicted_condition === 'Warning';
                return (
                  <div
                    key={step.step}
                    className="p-3.5 bg-slate-50 border border-slate-200 rounded-lg flex items-center justify-between gap-2"
                  >
                    <div className="min-w-0">
                      <span className="font-semibold text-slate-800 block">
                        +{step.horizon_minutes} min ({step.timestamp})
                      </span>
                      <span className="text-slate-500 font-mono text-sm font-bold">
                        {step.predicted_temperature}°C
                      </span>
                    </div>
                    <span
                      className={`px-2.5 py-1 rounded text-[11px] font-semibold shrink-0 ${
                        isHigh
                          ? 'bg-rose-100 text-rose-700'
                          : isWarn
                          ? 'bg-amber-100 text-amber-700'
                          : 'bg-emerald-100 text-emerald-700'
                      }`}
                    >
                      {step.predicted_condition}
                    </span>
                  </div>
                );
              })}
            </div>
          )}

          {Array.isArray(forecastResult.warnings) && forecastResult.warnings.length > 0 && (
            <div className="space-y-2">
              <span className="text-xs font-semibold text-slate-700 block">Threshold-Based Predictive Warnings</span>
              {forecastResult.warnings.map((w: any, idx: number) => (
                <div
                  key={w.id ?? idx}
                  className="p-3.5 bg-amber-50 border border-amber-200 rounded-lg text-xs text-amber-900 space-y-1"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 font-semibold">
                    <span>
                      {w.risk_category} at +{w.forecast_horizon_minutes}m ({w.predicted_temperature}°C ≥ {w.threshold_crossed}°C)
                    </span>
                    <span className="text-[11px] font-mono">{w.expected_crossing_time}</span>
                  </div>
                  <p className="text-amber-800 leading-relaxed">{w.recommended_action}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Recent Predictions Table */}
      {recentPredictions.length > 0 && (
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden min-w-0">
          <div className="p-4 border-b border-slate-100 flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-800">Recent Online Prediction Log</h3>
              <p className="text-xs text-slate-500">
                Historical telemetry risk evaluations processed by trained classification models
              </p>
            </div>
            <span className="text-xs text-slate-400 font-medium">{recentPredictions.length} records</span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                <tr>
                  <th className="py-2.5 px-4 font-semibold">Asset ID</th>
                  <th className="py-2.5 px-4 font-semibold">Model</th>
                  <th className="py-2.5 px-4 font-semibold">Predicted Condition</th>
                  <th className="py-2.5 px-4 font-semibold">Temperature</th>
                  <th className="py-2.5 px-4 font-semibold">Operating Hours</th>
                  <th className="py-2.5 px-4 font-semibold">Anomaly Flag</th>
                  <th className="py-2.5 px-4 font-semibold">Timestamp</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {recentPredictions.map((r: any) => {
                  const isHigh = r.predicted_condition?.toLowerCase().includes('high');
                  const isWarn = r.predicted_condition?.toLowerCase().includes('warn');
                  const tempVal = r.input_features?.temperature_c ?? r.input_features?.temperature;
                  const hoursVal = r.input_features?.continuous_operating_hours;
                  return (
                    <tr key={r.id} className="hover:bg-slate-50">
                      <td className="py-2.5 px-4 font-semibold text-slate-800">{r.machine_id}</td>
                      <td className="py-2.5 px-4 text-slate-600">
                        {r.model_name ? `${r.model_name} (${(r.algorithm || '').toUpperCase()})` : 'N/A'}
                      </td>
                      <td className="py-2.5 px-4">
                        <span
                          className={`px-2 py-0.5 rounded text-[11px] font-semibold ${
                            isHigh
                              ? 'bg-rose-100 text-rose-700'
                              : isWarn
                              ? 'bg-amber-100 text-amber-700'
                              : 'bg-emerald-100 text-emerald-700'
                          }`}
                        >
                          {r.predicted_condition}
                        </span>
                      </td>
                      <td className="py-2.5 px-4 font-mono">
                        {tempVal !== undefined && tempVal !== null ? `${tempVal}°C` : 'N/A'}
                      </td>
                      <td className="py-2.5 px-4 font-mono">
                        {hoursVal !== undefined && hoursVal !== null ? `${hoursVal}h` : 'N/A'}
                      </td>
                      <td className="py-2.5 px-4">
                        {r.anomaly_detected ? (
                          <span className="text-rose-600 font-semibold inline-flex items-center space-x-1">
                            <AlertTriangle className="w-3.5 h-3.5" />
                            <span>Risk Flagged</span>
                          </span>
                        ) : (
                          <span className="text-emerald-600 font-semibold inline-flex items-center space-x-1">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            <span>Nominal</span>
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-4 text-slate-400">
                        {new Date(r.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
