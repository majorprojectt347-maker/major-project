import React, { useState, useEffect } from 'react';
import { platformService } from '../services/api';
import {
  Cpu,
  Play,
  Activity,
  Trash2,
  CheckCircle2,
  BarChart2,
  GitCompare,
  TrendingUp,
  Clock,
  Calendar,
  Layers,
  AlertTriangle
} from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  LineChart,
  Line
} from 'recharts';

interface ModelPerformancePageProps {
  onModelTrained?: () => void;
}

export const ModelPerformancePage: React.FC<ModelPerformancePageProps> = ({ onModelTrained }) => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [models, setModels] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null);
  const [selectedDatasetDetail, setSelectedDatasetDetail] = useState<any>(null);

  // Training workflow & form state
  const [trainingMode, setTrainingMode] = useState<'classification' | 'forecasting'>('classification');
  const [modelName, setModelName] = useState('Random Forest Condition Classifier');
  const [algorithm, setAlgorithm] = useState('random_forest'); // random_forest, xgboost | lstm
  const [targetColumn, setTargetColumn] = useState('');
  const [availableCols, setAvailableCols] = useState<string[]>([]);
  const [eligibleTargetCols, setEligibleTargetCols] = useState<string[]>([]);
  const [eligibleFeatureCols, setEligibleFeatureCols] = useState<string[]>([]);
  const [featureColumns, setFeatureColumns] = useState<string[]>([]);
  const [testSize, setTestSize] = useState(0.2);
  const [sequenceLength, setSequenceLength] = useState(10);
  const [nEstimators, setNEstimators] = useState(100);
  const [epochs, setEpochs] = useState(15);

  const [training, setTraining] = useState(false);
  const [selectedModel, setSelectedModel] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async () => {
    try {
      const [dsList, mList] = await Promise.all([
        platformService.getDatasets(),
        platformService.getModels()
      ]);
      setDatasets(dsList);
      setModels(mList);

      if (dsList.length > 0 && !selectedDatasetId) {
        const preferred =
          dsList.find((d: any) => (d.eligible_classification_targets || []).length > 0) || dsList[0];
        setSelectedDatasetId(preferred.id);
        const fullDs = await platformService.getDataset(preferred.id);
        setSelectedDatasetDetail(fullDs);
        inspectDatasetCols(fullDs, trainingMode);
      }
      if (mList.length > 0 && !selectedModel) {
        setSelectedModel(mList[0]);
      }
    } catch (err) {
      console.error(err);
    }
  };

  const handleDatasetChange = async (dsId: number) => {
    setSelectedDatasetId(dsId);
    setError(null);
    try {
      const ds = await platformService.getDataset(dsId);
      setSelectedDatasetDetail(ds);
      inspectDatasetCols(ds, trainingMode);
    } catch (err) {
      console.error(err);
    }
  };

  const inspectDatasetCols = (ds: any, mode: 'classification' | 'forecasting') => {
    const columnsMeta = ds?.column_info?.columns || {};
    const cols = Object.keys(columnsMeta);
    setAvailableCols(cols);

    const numCols = cols.filter((c) => {
      const meta = columnsMeta[c];
      return (
        meta?.type === 'numerical' &&
        (meta?.unique_count ?? 0) > 0 &&
        !c.toLowerCase().includes('id')
      );
    });
    setEligibleFeatureCols(numCols);

    if (mode === 'classification') {
      const catTargets = cols.filter((c) => {
        const meta = columnsMeta[c];
        return (
          meta?.type === 'categorical' &&
          (meta?.unique_count ?? 0) >= 2 &&
          (meta?.unique_count ?? 0) <= 20 &&
          !c.toLowerCase().endsWith('id')
        );
      });
      setEligibleTargetCols(catTargets);
      const preferredTarget =
        catTargets.find((c) => c.toLowerCase().includes('condition') || c.toLowerCase().includes('label')) ||
        catTargets[0] ||
        '';
      setTargetColumn(preferredTarget);
      setFeatureColumns(numCols.filter((c) => c !== preferredTarget).slice(0, 4));
    } else {
      setEligibleTargetCols(numCols);
      const candTarget =
        numCols.find((c) => c.toLowerCase().includes('temp') && !c.toLowerCase().includes('ambient')) ||
        numCols[0] ||
        '';
      setTargetColumn(candTarget);
      setFeatureColumns(numCols.slice(0, 4));
    }
  };

  const handleTrainingModeChange = (mode: 'classification' | 'forecasting') => {
    setTrainingMode(mode);
    setError(null);
    if (mode === 'classification') {
      setAlgorithm('random_forest');
      setModelName('Random Forest Condition Classifier');
    } else {
      setAlgorithm('lstm');
      setModelName('LSTM Temperature Forecaster');
    }
    if (selectedDatasetDetail) {
      inspectDatasetCols(selectedDatasetDetail, mode);
    }
  };

  const toggleFeature = (col: string) => {
    if (featureColumns.includes(col)) {
      if (featureColumns.length === 1) return;
      setFeatureColumns(featureColumns.filter((c) => c !== col));
    } else {
      setFeatureColumns([...featureColumns, col]);
    }
  };

  const handleTrain = async () => {
    if (!selectedDatasetId || !targetColumn || featureColumns.length === 0) return;
    try {
      setTraining(true);
      setError(null);
      const res = await platformService.trainModel({
        dataset_id: selectedDatasetId,
        name: modelName,
        algorithm,
        task_type: trainingMode === 'forecasting' ? 'regression' : 'classification',
        target_column: targetColumn,
        feature_columns: featureColumns,
        hyperparameters: { n_estimators: nEstimators, epochs: epochs },
        test_size: testSize,
        sequence_length: sequenceLength
      });
      setSelectedModel(res);
      await loadData();
      onModelTrained?.();
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Training failed.');
    } finally {
      setTraining(false);
    }
  };

  const handleDeleteModel = async (id: number) => {
    if (!confirm('Delete this trained model artifact?')) return;
    try {
      await platformService.deleteModel(id);
      if (selectedModel?.id === id) setSelectedModel(null);
      loadData();
    } catch (err) {
      console.error(err);
    }
  };

  const metrics = selectedModel?.metrics || {};

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold text-slate-900 tracking-tight">Model Performance & Training Studio</h2>
        <p className="text-sm text-slate-500 mt-0.5">Train and evaluate TensorFlow/Keras LSTM sequential predictors, Random Forest, and XGBoost classifiers</p>
      </div>

      {/* Training Configuration Form */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <h3 className="text-sm font-semibold text-slate-800 flex items-center space-x-2">
            <Cpu className="w-4 h-4 text-blue-600" />
            <span>Model Architecture &amp; Training Parameters</span>
          </h3>

          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-1 text-xs">
            <button
              type="button"
              onClick={() => handleTrainingModeChange('classification')}
              className={`px-3 py-1.5 rounded-md font-semibold transition ${
                trainingMode === 'classification'
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Equipment Condition Classification (RF / XGBoost)
            </button>
            <button
              type="button"
              onClick={() => handleTrainingModeChange('forecasting')}
              className={`px-3 py-1.5 rounded-md font-semibold transition ${
                trainingMode === 'forecasting'
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Temperature Forecasting (LSTM)
            </button>
          </div>
        </div>

        {trainingMode === 'classification' && eligibleTargetCols.length === 0 && selectedDatasetId && (
          <div className="p-3.5 bg-amber-50 border border-amber-200 text-amber-900 rounded-lg text-xs flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
            <div className="flex items-start space-x-2">
              <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
              <span>
                The selected dataset does not contain a categorical target column with at least 2 distinct classes for classification.
              </span>
            </div>
            {(() => {
              const suitable = datasets.find((d) => (d.eligible_classification_targets || []).length > 0);
              return suitable ? (
                <button
                  type="button"
                  onClick={() => handleDatasetChange(suitable.id)}
                  className="px-3 py-1.5 bg-amber-600 hover:bg-amber-700 text-white rounded-md font-semibold shrink-0 transition"
                >
                  Use Labelled Dataset ({suitable.original_name})
                </button>
              ) : null;
            })()}
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 text-xs">
          <div>
            <label htmlFor="modelNameInput" className="font-medium text-slate-700 block mb-1">Model Name</label>
            <input
              id="modelNameInput"
              name="modelNameInput"
              type="text"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
            />
          </div>

          <div>
            <label htmlFor="modelDatasetSelect" className="font-medium text-slate-700 block mb-1">Dataset</label>
            <select
              id="modelDatasetSelect"
              name="modelDatasetSelect"
              value={selectedDatasetId || ''}
              onChange={(e) => handleDatasetChange(Number(e.target.value))}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>{d.original_name}</option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="modelAlgorithmSelect" className="font-medium text-slate-700 block mb-1">Algorithm</label>
            <select
              id="modelAlgorithmSelect"
              name="modelAlgorithmSelect"
              value={algorithm}
              onChange={(e) => {
                const alg = e.target.value;
                setAlgorithm(alg);
                if (alg === 'lstm') {
                  setModelName('LSTM Temperature Forecaster');
                } else if (alg === 'random_forest') {
                  setModelName('Random Forest Condition Classifier');
                } else {
                  setModelName('XGBoost Condition Classifier');
                }
              }}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
            >
              {trainingMode === 'classification' ? (
                <>
                  <option value="random_forest">Random Forest Classifier (Ensemble)</option>
                  <option value="xgboost">XGBoost Classifier (Gradient Boosted)</option>
                </>
              ) : (
                <option value="lstm">LSTM Time-Series Network (TensorFlow/Keras)</option>
              )}
            </select>
          </div>

          <div>
            <label htmlFor="modelTargetColSelect" className="font-medium text-slate-700 block mb-1">Target Column</label>
            <select
              id="modelTargetColSelect"
              name="modelTargetColSelect"
              value={targetColumn}
              onChange={(e) => setTargetColumn(e.target.value)}
              disabled={eligibleTargetCols.length === 0}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium disabled:opacity-60"
            >
              {eligibleTargetCols.length === 0 ? (
                <option value="">No eligible target column</option>
              ) : (
                eligibleTargetCols.map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))
              )}
            </select>
          </div>
        </div>

        {/* Hyperparameter Inputs */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs pt-1">
          {algorithm === 'lstm' ? (
            <>
              <div>
                <label htmlFor="modelSeqLengthInput" className="font-medium text-slate-700 block mb-1">Lookback Window (Steps)</label>
                <input
                  id="modelSeqLengthInput"
                  name="modelSeqLengthInput"
                  type="number"
                  min="4"
                  max="50"
                  value={sequenceLength}
                  onChange={(e) => setSequenceLength(Number(e.target.value) || 10)}
                  className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
                />
                <span className="text-[10px] text-slate-400 mt-0.5 block">10 steps = 150 minutes context</span>
              </div>
              <div>
                <label htmlFor="modelEpochsInput" className="font-medium text-slate-700 block mb-1">Training Epochs</label>
                <input
                  id="modelEpochsInput"
                  name="modelEpochsInput"
                  type="number"
                  min="5"
                  max="100"
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value) || 15)}
                  className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
                />
                <span className="text-[10px] text-slate-400 mt-0.5 block">Recurrent backpropagation passes</span>
              </div>
            </>
          ) : (
            <div>
              <label htmlFor="modelEstimatorsInput" className="font-medium text-slate-700 block mb-1">Number of Estimators</label>
              <input
                id="modelEstimatorsInput"
                name="modelEstimatorsInput"
                type="number"
                min="10"
                max="500"
                value={nEstimators}
                onChange={(e) => setNEstimators(Number(e.target.value) || 100)}
                className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              />
            </div>
          )}

          <div>
            <label htmlFor="modelTestSizeSelect" className="font-medium text-slate-700 block mb-1">Test Split Ratio</label>
            <select
              id="modelTestSizeSelect"
              name="modelTestSizeSelect"
              value={testSize}
              onChange={(e) => setTestSize(Number(e.target.value))}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
            >
              <option value={0.15}>15% Test Split (Chronological)</option>
              <option value={0.20}>20% Test Split (Chronological)</option>
              <option value={0.25}>25% Test Split (Chronological)</option>
            </select>
            <span className="text-[10px] text-slate-400 mt-0.5 block">Guaranteed no forward data leakage</span>
          </div>
        </div>

        {/* Feature Checkboxes */}
        <div>
          <label className="text-xs font-medium text-slate-700 block mb-2">Selected Feature Columns:</label>
          <div className="flex flex-wrap gap-2">
            {(eligibleFeatureCols.length > 0 ? eligibleFeatureCols : availableCols).map((col) => {
              if (col === targetColumn) return null;
              const isSelected = featureColumns.includes(col);
              return (
                <button
                  key={col}
                  type="button"
                  onClick={() => toggleFeature(col)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition ${
                    isSelected
                      ? 'bg-blue-600 text-white border-blue-600 shadow-sm'
                      : 'bg-slate-50 text-slate-600 border-slate-200 hover:bg-slate-100'
                  }`}
                >
                  {col}
                </button>
              );
            })}
          </div>
        </div>

        <div className="pt-2 flex justify-between items-center text-xs text-slate-500">
          <span>Split: {(100 - testSize * 100).toFixed(0)}% Train / {(testSize * 100).toFixed(0)}% Test (Chronological if timestamped)</span>
          <button
            onClick={handleTrain}
            disabled={training || !targetColumn || featureColumns.length === 0}
            className="px-5 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 text-white font-semibold rounded-lg shadow transition inline-flex items-center space-x-2"
          >
            {training ? <Activity className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 fill-white" />}
            <span>{training ? 'Training Model...' : 'Train Model'}</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="p-3 bg-rose-50 border border-rose-200 text-rose-800 rounded-lg text-xs">
          {error}
        </div>
      )}

      {/* Selected Model Performance View */}
      {selectedModel && (
        <div className="space-y-6">
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex justify-between items-center">
            <div>
              <span className="text-xs font-semibold text-blue-600 uppercase tracking-wider">Active Evaluated Model</span>
              <h3 className="text-lg font-bold text-slate-900 mt-0.5">{selectedModel.name} ({selectedModel.algorithm?.toUpperCase()})</h3>
              <p className="text-xs text-slate-500">
                Task: {selectedModel.task_type} | Target: {selectedModel.target_column} | Training Time: {metrics.training_time_seconds ?? 0}s
              </p>
            </div>
            <div className="flex items-center space-x-2">
              <label htmlFor="activeModelSelect" className="sr-only">Select Evaluated Model</label>
              <select
                id="activeModelSelect"
                name="activeModelSelect"
                value={selectedModel.id}
                onChange={(e) => {
                  const m = models.find((x) => x.id === Number(e.target.value));
                  if (m) setSelectedModel(m);
                }}
                className="p-1.5 border border-slate-200 rounded-lg text-xs font-medium"
              >
                {models.map((m) => (
                  <option key={m.id} value={m.id}>{m.name} ({m.algorithm})</option>
                ))}
              </select>
            </div>
          </div>

          {/* Metric Cards */}
          {selectedModel.task_type === 'classification' ? (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Test Accuracy</span>
                <div className="mt-1 text-2xl font-bold text-slate-900">{(metrics.accuracy * 100)?.toFixed(1)}%</div>
                <div className="mt-1 text-xs text-slate-500">Evaluated on {metrics.test_samples} unseen test records</div>
              </div>

              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Precision (Macro)</span>
                <div className="mt-1 text-2xl font-bold text-slate-900">{(metrics.precision_macro * 100)?.toFixed(1)}%</div>
                <div className="mt-1 text-xs text-slate-500">Weighted: {(metrics.precision_weighted * 100)?.toFixed(1)}%</div>
              </div>

              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Recall (Macro)</span>
                <div className="mt-1 text-2xl font-bold text-slate-900">{(metrics.recall_macro * 100)?.toFixed(1)}%</div>
                <div className="mt-1 text-xs text-slate-500">Weighted: {(metrics.recall_weighted * 100)?.toFixed(1)}%</div>
              </div>

              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">F1-Score (Macro)</span>
                <div className="mt-1 text-2xl font-bold text-emerald-600">{(metrics.f1_macro * 100)?.toFixed(1)}%</div>
                <div className="mt-1 text-xs text-slate-500">Weighted: {(metrics.f1_weighted * 100)?.toFixed(1)}%</div>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Mean Absolute Error (MAE)</span>
                <div className="mt-1 text-2xl font-bold text-slate-900">{metrics.mae?.toFixed(3)}°C</div>
                <div className="mt-1 text-xs text-slate-500">Average absolute error magnitude</div>
              </div>

              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Root Mean Squared Error (RMSE)</span>
                <div className="mt-1 text-2xl font-bold text-indigo-600">{metrics.rmse?.toFixed(3)}°C</div>
                <div className="mt-1 text-xs text-slate-500">Penalizes large outlier variance</div>
              </div>

              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Training Loss (Final MSE)</span>
                <div className="mt-1 text-2xl font-bold text-slate-900">{metrics.final_train_loss ?? 'N/A'}</div>
                <div className="mt-1 text-xs text-slate-500">Validation Loss: {metrics.final_val_loss ?? 'N/A'}</div>
              </div>

              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
                <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Sequence Lookback</span>
                <div className="mt-1 text-2xl font-bold text-emerald-600">{metrics.sequence_length ?? 10} Steps</div>
                <div className="mt-1 text-xs text-slate-500">15-minute sliding intervals</div>
              </div>
            </div>
          )}

          {/* Chronological Train, Validation, Test Splits Information */}
          {selectedModel.task_type === 'regression' && metrics.date_splits && (
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <div className="flex items-center space-x-2">
                <Calendar className="w-4 h-4 text-blue-600" />
                <h4 className="text-sm font-semibold text-slate-800">Chronological Partitioning & Temporal Split Verification</h4>
              </div>
              <p className="text-xs text-slate-500">
                To guarantee zero forward-looking data leakage, splits are strictly chronological rather than randomly shuffled:
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1 text-xs">
                <div className="p-3 bg-blue-50/60 rounded-xl border border-blue-200">
                  <div className="font-bold text-blue-900">Training Split (60%)</div>
                  <div className="text-blue-800 font-mono mt-1">{metrics.date_splits.train?.count} Sequences</div>
                  <div className="text-[11px] text-blue-600 mt-1">
                    {metrics.date_splits.train?.start} <br />to {metrics.date_splits.train?.end}
                  </div>
                </div>

                <div className="p-3 bg-amber-50/60 rounded-xl border border-amber-200">
                  <div className="font-bold text-amber-900">Validation Split (20%)</div>
                  <div className="text-amber-800 font-mono mt-1">{metrics.date_splits.val?.count} Sequences</div>
                  <div className="text-[11px] text-amber-600 mt-1">
                    {metrics.date_splits.val?.start} <br />to {metrics.date_splits.val?.end}
                  </div>
                </div>

                <div className="p-3 bg-emerald-50/60 rounded-xl border border-emerald-200">
                  <div className="font-bold text-emerald-900">Holdout Test Split (20%)</div>
                  <div className="text-emerald-800 font-mono mt-1">{metrics.date_splits.test?.count} Sequences</div>
                  <div className="text-[11px] text-emerald-600 mt-1">
                    {metrics.date_splits.test?.start} <br />to {metrics.date_splits.test?.end}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* LSTM Loss Curves (Training vs Validation) */}
          {selectedModel.task_type === 'regression' && metrics.loss_curve?.length > 0 && (
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <h4 className="text-sm font-semibold text-slate-800">LSTM Training & Validation Loss Progression</h4>
              <p className="text-xs text-slate-500">Mean Squared Error (MSE) convergence curve across epochs</p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={metrics.loss_curve}>
                    <XAxis dataKey="epoch" tick={{ fontSize: 10 }} label={{ value: 'Epoch', position: 'insideBottom', offset: -5, fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="train_loss" stroke="#3b82f6" strokeWidth={2} dot={false} name="Training Loss" />
                    <Line type="monotone" dataKey="val_loss" stroke="#f59e0b" strokeWidth={2} strokeDasharray="3 3" dot={false} name="Validation Loss" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Actual vs Predicted Sequential Trajectory */}
          {selectedModel.task_type === 'regression' && metrics.comparison_data?.length > 0 && (
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <h4 className="text-sm font-semibold text-slate-800">Holdout Test Set: Actual vs Predicted Temperature</h4>
              <p className="text-xs text-slate-500">Unseen test sequences evaluated against actual temperature ground-truth (°C)</p>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={metrics.comparison_data}>
                    <XAxis dataKey="step" tick={{ fontSize: 10 }} label={{ value: 'Sequential Test Index', position: 'insideBottom', offset: -5, fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 11 }} unit="°C" />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="actual" stroke="#1e293b" strokeWidth={2} dot={false} name="Actual Ground Truth (°C)" />
                    <Line type="monotone" dataKey="predicted" stroke="#3b82f6" strokeWidth={2} strokeDasharray="3 3" dot={false} name="LSTM Predicted (°C)" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Feature Importance or Confusion Matrix for Classification */}
          {selectedModel.task_type === 'classification' && metrics.feature_importances?.length > 0 && (
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <h4 className="text-sm font-semibold text-slate-800">Feature Importance Ranking</h4>
              <p className="text-xs text-slate-500">Normalized Gini importance / split gain contributing to condition prediction</p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={metrics.feature_importances} layout="vertical">
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis dataKey="feature" type="category" tick={{ fontSize: 11 }} width={140} />
                    <Tooltip />
                    <Bar dataKey="importance" fill="#3b82f6" radius={[0, 4, 4, 0]} name="Importance Weight" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {selectedModel.task_type === 'classification' && metrics.confusion_matrix && (
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <h4 className="text-sm font-semibold text-slate-800">Confusion Matrix</h4>
              <p className="text-xs text-slate-500">Classification cross-tabulation of true condition labels vs model predicted classes</p>
              <div className="overflow-x-auto">
                <table className="text-xs border border-slate-200 text-center">
                  <thead>
                    <tr className="bg-slate-100">
                      <th className="p-2 border border-slate-200 font-semibold text-left">True \ Pred</th>
                      {metrics.confusion_matrix.classes?.map((c: string) => (
                        <th key={c} className="p-2 border border-slate-200 font-semibold">{c}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.confusion_matrix.matrix?.map((row: number[], rIdx: number) => (
                      <tr key={rIdx}>
                        <td className="p-2 border border-slate-200 font-semibold bg-slate-50 text-left">
                          {metrics.confusion_matrix.classes[rIdx]}
                        </td>
                        {row.map((val: number, cIdx: number) => (
                          <td
                            key={cIdx}
                            className={`p-2 border border-slate-200 font-mono ${
                              rIdx === cIdx ? 'bg-emerald-50 text-emerald-800 font-bold' : 'text-slate-600'
                            }`}
                          >
                            {val}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Model Registry Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-4 border-b border-slate-100">
          <h3 className="text-sm font-semibold text-slate-800">Trained Model Registry ({models.length})</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
              <tr>
                <th className="py-2.5 px-4 font-semibold">Model Name</th>
                <th className="py-2.5 px-4 font-semibold">Algorithm</th>
                <th className="py-2.5 px-4 font-semibold">Task</th>
                <th className="py-2.5 px-4 font-semibold">Key Metric</th>
                <th className="py-2.5 px-4 font-semibold">Trained Date</th>
                <th className="py-2.5 px-4 font-semibold text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {models.map((m) => (
                <tr key={m.id} className="hover:bg-slate-50 transition">
                  <td className="py-2.5 px-4 font-bold text-slate-800">{m.name}</td>
                  <td className="py-2.5 px-4 uppercase text-slate-600 font-mono text-[11px]">{m.algorithm}</td>
                  <td className="py-2.5 px-4 capitalize text-slate-600">{m.task_type}</td>
                  <td className="py-2.5 px-4 font-mono font-semibold text-slate-800">
                    {m.task_type === 'classification'
                      ? `Accuracy: ${(m.metrics?.accuracy * 100)?.toFixed(1)}%`
                      : `MAE: ${m.metrics?.mae?.toFixed(3)}°C`}
                  </td>
                  <td className="py-2.5 px-4 text-slate-500">{new Date(m.created_at).toLocaleDateString()}</td>
                  <td className="py-2.5 px-4 text-right space-x-2">
                    <button
                      onClick={() => setSelectedModel(m)}
                      className="px-2.5 py-1 text-xs bg-slate-100 hover:bg-slate-200 text-slate-700 rounded transition"
                    >
                      View
                    </button>
                    <button
                      onClick={() => handleDeleteModel(m.id)}
                      className="px-2.5 py-1 text-xs bg-rose-50 hover:bg-rose-100 text-rose-600 rounded transition"
                    >
                      Delete
                    </button>
                  </td>
                </tr>
              ))}
              {models.length === 0 && (
                <tr>
                  <td colSpan={6} className="py-6 text-center text-slate-400">No models trained yet. Train one above.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
