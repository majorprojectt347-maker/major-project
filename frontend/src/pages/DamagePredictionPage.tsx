import React, { useState, useEffect } from 'react';
import { platformService } from '../services/api';
import {
  ShieldAlert,
  Play,
  Activity,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  HelpCircle,
  Wrench,
  Clock,
  RefreshCw,
  Sparkles
} from 'lucide-react';

export const DamagePredictionPage: React.FC = () => {
  const [models, setModels] = useState<any[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<number | null>(null);
  const [machineId, setMachineId] = useState('M001');
  const [features, setFeatures] = useState<Record<string, any>>({
    temperature_c: 34.5,
    continuous_operating_hours: 8.0,
    average_load_percentage: 65.0,
    ambient_temperature_c: 24.0,
    load_percentage: 65.0
  });

  const [predicting, setPredicting] = useState(false);
  const [syncing, setSyncing] = useState(false);
  const [prediction, setPrediction] = useState<any>(null);
  const [recentPredictions, setRecentPredictions] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadModelsAndRecent();
  }, []);

  const loadModelsAndRecent = async () => {
    try {
      const modelList = await platformService.getModels();
      const validClassifiers = modelList.filter((m: any) => m.task_type === 'classification');
      setModels(validClassifiers);
      if (validClassifiers.length > 0) {
        setSelectedModelId(validClassifiers[0].id);
      }
      const recents = await platformService.getRecentPredictions();
      setRecentPredictions(recents);
    } catch (err) {
      console.error(err);
    }
  };

  const handleAutoTrain = async () => {
    try {
      setSyncing(true);
      setError(null);
      await platformService.syncModels();
      await loadModelsAndRecent();
    } catch (err: any) {
      setError('Failed to auto-train classification models: ' + (err.response?.data?.detail || err.message));
    } finally {
      setSyncing(false);
    }
  };

  const applyPreset = (temp: number, hours: number, load: number) => {
    setFeatures({
      ...features,
      temperature_c: temp,
      temperature: temp,
      continuous_operating_hours: hours,
      average_load_percentage: load,
      load_percentage: load
    });
  };

  const handlePredict = async () => {
    if (!selectedModelId) {
      alert('Please train or select a classification model first from the Model Performance page.');
      return;
    }
    try {
      setPredicting(true);
      setError(null);
      const res = await platformService.createPrediction({
        model_id: selectedModelId,
        machine_id: machineId,
        features: features
      });
      setPrediction(res);
      const recents = await platformService.getRecentPredictions();
      setRecentPredictions(recents);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Prediction failed.');
    } finally {
      setPredicting(false);
    }
  };

  const selectedModel = models.find((m) => m.id === selectedModelId);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold text-slate-900 tracking-tight">Equipment Damage & Risk Prediction</h2>
        <p className="text-sm text-slate-500 mt-0.5">
          Evaluate multi-sensor telemetry through trained ensemble models to estimate equipment degradation risks
        </p>
      </div>

      {models.length === 0 && (
        <div className="p-4 bg-amber-50 border border-amber-200 text-amber-900 rounded-xl text-xs flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
          <div className="flex items-center space-x-2">
            <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0" />
            <span>No classification models found. Click to automatically train initial models or train one in Model Performance.</span>
          </div>
          <button
            onClick={handleAutoTrain}
            disabled={syncing}
            className="px-3.5 py-1.5 bg-amber-600 hover:bg-amber-700 text-white rounded-lg text-xs font-semibold shadow transition flex items-center space-x-1.5 shrink-0"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${syncing ? 'animate-spin' : ''}`} />
            <span>{syncing ? 'Training Models...' : 'Auto-Train Classification Models'}</span>
          </button>
        </div>
      )}

      {/* Prediction Input Form & Model Selector */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2">
          <h3 className="text-sm font-semibold text-slate-800">Operational Telemetry Input</h3>
          
          {/* Quick Scenario Preset Buttons */}
          <div className="flex items-center space-x-2 text-[11px]">
            <span className="text-slate-400 font-medium">Quick Presets:</span>
            <button
              type="button"
              onClick={() => applyPreset(26.5, 4.0, 40)}
              className="px-2 py-1 bg-emerald-50 text-emerald-700 hover:bg-emerald-100 border border-emerald-200 rounded font-medium transition"
            >
              Nominal (&lt;30°C)
            </button>
            <button
              type="button"
              onClick={() => applyPreset(34.5, 14.0, 70)}
              className="px-2 py-1 bg-amber-50 text-amber-700 hover:bg-amber-100 border border-amber-200 rounded font-medium transition"
            >
              Warning (35°C)
            </button>
            <button
              type="button"
              onClick={() => applyPreset(43.5, 22.0, 90)}
              className="px-2 py-1 bg-rose-50 text-rose-700 hover:bg-rose-100 border border-rose-200 rounded font-medium transition"
            >
              Risk (&gt;40°C)
            </button>
          </div>
        </div>
        
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <div>
            <label htmlFor="damageModelSelect" className="font-medium text-slate-700 block mb-1">Select Trained Model</label>
            <select
              id="damageModelSelect"
              name="damageModelSelect"
              value={selectedModelId || ''}
              onChange={(e) => setSelectedModelId(Number(e.target.value))}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>{m.name} ({m.algorithm.toUpperCase()})</option>
              ))}
            </select>
            {selectedModel && (
              <span className="text-[11px] text-slate-500 mt-1 block">
                Target: {selectedModel.target_column} | Algorithm: {selectedModel.algorithm.toUpperCase()}
              </span>
            )}
          </div>

          <div>
            <label htmlFor="damageMachineInput" className="font-medium text-slate-700 block mb-1">Machine Asset ID</label>
            <input
              id="damageMachineInput"
              name="damageMachineInput"
              type="text"
              value={machineId}
              onChange={(e) => setMachineId(e.target.value)}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
              placeholder="e.g. M001"
            />
          </div>

          <div>
            <label htmlFor="damageTempInput" className="font-medium text-slate-700 block mb-1">Temperature (°C)</label>
            <input
              id="damageTempInput"
              name="damageTempInput"
              type="number"
              step="0.1"
              value={features.temperature_c ?? features.temperature ?? 34.5}
              onChange={(e) => {
                const val = parseFloat(e.target.value) || 0;
                setFeatures({ ...features, temperature_c: val, temperature: val });
              }}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
            />
            <span className="text-[10px] text-slate-400 mt-0.5 block">&lt;30°C: Normal, 30–40°C: Warning, &gt;40°C: Risk</span>
          </div>

          <div>
            <label htmlFor="damageHoursInput" className="font-medium text-slate-700 block mb-1">Continuous Operating Hours (h)</label>
            <input
              id="damageHoursInput"
              name="damageHoursInput"
              type="number"
              step="0.5"
              value={features.continuous_operating_hours ?? 8.0}
              onChange={(e) => setFeatures({ ...features, continuous_operating_hours: parseFloat(e.target.value) || 0 })}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
            />
            <span className="text-[10px] text-slate-400 mt-0.5 block">&lt;12h: Normal, 12–20h: Warning, &gt;20h: Risk</span>
          </div>

          <div>
            <label htmlFor="damageLoadInput" className="font-medium text-slate-700 block mb-1">Average Load Percentage (%)</label>
            <input
              id="damageLoadInput"
              name="damageLoadInput"
              type="number"
              step="1"
              min="0"
              max="100"
              value={features.average_load_percentage ?? features.load_percentage ?? 65.0}
              onChange={(e) => {
                const val = parseFloat(e.target.value) || 0;
                setFeatures({ ...features, average_load_percentage: val, load_percentage: val });
              }}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
            />
          </div>

          <div>
            <label htmlFor="damageAmbientInput" className="font-medium text-slate-700 block mb-1">Ambient Temperature (°C)</label>
            <input
              id="damageAmbientInput"
              name="damageAmbientInput"
              type="number"
              step="0.5"
              value={features.ambient_temperature_c ?? 24.0}
              onChange={(e) => setFeatures({ ...features, ambient_temperature_c: parseFloat(e.target.value) || 0 })}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
            />
          </div>
        </div>

        <div className="pt-2 flex justify-end">
          <button
            onClick={handlePredict}
            disabled={predicting || models.length === 0}
            className="px-5 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 text-white text-xs font-semibold rounded-lg shadow transition inline-flex items-center space-x-2"
          >
            {predicting ? <Activity className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 fill-white" />}
            <span>{predicting ? 'Evaluating Model Inference...' : 'Evaluate Equipment Risk'}</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="p-3 bg-rose-50 border border-rose-200 text-rose-800 rounded-lg text-xs">
          {error}
        </div>
      )}

      {/* Prediction Output Card */}
      {prediction && (
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-5">
          <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2 border-b border-slate-100 pb-4">
            <div>
              <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Asset Prediction Result</span>
              <h3 className="text-lg font-bold text-slate-900 mt-0.5">Machine: {prediction.machine_id}</h3>
            </div>
            <div>
              {prediction.predicted_condition?.toLowerCase().includes('high') ? (
                <span className="px-3 py-1.5 rounded-lg text-xs font-bold bg-rose-100 text-rose-700 border border-rose-300 inline-flex items-center space-x-1.5">
                  <XCircle className="w-4 h-4" />
                  <span>High Risk Condition</span>
                </span>
              ) : prediction.predicted_condition?.toLowerCase().includes('warn') ? (
                <span className="px-3 py-1.5 rounded-lg text-xs font-bold bg-amber-100 text-amber-700 border border-amber-300 inline-flex items-center space-x-1.5">
                  <AlertTriangle className="w-4 h-4" />
                  <span>Warning Condition</span>
                </span>
              ) : (
                <span className="px-3 py-1.5 rounded-lg text-xs font-bold bg-emerald-100 text-emerald-700 border border-emerald-300 inline-flex items-center space-x-1.5">
                  <CheckCircle2 className="w-4 h-4" />
                  <span>Normal Condition</span>
                </span>
              )}
            </div>
          </div>

          {/* Probabilities Breakdown */}
          {prediction.probabilities && (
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
                  <div key={idx} className="p-3 bg-slate-50 rounded-lg border border-slate-200/60">
                    <span className="text-slate-500 block text-[11px] uppercase tracking-wider">{item.feature?.replace('_', ' ')}</span>
                    <div className="mt-1 flex items-baseline justify-between">
                      <span className="text-base font-bold text-slate-800 font-mono">{String(item.value)}</span>
                      <span className="text-[11px] text-blue-600 font-semibold">Importance: {(item.importance * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Actionable Engineering Recommendation */}
          <div className="p-4 bg-slate-50/80 rounded-xl border border-slate-200 space-y-1.5">
            <div className="flex items-center space-x-2 text-xs font-bold text-slate-800">
              <Wrench className="w-4 h-4 text-blue-600" />
              <span>Recommended Engineering Protocol</span>
            </div>
            <p className="text-xs text-slate-600 leading-relaxed pl-6">
              {prediction.maintenance_recommendation}
            </p>
          </div>
        </div>
      )}

      {/* Recent Predictions Table */}
      {recentPredictions.length > 0 && (
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
          <div className="p-4 border-b border-slate-100 flex justify-between items-center">
            <div>
              <h3 className="text-sm font-semibold text-slate-800">Recent Online Prediction Log</h3>
              <p className="text-xs text-slate-500">Historical telemetry risk evaluations processed by trained ensemble classifiers</p>
            </div>
            <span className="text-xs text-slate-400 font-medium">{recentPredictions.length} records</span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                <tr>
                  <th className="py-2.5 px-4 font-semibold">Asset ID</th>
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
                  return (
                    <tr key={r.id} className="hover:bg-slate-50">
                      <td className="py-2.5 px-4 font-semibold text-slate-800">{r.machine_id}</td>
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
                        {r.input_features?.temperature_c ?? r.input_features?.temperature ?? 'N/A'}°C
                      </td>
                      <td className="py-2.5 px-4 font-mono">
                        {r.input_features?.continuous_operating_hours ?? 'N/A'}h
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
