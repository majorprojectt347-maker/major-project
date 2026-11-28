import React, { useState, useEffect } from 'react';
import { platformService } from '../services/api';
import {
  AlertTriangle,
  Play,
  Activity,
  CheckCircle2,
  Sliders,
  Filter,
  BarChart2
} from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend
} from 'recharts';

export const AnomalyPage: React.FC = () => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null);
  const [availableFeatures, setAvailableFeatures] = useState<string[]>([]);
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [contamination, setContamination] = useState<number>(0.05);
  const [nEstimators, setNEstimators] = useState<number>(100);
  const [machineFilter, setMachineFilter] = useState<string>('');
  
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadDatasets();
  }, []);

  const loadDatasets = async () => {
    try {
      const data = await platformService.getDatasets();
      setDatasets(data);
      if (data.length > 0) {
        setSelectedDatasetId(data[0].id);
        extractFeatures(data[0]);
      }
    } catch (err) {
      console.error(err);
    }
  };

  const handleDatasetChange = async (dsId: number) => {
    setSelectedDatasetId(dsId);
    setResult(null);
    try {
      const ds = await platformService.getDataset(dsId);
      extractFeatures(ds);
    } catch (err) {
      console.error(err);
    }
  };

  const extractFeatures = (ds: any) => {
    const cols = ds.column_info?.columns || {};
    const numCols = Object.keys(cols).filter(
      (c) => cols[c].type === 'numerical' && !c.toLowerCase().includes('id')
    );
    setAvailableFeatures(numCols);
    setSelectedFeatures(numCols.slice(0, 4));
  };

  const toggleFeature = (feat: string) => {
    if (selectedFeatures.includes(feat)) {
      if (selectedFeatures.length === 1) return; // Keep at least one
      setSelectedFeatures(selectedFeatures.filter((f) => f !== feat));
    } else {
      setSelectedFeatures([...selectedFeatures, feat]);
    }
  };

  const handleRunDetection = async () => {
    if (!selectedDatasetId || selectedFeatures.length === 0) return;
    try {
      setRunning(true);
      setError(null);
      const res = await platformService.detectAnomalies({
        dataset_id: selectedDatasetId,
        features: selectedFeatures,
        contamination,
        n_estimators: nEstimators,
        machine_id_filter: machineFilter || undefined,
      });
      setResult(res);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Anomaly detection failed.');
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold text-slate-900 tracking-tight">Unsupervised Anomaly Detection</h2>
        <p className="text-sm text-slate-500 mt-0.5">Isolation Forest tree partitioning to identify multidimensional sensor outliers and operational anomalies</p>
      </div>

      {/* Configuration Form Card */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
        <h3 className="text-sm font-semibold text-slate-800 flex items-center space-x-2">
          <Sliders className="w-4 h-4 text-blue-600" />
          <span>Algorithm Configuration & Hyperparameters</span>
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <div>
            <label htmlFor="anomalyDatasetSelect" className="font-medium text-slate-700 block mb-1">Target Dataset</label>
            <select
              id="anomalyDatasetSelect"
              name="anomalyDatasetSelect"
              value={selectedDatasetId || ''}
              onChange={(e) => handleDatasetChange(Number(e.target.value))}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>{d.original_name} ({d.record_count} rows)</option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="anomalyContaminationInput" className="font-medium text-slate-700 block mb-1">Contamination Threshold: {(contamination * 100).toFixed(1)}%</label>
            <input
              id="anomalyContaminationInput"
              name="anomalyContaminationInput"
              type="range"
              min="0.01"
              max="0.20"
              step="0.01"
              value={contamination}
              onChange={(e) => setContamination(parseFloat(e.target.value))}
              className="w-full accent-blue-600 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-slate-400 mt-0.5">
              <span>1% (Conservative)</span>
              <span>20% (Aggressive)</span>
            </div>
          </div>

          <div>
            <label htmlFor="anomalyEstimatorsInput" className="font-medium text-slate-700 block mb-1">Number of Estimators</label>
            <input
              id="anomalyEstimatorsInput"
              name="anomalyEstimatorsInput"
              type="number"
              min="50"
              max="300"
              step="10"
              value={nEstimators}
              onChange={(e) => setNEstimators(parseInt(e.target.value) || 100)}
              className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium"
            />
          </div>
        </div>

        {/* Feature Checkboxes */}
        <div>
          <label className="text-xs font-medium text-slate-700 block mb-2">Input Numerical Features for Isolation Trees:</label>
          <div className="flex flex-wrap gap-2">
            {availableFeatures.map((feat) => {
              const isSelected = selectedFeatures.includes(feat);
              return (
                <button
                  key={feat}
                  type="button"
                  onClick={() => toggleFeature(feat)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition ${
                    isSelected
                      ? 'bg-blue-600 text-white border-blue-600 shadow-sm'
                      : 'bg-slate-50 text-slate-600 border-slate-200 hover:bg-slate-100'
                  }`}
                >
                  {feat}
                </button>
              );
            })}
          </div>
        </div>

        <div className="pt-2 flex justify-end">
          <button
            onClick={handleRunDetection}
            disabled={running || selectedFeatures.length === 0}
            className="px-5 py-2 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 text-white text-xs font-semibold rounded-lg shadow transition inline-flex items-center space-x-2"
          >
            {running ? <Activity className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 fill-white" />}
            <span>{running ? 'Partitioning Feature Trees...' : 'Execute Isolation Forest'}</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="p-3 bg-rose-50 border border-rose-200 text-rose-800 rounded-lg text-xs">
          {error}
        </div>
      )}

      {/* Detection Results */}
      {result && (
        <div className="space-y-6">
          {/* Result KPIs */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Total Scanned</span>
              <div className="mt-1 text-2xl font-bold text-slate-900">{result.total_records}</div>
              <div className="mt-1 text-xs text-slate-500">Evaluated sensor samples</div>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Identified Anomalies</span>
              <div className="mt-1 text-2xl font-bold text-rose-600">{result.anomaly_count}</div>
              <div className="mt-1 text-xs text-slate-500">{result.anomaly_percentage}% of total dataset</div>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Baseline Nominal</span>
              <div className="mt-1 text-2xl font-bold text-emerald-600">{result.normal_count}</div>
              <div className="mt-1 text-xs text-slate-500">Records conforming to typical cluster</div>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Max Anomaly Score</span>
              <div className="mt-1 text-2xl font-bold text-indigo-600">{result.score_distribution?.max?.toFixed(3)}</div>
              <div className="mt-1 text-xs text-slate-500">Mean: {result.score_distribution?.mean?.toFixed(3)}</div>
            </div>
          </div>

          {/* Anomaly Score Distribution Chart */}
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
            <h3 className="text-sm font-semibold text-slate-800">Anomaly Score Distribution (Histogram)</h3>
            <p className="text-xs text-slate-500">Frequency distribution of decision tree path length outlier scores (higher score = greater anomaly severity)</p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={result.distribution_bins}>
                  <XAxis dataKey="bin" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#dc2626" radius={[4, 4, 0, 0]} name="Observations" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Anomalous Records Table */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="p-4 border-b border-slate-100 flex justify-between items-center">
              <div>
                <h3 className="text-sm font-semibold text-slate-800">Top Anomalous Observations</h3>
                <p className="text-xs text-slate-500">Records isolated by tree depth thresholding as abnormal operational states</p>
              </div>
            </div>
            <div className="overflow-x-auto max-h-96">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-200 sticky top-0">
                  <tr>
                    <th className="py-2.5 px-4 font-semibold">Anomaly Flag</th>
                    <th className="py-2.5 px-4 font-semibold">Anomaly Score</th>
                    {selectedFeatures.map((f) => (
                      <th key={f} className="py-2.5 px-4 font-semibold">{f}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                  {result.sample_records
                    ?.filter((r: any) => r.anomaly)
                    .slice(0, 30)
                    .map((r: any, idx: number) => (
                      <tr key={idx} className="bg-rose-50/40 hover:bg-rose-50/70 transition">
                        <td className="py-2 px-4">
                          <span className="px-2 py-0.5 rounded font-bold text-[10px] bg-rose-600 text-white">
                            ANOMALY
                          </span>
                        </td>
                        <td className="py-2 px-4 font-bold text-rose-700">{r.anomaly_score}</td>
                        {selectedFeatures.map((f) => (
                          <td key={f} className="py-2 px-4 text-slate-700">{r[f]}</td>
                        ))}
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
