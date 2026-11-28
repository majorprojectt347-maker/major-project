import React, { useState, useEffect } from 'react';
import { platformService } from '../services/api';
import {
  Thermometer,
  Flame,
  Activity,
  SlidersHorizontal,
  Info,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Clock,
  Sparkles,
  TrendingUp,
  ShieldAlert,
  Wrench,
  Check
} from 'lucide-react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ReferenceLine
} from 'recharts';

export const TemperaturePage: React.FC = () => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null);
  const [selectedMachine, setSelectedMachine] = useState<string>('');
  const [analysis, setAnalysis] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  // LSTM Forecasting state
  const [forecastHorizon, setForecastHorizon] = useState<number>(60); // 15, 30, 45, 60 min
  const [timeAnchor, setTimeAnchor] = useState<'live' | 'dataset'>('live');
  const [forecastLoading, setForecastLoading] = useState(false);
  const [forecastData, setForecastData] = useState<any>(null);
  const [forecastError, setForecastError] = useState<string | null>(null);
  const [warningsList, setWarningsList] = useState<any[]>([]);

  useEffect(() => {
    loadDatasets();
  }, []);

  const loadDatasets = async () => {
    try {
      const data = await platformService.getDatasets();
      setDatasets(data);
      const tempDs = data.find((d: any) => d.dataset_type === 'temperature' || d.original_name.includes('temp'));
      if (tempDs) {
        setSelectedDatasetId(tempDs.id);
      } else if (data.length > 0) {
        setSelectedDatasetId(data[0].id);
      }
    } catch (err) {
      console.error(err);
    }
  };

  useEffect(() => {
    if (selectedDatasetId) {
      loadAnalysis(selectedDatasetId, selectedMachine);
      loadForecast(selectedDatasetId, selectedMachine, forecastHorizon, timeAnchor);
      loadWarnings(selectedMachine);
    }
  }, [selectedDatasetId, selectedMachine, forecastHorizon, timeAnchor]);

  const loadAnalysis = async (dsId: number, machineId?: string) => {
    try {
      setLoading(true);
      const res = await platformService.getTemperatureAnalysis(dsId, machineId || undefined);
      setAnalysis(res);
      if (!selectedMachine && res.machines?.length > 0) {
        setSelectedMachine(res.machines[0]);
      }
    } catch (err: any) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const loadForecast = async (dsId: number, machineId?: string, horizon: number = 60, anchor: string = timeAnchor) => {
    try {
      setForecastLoading(true);
      setForecastError(null);
      const res = await platformService.getTemperatureForecast({
        dataset_id: dsId,
        machine_id: machineId || undefined,
        horizon_minutes: horizon,
        sequence_length: 10,
        time_anchor: anchor
      });
      setForecastData(res);
      if (res.warnings?.length > 0) {
        loadWarnings(machineId);
      }
    } catch (err: any) {
      if (err.code === 'ECONNABORTED' || err.message?.includes('timeout')) {
        setForecastError('Request timed out. The backend server took too long to respond. Please try again.');
      } else if (err.response?.status === 502) {
        setForecastError('HTTP 502 Bad Gateway: Render backend server may be spinning up from idle. Please retry in 10-20 seconds.');
      } else if (err.response?.status === 500) {
        setForecastError(`Backend error (500): ${err.response?.data?.detail || 'Internal server error'}`);
      } else if (!err.response && err.message) {
        setForecastError(`Network / CORS Error: ${err.message}. Verify backend URL and connectivity.`);
      } else {
        setForecastError(err.response?.data?.detail || 'Failed to generate LSTM forecast.');
      }
    } finally {
      setForecastLoading(false);
    }
  };

  const loadWarnings = async (machineId?: string) => {
    try {
      const list = await platformService.getPredictiveWarnings({
        machine_id: machineId || undefined
      });
      setWarningsList(list);
    } catch (err) {
      console.error(err);
    }
  };

  const handleUpdateWarningStatus = async (warningId: number, newStatus: string) => {
    try {
      await platformService.updateWarningStatus(warningId, newStatus);
      loadWarnings(selectedMachine);
    } catch (err) {
      console.error(err);
    }
  };

  const stats = analysis?.stats || {};
  const condDist = stats?.condition_distribution || {};
  const thresholds = analysis?.thresholds || { normal_max: 30, warning_max: 40 };
  const trendData = analysis?.trend_data || [];
  const machines = analysis?.machines || [];
  const machineSummary = analysis?.machine_summary || [];

  // Build continuous historical + forecasted sequence for Recharts
  const combinedTrajectoryData = React.useMemo(() => {
    if (!forecastData) return [];
    const hist = (forecastData.historical_chart_data || []).slice(-30);
    const fc = forecastData.forecast_chart_data || [];
    
    // Connect the last historical point with the first forecasted point
    const result: any[] = [];
    hist.forEach((pt: any) => {
      result.push({
        timestamp: pt.timestamp.split(' ')[1] || pt.timestamp,
        fullTimestamp: pt.timestamp,
        historical_temperature: pt.historical_temperature,
        predicted_temperature: null,
        isForecast: false,
        type: 'Historical Observation'
      });
    });

    if (hist.length > 0 && fc.length > 0) {
      // Anchor point for smooth line continuity
      result[result.length - 1].predicted_temperature = hist[hist.length - 1].historical_temperature;
    }

    fc.forEach((pt: any) => {
      result.push({
        timestamp: pt.timestamp.split(' ')[1] || pt.timestamp,
        fullTimestamp: pt.timestamp,
        historical_temperature: null,
        predicted_temperature: pt.predicted_temperature,
        isForecast: true,
        type: `LSTM Forecast (+${pt.horizon_minutes}m)`
      });
    });

    return result;
  }, [forecastData]);

  // Overall status evaluation from active warnings
  const highestRiskWarning = forecastData?.warnings?.find((w: any) => w.risk_category === 'High Risk')
    || forecastData?.warnings?.find((w: any) => w.risk_category === 'Warning');

  return (
    <div className="space-y-6">
      {/* Header & Controls */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <h2 className="text-2xl font-bold text-slate-900 tracking-tight">Temperature-Based Monitoring & LSTM Forecasting</h2>
          <p className="text-sm text-slate-500 mt-0.5">Sequential thermal trend analysis, rolling variance tracking, and predictive LSTM overheating warnings</p>
        </div>

        {/* Dataset & Machine Selector */}
        <div className="flex items-center space-x-3 text-xs">
          <div>
            <label htmlFor="tempDatasetSelect" className="text-slate-500 mr-2 font-medium">Dataset:</label>
            <select
              id="tempDatasetSelect"
              name="tempDatasetSelect"
              value={selectedDatasetId || ''}
              onChange={(e) => setSelectedDatasetId(Number(e.target.value))}
              className="p-1.5 border border-slate-200 rounded-lg bg-white shadow-sm font-medium"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>{d.original_name}</option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="tempMachineSelect" className="text-slate-500 mr-2 font-medium">Machine ID:</label>
            <select
              id="tempMachineSelect"
              name="tempMachineSelect"
              value={selectedMachine}
              onChange={(e) => setSelectedMachine(e.target.value)}
              className="p-1.5 border border-slate-200 rounded-lg bg-white shadow-sm font-medium"
            >
              {machines.map((m: string) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Distinction & Operational Notice */}
      <div className="p-3.5 bg-blue-50/70 border border-blue-200 text-blue-900 rounded-xl text-xs flex items-start space-x-2.5">
        <Info className="w-4 h-4 text-blue-600 mt-0.5 shrink-0" />
        <div>
          <span className="font-semibold">Dual Engineering Architecture:</span> The platform strictly distinguishes between <strong>rule-based threshold monitoring</strong> of historical observations (Normal: &lt;{thresholds.normal_max}°C, Warning: {thresholds.normal_max}–{thresholds.warning_max}°C, High Risk: &ge;{thresholds.warning_max}°C) and <strong>predictive LSTM temperature forecasting</strong> that models sequential trajectories into future 15-minute intervals to trigger early warnings prior to threshold breaches.
        </div>
      </div>

      {/* Key Thermal Metric Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
          <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Current / Last Reading</span>
          <div className="mt-1 text-2xl font-bold text-slate-900">
            {forecastData?.current_temperature ?? stats.average_temperature ?? 0}°C
          </div>
          <div className="mt-1 text-xs text-slate-500">Asset: {selectedMachine || 'All'}</div>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
          <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Historical Peak Temp</span>
          <div className={`mt-1 text-2xl font-bold ${stats.max_temperature >= thresholds.warning_max ? 'text-rose-600' : 'text-slate-900'}`}>
            {stats.max_temperature ?? 0}°C
          </div>
          <div className="mt-1 text-xs text-slate-500">Historical Min: {stats.min_temperature ?? 0}°C</div>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
          <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Next 60m Max Forecast</span>
          <div className="mt-1 text-2xl font-bold text-blue-600">
            {forecastData?.forecast_steps?.length > 0
              ? `${Math.max(...forecastData.forecast_steps.map((f: any) => f.predicted_temperature))}°C`
              : 'N/A'}
          </div>
          <div className="mt-1 text-xs text-slate-500">Projected by LSTM network</div>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
          <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Predictive Status</span>
          <div className="mt-1">
            {highestRiskWarning?.risk_category === 'High Risk' ? (
              <span className="inline-flex items-center text-sm font-bold text-rose-600">
                <XCircle className="w-4 h-4 mr-1 text-rose-600" /> High-Risk Breach
              </span>
            ) : highestRiskWarning?.risk_category === 'Warning' ? (
              <span className="inline-flex items-center text-sm font-bold text-amber-500">
                <AlertTriangle className="w-4 h-4 mr-1 text-amber-500" /> Early Warning
              </span>
            ) : (
              <span className="inline-flex items-center text-sm font-bold text-emerald-600">
                <CheckCircle2 className="w-4 h-4 mr-1 text-emerald-500" /> Nominal Trend
              </span>
            )}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {forecastData?.warnings?.length ?? 0} upcoming warning events
          </div>
        </div>
      </div>

      {/* ========================================================= */}
      {/* SECTION: LSTM TEMPERATURE FORECASTING & TRAJECTORY CHART  */}
      {/* ========================================================= */}
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-4">
        <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-3 border-b border-slate-100 pb-4">
          <div>
            <div className="flex items-center space-x-2">
              <Sparkles className="w-4 h-4 text-blue-600" />
              <h3 className="text-sm font-bold text-slate-900 uppercase tracking-wider">
                LSTM Future Temperature Forecast & Trajectory Projection
              </h3>
            </div>
            <p className="text-xs text-slate-500 mt-0.5">
              Sequence lookback window evaluated via recurrent LSTM layers to forecast future 15-minute intervals for Machine {selectedMachine}
            </p>
          </div>

          {/* Horizon & Time Anchor Controls */}
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <div className="flex items-center space-x-1.5 bg-slate-50 p-1 rounded-lg border border-slate-200">
              <span className="text-[11px] font-semibold text-slate-500 pl-1.5">Anchor:</span>
              <button
                type="button"
                onClick={() => setTimeAnchor('live')}
                className={`px-2 py-1 rounded font-semibold transition inline-flex items-center space-x-1.5 text-xs ${
                  timeAnchor === 'live'
                    ? 'bg-emerald-600 text-white shadow-xs'
                    : 'text-slate-600 hover:bg-slate-200'
                }`}
                title="Forecasts 15-60 min from the real current clock time"
              >
                <span className={`w-1.5 h-1.5 rounded-full ${timeAnchor === 'live' ? 'bg-emerald-200 animate-pulse' : 'bg-slate-400'}`}></span>
                <span>Live Real-Time (Now)</span>
              </button>
              <button
                type="button"
                onClick={() => setTimeAnchor('dataset')}
                className={`px-2 py-1 rounded font-semibold transition text-xs ${
                  timeAnchor === 'dataset'
                    ? 'bg-slate-800 text-white shadow-xs'
                    : 'text-slate-600 hover:bg-slate-200'
                }`}
                title="Forecasts from the original recorded dataset timestamp"
              >
                Dataset Time
              </button>
            </div>

            <div className="flex items-center space-x-1.5">
              <span className="font-semibold text-slate-600">Horizon:</span>
              {[15, 30, 45, 60].map((h) => (
                <button
                  key={h}
                  type="button"
                  onClick={() => setForecastHorizon(h)}
                  className={`px-2.5 py-1 rounded-lg font-semibold transition ${
                    forecastHorizon === h
                      ? 'bg-blue-600 text-white shadow-sm'
                      : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                  }`}
                >
                  +{h}m
                </button>
              ))}
              <button
                onClick={() => selectedDatasetId && loadForecast(selectedDatasetId, selectedMachine, forecastHorizon, timeAnchor)}
                disabled={forecastLoading}
                className="ml-1 px-3 py-1 bg-slate-900 hover:bg-slate-800 disabled:bg-slate-300 text-white rounded-lg font-medium shadow-sm transition inline-flex items-center space-x-1.5"
                title="Re-run forecast from current time"
              >
                {forecastLoading ? <Activity className="w-3.5 h-3.5 animate-spin" /> : <TrendingUp className="w-3.5 h-3.5" />}
                <span>{forecastLoading ? 'Forecasting...' : 'Run Forecast'}</span>
              </button>
            </div>
          </div>
        </div>

        {forecastError && (
          <div className="p-3 bg-rose-50 border border-rose-200 text-rose-800 rounded-lg text-xs">
            {forecastError}
          </div>
        )}

        {/* Trajectory Recharts: Historical vs Forecasted */}
        <div className="h-80 w-full">
          {forecastLoading ? (
            <div className="flex items-center justify-center h-full text-xs text-slate-500">
              <Activity className="w-5 h-5 animate-spin text-blue-600 mr-2" />
              <span>Projecting sequential LSTM temperature trajectory...</span>
            </div>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={combinedTrajectoryData}>
                <XAxis dataKey="timestamp" tick={{ fontSize: 10 }} />
                <YAxis domain={['auto', 'auto']} tick={{ fontSize: 11 }} unit="°C" />
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const data = payload[0].payload;
                      return (
                        <div className="bg-slate-900 text-white p-2.5 rounded-lg text-xs shadow-lg space-y-1">
                          <div className="font-semibold">{data.fullTimestamp}</div>
                          <div className="text-[11px] text-slate-300">{data.type}</div>
                          {data.historical_temperature !== null && (
                            <div className="text-emerald-400 font-mono">
                              Historical: {data.historical_temperature}°C
                            </div>
                          )}
                          {data.predicted_temperature !== null && (
                            <div className="text-blue-400 font-bold font-mono">
                              LSTM Forecast: {data.predicted_temperature}°C
                            </div>
                          )}
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Legend />
                <ReferenceLine
                  y={thresholds.normal_max}
                  stroke="#f59e0b"
                  strokeDasharray="3 3"
                  label={{ value: `Warning (${thresholds.normal_max}°C)`, fill: '#f59e0b', fontSize: 10, position: 'insideTopRight' }}
                />
                <ReferenceLine
                  y={thresholds.warning_max}
                  stroke="#dc2626"
                  strokeDasharray="3 3"
                  label={{ value: `High Risk (${thresholds.warning_max}°C)`, fill: '#dc2626', fontSize: 10, position: 'insideTopRight' }}
                />
                <Line
                  type="monotone"
                  dataKey="historical_temperature"
                  stroke="#334155"
                  strokeWidth={2}
                  dot={{ r: 2, fill: '#334155' }}
                  name="Historical Observation (°C)"
                />
                <Line
                  type="monotone"
                  dataKey="predicted_temperature"
                  stroke="#2563eb"
                  strokeWidth={2.5}
                  strokeDasharray="5 5"
                  dot={{ r: 4, fill: '#2563eb' }}
                  name="LSTM Forecasted Trajectory (°C)"
                />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>

        {/* Forecasted Steps Summary Cards */}
        {forecastData?.forecast_steps?.length > 0 && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2">
            {forecastData.forecast_steps.map((f: any) => {
              const isHigh = f.predicted_condition === 'High Risk';
              const isWarn = f.predicted_condition === 'Warning';
              return (
                <div
                  key={f.step}
                  className={`p-3 rounded-xl border transition ${
                    isHigh
                      ? 'bg-rose-50/80 border-rose-200'
                      : isWarn
                      ? 'bg-amber-50/80 border-amber-200'
                      : 'bg-slate-50 border-slate-200'
                  }`}
                >
                  <div className="flex justify-between items-center text-[11px]">
                    <span className="font-semibold text-slate-500">+{f.horizon_minutes} Minutes</span>
                    <span
                      className={`px-1.5 py-0.2 rounded font-bold text-[10px] ${
                        isHigh
                          ? 'bg-rose-600 text-white'
                          : isWarn
                          ? 'bg-amber-500 text-white'
                          : 'bg-emerald-600 text-white'
                      }`}
                    >
                      {f.predicted_condition}
                    </span>
                  </div>
                  <div className={`text-xl font-bold mt-1 ${isHigh ? 'text-rose-700' : isWarn ? 'text-amber-700' : 'text-slate-800'}`}>
                    {f.predicted_temperature}°C
                  </div>
                  <div className="text-[10px] text-slate-400 mt-0.5 truncate" title={f.timestamp}>
                    Est. {f.timestamp.split(' ')[1] || f.timestamp}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* ========================================================= */}
      {/* SECTION: PREDICTIVE WARNING NOTIFICATION PANEL            */}
      {/* ========================================================= */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-4 border-b border-slate-100 flex justify-between items-center bg-slate-50/60">
          <div className="flex items-center space-x-2">
            <ShieldAlert className="w-4 h-4 text-rose-600" />
            <h3 className="text-sm font-bold text-slate-900">Predictive Warning Engine Alerts</h3>
          </div>
          <span className="text-xs text-slate-500">
            {warningsList.filter((w) => w.warning_status === 'Active').length} Active Warnings
          </span>
        </div>

        <div className="divide-y divide-slate-100 p-4 space-y-3">
          {warningsList.map((w: any) => {
            const isHigh = w.risk_category === 'High Risk';
            const isAcknowledged = w.warning_status === 'Acknowledged';
            const isResolved = w.warning_status === 'Resolved';

            return (
              <div
                key={w.id}
                className={`p-4 rounded-xl border transition ${
                  isResolved
                    ? 'bg-slate-50/50 border-slate-200 opacity-60'
                    : isHigh
                    ? 'bg-rose-50/70 border-rose-200 shadow-sm'
                    : 'bg-amber-50/70 border-amber-200 shadow-sm'
                }`}
              >
                <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-2">
                  <div className="flex items-center space-x-2">
                    <span
                      className={`px-2 py-0.5 rounded text-[11px] font-bold ${
                        isHigh ? 'bg-rose-600 text-white' : 'bg-amber-500 text-white'
                      }`}
                    >
                      {w.risk_category?.toLowerCase().includes('high') ? 'High Risk' : 'Warning Alert'}
                    </span>
                    <span className="font-bold text-xs text-slate-900">Machine {w.machine_id}</span>
                    <span className="text-xs text-slate-500">
                      • Horizon: +{w.forecast_horizon_minutes} min ({w.expected_crossing_time})
                    </span>
                    {w.is_passed && (
                      <span className="text-[10px] bg-slate-200 text-slate-600 px-1.5 py-0.2 rounded font-semibold">
                        Breach Time Passed
                      </span>
                    )}
                  </div>

                  {/* Warning Status & Action Buttons */}
                  <div className="flex items-center space-x-2">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                        isResolved
                          ? 'bg-emerald-100 text-emerald-800'
                          : isAcknowledged
                          ? 'bg-blue-100 text-blue-800'
                          : w.is_passed
                          ? 'bg-slate-200 text-slate-700'
                          : 'bg-rose-100 text-rose-800 animate-pulse'
                      }`}
                    >
                      {w.is_passed && !isResolved ? 'Breach Passed' : w.warning_status}
                    </span>
                    {!isResolved && (
                      <>
                        {!isAcknowledged && (
                          <button
                            onClick={() => handleUpdateWarningStatus(w.id, 'Acknowledged')}
                            className="px-2.5 py-1 text-[11px] font-medium bg-white hover:bg-slate-100 text-slate-700 border border-slate-200 rounded shadow-xs"
                          >
                            Acknowledge
                          </button>
                        )}
                        <button
                          onClick={() => handleUpdateWarningStatus(w.id, 'Resolved')}
                          className="px-2.5 py-1 text-[11px] font-medium bg-emerald-600 hover:bg-emerald-700 text-white rounded shadow-xs inline-flex items-center space-x-1"
                        >
                          <Check className="w-3 h-3" />
                          <span>Resolve</span>
                        </button>
                      </>
                    )}
                  </div>
                </div>

                {/* Details Breakdown */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs mt-3 bg-white/70 p-2.5 rounded-lg border border-slate-200/60">
                  <div>
                    <span className="text-slate-500 text-[11px] block">Current Historical Temp:</span>
                    <span className="font-semibold text-slate-800">{w.current_temperature}°C</span>
                  </div>
                  <div>
                    <span className="text-slate-500 text-[11px] block">Projected Temp:</span>
                    <span className={`font-bold ${isHigh ? 'text-rose-700' : 'text-amber-700'}`}>
                      {w.predicted_temperature}°C
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 text-[11px] block">Threshold Crossed:</span>
                    <span className="font-semibold text-slate-800">&ge;{w.threshold_crossed}°C</span>
                  </div>
                  <div>
                    <span className="text-slate-500 text-[11px] block">Expected Breach Time:</span>
                    <span className="font-mono text-slate-700 text-[11px] block">{w.expected_crossing_time}</span>
                    {w.time_diff_str && (
                      <span className={`text-[10px] font-semibold ${w.is_passed ? 'text-slate-400' : 'text-blue-600'}`}>
                        {w.time_diff_str}
                      </span>
                    )}
                  </div>
                </div>

                {/* Recommended Engineering Action */}
                <div className="mt-2.5 text-xs text-slate-700 flex items-start space-x-1.5">
                  <Wrench className="w-3.5 h-3.5 text-blue-600 shrink-0 mt-0.5" />
                  <span className="font-medium">{w.recommended_action}</span>
                </div>
              </div>
            );
          })}

          {warningsList.length === 0 && (
            <div className="p-8 text-center text-slate-400 text-xs">
              No predictive warnings generated yet. Execute an LSTM forecast above to evaluate prospective thermal conditions.
            </div>
          )}
        </div>
      </div>

      {/* Historical Sequential Temperature Trend Chart with Rolling Mean */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
        <div className="flex justify-between items-center">
          <div>
            <h3 className="text-sm font-semibold text-slate-800">Historical Temperature Trend & Rolling Variance</h3>
            <p className="text-xs text-slate-500">Chronological ground-truth observations and 4-sample rolling window moving average</p>
          </div>
          <div className="flex items-center space-x-3 text-xs">
            <span className="inline-flex items-center text-emerald-600"><span className="w-2.5 h-2.5 rounded-full bg-emerald-500 mr-1"></span> Normal (&lt;{thresholds.normal_max}°C)</span>
            <span className="inline-flex items-center text-amber-500"><span className="w-2.5 h-2.5 rounded-full bg-amber-400 mr-1"></span> Warning ({thresholds.normal_max}–{thresholds.warning_max}°C)</span>
            <span className="inline-flex items-center text-rose-600"><span className="w-2.5 h-2.5 rounded-full bg-rose-500 mr-1"></span> High Risk (&ge;{thresholds.warning_max}°C)</span>
          </div>
        </div>

        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={trendData}>
              <XAxis dataKey="timestamp" tick={{ fontSize: 10 }} />
              <YAxis domain={['auto', 'auto']} tick={{ fontSize: 11 }} unit="°C" />
              <Tooltip />
              <Legend />
              <ReferenceLine y={thresholds.normal_max} stroke="#f59e0b" strokeDasharray="3 3" />
              <ReferenceLine y={thresholds.warning_max} stroke="#dc2626" strokeDasharray="3 3" />
              <Line type="monotone" dataKey="temperature" stroke="#3b82f6" strokeWidth={2} dot={false} name="Actual Temp (°C)" />
              <Line type="monotone" dataKey="rolling_mean" stroke="#10b981" strokeWidth={1.5} dot={false} name="Rolling Mean (w=4)" />
              <Line type="monotone" dataKey="ambient_temp" stroke="#94a3b8" strokeWidth={1} strokeDasharray="2 2" dot={false} name="Ambient Temp (°C)" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Machine-wise Comparison Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-4 border-b border-slate-100">
          <h3 className="text-sm font-semibold text-slate-800">Machine-Wise Temperature Comparison</h3>
          <p className="text-xs text-slate-500">Summary statistics across monitored industrial machines</p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
              <tr>
                <th className="py-2.5 px-4 font-semibold">Machine ID</th>
                <th className="py-2.5 px-4 font-semibold">Total Records</th>
                <th className="py-2.5 px-4 font-semibold">Average Temp (°C)</th>
                <th className="py-2.5 px-4 font-semibold">Peak Temp (°C)</th>
                <th className="py-2.5 px-4 font-semibold">High-Risk Events (&ge;{thresholds.warning_max}°C)</th>
                <th className="py-2.5 px-4 font-semibold">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {machineSummary.map((m: any) => {
                const isSelected = selectedMachine === m.machine_id;
                return (
                  <tr
                    key={m.machine_id}
                    onClick={() => setSelectedMachine(m.machine_id)}
                    className={`cursor-pointer transition ${isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50'}`}
                  >
                    <td className="py-2.5 px-4 font-semibold text-slate-800 flex items-center space-x-1.5">
                      <span>{m.machine_id}</span>
                      {isSelected && <span className="text-[10px] bg-blue-600 text-white px-1.5 py-0.2 rounded">Active</span>}
                    </td>
                    <td className="py-2.5 px-4 text-slate-600">{m.records}</td>
                    <td className="py-2.5 px-4 font-medium">{m.avg_temp}°C</td>
                    <td className={`py-2.5 px-4 font-medium ${m.max_temp >= thresholds.warning_max ? 'text-rose-600' : 'text-slate-800'}`}>
                      {m.max_temp}°C
                    </td>
                    <td className="py-2.5 px-4">
                      <span className={`px-2 py-0.5 rounded text-[11px] font-semibold ${m.high_risk_records > 0 ? 'bg-rose-100 text-rose-700' : 'bg-slate-100 text-slate-600'}`}>
                        {m.high_risk_records}
                      </span>
                    </td>
                    <td className="py-2.5 px-4">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelectedMachine(m.machine_id);
                          if (selectedDatasetId) loadForecast(selectedDatasetId, m.machine_id, forecastHorizon);
                        }}
                        className="px-2.5 py-1 text-[11px] bg-slate-100 hover:bg-slate-200 text-slate-700 rounded font-medium inline-flex items-center space-x-1"
                      >
                        <Sparkles className="w-3 h-3 text-blue-600" />
                        <span>Forecast</span>
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
