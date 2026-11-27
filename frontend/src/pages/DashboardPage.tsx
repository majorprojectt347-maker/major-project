import React, { useEffect, useState } from 'react';
import { platformService } from '../services/api';
import {
  Database,
  Cpu,
  AlertTriangle,
  HardDrive,
  Activity,
  CheckCircle2,
  Clock,
  Flame,
  ShieldAlert,
  Sparkles,
  TrendingUp,
  XCircle,
  Calendar,
  Wrench
} from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  PieChart,
  Pie,
  Cell,
  LineChart,
  Line
} from 'recharts';

export const DashboardPage: React.FC = () => {
  const [stats, setStats] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadStats();
  }, []);

  const loadStats = async () => {
    try {
      setLoading(true);
      const data = await platformService.getDashboardStats();
      setStats(data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-slate-500 flex items-center space-x-2">
          <Activity className="w-5 h-5 animate-spin text-blue-600" />
          <span>Loading analytics platform statistics...</span>
        </div>
      </div>
    );
  }

  const s = stats?.summary || {};
  const pw = stats?.predictive_warnings || {};
  const tempThresh = stats?.thresholds?.temperature || { normal_max: 30, warning_max: 40 };
  const condDist = stats?.condition_distribution || [];
  const tempDist = stats?.temperature_distribution || [];
  const opDist = stats?.operating_hours_distribution || [];
  const anomalyTrend = stats?.anomaly_trend || [];
  const procHistory = stats?.processing_history || [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex justify-between items-center">
        <div>
          <h2 className="text-2xl font-bold text-slate-900 tracking-tight">Industrial Monitoring Dashboard</h2>
          <p className="text-sm text-slate-500 mt-0.5">Real-time aggregated sensor observations, LSTM thermal forecasts, and predictive early warnings</p>
        </div>
        <button
          onClick={loadStats}
          className="px-3.5 py-1.5 text-xs font-medium bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 rounded-lg shadow-sm transition"
        >
          Refresh Data
        </button>
      </div>

      {/* KPI Cards Grid */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Uploaded Datasets</span>
            <div className="p-2 bg-blue-50 text-blue-600 rounded-lg"><Database className="w-4 h-4" /></div>
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-900">{s.total_datasets ?? 0}</div>
          <div className="mt-1 text-xs text-slate-500">{s.total_records?.toLocaleString() ?? 0} total records recorded</div>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Identified Machines</span>
            <div className="p-2 bg-indigo-50 text-indigo-600 rounded-lg"><HardDrive className="w-4 h-4" /></div>
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-900">{s.total_machines ?? 0} Units</div>
          <div className="mt-1 text-xs text-slate-500">Active monitored industrial assets</div>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Detected Anomalies</span>
            <div className="p-2 bg-amber-50 text-amber-600 rounded-lg"><AlertTriangle className="w-4 h-4" /></div>
          </div>
          <div className="mt-2 text-2xl font-bold text-amber-600">{s.detected_anomalies ?? 0}</div>
          <div className="mt-1 text-xs text-slate-500">Identified via Isolation Forest</div>
        </div>

        <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">ML Analyses</span>
            <div className="p-2 bg-emerald-50 text-emerald-600 rounded-lg"><Cpu className="w-4 h-4" /></div>
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-900">{s.total_ml_analyses ?? 0} Runs</div>
          <div className="mt-1 text-xs text-slate-500">{s.trained_models ?? 0} serialized models deployed</div>
        </div>
      </div>

      {/* ========================================================= */}
      {/* SECTION: LSTM PREDICTIVE WARNING & EARLY ALERT INDICATORS */}
      {/* ========================================================= */}
      <div className="bg-slate-900 text-white rounded-2xl p-6 shadow-md border border-slate-800 space-y-4">
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2 border-b border-slate-800 pb-3">
          <div className="flex items-center space-x-2.5">
            <div className="p-2 bg-blue-600/30 text-blue-400 rounded-lg border border-blue-500/30">
              <ShieldAlert className="w-5 h-5 text-blue-400 animate-pulse" />
            </div>
            <div>
              <h3 className="text-sm font-bold tracking-wide text-white uppercase">
                Predictive Early Warning Indicators (LSTM Engine)
              </h3>
              <p className="text-xs text-slate-400">
                Calculated from recurrent temporal model forecasts evaluated against thermal safety thresholds
              </p>
            </div>
          </div>

          <div className="text-right text-xs text-slate-400">
            <div>Latest Forecast Execution: <span className="text-slate-200 font-mono font-medium">{pw.latest_forecast_time || 'Just now'}</span></div>
          </div>
        </div>

        {/* 4 Warning Engine KPI Cards */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-xs">
          <div className="bg-slate-800/80 p-4 rounded-xl border border-slate-700/60">
            <span className="text-slate-400 block uppercase font-medium text-[11px] tracking-wider">
              Machines with Abnormal Forecast
            </span>
            <div className="mt-1.5 text-2xl font-bold text-white">
              {pw.predicted_abnormal_machines ?? 0} <span className="text-xs font-normal text-slate-400">assets</span>
            </div>
            <div className="mt-1 text-[11px] text-slate-400">Projected &ge;{tempThresh.normal_max}°C within 60 min</div>
          </div>

          <div className="bg-slate-800/80 p-4 rounded-xl border border-slate-700/60">
            <span className="text-slate-400 block uppercase font-medium text-[11px] tracking-wider">
              Upcoming Warning Conditions
            </span>
            <div className="mt-1.5 text-2xl font-bold text-amber-400">
              {pw.upcoming_warning_conditions ?? 0}
            </div>
            <div className="mt-1 text-[11px] text-slate-400">Elevated band ({tempThresh.normal_max}°C to &lt;{tempThresh.warning_max}°C)</div>
          </div>

          <div className="bg-slate-800/80 p-4 rounded-xl border border-slate-700/60">
            <span className="text-slate-400 block uppercase font-medium text-[11px] tracking-wider">
              Upcoming High-Risk Forecasts
            </span>
            <div className="mt-1.5 text-2xl font-bold text-rose-400">
              {pw.upcoming_high_risk_forecasts ?? 0}
            </div>
            <div className="mt-1 text-[11px] text-slate-400">Breach critical threshold &ge;{tempThresh.warning_max}°C</div>
          </div>

          <div className="bg-slate-800/80 p-4 rounded-xl border border-slate-700/60">
            <span className="text-slate-400 block uppercase font-medium text-[11px] tracking-wider">
              Next Threshold Crossing
            </span>
            <div className="mt-1.5 text-sm font-bold text-blue-300 font-mono truncate" title={pw.next_threshold_crossing || 'None Projected'}>
              {pw.next_threshold_crossing ? pw.next_threshold_crossing.split(' ')[1] || pw.next_threshold_crossing : 'None Projected'}
            </div>
            <div className="mt-1 text-[11px] text-slate-400 truncate">
              {pw.next_threshold_crossing ? pw.next_threshold_crossing.split(' ')[0] : 'All assets nominal'}
            </div>
          </div>
        </div>

        {/* Live Active Warning Feed */}
        {pw.recent_warnings?.length > 0 && (
          <div className="pt-2">
            <div className="text-xs font-bold text-slate-300 uppercase tracking-wider mb-2 flex items-center justify-between">
              <span>Active Early Warnings Requiring Maintenance Review:</span>
              <span className="text-slate-400 font-normal">Latest {pw.recent_warnings.length} alerts</span>
            </div>
            <div className="space-y-2">
              {pw.recent_warnings.map((w: any) => {
                const isHigh = w.risk_category === 'High Risk';
                return (
                  <div
                    key={w.id}
                    className={`p-3 rounded-xl border flex flex-col md:flex-row justify-between items-start md:items-center gap-2 text-xs ${
                      isHigh
                        ? 'bg-rose-950/40 border-rose-800/60 text-rose-200'
                        : 'bg-amber-950/40 border-amber-800/60 text-amber-200'
                    }`}
                  >
                    <div className="flex items-center space-x-2">
                      <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${isHigh ? 'bg-rose-600 text-white' : 'bg-amber-500 text-slate-900'}`}>
                        {w.risk_category}
                      </span>
                      <span className="font-bold text-white">Machine {w.machine_id}</span>
                      <span className="text-slate-400">
                        • Projected: <span className="font-bold text-white">{w.predicted_temperature}°C</span> (Current: {w.current_temperature}°C)
                      </span>
                      <span className="text-slate-400">• Horizon: +{w.forecast_horizon_minutes}m</span>
                    </div>

                    <div className="text-slate-300 text-[11px] truncate max-w-md flex items-center space-x-1" title={w.recommended_action}>
                      <Wrench className="w-3.5 h-3.5 text-blue-400 shrink-0" />
                      <span className="truncate">{w.recommended_action}</span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Condition Health Summary Banner */}
      <div className="grid grid-cols-3 gap-4">
        <div className="bg-emerald-50 border border-emerald-200/80 rounded-xl p-4 flex items-center space-x-3.5">
          <div className="p-2.5 bg-emerald-100 rounded-lg text-emerald-700"><CheckCircle2 className="w-5 h-5" /></div>
          <div>
            <div className="text-xs font-semibold text-emerald-800 uppercase tracking-wider">Normal Condition</div>
            <div className="text-xl font-bold text-emerald-900">{s.normal_records?.toLocaleString() ?? 0} <span className="text-xs font-normal text-emerald-700">records</span></div>
          </div>
        </div>

        <div className="bg-amber-50 border border-amber-200/80 rounded-xl p-4 flex items-center space-x-3.5">
          <div className="p-2.5 bg-amber-100 rounded-lg text-amber-700"><Clock className="w-5 h-5" /></div>
          <div>
            <div className="text-xs font-semibold text-amber-800 uppercase tracking-wider">Warning Condition</div>
            <div className="text-xl font-bold text-amber-900">{s.warning_records?.toLocaleString() ?? 0} <span className="text-xs font-normal text-amber-700">records</span></div>
          </div>
        </div>

        <div className="bg-rose-50 border border-rose-200/80 rounded-xl p-4 flex items-center space-x-3.5">
          <div className="p-2.5 bg-rose-100 rounded-lg text-rose-700"><Flame className="w-5 h-5" /></div>
          <div>
            <div className="text-xs font-semibold text-rose-800 uppercase tracking-wider">High Risk Condition</div>
            <div className="text-xl font-bold text-rose-900">{s.high_risk_records?.toLocaleString() ?? 0} <span className="text-xs font-normal text-rose-700">records</span></div>
          </div>
        </div>
      </div>

      {/* Visualizations Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Condition Distribution Chart */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-1">Equipment Condition Breakdown</h3>
          <p className="text-xs text-slate-500 mb-4">Proportion of records classified into Normal, Warning, and High Risk</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={condDist}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  outerRadius={80}
                  label={({ name, percent }: any) => `${name} ${(percent * 100).toFixed(0)}%`}
                >
                  {condDist.map((entry: any, index: number) => (
                    <Cell key={`cell-${index}`} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Temperature Distribution Chart */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-1">Temperature Distribution (°C)</h3>
          <p className="text-xs text-slate-500 mb-4">Frequency histogram of sensor temperature readings</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={tempDist}>
                <XAxis dataKey="range" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#3b82f6" radius={[4, 4, 0, 0]} name="Observations" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Operating Hours Distribution */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-1">Continuous Operating Hours Distribution</h3>
          <p className="text-xs text-slate-500 mb-4">Observed machine continuous operating durations</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={opDist}>
                <XAxis dataKey="range" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#8b5cf6" radius={[4, 4, 0, 0]} name="Records" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Anomaly Trend */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-1">Anomaly Detection Trend</h3>
          <p className="text-xs text-slate-500 mb-4">Detected anomalies across sequential analysis iterations</p>
          <div className="h-64">
            {anomalyTrend.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={anomalyTrend}>
                  <XAxis dataKey="date" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Line type="monotone" dataKey="anomalies" stroke="#ef4444" strokeWidth={2} name="Anomalies" />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex items-center justify-center h-full text-xs text-slate-400">
                Run Anomaly Detection on a dataset to view historical trend.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Dataset Processing History Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-4 border-b border-slate-100 flex justify-between items-center">
          <div>
            <h3 className="text-sm font-semibold text-slate-800">Dataset Processing History</h3>
            <p className="text-xs text-slate-500">Recently uploaded datasets and structural ingestion records</p>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
              <tr>
                <th className="py-2.5 px-4 font-semibold">Dataset Name</th>
                <th className="py-2.5 px-4 font-semibold">Type</th>
                <th className="py-2.5 px-4 font-semibold">Records</th>
                <th className="py-2.5 px-4 font-semibold">Processed Date</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {procHistory.map((item: any) => (
                <tr key={item.id} className="hover:bg-slate-50/70 transition">
                  <td className="py-2.5 px-4 font-medium text-slate-800">{item.name}</td>
                  <td className="py-2.5 px-4">
                    <span className="capitalize px-2 py-0.5 rounded-full text-[11px] font-medium bg-slate-100 text-slate-700">
                      {item.type.replace('_', ' ')}
                    </span>
                  </td>
                  <td className="py-2.5 px-4 text-slate-600">{item.records?.toLocaleString()}</td>
                  <td className="py-2.5 px-4 text-slate-500">{item.date}</td>
                </tr>
              ))}
              {procHistory.length === 0 && (
                <tr>
                  <td colSpan={4} className="py-6 text-center text-slate-400">No datasets processed yet.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
