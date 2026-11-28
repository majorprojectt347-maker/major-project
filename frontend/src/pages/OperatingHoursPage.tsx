import React, { useState, useEffect } from 'react';
import { platformService } from '../services/api';
import {
  Clock,
  HardDrive,
  Activity,
  AlertTriangle,
  Wrench,
  Gauge,
  CheckCircle2,
  XCircle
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

export const OperatingHoursPage: React.FC = () => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null);
  const [selectedMachine, setSelectedMachine] = useState<string>('');
  const [analysis, setAnalysis] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    loadDatasets();
  }, []);

  const loadDatasets = async () => {
    try {
      const data = await platformService.getDatasets();
      setDatasets(data);
      const opDs = data.find((d: any) => d.dataset_type === 'operating_hours' || d.original_name.includes('operating'));
      if (opDs) {
        setSelectedDatasetId(opDs.id);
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
    }
  }, [selectedDatasetId, selectedMachine]);

  const loadAnalysis = async (dsId: number, machineId?: string) => {
    try {
      setLoading(true);
      const res = await platformService.getOperatingHoursAnalysis(dsId, machineId || undefined);
      setAnalysis(res);
    } catch (err: any) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const stats = analysis?.stats || {};
  const machineComp = analysis?.machine_comparison || [];
  const records = analysis?.records || [];
  const machines = analysis?.machines || [];
  const thresholds = analysis?.thresholds || { warning: 12, high_risk: 20 };

  return (
    <div className="space-y-6">
      {/* Header & Filter Controls */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <h2 className="text-2xl font-bold text-slate-900 tracking-tight">Operating-Hours Equipment Monitoring</h2>
          <p className="text-sm text-slate-500 mt-0.5">Continuous runtime stress, cumulative operating life, and maintenance interval wear tracking</p>
        </div>

        <div className="flex items-center space-x-3 text-xs">
          <div>
            <label htmlFor="opHoursDatasetSelect" className="text-slate-500 mr-2 font-medium">Dataset:</label>
            <select
              id="opHoursDatasetSelect"
              name="opHoursDatasetSelect"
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
            <label htmlFor="opHoursMachineSelect" className="text-slate-500 mr-2 font-medium">Machine ID:</label>
            <select
              id="opHoursMachineSelect"
              name="opHoursMachineSelect"
              value={selectedMachine}
              onChange={(e) => setSelectedMachine(e.target.value)}
              className="p-1.5 border border-slate-200 rounded-lg bg-white shadow-sm font-medium"
            >
              <option value="">All Machines</option>
              {machines.map((m: string) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {loading ? (
        <div className="flex items-center justify-center h-64 text-slate-500 text-xs">
          <Activity className="w-5 h-5 animate-spin text-blue-600 mr-2" />
          <span>Analyzing operating hours and maintenance exposure...</span>
        </div>
      ) : (
        <>
          {/* Summary KPIs */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Avg Continuous Run</span>
              <div className="mt-1 text-2xl font-bold text-slate-900">{stats.avg_continuous_hours ?? 0} hrs</div>
              <div className="mt-1 text-xs text-slate-500">Threshold: Warn &ge;{thresholds.warning}h, High &ge;{thresholds.high_risk}h</div>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Avg Accumulated Hours</span>
              <div className="mt-1 text-2xl font-bold text-slate-900">{stats.avg_total_hours?.toLocaleString() ?? 0} hrs</div>
              <div className="mt-1 text-xs text-slate-500">Cumulative machinery lifecycle</div>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Hours Since Maintenance</span>
              <div className="mt-1 text-2xl font-bold text-indigo-600">{stats.avg_hours_since_maint?.toLocaleString() ?? 0} hrs</div>
              <div className="mt-1 text-xs text-slate-500">Mean service interval elapsed</div>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-xs font-medium text-slate-500 uppercase tracking-wider">Mean Operating Load</span>
              <div className="mt-1 text-2xl font-bold text-slate-900">{stats.avg_load_percentage ?? 0}%</div>
              <div className="mt-1 text-xs text-slate-500">Active machine workload</div>
            </div>
          </div>

          {/* Machine-wise Comparison Bar Chart */}
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
            <h3 className="text-sm font-semibold text-slate-800">Machine Runtime & Maintenance Comparison</h3>
            <p className="text-xs text-slate-500">Mean continuous operating hours vs hours since last scheduled maintenance service</p>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={machineComp}>
                  <XAxis dataKey="machine_id" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="avg_continuous_hours" fill="#3b82f6" name="Continuous Hours" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="avg_hours_since_maint" fill="#f59e0b" name="Hours Since Maintenance" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Machine Aggregates Table */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="p-4 border-b border-slate-100">
              <h3 className="text-sm font-semibold text-slate-800">Operational Breakdown by Asset</h3>
              <p className="text-xs text-slate-500">Asset-specific runtime duration, peak continuous runs, and maintenance wear indicators</p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                  <tr>
                    <th className="py-2.5 px-4 font-semibold">Machine ID</th>
                    <th className="py-2.5 px-4 font-semibold">Avg Continuous (hrs)</th>
                    <th className="py-2.5 px-4 font-semibold">Max Continuous (hrs)</th>
                    <th className="py-2.5 px-4 font-semibold">Total Operating (hrs)</th>
                    <th className="py-2.5 px-4 font-semibold">Hours Since Maintenance</th>
                    <th className="py-2.5 px-4 font-semibold">Avg Load</th>
                    <th className="py-2.5 px-4 font-semibold">Evaluation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {machineComp.map((m: any) => {
                    const isLong = m.max_continuous_hours >= thresholds.high_risk;
                    const isWarn = m.max_continuous_hours >= thresholds.warning;
                    return (
                      <tr key={m.machine_id} className="hover:bg-slate-50 transition">
                        <td className="py-2.5 px-4 font-semibold text-slate-800">{m.machine_id}</td>
                        <td className="py-2.5 px-4 text-slate-700">{m.avg_continuous_hours}h</td>
                        <td className={`py-2.5 px-4 font-medium ${isLong ? 'text-rose-600' : (isWarn ? 'text-amber-500' : 'text-slate-800')}`}>
                          {m.max_continuous_hours}h
                        </td>
                        <td className="py-2.5 px-4 text-slate-600">{m.avg_total_hours?.toLocaleString()}h</td>
                        <td className="py-2.5 px-4 text-slate-600">{m.avg_hours_since_maint?.toLocaleString()}h</td>
                        <td className="py-2.5 px-4 font-medium">{m.avg_load}%</td>
                        <td className="py-2.5 px-4">
                          {isLong ? (
                            <span className="inline-flex items-center text-rose-600 font-semibold text-[11px]"><XCircle className="w-3.5 h-3.5 mr-1" /> Heavy Run (High Risk)</span>
                          ) : isWarn ? (
                            <span className="inline-flex items-center text-amber-500 font-semibold text-[11px]"><AlertTriangle className="w-3.5 h-3.5 mr-1" /> Extended Run</span>
                          ) : (
                            <span className="inline-flex items-center text-emerald-600 font-semibold text-[11px]"><CheckCircle2 className="w-3.5 h-3.5 mr-1" /> Normal Duty</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
