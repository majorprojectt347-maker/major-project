import React, { useState, useEffect } from 'react';
import { platformService } from '../services/api';
import {
  FileText,
  Download,
  FileSpreadsheet,
  Calendar,
  CheckCircle2,
  AlertTriangle,
  AlertOctagon,
  Clock,
  TrendingUp,
  Activity,
  Layers,
  Filter,
  Search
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

export const ReportsPage: React.FC = () => {
  const [history, setHistory] = useState<any[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [selectedAnalysis, setSelectedAnalysis] = useState<any | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  
  // Filter state for chronological timeline table
  const [conditionFilter, setConditionFilter] = useState<'All' | 'Normal' | 'Warning' | 'High Risk'>('All');
  const [searchMachine, setSearchMachine] = useState('');
  const [page, setPage] = useState(1);
  const pageSize = 15;

  useEffect(() => {
    loadHistory();
  }, []);

  const loadHistory = async () => {
    try {
      const data = await platformService.getAnalysisHistory();
      setHistory(data);
      if (data.length > 0) {
        setSelectedId(data[0].id);
        loadDetail(data[0].id);
      }
    } catch (err) {
      console.error(err);
    }
  };

  const handleSelectAnalysis = (id: number) => {
    setSelectedId(id);
    setPage(1);
    loadDetail(id);
  };

  const loadDetail = async (id: number) => {
    try {
      setLoadingDetail(true);
      const detail = await platformService.getAnalysisDetail(id);
      setSelectedAnalysis(detail);
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingDetail(false);
    }
  };

  const condCounts = selectedAnalysis?.condition_counts || { Normal: 0, Warning: 0, 'High Risk': 0, total: 0 };
  const condPcts = selectedAnalysis?.condition_percentages || { Normal: 0, Warning: 0, 'High Risk': 0 };
  const timelineSummary = selectedAnalysis?.timeline_summary || [];
  const rawChronRecords = selectedAnalysis?.chronological_records || [];

  // Filtered chronological timeline records
  const filteredChronRecords = rawChronRecords.filter((r: any) => {
    const matchesCond = conditionFilter === 'All' || r.condition === conditionFilter;
    const matchesSearch = !searchMachine || r.machine_id?.toLowerCase().includes(searchMachine.toLowerCase()) || r.timestamp?.includes(searchMachine);
    return matchesCond && matchesSearch;
  });

  const totalPages = Math.ceil(filteredChronRecords.length / pageSize) || 1;
  const paginatedRecords = filteredChronRecords.slice((page - 1) * pageSize, page * pageSize);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold text-slate-900 tracking-tight">Maintenance Reports & Analytics Export</h2>
        <p className="text-sm text-slate-500 mt-0.5">
          Generate formal audit reports with condition breakdowns (Normal, Warning, Risk) and chronological time-series tracking
        </p>
      </div>

      {/* Report Selection & Action Toolbar */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
        <div className="flex items-center space-x-3 text-xs w-full md:w-auto">
          <label htmlFor="reportSessionSelect" className="font-semibold text-slate-700 whitespace-nowrap">Select Analysis Session:</label>
          <select
            id="reportSessionSelect"
            name="reportSessionSelect"
            value={selectedId || ''}
            onChange={(e) => handleSelectAnalysis(Number(e.target.value))}
            className="p-2 border border-slate-200 rounded-lg bg-slate-50 font-medium w-full md:w-96 text-xs"
          >
            {history.map((h) => (
              <option key={h.id} value={h.id}>
                #{h.id} - {h.dataset_name} ({h.analysis_type?.replace('_', ' ')}) - {new Date(h.created_at).toLocaleDateString()}
              </option>
            ))}
          </select>
        </div>

        {selectedId && (
          <div className="flex items-center space-x-2">
            <button
              onClick={() => platformService.downloadCsvReport(selectedId)}
              className="px-4 py-2 border border-slate-200 text-slate-700 hover:bg-slate-50 rounded-lg text-xs font-semibold shadow-sm transition inline-flex items-center space-x-1.5"
            >
              <FileSpreadsheet className="w-4 h-4 text-emerald-600" />
              <span>Export CSV (With Timeline)</span>
            </button>
            <button
              onClick={() => platformService.downloadPdfReport(selectedId)}
              className="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-lg text-xs font-semibold shadow transition inline-flex items-center space-x-1.5"
            >
              <Download className="w-4 h-4" />
              <span>Download PDF Report</span>
            </button>
          </div>
        )}
      </div>

      {/* Interactive Report Document Preview */}
      {selectedAnalysis ? (
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-8 space-y-6 max-w-4xl mx-auto">
          {/* Document Header */}
          <div className="border-b border-slate-200 pb-5">
            <div className="flex justify-between items-start">
              <div>
                <span className="text-[11px] font-bold text-blue-600 uppercase tracking-widest">
                  Industrial Predictive Maintenance Report
                </span>
                <h3 className="text-xl font-bold text-slate-900 mt-1">Sensor Telemetry & Reliability Assessment</h3>
              </div>
              <div className="text-right text-xs text-slate-400">
                <div>Document ID: REP-{selectedAnalysis.id}-2026</div>
                <div>Issued: {new Date(selectedAnalysis.created_at).toLocaleString()}</div>
              </div>
            </div>
          </div>

          {/* Section 1: Ingestion & Dataset Info */}
          <div className="space-y-3">
            <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-2">
              <span className="w-2 h-2 rounded-full bg-blue-600"></span>
              <span>1. Dataset & Target System Identification</span>
            </h4>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
              <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
                <span className="text-slate-500 block">Dataset Name</span>
                <span className="font-semibold text-slate-800 truncate block">{selectedAnalysis.dataset_name}</span>
              </div>
              <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
                <span className="text-slate-500 block">Analysis Type</span>
                <span className="font-semibold capitalize text-slate-800">{selectedAnalysis.analysis_type?.replace('_', ' ')}</span>
              </div>
              <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
                <span className="text-slate-500 block">Algorithm Architecture</span>
                <span className="font-semibold text-blue-600">{selectedAnalysis.model_name || 'Ensemble Model'}</span>
              </div>
              <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
                <span className="text-slate-500 block">Execution Timestamp</span>
                <span className="font-semibold text-slate-800">{new Date(selectedAnalysis.created_at).toLocaleDateString()}</span>
              </div>
            </div>
          </div>

          {/* Section 2: Condition Classification Counts (Normal / Warning / Risk) */}
          <div className="space-y-3">
            <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center justify-between">
              <div className="flex items-center space-x-2">
                <span className="w-2 h-2 rounded-full bg-blue-600"></span>
                <span>2. Condition Classification Breakdown (Normal, Warning, Risk)</span>
              </div>
              <span className="text-[11px] font-normal text-slate-500">
                Total Evaluated Records: <strong>{condCounts.total || rawChronRecords.length}</strong>
              </span>
            </h4>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {/* Normal Card */}
              <div className="p-4 bg-emerald-50/80 border border-emerald-200/80 rounded-xl relative overflow-hidden">
                <div className="flex justify-between items-start">
                  <div>
                    <span className="text-xs font-bold text-emerald-800 uppercase tracking-wider block">Normal Conditions</span>
                    <div className="mt-1.5 text-2xl font-bold text-emerald-700">{condCounts.Normal}</div>
                    <div className="text-[11px] text-emerald-600 mt-0.5">{condPcts.Normal}% of total observations</div>
                  </div>
                  <div className="p-2 bg-emerald-100 text-emerald-700 rounded-lg">
                    <CheckCircle2 className="w-5 h-5" />
                  </div>
                </div>
                <div className="mt-3 text-[11px] text-emerald-700 bg-emerald-100/60 p-1.5 rounded font-medium">
                  Ceiling: &lt; 30.0°C (Baseline Nominal Operation)
                </div>
              </div>

              {/* Warning Card */}
              <div className="p-4 bg-amber-50/80 border border-amber-200/80 rounded-xl relative overflow-hidden">
                <div className="flex justify-between items-start">
                  <div>
                    <span className="text-xs font-bold text-amber-800 uppercase tracking-wider block">Warning Conditions</span>
                    <div className="mt-1.5 text-2xl font-bold text-amber-600">{condCounts.Warning}</div>
                    <div className="text-[11px] text-amber-600 mt-0.5">{condPcts.Warning}% of total observations</div>
                  </div>
                  <div className="p-2 bg-amber-100 text-amber-700 rounded-lg">
                    <AlertTriangle className="w-5 h-5" />
                  </div>
                </div>
                <div className="mt-3 text-[11px] text-amber-800 bg-amber-100/60 p-1.5 rounded font-medium">
                  Elevated Band: 30.0°C to 40.0°C (Load & Thermal Review)
                </div>
              </div>

              {/* High Risk Card */}
              <div className="p-4 bg-rose-50/80 border border-rose-200/80 rounded-xl relative overflow-hidden">
                <div className="flex justify-between items-start">
                  <div>
                    <span className="text-xs font-bold text-rose-800 uppercase tracking-wider block">Risk / High-Risk</span>
                    <div className="mt-1.5 text-2xl font-bold text-rose-600">{condCounts['High Risk']}</div>
                    <div className="text-[11px] text-rose-600 mt-0.5">{condPcts['High Risk']}% of total observations</div>
                  </div>
                  <div className="p-2 bg-rose-100 text-rose-700 rounded-lg">
                    <AlertOctagon className="w-5 h-5" />
                  </div>
                </div>
                <div className="mt-3 text-[11px] text-rose-800 bg-rose-100/60 p-1.5 rounded font-medium">
                  Safety Threshold: &gt; 40.0°C (Immediate Action Advised)
                </div>
              </div>
            </div>
          </div>

          {/* Section 3: Time-Series Progression Chart */}
          {timelineSummary.length > 0 && (
            <div className="space-y-3">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-2">
                <span className="w-2 h-2 rounded-full bg-blue-600"></span>
                <span>3. Chronological Condition Progression (Occurrences Over Time)</span>
              </h4>
              <div className="bg-slate-50/80 p-4 rounded-xl border border-slate-200">
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={timelineSummary}>
                      <XAxis dataKey="time_period" tick={{ fontSize: 10 }} />
                      <YAxis tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="normal" name="Normal (<30°C)" fill="#10b981" stackId="a" />
                      <Bar dataKey="warning" name="Warning (30-40°C)" fill="#f59e0b" stackId="a" />
                      <Bar dataKey="high_risk" name="High Risk (>40°C)" fill="#ef4444" stackId="a" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* Section 4: Chronological Condition Timeline Table (With Time) */}
          <div className="space-y-3">
            <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-2">
                <span className="w-2 h-2 rounded-full bg-blue-600"></span>
                <span>4. Chronological Telemetry Log (With Timestamps & Condition States)</span>
              </h4>

              {/* Filtering Controls */}
              <div className="flex items-center space-x-2 text-xs">
                <div className="flex items-center space-x-1 border border-slate-200 rounded-lg px-2 py-1 bg-slate-50">
                  <Search className="w-3.5 h-3.5 text-slate-400" />
                  <label htmlFor="reportSearchInput" className="sr-only">Search Machine or Time</label>
                  <input
                    id="reportSearchInput"
                    name="reportSearchInput"
                    type="text"
                    placeholder="Search Machine / Time..."
                    value={searchMachine}
                    onChange={(e) => {
                      setSearchMachine(e.target.value);
                      setPage(1);
                    }}
                    className="bg-transparent border-none outline-none text-xs w-36 text-slate-700"
                  />
                </div>

                <label htmlFor="reportConditionFilter" className="sr-only">Filter by Condition</label>
                <select
                  id="reportConditionFilter"
                  name="reportConditionFilter"
                  value={conditionFilter}
                  onChange={(e: any) => {
                    setConditionFilter(e.target.value);
                    setPage(1);
                  }}
                  className="p-1 border border-slate-200 rounded-lg bg-slate-50 font-medium text-xs text-slate-700"
                >
                  <option value="All">All Conditions</option>
                  <option value="Normal">Normal Only</option>
                  <option value="Warning">Warning Only</option>
                  <option value="High Risk">High Risk Only</option>
                </select>
              </div>
            </div>

            <div className="overflow-x-auto border border-slate-200 rounded-xl">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-700 border-b border-slate-200">
                  <tr>
                    <th className="py-2.5 px-3.5 font-semibold">Time / Timestamp</th>
                    <th className="py-2.5 px-3.5 font-semibold">Machine ID</th>
                    <th className="py-2.5 px-3.5 font-semibold">Metric</th>
                    <th className="py-2.5 px-3.5 font-semibold">Measured Value</th>
                    <th className="py-2.5 px-3.5 font-semibold">Condition State</th>
                    <th className="py-2.5 px-3.5 font-semibold">Operational Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {paginatedRecords.length > 0 ? (
                    paginatedRecords.map((r: any, idx: number) => {
                      const isHigh = r.condition === 'High Risk';
                      const isWarn = r.condition === 'Warning';
                      return (
                        <tr key={idx} className="hover:bg-slate-50/70 transition">
                          <td className="py-2 px-3.5 font-mono text-slate-600 whitespace-nowrap">{r.timestamp}</td>
                          <td className="py-2 px-3.5 font-semibold text-slate-800">{r.machine_id}</td>
                          <td className="py-2 px-3.5 text-slate-500">{r.metric_name}</td>
                          <td className="py-2 px-3.5 font-bold font-mono text-slate-800">
                            {typeof r.value === 'number' ? `${r.value}°C` : r.value}
                          </td>
                          <td className="py-2 px-3.5">
                            <span
                              className={`px-2 py-0.5 rounded text-[10px] font-semibold inline-flex items-center space-x-1 ${
                                isHigh
                                  ? 'bg-rose-100 text-rose-700 border border-rose-200'
                                  : isWarn
                                  ? 'bg-amber-100 text-amber-700 border border-amber-200'
                                  : 'bg-emerald-100 text-emerald-700 border border-emerald-200'
                              }`}
                            >
                              <span>{r.condition}</span>
                            </span>
                          </td>
                          <td className="py-2 px-3.5 text-[11px] text-slate-500">
                            {isHigh
                              ? 'Immediate Thermal Inspection'
                              : isWarn
                              ? 'Verify Radiator & Cool-down'
                              : 'Nominal Baseline'}
                          </td>
                        </tr>
                      );
                    })
                  ) : (
                    <tr>
                      <td colSpan={6} className="py-6 text-center text-slate-400">
                        No telemetry entries matched current filter.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>

            {/* Pagination Controls */}
            {totalPages > 1 && (
              <div className="flex justify-between items-center text-xs text-slate-500 pt-1">
                <span>
                  Showing {(page - 1) * pageSize + 1} to {Math.min(page * pageSize, filteredChronRecords.length)} of {filteredChronRecords.length} entries
                </span>
                <div className="flex items-center space-x-1.5">
                  <button
                    onClick={() => setPage(Math.max(1, page - 1))}
                    disabled={page === 1}
                    className="px-2.5 py-1 border border-slate-200 rounded disabled:opacity-40 hover:bg-slate-50"
                  >
                    Previous
                  </button>
                  <span className="font-semibold text-slate-700">
                    {page} / {totalPages}
                  </span>
                  <button
                    onClick={() => setPage(Math.min(totalPages, page + 1))}
                    disabled={page === totalPages}
                    className="px-2.5 py-1 border border-slate-200 rounded disabled:opacity-40 hover:bg-slate-50"
                  >
                    Next
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Section 5: Empirical Model Evaluation Findings */}
          <div className="space-y-3">
            <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-2">
              <span className="w-2 h-2 rounded-full bg-blue-600"></span>
              <span>5. Empirical Model Evaluation Findings</span>
            </h4>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border border-slate-200 rounded-lg">
                <thead className="bg-slate-50 text-slate-700">
                  <tr>
                    <th className="py-2 px-3 font-semibold">Evaluation Metric</th>
                    <th className="py-2 px-3 font-semibold">Measured Score / Value</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {Object.entries(selectedAnalysis.metrics || {}).map(([key, val]: [string, any]) => {
                    if (typeof val === 'object') return null;
                    return (
                      <tr key={key}>
                        <td className="py-2 px-3 font-medium capitalize text-slate-800">{key.replace('_', ' ')}</td>
                        <td className="py-2 px-3 font-mono text-slate-600">{String(val)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Section 6: Engineering Maintenance Action Plan */}
          <div className="space-y-3">
            <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-2">
              <span className="w-2 h-2 rounded-full bg-blue-600"></span>
              <span>6. Recommended Maintenance & Inspection Actions</span>
            </h4>
            <div className="p-4 bg-slate-50 rounded-xl border border-slate-200 text-xs space-y-2 text-slate-700 leading-relaxed">
              <p>• Schedule physical thermal inspection for all assets flagged under 'High Risk' condition status (&gt;40°C).</p>
              <p>• Inspect radiator cooling vents, airflow fans, and bearing lubrication on units experiencing Warning states (30°C - 40°C).</p>
              <p>• Check equipment running continuously past threshold hours and cycle duty-loads where feasible.</p>
            </div>
          </div>
        </div>
      ) : (
        <div className="bg-white p-12 text-center rounded-xl border border-slate-200 text-slate-400 text-xs">
          No analysis sessions recorded yet. Run an Anomaly Detection or Model Training session to generate formal reports.
        </div>
      )}
    </div>
  );
};
