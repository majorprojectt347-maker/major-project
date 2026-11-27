import React, { useState, useEffect } from 'react';
import { platformService } from '../services/api';
import {
  History,
  FileText,
  Trash2,
  Eye,
  CheckCircle2,
  Calendar,
  X
} from 'lucide-react';

export const AnalysisHistoryPage: React.FC = () => {
  const [history, setHistory] = useState<any[]>([]);
  const [selectedAnalysis, setSelectedAnalysis] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    loadHistory();
  }, []);

  const loadHistory = async () => {
    try {
      setLoading(true);
      const data = await platformService.getAnalysisHistory();
      setHistory(data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleDelete = async (id: number) => {
    if (!confirm('Delete this historical analysis record?')) return;
    try {
      await platformService.deleteAnalysis(id);
      if (selectedAnalysis?.id === id) setSelectedAnalysis(null);
      loadHistory();
    } catch (err) {
      console.error(err);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold text-slate-900 tracking-tight">Analysis History & Audit Log</h2>
        <p className="text-sm text-slate-500 mt-0.5">Persistent database log of all automated dataset preprocessing, anomaly runs, and ML training runs</p>
      </div>

      {/* History Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-4 border-b border-slate-100 flex justify-between items-center">
          <h3 className="text-sm font-semibold text-slate-800">Historical Execution Log ({history.length})</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
              <tr>
                <th className="py-2.5 px-4 font-semibold">Run ID</th>
                <th className="py-2.5 px-4 font-semibold">Dataset</th>
                <th className="py-2.5 px-4 font-semibold">Analysis Type</th>
                <th className="py-2.5 px-4 font-semibold">Model / Algorithm</th>
                <th className="py-2.5 px-4 font-semibold">Summary Finding</th>
                <th className="py-2.5 px-4 font-semibold">Date & Time</th>
                <th className="py-2.5 px-4 font-semibold text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {history.map((h) => (
                <tr key={h.id} className="hover:bg-slate-50 transition">
                  <td className="py-2.5 px-4 font-mono text-slate-500">#{h.id}</td>
                  <td className="py-2.5 px-4 font-medium text-slate-800">{h.dataset_name}</td>
                  <td className="py-2.5 px-4 capitalize text-slate-600">
                    <span className="px-2 py-0.5 rounded-full bg-slate-100 font-medium">
                      {h.analysis_type?.replace('_', ' ')}
                    </span>
                  </td>
                  <td className="py-2.5 px-4 font-medium text-blue-600">{h.model_name || 'N/A'}</td>
                  <td className="py-2.5 px-4 text-slate-600">
                    {h.metrics?.accuracy ? `Acc: ${(h.metrics.accuracy * 100).toFixed(1)}%` : (
                      h.metrics?.anomaly_count !== undefined ? `${h.metrics.anomaly_count} Anomalies Detected` : 'Completed'
                    )}
                  </td>
                  <td className="py-2.5 px-4 text-slate-500">{new Date(h.created_at).toLocaleString()}</td>
                  <td className="py-2.5 px-4 text-right space-x-2">
                    <button
                      onClick={() => setSelectedAnalysis(h)}
                      className="px-2.5 py-1 text-xs bg-slate-100 hover:bg-slate-200 text-slate-700 rounded transition inline-flex items-center space-x-1"
                    >
                      <Eye className="w-3.5 h-3.5" />
                      <span>Details</span>
                    </button>
                    <button
                      onClick={() => platformService.downloadPdfReport(h.id)}
                      className="px-2.5 py-1 text-xs bg-blue-50 hover:bg-blue-100 text-blue-600 rounded transition inline-flex items-center space-x-1"
                    >
                      <FileText className="w-3.5 h-3.5" />
                      <span>PDF</span>
                    </button>
                    <button
                      onClick={() => handleDelete(h.id)}
                      className="px-2.5 py-1 text-xs bg-rose-50 hover:bg-rose-100 text-rose-600 rounded transition"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </td>
                </tr>
              ))}
              {history.length === 0 && (
                <tr>
                  <td colSpan={7} className="py-8 text-center text-slate-400">
                    No historical analysis runs yet. Execute an anomaly detection or model training run to populate this log.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Analysis Detail Modal */}
      {selectedAnalysis && (
        <div className="fixed inset-0 bg-slate-900/40 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-xl shadow-xl border border-slate-200 max-w-lg w-full p-6 space-y-4">
            <div className="flex justify-between items-center">
              <div>
                <h3 className="text-base font-semibold text-slate-900">Analysis Details #{selectedAnalysis.id}</h3>
                <p className="text-xs text-slate-500">{selectedAnalysis.analysis_type?.replace('_', ' ').toUpperCase()} | {selectedAnalysis.dataset_name}</p>
              </div>
              <button onClick={() => setSelectedAnalysis(null)} className="text-slate-400 hover:text-slate-600">
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="space-y-3 text-xs">
              <div>
                <span className="font-semibold text-slate-700 block mb-1">Execution Parameters:</span>
                <pre className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-slate-800 font-mono text-[11px] overflow-x-auto">
                  {JSON.stringify(selectedAnalysis.parameters, null, 2)}
                </pre>
              </div>

              <div>
                <span className="font-semibold text-slate-700 block mb-1">Measured Performance Metrics:</span>
                <pre className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-slate-800 font-mono text-[11px] overflow-x-auto">
                  {JSON.stringify(selectedAnalysis.metrics, null, 2)}
                </pre>
              </div>
            </div>

            <div className="flex justify-between items-center pt-2">
              <span className="text-[11px] text-slate-400">{new Date(selectedAnalysis.created_at).toLocaleString()}</span>
              <div className="space-x-2">
                <button
                  onClick={() => platformService.downloadCsvReport(selectedAnalysis.id)}
                  className="px-3 py-1.5 border border-slate-200 text-slate-700 rounded-lg hover:bg-slate-50 text-xs font-medium"
                >
                  Download CSV
                </button>
                <button
                  onClick={() => platformService.downloadPdfReport(selectedAnalysis.id)}
                  className="px-3 py-1.5 bg-blue-600 hover:bg-blue-700 text-white rounded-lg text-xs font-semibold shadow"
                >
                  Download PDF Report
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
