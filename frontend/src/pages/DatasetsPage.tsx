import React, { useState, useEffect } from 'react';
import { platformService } from '../services/api';
import {
  Upload,
  Trash2,
  Eye,
  FileSpreadsheet,
  AlertCircle,
  CheckCircle,
  Sliders,
  X
} from 'lucide-react';

export const DatasetsPage: React.FC = () => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDataset, setSelectedDataset] = useState<any>(null);
  const [previewData, setPreviewData] = useState<any[]>([]);
  const [uploading, setUploading] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  // Preprocessing modal state
  const [showPreprocessModal, setShowPreprocessModal] = useState(false);
  const [prepStrategy, setPrepStrategy] = useState('mean');
  const [removeDuplicates, setRemoveDuplicates] = useState(true);
  const [normalizeNumerical, setNormalizeNumerical] = useState(false);
  const [prepSummary, setPrepSummary] = useState<any>(null);

  useEffect(() => {
    loadDatasets();
  }, []);

  const loadDatasets = async () => {
    try {
      const data = await platformService.getDatasets();
      setDatasets(data);
      if (data.length > 0 && !selectedDataset) {
        loadDatasetDetails(data[0].id);
      }
    } catch (err) {
      console.error(err);
    }
  };

  const loadDatasetDetails = async (id: number) => {
    try {
      const data = await platformService.getDataset(id);
      setSelectedDataset(data);
      setPreviewData(data.preview_data || []);
      setPrepSummary(null);
    } catch (err) {
      console.error(err);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (!file.name.endsWith('.csv')) {
      alert('Only .csv files are supported.');
      return;
    }

    try {
      setUploading(true);
      setMessage(null);
      const res = await platformService.uploadDataset(file);
      setMessage('Dataset uploaded and analyzed successfully!');
      await loadDatasets();
      if (res.dataset) {
        setSelectedDataset(res.dataset);
        setPreviewData(res.dataset.preview_data || []);
      }
    } catch (err: any) {
      alert(err.response?.data?.detail || 'Upload failed.');
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (id: number) => {
    if (!confirm('Are you sure you want to delete this dataset and all related model references?')) return;
    try {
      await platformService.deleteDataset(id);
      if (selectedDataset?.id === id) {
        setSelectedDataset(null);
        setPreviewData([]);
      }
      loadDatasets();
    } catch (err) {
      console.error(err);
    }
  };

  const handleRunPreprocess = async () => {
    if (!selectedDataset) return;
    try {
      const res = await platformService.preprocessDataset(selectedDataset.id, {
        missing_value_strategy: prepStrategy,
        remove_duplicates: removeDuplicates,
        normalize_numerical: normalizeNumerical,
      });
      setPrepSummary(res.summary);
      setPreviewData(res.preview || []);
      setShowPreprocessModal(false);
    } catch (err: any) {
      alert(err.response?.data?.detail || 'Preprocessing failed.');
    }
  };

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex justify-between items-center">
        <div>
          <h2 className="text-2xl font-bold text-slate-900 tracking-tight">Dataset Management</h2>
          <p className="text-sm text-slate-500 mt-0.5">Upload, inspect data schemas, assess quality metrics, and configure preprocessing</p>
        </div>

        {/* Upload Button */}
        <label htmlFor="datasetCsvUpload" className="cursor-pointer inline-flex items-center space-x-2 px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold rounded-lg shadow transition">
          <Upload className="w-4 h-4" />
          <span>{uploading ? 'Analyzing CSV...' : 'Upload Sensor CSV'}</span>
          <input id="datasetCsvUpload" name="datasetCsvUpload" type="file" accept=".csv" onChange={handleFileUpload} className="hidden" disabled={uploading} />
        </label>
      </div>

      {message && (
        <div className="p-3 bg-emerald-50 border border-emerald-200 text-emerald-800 rounded-lg text-xs flex items-center space-x-2">
          <CheckCircle className="w-4 h-4 text-emerald-600 shrink-0" />
          <span>{message}</span>
        </div>
      )}

      {/* Dataset List Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-4 border-b border-slate-100 flex justify-between items-center">
          <h3 className="text-sm font-semibold text-slate-800">Uploaded Datasets ({datasets.length})</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
              <tr>
                <th className="py-2.5 px-4 font-semibold">Dataset Name</th>
                <th className="py-2.5 px-4 font-semibold">Type</th>
                <th className="py-2.5 px-4 font-semibold">Records</th>
                <th className="py-2.5 px-4 font-semibold">Size</th>
                <th className="py-2.5 px-4 font-semibold">Uploaded</th>
                <th className="py-2.5 px-4 font-semibold text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {datasets.map((d) => {
                const isSelected = selectedDataset?.id === d.id;
                return (
                  <tr key={d.id} className={`${isSelected ? 'bg-blue-50/50' : 'hover:bg-slate-50'} transition`}>
                    <td className="py-3 px-4 font-medium text-slate-800 flex items-center space-x-2">
                      <FileSpreadsheet className="w-4 h-4 text-blue-500" />
                      <span>{d.original_name}</span>
                    </td>
                    <td className="py-3 px-4">
                      <span className="capitalize px-2 py-0.5 rounded-full text-[11px] font-medium bg-slate-100 text-slate-700">
                        {d.dataset_type.replace('_', ' ')}
                      </span>
                    </td>
                    <td className="py-3 px-4 text-slate-600">{d.record_count.toLocaleString()}</td>
                    <td className="py-3 px-4 text-slate-500">{(d.file_size_bytes / 1024).toFixed(1)} KB</td>
                    <td className="py-3 px-4 text-slate-500">{new Date(d.created_at).toLocaleDateString()}</td>
                    <td className="py-3 px-4 text-right space-x-2">
                      <button
                        onClick={() => loadDatasetDetails(d.id)}
                        className="px-2.5 py-1 text-xs bg-slate-100 hover:bg-slate-200 text-slate-700 rounded transition inline-flex items-center space-x-1"
                      >
                        <Eye className="w-3.5 h-3.5" />
                        <span>Inspect</span>
                      </button>
                      <button
                        onClick={() => handleDelete(d.id)}
                        className="px-2.5 py-1 text-xs bg-rose-50 hover:bg-rose-100 text-rose-600 rounded transition inline-flex items-center space-x-1"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        <span>Delete</span>
                      </button>
                    </td>
                  </tr>
                );
              })}
              {datasets.length === 0 && (
                <tr>
                  <td colSpan={6} className="py-8 text-center text-slate-400">
                    No datasets uploaded yet. Upload a CSV file above.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Selected Dataset Inspection & Preview */}
      {selectedDataset && (
        <div className="space-y-6">
          {/* Quality Assessment & Preprocessing Bar */}
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-800">Data Quality & Schema Summary: {selectedDataset.original_name}</h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Total Rows: {selectedDataset.record_count} | Duplicates: {selectedDataset.column_info?.duplicate_count ?? 0} | Columns: {Object.keys(selectedDataset.column_info?.columns || {}).length}
              </p>
            </div>
            <button
              onClick={() => setShowPreprocessModal(true)}
              className="px-4 py-2 bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold rounded-lg shadow-sm transition inline-flex items-center space-x-2"
            >
              <Sliders className="w-4 h-4" />
              <span>Configure Preprocessing</span>
            </button>
          </div>

          {prepSummary && (
            <div className="p-4 bg-blue-50 border border-blue-200 text-blue-900 rounded-xl text-xs space-y-1">
              <div className="font-semibold text-blue-950">Preprocessing Completed:</div>
              {prepSummary.operations?.map((op: string, idx: number) => (
                <div key={idx} className="flex items-center space-x-1.5 text-blue-800">
                  <span>•</span>
                  <span>{op}</span>
                </div>
              ))}
            </div>
          )}

          {/* Columns Inspection Grid */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden p-4">
            <h4 className="text-xs font-semibold text-slate-800 uppercase tracking-wider mb-3">Detected Column Types & Missingness</h4>
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3">
              {Object.entries(selectedDataset.column_info?.columns || {}).map(([colName, colMeta]: [string, any]) => (
                <div key={colName} className="p-3 bg-slate-50 rounded-lg border border-slate-200/70 text-xs">
                  <div className="font-semibold text-slate-900 truncate" title={colName}>{colName}</div>
                  <div className="flex justify-between items-center mt-1 text-[11px] text-slate-500">
                    <span className="capitalize px-1.5 py-0.5 bg-slate-200 rounded text-slate-700">{colMeta.type}</span>
                    <span>{colMeta.dtype}</span>
                  </div>
                  <div className="mt-2 text-[11px] flex justify-between">
                    <span className="text-slate-500">Missing:</span>
                    <span className={colMeta.missing_count > 0 ? 'text-amber-600 font-semibold' : 'text-emerald-600 font-medium'}>
                      {colMeta.missing_count} ({colMeta.missing_percentage}%)
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Data Preview Table */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="p-4 border-b border-slate-100 flex justify-between items-center">
              <h4 className="text-xs font-semibold text-slate-800 uppercase tracking-wider">Preview (First 20 Records)</h4>
            </div>
            <div className="overflow-x-auto max-h-96">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-200 sticky top-0">
                  <tr>
                    {previewData.length > 0 &&
                      Object.keys(previewData[0]).map((key) => (
                        <th key={key} className="py-2.5 px-4 font-semibold whitespace-nowrap">{key}</th>
                      ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                  {previewData.map((row, rIdx) => (
                    <tr key={rIdx} className="hover:bg-slate-50">
                      {Object.values(row).map((val: any, cIdx) => (
                        <td key={cIdx} className="py-2 px-4 whitespace-nowrap text-slate-700">{String(val)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Preprocessing Modal */}
      {showPreprocessModal && (
        <div className="fixed inset-0 bg-slate-900/40 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-xl shadow-xl border border-slate-200 max-w-md w-full p-6 space-y-4">
            <div className="flex justify-between items-center">
              <h3 className="text-base font-semibold text-slate-900">Preprocess Dataset</h3>
              <button onClick={() => setShowPreprocessModal(false)} className="text-slate-400 hover:text-slate-600">
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="space-y-3 text-xs">
              <div>
                <label htmlFor="imputationStrategy" className="font-medium text-slate-700 block mb-1">Missing Value Imputation Strategy</label>
                <select
                  id="imputationStrategy"
                  name="imputationStrategy"
                  value={prepStrategy}
                  onChange={(e) => setPrepStrategy(e.target.value)}
                  className="w-full p-2 border border-slate-200 rounded-lg bg-slate-50 focus:outline-none focus:ring-1 focus:ring-blue-500"
                >
                  <option value="mean">Mean Imputation</option>
                  <option value="median">Median Imputation</option>
                  <option value="interpolate">Linear Interpolation</option>
                  <option value="ffill">Forward Fill (Time-Series)</option>
                  <option value="drop">Drop Incomplete Rows</option>
                </select>
              </div>

              <div className="flex items-center space-x-2 pt-1">
                <input
                  type="checkbox"
                  id="remDups"
                  name="remDups"
                  checked={removeDuplicates}
                  onChange={(e) => setRemoveDuplicates(e.target.checked)}
                  className="rounded text-blue-600 focus:ring-blue-500"
                />
                <label htmlFor="remDups" className="text-slate-700 font-medium">Remove Duplicate Records</label>
              </div>

              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  id="normNum"
                  name="normNum"
                  checked={normalizeNumerical}
                  onChange={(e) => setNormalizeNumerical(e.target.checked)}
                  className="rounded text-blue-600 focus:ring-blue-500"
                />
                <label htmlFor="normNum" className="text-slate-700 font-medium">Standard-Scale Numerical Features</label>
              </div>
            </div>

            <div className="flex justify-end space-x-2 pt-2">
              <button
                onClick={() => setShowPreprocessModal(false)}
                className="px-3 py-1.5 border border-slate-200 text-slate-600 rounded-lg hover:bg-slate-50 text-xs font-medium"
              >
                Cancel
              </button>
              <button
                onClick={handleRunPreprocess}
                className="px-4 py-1.5 bg-blue-600 hover:bg-blue-700 text-white rounded-lg text-xs font-semibold shadow"
              >
                Apply Preprocessing
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
