import axios from 'axios';

// Resolve API base URL from Vite environment variable with smart fallback
const resolveApiBaseUrl = (): string => {
  const envUrl = import.meta.env.VITE_API_BASE_URL;
  if (!envUrl) {
    return 'http://localhost:8000/api';
  }
  const cleanUrl = envUrl.trim().replace(/\/+$/, '');
  return cleanUrl.endsWith('/api') ? cleanUrl : `${cleanUrl}/api`;
};

export const API_BASE_URL = resolveApiBaseUrl();

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 45000,
});

export default api;

export const platformService = {
  // Dashboard
  getDashboardStats: async () => {
    const res = await api.get('/dashboard/stats');
    return res.data;
  },

  // Datasets
  getDatasets: async () => {
    const res = await api.get('/datasets');
    return res.data;
  },
  getDataset: async (id: number) => {
    const res = await api.get(`/datasets/${id}`);
    return res.data;
  },
  uploadDataset: async (file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    const res = await api.post('/datasets/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return res.data;
  },
  deleteDataset: async (id: number) => {
    const res = await api.delete(`/datasets/${id}`);
    return res.data;
  },
  preprocessDataset: async (id: number, params: any) => {
    const res = await api.post(`/datasets/${id}/preprocess`, params);
    return res.data;
  },

  // Temperature Analysis & LSTM Forecasting
  getTemperatureAnalysis: async (datasetId: number, machineId?: string) => {
    const params = machineId ? { machine_id: machineId } : {};
    const res = await api.get(`/temperature/${datasetId}/analysis`, { params });
    return res.data;
  },
  getTemperatureForecast: async (params: {
    dataset_id: number;
    machine_id?: string;
    model_id?: number;
    horizon_minutes?: number;
    sequence_length?: number;
    time_anchor?: string;
  }) => {
    const res = await api.post('/temperature/forecast', params);
    return res.data;
  },
  getPredictiveWarnings: async (params?: {
    machine_id?: string;
    risk_category?: string;
    status?: string;
  }) => {
    const res = await api.get('/temperature/warnings', { params });
    return res.data;
  },
  updateWarningStatus: async (warningId: number, status: string) => {
    const res = await api.patch(`/temperature/warnings/${warningId}/status`, { status });
    return res.data;
  },

  // Operating Hours Analysis
  getOperatingHoursAnalysis: async (datasetId: number, machineId?: string) => {
    const params = machineId ? { machine_id: machineId } : {};
    const res = await api.get(`/operating-hours/${datasetId}/analysis`, { params });
    return res.data;
  },

  // Anomaly Detection
  detectAnomalies: async (params: {
    dataset_id: number;
    features: string[];
    contamination: number;
    n_estimators: number;
    machine_id_filter?: string;
  }) => {
    const res = await api.post('/anomaly/detect', params);
    return res.data;
  },

  // Models
  getModels: async () => {
    const res = await api.get('/models');
    return res.data;
  },
  getModel: async (id: number) => {
    const res = await api.get(`/models/${id}`);
    return res.data;
  },
  trainModel: async (params: {
    dataset_id: number;
    name: string;
    algorithm: string;
    task_type: string;
    target_column?: string;
    feature_columns: string[];
    hyperparameters?: any;
    test_size?: number;
    sequence_length?: number;
  }) => {
    const res = await api.post('/models/train', params);
    return res.data;
  },
  deleteModel: async (id: number) => {
    const res = await api.delete(`/models/${id}`);
    return res.data;
  },

  // Predictions
  createPrediction: async (params: {
    model_id: number;
    dataset_id?: number;
    machine_id?: string;
    features: Record<string, any>;
  }) => {
    const res = await api.post('/predictions', params);
    return res.data;
  },
  getRecentPredictions: async () => {
    const res = await api.get('/predictions/recent');
    return res.data;
  },

  // Analysis History
  getAnalysisHistory: async () => {
    const res = await api.get('/analysis/history');
    return res.data;
  },
  getAnalysisDetail: async (id: number) => {
    const res = await api.get(`/analysis/${id}`);
    return res.data;
  },
  deleteAnalysis: async (id: number) => {
    const res = await api.delete(`/analysis/${id}`);
    return res.data;
  },

  // Reports
  downloadPdfReport: (analysisId: number) => {
    window.open(`${API_BASE_URL}/reports/${analysisId}/pdf`, '_blank');
  },
  downloadCsvReport: (analysisId: number) => {
    window.open(`${API_BASE_URL}/reports/${analysisId}/csv`, '_blank');
  },

  // Settings
  getSettings: async () => {
    const res = await api.get('/settings');
    return res.data;
  },
  updateSettings: async (settings: any) => {
    const res = await api.post('/settings', settings);
    return res.data;
  },
  syncModels: async () => {
    const res = await api.post('/settings/sync-models');
    return res.data;
  },
};
