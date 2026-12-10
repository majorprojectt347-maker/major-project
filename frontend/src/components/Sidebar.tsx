import React from 'react';
import {
  LayoutDashboard,
  Database,
  Thermometer,
  Clock,
  AlertTriangle,
  ShieldAlert,
  Cpu,
  History,
  FileText,
  Settings,
  Activity
} from 'lucide-react';

interface SidebarProps {
  currentTab: string;
  onSelectTab: (tab: string) => void;
}

const navItems = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'datasets', label: 'Dataset Management', icon: Database },
  { id: 'temperature', label: 'Temperature Monitoring', icon: Thermometer },
  { id: 'operating-hours', label: 'Operating Hours', icon: Clock },
  { id: 'anomaly', label: 'Anomaly Detection', icon: AlertTriangle },
  { id: 'damage-prediction', label: 'Damage Prediction', icon: ShieldAlert },
  { id: 'model-performance', label: 'Model Performance', icon: Cpu },
  { id: 'analysis-history', label: 'Analysis History', icon: History },
  { id: 'reports', label: 'Reports', icon: FileText },
  { id: 'settings', label: 'Settings', icon: Settings },
];

export const Sidebar: React.FC<SidebarProps> = ({ currentTab, onSelectTab }) => {
  return (
    <aside className="w-64 bg-slate-900 text-slate-300 flex flex-col shrink-0 min-h-screen h-dvh sticky top-0 shadow-xl border-r border-slate-800">
      {/* Brand Header */}
      <div className="p-5 border-b border-slate-800 flex items-center space-x-3">
        <div className="w-10 h-10 rounded-lg bg-blue-600 flex items-center justify-center text-white shadow-md">
          <Activity className="w-6 h-6 animate-pulse" />
        </div>
        <div>
          <h1 className="text-base font-bold text-white tracking-wide">SensorOps ML</h1>
          <p className="text-xs text-slate-400">Predictive Maintenance</p>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = currentTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onSelectTab(item.id)}
              className={`w-full flex items-center space-x-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition-all ${
                isActive
                  ? 'bg-blue-600 text-white shadow-sm font-semibold'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
              }`}
            >
              <Icon className={`w-4 h-4 ${isActive ? 'text-white' : 'text-slate-400'}`} />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* System Status Footer */}
      <div className="p-4 border-t border-slate-800 bg-slate-950/40">
        <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
          <span>Engine Status</span>
          <span className="inline-flex items-center text-emerald-400 font-medium">
            <span className="w-2 h-2 rounded-full bg-emerald-500 mr-1.5 animate-ping"></span>
            Active
          </span>
        </div>
        <div className="text-[11px] text-slate-500">
          FastAPI + Scikit-Learn + XGBoost
        </div>
      </div>
    </aside>
  );
};
