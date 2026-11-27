import React from "react";
import {
  LayoutDashboard,
  Database,
  Network,
  BrainCircuit,
  GraduationCap,
  Server,
  Scale,
  FileSpreadsheet,
  SlidersHorizontal,
  ClipboardCheck,
  Activity,
} from "lucide-react";

const NAV_GROUPS = [
  {
    group: "Core Analytics",
    items: [
      { id: "dashboard", label: "Overview Dashboard", icon: LayoutDashboard, description: "Cohort KPIs & activity" },
      { id: "dataset", label: "Dataset Intelligence", icon: Database, description: "Schema, audit & upload" },
      { id: "clustering", label: "Cohort Analysis", icon: Network, description: "K-Means academic groups" },
    ],
  },
  {
    group: "Prediction & XAI",
    items: [
      { id: "prediction", label: "Risk Prediction & XAI", icon: BrainCircuit, description: "Multi-stage risk & SHAP" },
      { id: "batch", label: "Batch Prediction", icon: FileSpreadsheet, description: "Bulk CSV cohort scoring" },
      { id: "whatif", label: "What-If Simulator", icon: SlidersHorizontal, description: "Counterfactual sensitivity" },
    ],
  },
  {
    group: "Research & Workflows",
    items: [
      { id: "comparison", label: "Model Research Lab", icon: Scale, description: "Benchmarks, fairness & CV" },
      { id: "students", label: "Student Interventions", icon: ClipboardCheck, description: "Advisor plans & tracking" },
      { id: "admin", label: "Governance & Monitor", icon: Activity, description: "Registry, drift & logs" },
    ],
  },
];

export default function Sidebar({ activeTab, setActiveTab, health }) {
  return (
    <aside className="w-64 bg-navy-900 text-white flex flex-col shrink-0 border-r border-navy-800 shadow-xl">
      <div className="p-4 border-b border-navy-800/80">
        <div className="flex items-center space-x-3">
          <div className="p-2 bg-navy-700/80 rounded-xl text-blue-300 shadow-inner">
            <GraduationCap className="w-5 h-5" />
          </div>
          <div>
            <div className="text-[10px] font-bold tracking-wider uppercase text-blue-300">
              MIT Academy of Engineering
            </div>
            <h1 className="font-bold text-sm tracking-tight text-white leading-tight mt-0.5">
              Student Success AI
            </h1>
          </div>
        </div>
        <div className="mt-2.5 inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-medium bg-navy-800 text-blue-200 border border-navy-700">
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 mr-1.5"></span>
          v2.0 Early Warning Platform
        </div>
      </div>

      <nav className="flex-1 p-3 space-y-4 overflow-y-auto">
        {NAV_GROUPS.map((grp) => (
          <div key={grp.group} className="space-y-1">
            <div className="px-3 py-1 text-[10px] font-semibold tracking-wider text-navy-300 uppercase">
              {grp.group}
            </div>
            {grp.items.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id)}
                  className={`w-full flex items-start space-x-2.5 px-3 py-2 rounded-lg text-left transition-all duration-150 ${
                    isActive
                      ? "bg-navy-700 text-white shadow-md font-semibold border-l-4 border-blue-400"
                      : "text-navy-200 hover:bg-navy-800 hover:text-white"
                  }`}
                >
                  <Icon className={`w-4 h-4 mt-0.5 shrink-0 ${isActive ? "text-blue-300" : "text-navy-400"}`} />
                  <div>
                    <div className="text-xs leading-snug">{item.label}</div>
                    <div className="text-[10px] text-navy-300 font-normal opacity-90 leading-tight">
                      {item.description}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        ))}
      </nav>

      <div className="p-3.5 border-t border-navy-800 bg-navy-950/60">
        <div className="flex items-center justify-between text-xs mb-2">
          <span className="text-navy-300 flex items-center gap-1.5">
            <Server className="w-3.5 h-3.5 text-navy-400" />
            Backend API
          </span>
          <span
            className={`px-2 py-0.5 rounded-full text-[10px] font-medium ${
              health?.status === "healthy"
                ? "bg-emerald-950 text-emerald-300 border border-emerald-800"
                : "bg-amber-950 text-amber-300 border border-amber-800"
            }`}
          >
            {health?.status === "healthy" ? "Online" : "Connecting..."}
          </span>
        </div>
        <div className="text-[11px] text-navy-300 space-y-1">
          <div className="flex justify-between">
            <span>Active Records:</span>
            <span className="text-white font-medium">{health?.dataset_records || 4424}</span>
          </div>
          <div className="flex justify-between">
            <span>Database:</span>
            <span className={health?.database_connected ? "text-emerald-400 font-medium" : "text-amber-400"}>
              {health?.database_connected ? "SQLite Connected" : "Checking"}
            </span>
          </div>
          <div className="flex justify-between">
            <span>Weka Bridge:</span>
            <span className={health?.weka_ready ? "text-emerald-400 font-medium" : "text-amber-400"}>
              {health?.weka_bridge_ready ? "Fast Worker" : health?.weka_ready ? "CLI Ready" : "Pending"}
            </span>
          </div>
        </div>
      </div>
    </aside>
  );
}
