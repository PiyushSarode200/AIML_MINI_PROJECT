import React, { useState, useEffect } from "react";
import {
  Users,
  Layers,
  GraduationCap,
  Network,
  Activity,
  CheckCircle2,
  ArrowRight,
  BarChart3,
  Award,
  History,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
} from "recharts";
import StatCard from "../components/StatCard";
import DisclaimerBanner from "../components/DisclaimerBanner";
import { api } from "../services/api";

const TARGET_COLORS = {
  Graduate: "#10b981",
  Dropout: "#ef4444",
  Enrolled: "#f59e0b",
};

const CLUSTER_COLORS = ["#3b82f6", "#8b5cf6", "#06b6d4", "#f97316"];

function getBadgeStyle(cls) {
  switch (cls) {
    case "Graduate":
      return "bg-emerald-100 text-emerald-800 border-emerald-200";
    case "Dropout":
      return "bg-rose-100 text-rose-800 border-rose-200";
    default:
      return "bg-amber-100 text-amber-800 border-amber-200";
  }
}

export default function Dashboard({ summary, clustering, comparison, health, setActiveTab }) {
  const [recentPredictions, setRecentPredictions] = useState([]);

  useEffect(() => {
    let active = true;
    api.getRecentPredictions().then((res) => {
      if (active && res.success && res.data) {
        setRecentPredictions(res.data);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const totalStudents = summary?.total_records || 0;
  const totalFeatures = summary?.total_features || 36;
  const targetDist = summary?.target_distribution || {};
  const sem2Models = comparison?.models || [];
  const recommendedModel = sem2Models.find((m) => m.is_recommended) || sem2Models[0];

  const targetChartData = Object.entries(targetDist).map(([name, data]) => ({
    name,
    count: data.count,
    percentage: data.percentage,
    fill: TARGET_COLORS[name] || "#64748b",
  }));

  const clusterChartData = (clustering?.cluster_distribution || []).map((c, idx) => ({
    name: c.cluster,
    count: c.count,
    percentage: c.percentage,
    fill: CLUSTER_COLORS[idx % CLUSTER_COLORS.length],
  }));

  const academicData = [
    {
      metric: "Admission Grade",
      avg: summary?.academic_highlights?.["Admission grade"]?.mean ?? "-",
      scale: "/200",
    },
    {
      metric: "1st Sem Approved",
      avg: summary?.academic_highlights?.["Curricular units 1st sem (approved)"]?.mean ?? "-",
      scale: "units",
    },
    {
      metric: "2nd Sem Approved",
      avg: summary?.academic_highlights?.["Curricular units 2nd sem (approved)"]?.mean ?? "-",
      scale: "units",
    },
    {
      metric: "Age at Enrollment",
      avg: summary?.academic_highlights?.["Age at enrollment"]?.mean ?? "-",
      scale: "years",
    },
  ];

  return (
    <div className="space-y-6">
      <DisclaimerBanner />

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Active Dataset Records"
          value={totalStudents.toLocaleString()}
          subtitle={summary?.dataset_label || "UCI Benchmark Dataset"}
          icon={Users}
          color="blue"
          badge={summary?.is_custom_upload ? "Uploaded" : "Benchmark"}
        />
        <StatCard
          title="Canonical Attributes"
          value={totalFeatures}
          subtitle="3 Temporal Checkpoints (A/B/C)"
          icon={Layers}
          color="purple"
          badge="36 Features"
        />
        <StatCard
          title="Cohort Graduation Rate"
          value={`${targetDist.Graduate?.percentage ?? "-"}%`}
          subtitle={`${(targetDist.Graduate?.count ?? 0).toLocaleString()} graduates`}
          icon={GraduationCap}
          color="emerald"
        />
        <StatCard
          title="Cohort Dropout Rate"
          value={`${targetDist.Dropout?.percentage ?? "-"}%`}
          subtitle={`${(targetDist.Dropout?.count ?? 0).toLocaleString()} discontinued`}
          icon={Activity}
          color="rose"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm col-span-1 lg:col-span-2">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="font-bold text-navy-950 text-base">Student Outcome Distribution (Target)</h3>
              <p className="text-xs text-slate-500">Observed class distribution across Dropout, Enrolled, and Graduate</p>
            </div>
            <button
              onClick={() => setActiveTab("dataset")}
              className="text-xs font-semibold text-navy-700 hover:text-navy-900 inline-flex items-center gap-1"
            >
              Explore Data <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={targetChartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="name" tick={{ fontSize: 12, fill: "#475569" }} />
                <YAxis tick={{ fontSize: 12, fill: "#475569" }} />
                <Tooltip
                  formatter={(val, _name, item) => [`${val} students (${item.payload.percentage}%)`, "Count"]}
                  contentStyle={{ backgroundColor: "#0f243d", color: "#fff", borderRadius: "8px", fontSize: "12px" }}
                />
                <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                  {targetChartData.map((entry, idx) => (
                    <Cell key={`cell-${idx}`} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="grid grid-cols-3 gap-3 mt-4 pt-4 border-t border-slate-100 text-center">
            {targetChartData.map((t) => (
              <div key={t.name} className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                <div className="text-xs font-medium text-slate-600">{t.name}</div>
                <div className="text-lg font-bold text-navy-950">{t.count.toLocaleString()}</div>
                <div className="text-[11px] font-semibold text-slate-500">{t.percentage}% of cohort</div>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-2">
              <h3 className="font-bold text-navy-950 text-base">Unsupervised Cohorts</h3>
              <span className="text-[11px] px-2 py-0.5 rounded-full font-semibold bg-blue-100 text-navy-800">
                k = {clustering?.n_clusters || 3}
              </span>
            </div>
            <p className="text-xs text-slate-500 mb-4">K-Means segmentation profile</p>

            <div className="h-44">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={clusterChartData}
                    cx="50%"
                    cy="50%"
                    innerRadius={45}
                    outerRadius={70}
                    paddingAngle={3}
                    dataKey="count"
                  >
                    {clusterChartData.map((entry, idx) => (
                      <Cell key={`pie-${idx}`} fill={entry.fill} />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(val, _name, item) => [`${val} students (${item.payload.percentage}%)`, item.payload.name]}
                    contentStyle={{ backgroundColor: "#0f243d", color: "#fff", borderRadius: "8px", fontSize: "12px" }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>

            <div className="space-y-2 mt-2">
              {clusterChartData.map((c) => (
                <div key={c.name} className="flex items-center justify-between text-xs">
                  <div className="flex items-center space-x-2">
                    <span className="w-3 h-3 rounded-full" style={{ backgroundColor: c.fill }}></span>
                    <span className="font-medium text-slate-700">{c.name}</span>
                  </div>
                  <span className="font-semibold text-navy-950">{c.count} ({c.percentage}%)</span>
                </div>
              ))}
            </div>
          </div>

          <button
            onClick={() => setActiveTab("clustering")}
            className="w-full mt-4 py-2 px-3 bg-navy-50 hover:bg-navy-100 text-navy-800 text-xs font-semibold rounded-lg border border-navy-200 transition-colors flex items-center justify-center gap-1.5"
          >
            <Network className="w-4 h-4" /> Explore Cohort Analysis
          </button>
        </div>
      </div>

      {recentPredictions.length > 0 && (
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between mb-3">
            <h3 className="font-bold text-navy-950 text-base flex items-center gap-2">
              <History className="w-4 h-4 text-navy-700" /> Recent Prediction Audit Log
            </h3>
            <span className="text-[11px] text-slate-500 font-medium">Persisted SQLite Telemetry</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead className="bg-slate-50 text-slate-600 font-semibold text-[11px] border-b border-slate-200">
                <tr>
                  <th className="p-2.5">Timestamp</th>
                  <th className="p-2.5">Checkpoint</th>
                  <th className="p-2.5">Model</th>
                  <th className="p-2.5">Predicted Outcome</th>
                  <th className="p-2.5">Dropout Risk %</th>
                  <th className="p-2.5">Risk Tier</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-medium text-slate-800">
                {recentPredictions.slice(0, 6).map((p) => (
                  <tr key={p.id} className="hover:bg-slate-50/60">
                    <td className="p-2.5 text-slate-500 text-[11px]">{p.timestamp}</td>
                    <td className="p-2.5 text-slate-600">{p.checkpoint || "semester_2"}</td>
                    <td className="p-2.5 font-mono text-[11px]">{p.model_used}</td>
                    <td className="p-2.5">
                      <span className={`px-2 py-0.5 rounded text-[11px] font-bold border ${getBadgeStyle(p.predicted_class)}`}>
                        {p.predicted_class}
                      </span>
                    </td>
                    <td className="p-2.5 font-bold">{p.dropout_probability ?? "-"}%</td>
                    <td className="p-2.5 text-slate-700 font-semibold">{p.risk_level}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-bold text-navy-950 text-base flex items-center gap-2">
              <BarChart3 className="w-5 h-5 text-navy-700" /> Verified ML Pipeline Status
            </h3>
            <span className="text-xs px-2.5 py-0.5 rounded-full bg-slate-100 text-slate-700 font-medium border border-slate-200">
              Registry v2.0
            </span>
          </div>

          <div className="space-y-3">
            <div className="p-3.5 rounded-lg bg-emerald-50/60 border border-emerald-200 flex items-start justify-between">
              <div>
                <div className="flex items-center space-x-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                  <span className="font-bold text-sm text-emerald-950">K-Means Cohort Segmentation</span>
                </div>
                <p className="text-xs text-emerald-900 mt-1">
                  Silhouette: <strong>{clustering?.silhouette_score ?? "-"}</strong> | Davies-Bouldin:{" "}
                  <strong>{clustering?.davies_bouldin_index ?? "-"}</strong>
                </p>
              </div>
              <span className="text-[11px] font-semibold px-2 py-0.5 rounded bg-emerald-200/60 text-emerald-900">
                Active
              </span>
            </div>

            <div className="p-3.5 rounded-lg bg-emerald-50/60 border border-emerald-200 flex items-start justify-between">
              <div>
                <div className="flex items-center space-x-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                  <span className="font-bold text-sm text-emerald-950">Recommended Checkpoint Model</span>
                </div>
                <p className="text-xs text-emerald-900 mt-1">
                  <strong>{recommendedModel?.model_name || "Loading..."}</strong> • Test Acc:{" "}
                  <strong>{recommendedModel?.accuracy ?? "-"}%</strong> • Macro F1:{" "}
                  <strong>{recommendedModel?.macro_f1 ?? "-"}%</strong>
                </p>
                <p className="text-[11px] text-emerald-800 mt-0.5">
                  Thresholds: Moderate &ge; {Math.round((health?.thresholds?.moderate_risk ?? 0.3) * 100)}%, High &ge;{" "}
                  {Math.round((health?.thresholds?.high_risk ?? 0.5) * 100)}%
                </p>
              </div>
              <button
                onClick={() => setActiveTab("comparison")}
                className="text-[11px] font-semibold px-2.5 py-1 rounded bg-navy-900 text-white hover:bg-navy-800"
              >
                Research Lab
              </button>
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-100 flex justify-between items-center text-xs">
            <span className="text-slate-500">Locked Stratified 80:20 Holdout (885 Students)</span>
            <button
              onClick={() => setActiveTab("prediction")}
              className="text-navy-700 font-semibold hover:underline inline-flex items-center gap-1"
            >
              Run Risk Assessment <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-bold text-navy-950 text-base flex items-center gap-2">
              <Award className="w-5 h-5 text-navy-700" /> Cohort Baseline Statistics
            </h3>
            <span className="text-xs px-2.5 py-0.5 rounded-full bg-slate-100 text-slate-700 font-medium border border-slate-200">
              {totalStudents.toLocaleString()} Students
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3">
            {academicData.map((item) => (
              <div key={item.metric} className="p-3 bg-slate-50 rounded-lg border border-slate-200">
                <div className="text-[11px] font-medium text-slate-500 uppercase">{item.metric}</div>
                <div className="text-xl font-bold text-navy-950 mt-1">
                  {item.avg} <span className="text-xs font-normal text-slate-500">{item.scale}</span>
                </div>
              </div>
            ))}
          </div>

          <div className="mt-4 p-3 bg-navy-50/50 rounded-lg border border-navy-100 text-xs text-navy-900 leading-relaxed">
            <strong>Scientific Caution:</strong> Benchmark metrics reflect Portuguese higher education records (Realinho et al., 2022). Local calibration is required before institutional rollout.
          </div>
        </div>
      </div>
    </div>
  );
}
